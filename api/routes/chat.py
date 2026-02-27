"""
Chat route – REST, WebSocket, and SSE endpoints for clinical chat interactions.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Request, Depends
from fastapi.responses import StreamingResponse

from api.schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    HITLQueueItem,
    HITLQueueResponse,
)
from api.dependencies import (
    get_current_user,
    authenticate_websocket,
    require_permission,
)

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["chat"])

# ---------------------------------------------------------------------------
# Session store – maintains session_id continuity across requests
# ---------------------------------------------------------------------------
# Maps session_id → {patient_id, message_count, last_active}
_session_store: dict[str, dict] = {}
_MAX_SESSIONS: int = 10_000          # evict oldest sessions beyond this limit
_SESSION_TTL: float = 86_400.0       # 24 hours


def _evict_stale_sessions() -> None:
    """Remove sessions older than _SESSION_TTL, or oldest if over capacity."""
    import time
    now = time.time()
    # Remove expired sessions
    expired = [
        sid for sid, meta in _session_store.items()
        if now - meta.get("last_active", 0) > _SESSION_TTL
    ]
    for sid in expired:
        del _session_store[sid]

    # If still over capacity, evict oldest
    if len(_session_store) > _MAX_SESSIONS:
        sorted_sessions = sorted(
            _session_store.items(), key=lambda kv: kv[1].get("last_active", 0)
        )
        to_remove = len(_session_store) - _MAX_SESSIONS
        for sid, _ in sorted_sessions[:to_remove]:
            del _session_store[sid]


def _get_or_create_session(session_id: str | None, patient_id: str = "") -> str:
    """Return a consistent session_id, creating one if needed."""
    import time
    if session_id and session_id in _session_store:
        _session_store[session_id]["last_active"] = time.time()
        _session_store[session_id]["message_count"] += 1
        return session_id

    # Evict stale sessions before adding a new one
    _evict_stale_sessions()

    sid = session_id or str(uuid.uuid4())
    _session_store[sid] = {
        "patient_id": patient_id,
        "message_count": 1,
        "last_active": time.time(),
    }
    return sid


# ---------------------------------------------------------------------------
# Singleton orchestrator + graph (avoid re-creating on every request)
# ---------------------------------------------------------------------------

_orch = None
_hitl = None


def _get_orchestrator():
    global _orch, _hitl
    if _orch is None:
        from agents.orchestrator import Orchestrator
        _orch = Orchestrator()
        _hitl = _orch.hitl_agent
    return _orch


# ---------------------------------------------------------------------------
# POST /chat  – synchronous (request/response)
# ---------------------------------------------------------------------------

@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, user: dict = Depends(get_current_user)) -> ChatResponse:
    """Process a clinical query through the full LangGraph pipeline."""
    session_id = _get_or_create_session(req.session_id, req.patient_id)
    logger.info("chat_request", query=req.query[:120], session_id=session_id, user_id=user["user_id"])

    try:
        from graphs.clinical_graph import run_graph

        result = await run_graph(
            query=req.query,
            session_id=session_id,
            patient_id=req.patient_id,
        )
    except Exception as exc:
        logger.error("chat_graph_error", error=str(exc))
        # Fallback to orchestrator directly
        orch = _get_orchestrator()
        result = await orch.process_query(
            req.query, session_id, patient_id=req.patient_id,
        )

    return ChatResponse(
        trace_id=result.get("trace_id", ""),
        session_id=session_id,
        response=result.get("final_response") or result.get("response", ""),
        confidence=float(result.get("confidence", 0.0)),
        requires_physician_review=bool(result.get("requires_physician_review", False)),
        intent=result.get("intent", "educational"),
        node_trace=result.get("node_trace", []),
        output_valid=result.get("output_valid", True),
        output_issues=result.get("output_issues", []),
        hypotheses=result.get("hypotheses", []),
        specialist_results=result.get("specialist_results", {}),
        explainability_report=result.get("explainability_report", {}),
        recommendations=result.get("recommendations", {}),
        knowledge_gaps=result.get("knowledge_gaps", []),
        context_analysis=result.get("context_analysis", {}),
    )


# ---------------------------------------------------------------------------
# GET /chat/stream – Server-Sent Events (SSE) for real-time node progress
# ---------------------------------------------------------------------------

@router.get("/chat/stream")
async def chat_stream(
    query: str,
    session_id: str = "",
    patient_id: str = "",
    user: dict = Depends(get_current_user),
):
    """SSE endpoint: streams node-completion events as the graph executes.

    The frontend connects to this with ``EventSource`` and receives
    real-time progress updates for each pipeline node.
    """
    session_id = _get_or_create_session(session_id or None, patient_id)

    async def event_generator():
        yield f"data: {json.dumps({'event': 'start', 'session_id': session_id})}\n\n"

        try:
            from graphs.clinical_graph import _NODE_ORDER, GraphState

            initial: GraphState = {
                "raw_query": query,
                "session_id": session_id,
                "patient_id": patient_id,
                "trace_id": str(uuid.uuid4()),
                "node_trace": [],
            }

            state = dict(initial)
            for name, fn in _NODE_ORDER:
                yield f"data: {json.dumps({'event': 'node_start', 'node': name})}\n\n"

                if not state.get("safe", True) and name != "input_guard":
                    if name == "deliver":
                        state["final_response"] = state.get("blocked_reason", "Query blocked.")
                        state.setdefault("node_trace", []).append("deliver")
                    yield f"data: {json.dumps({'event': 'node_skip', 'node': name})}\n\n"
                    continue

                state = await fn(state)
                yield f"data: {json.dumps({'event': 'node_complete', 'node': name})}\n\n"

            # Final response
            final_payload = {
                "event": "response",
                "trace_id": state.get("trace_id", ""),
                "response": state.get("final_response") or state.get("response", ""),
                "confidence": float(state.get("confidence", 0.0)),
                "requires_physician_review": bool(state.get("requires_physician_review", False)),
                "node_trace": state.get("node_trace", []),
                "hypotheses": state.get("hypotheses", []),
                "specialist_results": state.get("specialist_results", {}),
                "output_valid": state.get("output_valid", True),
                "output_issues": state.get("output_issues", []),
                "explainability_report": state.get("explainability_report", {}),
                "recommendations": state.get("recommendations", {}),
                "knowledge_gaps": state.get("knowledge_gaps", []),
                "context_analysis": state.get("context_analysis", {}),
            }
            yield f"data: {json.dumps(final_payload)}\n\n"

        except Exception as exc:
            logger.error("sse_error", error=str(exc))
            yield f"data: {json.dumps({'event': 'error', 'message': 'An internal error occurred. Please try again.'})}\n\n"

        yield f"data: {json.dumps({'event': 'done'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# WebSocket /ws – streaming responses
# ---------------------------------------------------------------------------

@router.websocket("/ws")
async def websocket_chat(ws: WebSocket) -> None:
    """WebSocket endpoint for streaming clinical chat.

    Requires authentication via query param: ws://host/ws?token=<access_token>
    Client sends JSON: ``{"query": "...", "session_id": "...", "patient_id": "..."}``
    Server sends JSON frames as each node completes.
    """
    # Validate origin
    import os
    allowed_origins_str = os.environ.get("ALLOWED_ORIGINS", "")
    if allowed_origins_str:
        allowed_origins = [o.strip() for o in allowed_origins_str.split(",")]
        origin = ws.headers.get("origin", "")
        if origin and origin not in allowed_origins:
            await ws.close(code=1008, reason="Origin not allowed")
            return

    # Authenticate
    user = await authenticate_websocket(ws)

    await ws.accept()
    logger.info("ws_connected", user_id=user["user_id"])

    try:
        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_json({"error": "Invalid JSON"})
                continue

            query = data.get("query", "")
            session_id = _get_or_create_session(
                data.get("session_id") or None, data.get("patient_id", "")
            )
            patient_id = data.get("patient_id", "")

            if not query:
                await ws.send_json({"error": "Missing 'query'"})
                continue

            await ws.send_json({"event": "processing_start", "query": query})

            try:
                from graphs.clinical_graph import run_graph

                result = await run_graph(query, session_id, patient_id)
            except Exception as exc:
                orch = _get_orchestrator()
                result = await orch.process_query(query, session_id, patient_id=patient_id)

            # Stream node trace events
            node_trace = result.get("node_trace", [])
            for node_name in node_trace:
                await ws.send_json({"event": "node_complete", "node": node_name})

            # Final response
            await ws.send_json({
                "event": "response",
                "trace_id": result.get("trace_id", ""),
                "response": result.get("final_response") or result.get("response", ""),
                "confidence": float(result.get("confidence", 0.0)),
                "requires_physician_review": bool(result.get("requires_physician_review", False)),
                "node_trace": node_trace,
                "explainability_report": result.get("explainability_report", {}),
                "recommendations": result.get("recommendations", {}),
                "knowledge_gaps": result.get("knowledge_gaps", []),
                "context_analysis": result.get("context_analysis", {}),
            })

    except WebSocketDisconnect:
        logger.info("ws_disconnected")
    except Exception as exc:
        logger.error("ws_error", error=str(exc))


# ---------------------------------------------------------------------------
# Session management endpoints
# ---------------------------------------------------------------------------

@router.get("/sessions")
async def list_sessions(user: dict = Depends(require_permission("admin"))) -> dict:
    """Return all active sessions with metadata. Admin only."""
    return {
        "count": len(_session_store),
        "sessions": {
            sid: info for sid, info in _session_store.items()
        },
    }


# ---------------------------------------------------------------------------
# HITL queue endpoints
# ---------------------------------------------------------------------------

@router.get("/hitl/queue", response_model=HITLQueueResponse)
async def get_hitl_queue(user: dict = Depends(require_permission("view_hitl"))) -> HITLQueueResponse:
    """Return the current physician-review queue. Requires view_hitl permission."""
    orch = _get_orchestrator()
    queue = orch.hitl_agent.get_queue()
    items = [
        HITLQueueItem(
            trace_id=m.trace_id,
            session_id=m.session_id,
            query=m.payload.get("query", ""),
            response=str(m.payload.get("response", "")),
            confidence=float(m.payload.get("confidence", 0.0)),
        )
        for m in queue
    ]
    return HITLQueueResponse(count=len(items), items=items)


@router.post("/hitl/review/{trace_id}")
async def review_hitl_item(
    trace_id: str,
    feedback: FeedbackRequest,
    user: dict = Depends(require_permission("review_hitl")),
) -> dict:
    """Physician reviews a specific HITL item by trace_id. Requires review_hitl permission."""
    orch = _get_orchestrator()

    # Find and remove the item from the queue
    queue = orch.hitl_agent.get_queue()
    found = None
    for msg in queue:
        if msg.trace_id == trace_id:
            found = msg
            break

    if not found:
        return {"status": "not_found", "trace_id": trace_id}

    # Send feedback to RL agent
    orch._ensure_agents()
    if orch._rl_agent:
        try:
            await orch._rl_agent.receive_feedback(feedback.rating)
        except Exception:
            pass

    # Remove reviewed items
    orch.hitl_agent.queue = [m for m in queue if m.trace_id != trace_id]

    return {
        "status": "reviewed",
        "trace_id": trace_id,
        "rating": feedback.rating,
    }
