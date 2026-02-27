"""
Health check route.
"""

from __future__ import annotations

import time

from fastapi import APIRouter

from api.schemas import HealthResponse

router = APIRouter(tags=["health"])

# Cache with TTL — stale after 60 seconds
_cached: HealthResponse | None = None
_cached_at: float = 0.0
_CACHE_TTL: float = 60.0


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Liveness / readiness probe. Cached for 60 seconds."""
    global _cached, _cached_at
    if _cached is not None and (time.time() - _cached_at) < _CACHE_TTL:
        return _cached

    # Attempt to detect graph backend
    backend = "sequential"
    try:
        from graphs.clinical_graph import build_graph

        g = build_graph()
        if g is not None:
            backend = "langgraph"
    except Exception:
        pass

    # Count loaded agents
    agents_loaded = 0
    try:
        from agents.orchestrator import Orchestrator

        orch = Orchestrator()
        orch._ensure_agents()
        for attr in (
            "_coordinator", "_env_state", "_decision_maker",
            "_reasoning", "_rl_agent", "_ontology", "_dialogue_ctx",
            "_parallel_task", "_dialogue_mgr", "_p2p_mesh",
        ):
            if getattr(orch, attr, None) is not None:
                agents_loaded += 1
        agents_loaded += 2  # L1 + L2 always present
    except Exception:
        pass

    _cached = HealthResponse(
        status="ok",
        version="0.1.0",
        agents_loaded=agents_loaded,
        graph_backend=backend,
    )
    _cached_at = time.time()
    return _cached
