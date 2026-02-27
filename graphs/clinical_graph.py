"""
Clinical LangGraph – primary clinical reasoning state-machine.

Nodes execute in order:

    input_guard → context_retrieval → abductive_reasoning
    → specialist_dispatch → mcp_enrichment → synthesis → self_reflection
    → hitl_check → output_guard → deliver

Each node wraps the corresponding agent/guardrail class implemented in
earlier steps.  The graph is built with **langgraph** ``StateGraph``.

Usage
-----
::

    from graphs.clinical_graph import build_graph, run_graph
    result = await run_graph("What is sepsis?", session_id="s1")
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, TypedDict

import structlog

# ---------------------------------------------------------------------------
# Imports — agents & guardrails
# ---------------------------------------------------------------------------

from agents.base_agent import AgentMessage
from agents.orchestrator import LearningAgent, HumanInLoopAgent
from core.guardrails import InputGuardrail, OutputGuardrail
from memory.memory_os import MemoryOS

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Shared memory singletons
# ---------------------------------------------------------------------------
_memory_os = MemoryOS(agent_id="graph")


# ---------------------------------------------------------------------------
# Graph State schema
# ---------------------------------------------------------------------------


class GraphState(TypedDict, total=False):
    """Shared state flowing between graph nodes."""

    # -- inputs --
    raw_query: str
    session_id: str
    patient_id: str
    trace_id: str

    # -- guardrail outputs --
    safe: bool
    anonymized_query: str
    intent: str
    blocked_reason: str | None

    # -- context retrieval --
    dialogue_history: list[dict]
    environment_timeline: list[dict]
    ontology_codes: dict

    # -- context analysis (PRO + wearable patterns) --
    context_analysis: dict

    # -- specialist --
    specialist_results: dict

    # -- MCP enrichment --
    mcp_data: dict

    # -- synthesis --
    response: str
    confidence: float
    reasoning: list[str]
    hypotheses: list[dict]

    # -- reflection --
    reflection_iterations: int
    reflection_passed: bool

    # -- HITL --
    requires_physician_review: bool

    # -- output guardrail --
    output_valid: bool
    output_issues: list[str]

    # -- explainability --
    explainability_report: dict

    # -- recommendations --
    recommendations: dict

    # -- knowledge gap --
    knowledge_gaps: list[dict]

    # -- final --
    final_response: str
    node_trace: list[str]          # audit trail – names of executed nodes


# ---------------------------------------------------------------------------
# Lazy helpers (avoid heavy imports at module level)
# ---------------------------------------------------------------------------

_input_guardrail = InputGuardrail()
_output_guardrail = OutputGuardrail()
_learning_agent = LearningAgent()
_hitl_agent = HumanInLoopAgent()

# Lazy singletons for optional agents
_LAZY: dict[str, Any] = {}


def _get(name: str) -> Any:
    """Import + instantiate an agent lazily, return *None* on failure."""
    if name in _LAZY:
        return _LAZY[name]
    try:
        if name == "dialogue_ctx":
            from agents.dialogue_context import DialogueContextAgent
            _LAZY[name] = DialogueContextAgent()
        elif name == "env_state":
            from agents.environment_state import EnvironmentStateAgent
            _LAZY[name] = EnvironmentStateAgent()
        elif name == "ontology":
            from agents.ontology import OntologyAgent
            _LAZY[name] = OntologyAgent()
        elif name == "coordinator":
            from agents.specialists import MultiAgentCoordinator
            _LAZY[name] = MultiAgentCoordinator()
        elif name == "reasoning":
            from agents.reasoning import AbductiveReasoningAgent
            _LAZY[name] = AbductiveReasoningAgent()
        elif name == "decision_maker":
            from agents.decision_maker import DecisionMakerAgent
            _LAZY[name] = DecisionMakerAgent()
        elif name == "rl_agent":
            from agents.rl_agent import RLFeedbackAgent
            _LAZY[name] = RLFeedbackAgent()
        elif name == "dialogue_mgr":
            from agents.dialogue_manager import DialogueManagerAgent
            _LAZY[name] = DialogueManagerAgent()
        elif name == "explainability":
            from agents.explainability import ExplainabilityEngine
            _LAZY[name] = ExplainabilityEngine()
        elif name == "knowledge_gap":
            from agents.knowledge_gap_detector import KnowledgeGapDetector
            _LAZY[name] = KnowledgeGapDetector(persist_dir="data/knowledge_gaps")
        elif name == "recommendation":
            from agents.recommendation_engine import RecommendationEngine
            _LAZY[name] = RecommendationEngine()
        elif name == "context_analysis":
            from agents.context_analysis import ContextAnalysisEngine
            _LAZY[name] = ContextAnalysisEngine()
        else:
            _LAZY[name] = None
    except Exception:
        _LAZY[name] = None
    return _LAZY[name]


def _make_msg(state: GraphState, receiver: str = "graph") -> AgentMessage:
    """Build an ``AgentMessage`` from current graph state."""
    payload: dict[str, Any] = {
        "query": state.get("anonymized_query") or state.get("raw_query", ""),
        "patient_id": state.get("patient_id", ""),
    }
    # carry forward accumulated data
    for key in (
        "dialogue_history", "environment_timeline", "ontology_codes",
        "specialist_results", "response", "confidence", "reasoning",
        "hypotheses", "icd_codes", "snomed_concepts",
    ):
        if key in state and state[key] is not None:  # type: ignore[literal-required]
            payload[key] = state[key]  # type: ignore[literal-required]

    return AgentMessage(
        sender_agent_id="graph",
        receiver_agent_id=receiver,
        message_type="task",
        payload=payload,
        trace_id=state.get("trace_id", ""),
        session_id=state.get("session_id", ""),
    )


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------


async def node_input_guard(state: GraphState) -> GraphState:
    """1. Run InputGuardrail: anonymise PHI, classify intent, block unsafe."""
    result = await _input_guardrail.process(state["raw_query"])
    trace = list(state.get("node_trace") or [])
    trace.append("input_guard")
    return {
        **state,
        "safe": result["safe"],
        "anonymized_query": result["anonymized_text"],
        "intent": result["intent"],
        "blocked_reason": result.get("blocked_reason"),
        "node_trace": trace,
    }


async def node_context_retrieval(state: GraphState) -> GraphState:
    """2.  Retrieve dialogue history (L9), environment timeline (L4),
    and ontology codes (L8)."""
    msg = _make_msg(state)
    trace = list(state.get("node_trace") or [])
    trace.append("context_retrieval")

    # L9 – Dialogue Context
    dialogue_history: list[dict] = []
    ctx_agent = _get("dialogue_ctx")
    if ctx_agent:
        try:
            out = await ctx_agent.run(msg)
            dialogue_history = out.payload.get("dialogue_history", [])
            msg = out
        except Exception as exc:
            logger.warning("graph_l9_error", error=str(exc))

    # L4 – Environment State
    env_timeline: list[dict] = []
    env_agent = _get("env_state")
    if env_agent:
        try:
            out = await env_agent.run(msg)
            env_timeline = out.payload.get("timeline", [])
            msg = out
        except Exception as exc:
            logger.warning("graph_l4_error", error=str(exc))

    # L8 – Ontology
    ontology_codes: dict = {}
    onto_agent = _get("ontology")
    if onto_agent:
        try:
            out = await onto_agent.run(msg)
            ontology_codes = {
                "icd_codes": out.payload.get("icd_codes", []),
                "snomed_concepts": out.payload.get("snomed_concepts", []),
            }
            msg = out
        except Exception as exc:
            logger.warning("graph_l8_error", error=str(exc))

    # Context Analysis — PRO extraction & wearable behavioral patterns
    context_analysis_result: dict = {}
    ctx_engine = _get("context_analysis")
    if ctx_engine:
        try:
            query = state.get("anonymized_query") or state.get("raw_query", "")
            ca_result = ctx_engine.analyze(
                query,
                patient_id=state.get("patient_id", ""),
            )
            context_analysis_result = ctx_engine.result_to_dict(ca_result)
        except Exception as exc:
            logger.warning("context_analysis_error", error=str(exc))

    return {
        **state,
        "dialogue_history": dialogue_history,
        "environment_timeline": env_timeline,
        "ontology_codes": ontology_codes,
        "context_analysis": context_analysis_result,
        "node_trace": trace,
    }


async def node_abductive_reasoning(state: GraphState) -> GraphState:
    """3. Generate hypotheses via L6."""
    trace = list(state.get("node_trace") or [])
    trace.append("abductive_reasoning")

    hypotheses: list[dict] = []
    reasoning_agent = _get("reasoning")
    if reasoning_agent:
        msg = _make_msg(state, "L6_AbductiveReasoning")
        try:
            out = await reasoning_agent.run(msg)
            hypotheses = out.payload.get("hypotheses", [])
        except Exception as exc:
            logger.warning("graph_l6_error", error=str(exc))

    return {**state, "hypotheses": hypotheses, "node_trace": trace}


async def node_specialist_dispatch(state: GraphState) -> GraphState:
    """4. Dispatch query to relevant specialist agents via L3."""
    trace = list(state.get("node_trace") or [])
    trace.append("specialist_dispatch")

    specialist_results: dict = {}
    coord = _get("coordinator")
    if coord:
        msg = _make_msg(state, "L3_Coordinator")
        try:
            out = await coord.run(msg)
            specialist_results = {
                k: v
                for k, v in out.payload.items()
                if k.startswith("specialist_")
            }
        except Exception as exc:
            logger.warning("graph_l3_error", error=str(exc))

    return {**state, "specialist_results": specialist_results, "node_trace": trace}


async def node_mcp_enrichment(state: GraphState) -> GraphState:
    """4b. Enrich pipeline data using MCP tools for SNOMED/ICD mappings.

    Uses the MCP server (via HTTP client) to fetch additional clinical
    context — SNOMED mappings, activity mappings, and event data that
    complements what the specialist agents already found.
    """
    trace = list(state.get("node_trace") or [])
    trace.append("mcp_enrichment")

    mcp_data: dict[str, Any] = {}
    query = state.get("anonymized_query") or state.get("raw_query", "")

    try:
        from mcp.client import MCPClient
        client = MCPClient()

        # Check MCP server health first
        health = await client.health()
        mcp_available = health.get("status") == "ok"

        if mcp_available:
            logger.info("mcp_enrichment_start", query=query[:80])

            # 1. Get SNOMED mappings for ICD codes found by ontology agent
            icd_codes = []
            codes = state.get("ontology_codes") or {}
            for c in codes.get("icd_codes", [])[:5]:
                code = c.get("code", "")
                if code:
                    icd_codes.append(code)

            snomed_mappings = []
            for icd_code in icd_codes[:3]:  # Limit to avoid timeout
                try:
                    result = await client.call_tool("icd_snomed_mapping", icd_code=icd_code)
                    mappings = result.get("mappings", [])
                    if mappings:
                        snomed_mappings.extend(mappings[:5])
                except Exception:
                    pass

            if snomed_mappings:
                mcp_data["snomed_mappings"] = snomed_mappings

            # 2. Map clinical activities mentioned in query to SNOMED
            keywords = _extract_clinical_keywords(query)
            activity_mappings = []
            for kw in keywords[:3]:
                try:
                    result = await client.call_tool("activity_snomed_mapping", activity=kw)
                    maps = result.get("mappings", [])
                    if maps:
                        activity_mappings.extend(maps[:5])
                except Exception:
                    pass

            if activity_mappings:
                mcp_data["activity_mappings"] = activity_mappings

            logger.info(
                "mcp_enrichment_done",
                snomed_count=len(snomed_mappings),
                activity_count=len(activity_mappings),
            )
        else:
            logger.info("mcp_server_unavailable_skipping_enrichment")

    except Exception as exc:
        logger.warning("mcp_enrichment_error", error=str(exc))

    return {**state, "mcp_data": mcp_data, "node_trace": trace}


def _extract_clinical_keywords(query: str) -> list[str]:
    """Extract likely clinical terms from a query for MCP activity lookups."""
    import re
    # Common clinical procedure/condition keywords
    clinical_terms = [
        "sepsis", "intubation", "ventilation", "dialysis", "transfusion",
        "surgery", "infection", "cardiac", "renal", "hepatic", "respiratory",
        "troponin", "creatinine", "hemoglobin", "glucose", "potassium",
        "ecg", "echocardiography", "catheterization", "biopsy", "imaging",
        "medication", "antibiotic", "vasopressor", "sedation", "anesthesia",
        "discharge", "admission", "transfer", "consultation", "procedure",
    ]
    query_lower = query.lower()
    found = [term for term in clinical_terms if term in query_lower]

    # Also extract capitalized medical words from query
    words = re.findall(r'\b[A-Z][a-z]{3,}\b', query)
    found.extend([w.lower() for w in words if len(w) > 3])

    return list(dict.fromkeys(found))[:5]  # deduplicate, limit to 5


async def node_synthesis(state: GraphState) -> GraphState:
    """5. Synthesize a clinical answer using the LLM with all gathered data.

    Builds a comprehensive clinical prompt from:
    - The original query
    - ICD-10 codes (ontology agent + MCP enrichment)
    - SNOMED CT concepts (semantic search + MCP mappings)
    - Diagnostic hypotheses (abductive reasoning)
    - Specialist findings (cardiology, nephrology, etc.)
    - MCP-enriched activity/SNOMED mappings

    Then sends this to the LLM (HF Inference API or local) for synthesis.
    """
    trace = list(state.get("node_trace") or [])
    trace.append("synthesis")

    query = state.get("anonymized_query") or state.get("raw_query", "")

    # --- Build comprehensive clinical prompt ---
    prompt = _build_clinical_prompt(state)

    # --- Try LLM synthesis with the rich clinical prompt ---
    try:
        from core.model import load_llm
        from core.config import MAX_TOKENS_SYNTHESIS
        llm = load_llm(max_new_tokens=MAX_TOKENS_SYNTHESIS)
        response = llm.invoke(prompt)
        confidence = 0.85
        logger.info("synthesis_llm_ok", response_len=len(str(response)))
    except Exception as exc:
        logger.warning("synthesis_llm_error", error=str(exc))
        # Fallback: try via the learning agent (simpler prompt)
        try:
            msg = _make_msg(state, "L1_LearningAgent")
            result = await _learning_agent.run(msg)
            response = str(result.payload.get("response", ""))
            confidence = float(result.payload.get("confidence", 0.5))
            if "[LLM unavailable" in response:
                response = _build_fallback_response(state)
                confidence = 0.40
        except Exception:
            response = _build_fallback_response(state)
            confidence = 0.40

    # L5 – Decision Maker (info depth)
    dm = _get("decision_maker")
    depth = "standard"
    if dm:
        try:
            result_msg = _make_msg(state, "L5_DecisionMaker")
            result_msg.payload["response"] = response
            dm_out = await dm.run(result_msg)
            depth = dm_out.payload.get("depth", "standard")
        except Exception:
            pass

    return {
        **state,
        "response": response,
        "confidence": confidence,
        "reasoning": [],
        "node_trace": trace,
    }


def _build_clinical_prompt(state: GraphState) -> str:
    """Build a rich clinical prompt incorporating all pipeline data."""
    query = state.get("anonymized_query") or state.get("raw_query", "")

    sections: list[str] = []
    sections.append(f"Clinical Query: {query}")

    # Ontology codes
    codes = state.get("ontology_codes") or {}
    icd = codes.get("icd_codes", [])
    snomed = codes.get("snomed_concepts", [])

    if icd:
        icd_lines = []
        seen = set()
        for c in icd[:10]:
            code = c.get("code", "")
            desc = c.get("description", "")
            key = (code, desc)
            if key not in seen:
                seen.add(key)
                icd_lines.append(f"  - {code}: {desc}" if code else f"  - {desc}")
        if icd_lines:
            sections.append("Relevant ICD-10 codes from MIMIC-IV:\n" + "\n".join(icd_lines))

    if snomed:
        snomed_lines = []
        seen = set()
        for s in snomed[:8]:
            code = s.get("sct_code", "")
            desc = s.get("description", "")
            key = (code, desc)
            if key not in seen:
                seen.add(key)
                snomed_lines.append(f"  - {code}: {desc}" if code else f"  - {desc}")
        if snomed_lines:
            sections.append("SNOMED CT concepts:\n" + "\n".join(snomed_lines))

    # Hypotheses
    hypos = state.get("hypotheses") or []
    if hypos:
        hypo_lines = []
        for h in hypos[:5]:
            name = h.get("hypothesis", h.get("name", "Unknown"))
            conf = h.get("confidence", 0)
            hypo_lines.append(f"  - {name} (confidence: {conf:.0%})")
        sections.append("Diagnostic hypotheses generated by reasoning agent:\n" + "\n".join(hypo_lines))

    # Specialist findings
    spec = state.get("specialist_results") or {}
    if spec:
        spec_lines = []
        for name, data in spec.items():
            label = name.replace("specialist_", "").replace("_", " ").title()
            if isinstance(data, dict):
                n_icd = len(data.get("icd_matches", []))
                n_snomed = len(data.get("snomed_hits", []))
                n_events = len(data.get("event_summary", []))

                details = []
                # Include actual ICD descriptions
                for m in data.get("icd_matches", [])[:5]:
                    code = m.get("code", m.get("ICD_Code", ""))
                    desc = m.get("description", m.get("ICD_Code_Title", ""))
                    if code or desc:
                        details.append(f"    ICD: {code} — {desc}")

                # Include SNOMED hits
                for s in data.get("snomed_hits", [])[:3]:
                    desc = s.get("description", s.get("text", ""))
                    if desc:
                        details.append(f"    SNOMED: {desc}")

                # Include event summaries
                for e in data.get("event_summary", [])[:3]:
                    activity = e.get("activity", e.get("Activity", ""))
                    if activity:
                        details.append(f"    Event: {activity}")

                if details:
                    spec_lines.append(f"  {label}:")
                    spec_lines.extend(details)
                elif n_icd + n_snomed + n_events > 0:
                    spec_lines.append(
                        f"  {label}: {n_icd} ICD codes, "
                        f"{n_snomed} SNOMED concepts, {n_events} events"
                    )

        if spec_lines:
            sections.append("Specialist agent findings:\n" + "\n".join(spec_lines))

    # MCP enrichment data
    mcp = state.get("mcp_data") or {}
    if mcp.get("snomed_mappings"):
        mcp_lines = []
        seen = set()
        for m in mcp["snomed_mappings"][:8]:
            desc = m.get("SCT_DescriptionA_Type2", m.get("description", ""))
            code = m.get("SCT_ID", m.get("sct_code", ""))
            key = (str(code), desc)
            if key not in seen and desc:
                seen.add(key)
                mcp_lines.append(f"  - {code}: {desc}" if code else f"  - {desc}")
        if mcp_lines:
            sections.append("MCP SNOMED-CT enrichment:\n" + "\n".join(mcp_lines))

    if mcp.get("activity_mappings"):
        act_lines = []
        seen = set()
        for m in mcp["activity_mappings"][:5]:
            activity = m.get("Activity", "")
            sct_desc = m.get("SCT_DescriptionA_Type2", "")
            key = (activity, sct_desc)
            if key not in seen and activity:
                seen.add(key)
                act_lines.append(f"  - {activity} → {sct_desc}")
        if act_lines:
            sections.append("MCP Activity-to-SNOMED mappings:\n" + "\n".join(act_lines))

    # Final instruction
    sections.append(
        "\nBased on the above MIMIC-IV clinical data evidence, provide a comprehensive "
        "clinical response. Include:\n"
        "1. A clear answer to the clinical query\n"
        "2. Relevant ICD-10 codes and SNOMED concepts cited\n"
        "3. Clinical reasoning based on the evidence\n"
        "4. Any important clinical considerations or caveats\n"
        "5. A disclaimer that this is for educational purposes only"
    )

    return "\n\n".join(sections)


def _build_fallback_response(state: GraphState) -> str:
    """Compose a useful response from pipeline data when LLM is unavailable."""
    query = state.get("raw_query", state.get("anonymized_query", ""))
    parts: list[str] = [f"**Query:** {query}\n"]

    # Ontology codes
    codes = state.get("ontology_codes") or {}
    icd = codes.get("icd_codes", [])
    snomed = codes.get("snomed_concepts", [])
    if icd:
        parts.append("**Relevant ICD-10 Codes:**")
        seen = set()
        for c in icd[:10]:
            desc = c.get("description", c.get("code", ""))
            code = c.get("code", "")
            key = (code, desc)
            if key not in seen:
                seen.add(key)
                parts.append(f"- `{code}` — {desc}" if code else f"- {desc}")
        parts.append("")

    if snomed:
        parts.append("**SNOMED CT Concepts:**")
        seen = set()
        for s in snomed[:8]:
            desc = s.get("description", "")
            code = s.get("sct_code", "")
            key = (code, desc)
            if key not in seen:
                seen.add(key)
                parts.append(f"- `{code}` — {desc}" if code else f"- {desc}")
        parts.append("")

    # Hypotheses
    hypos = state.get("hypotheses") or []
    if hypos:
        parts.append("**Diagnostic Hypotheses:**")
        for i, h in enumerate(hypos[:5], 1):
            name = h.get("hypothesis", h.get("name", "Unknown"))
            conf = h.get("confidence", 0)
            parts.append(f"{i}. {name} (confidence: {conf:.0%})")
        parts.append("")

    # Specialist highlights
    spec = state.get("specialist_results") or {}
    if spec:
        parts.append("**Specialist Findings:**")
        for name, data in spec.items():
            label = name.replace("specialist_", "").replace("_", " ").title()
            if isinstance(data, dict):
                n_icd = len(data.get("icd_matches", []))
                n_snomed = len(data.get("snomed_hits", []))
                n_events = len(data.get("event_summary", []))
                total = n_icd + n_snomed + n_events
                if total > 0:
                    parts.append(
                        f"- **{label}**: {n_icd} ICD codes, "
                        f"{n_snomed} SNOMED concepts, {n_events} events"
                    )
        parts.append("")

    parts.append(
        "---\n"
        "*Note: MedGemma LLM is not available — showing raw MIMIC-IV data analysis. "
        "For natural-language explanations, ensure the model is downloaded and "
        "HF access is approved.*"
    )
    return "\n".join(parts)


async def node_self_reflection(state: GraphState) -> GraphState:
    """6. Self-reflection loop — verify response quality (bounded by timeout)."""
    trace = list(state.get("node_trace") or [])
    trace.append("self_reflection")

    max_iter = int(state.get("reflection_iterations", 0))
    from core.config import MAX_REFLECTION_ITERATIONS, REFLECTION_TIMEOUT_SECONDS

    # Simple heuristic: check specificity
    spec = OutputGuardrail.specificity_scorer(state.get("response", ""))
    passed = spec >= 0.50  # loose threshold during reflection

    iterations = 0

    async def _reflection_loop():
        nonlocal iterations, passed, state
        while not passed and iterations < MAX_REFLECTION_ITERATIONS:
            iterations += 1
            # Re-run synthesis to attempt improvement
            msg = _make_msg(state, "L1_LearningAgent")
            result = await _learning_agent.run(msg)
            new_resp = str(result.payload.get("response", ""))
            s = OutputGuardrail.specificity_scorer(new_resp)
            if s >= 0.50:
                passed = True
                state = {**state, "response": new_resp}  # type: ignore[assignment]

    # Apply total timeout to the reflection loop to prevent runaway
    try:
        await asyncio.wait_for(_reflection_loop(), timeout=REFLECTION_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        logger.warning(
            "reflection_timeout",
            iterations=iterations,
            timeout=REFLECTION_TIMEOUT_SECONDS,
        )

    return {
        **state,
        "reflection_iterations": iterations,
        "reflection_passed": passed,
        "node_trace": trace,
    }


async def node_hitl_check(state: GraphState) -> GraphState:
    """7. Check confidence → escalate to physician queue if low."""
    trace = list(state.get("node_trace") or [])
    trace.append("hitl_check")

    msg = _make_msg(state, "L2_HumanInLoopAgent")
    msg.payload["confidence"] = state.get("confidence", 0.5)
    result = await _hitl_agent.run(msg)

    # L7 – RL Feedback
    rl = _get("rl_agent")
    if rl:
        try:
            await rl.run(result)
        except Exception:
            pass

    return {
        **state,
        "requires_physician_review": result.payload.get(
            "requires_physician_review", False
        ),
        "node_trace": trace,
    }


async def node_output_guard(state: GraphState) -> GraphState:
    """8. Run OutputGuardrail on the final response."""
    trace = list(state.get("node_trace") or [])
    trace.append("output_guard")

    from agents.base_agent import _get_shared_loader

    loader = _get_shared_loader()
    resp_dict: dict[str, Any] = {
        "text": state.get("response", ""),
        "citations": [],
        "query_type": state.get("intent", "educational"),
    }

    out = await _output_guardrail.process(resp_dict, loader)

    return {
        **state,
        "output_valid": out["valid"],
        "output_issues": out.get("issues", []),
        "final_response": out["processed_response"]["text"],
        "node_trace": trace,
    }


async def node_deliver(state: GraphState) -> GraphState:
    """9. Final delivery — format with DialogueManager (L11) and persist to memory."""
    trace = list(state.get("node_trace") or [])
    trace.append("deliver")

    dm = _get("dialogue_mgr")
    if dm:
        msg = _make_msg(state, "L11_DialogueManager")
        msg.payload["response"] = state.get("final_response", "")
        msg.payload["hypotheses"] = state.get("hypotheses", [])
        try:
            out = await dm.run(msg)
            formatted = out.payload.get("formatted_response", "")
            if formatted:
                state = {**state, "final_response": formatted, "node_trace": trace}
        except Exception:
            pass

    # -- Persist conversation via MemoryOS (working → episodic) -----------
    final_response = state.get("final_response") or state.get("response", "")
    session_id = state.get("session_id", "")
    patient_id = state.get("patient_id", "")
    query = state.get("anonymized_query") or state.get("raw_query", "")

    # Use session_id as fallback key if no patient_id
    memory_key = patient_id or session_id
    if memory_key and final_response:
        try:
            messages = [
                {"role": "user", "content": query},
                {"role": "assistant", "content": final_response},
            ]
            _memory_os.page_to_tier(
                {
                    "session_id": session_id,
                    "patient_id": memory_key,
                    "messages": messages,
                },
                from_tier="working",
                to_tier="episodic",
            )
            logger.info(
                "memory_persist_ok",
                session_id=session_id,
                key=memory_key,
                msg_count=len(messages),
            )
        except Exception as exc:
            logger.warning("memory_persist_error", error=str(exc))

    # -- Database persistence (conversation + pipeline trace) ------------
    try:
        import asyncio
        from db.engine import get_async_session
        from db.repositories import (
            SessionRepository,
            ConversationRepository,
            PipelineTraceRepository,
        )

        async def _persist_to_db():
            async with get_async_session() as db:
                # Ensure session exists
                sess_repo = SessionRepository(db)
                await sess_repo.get_or_create(
                    session_id or None, patient_id=patient_id or None
                )

                # Store conversation exchange
                conv_repo = ConversationRepository(db)
                await conv_repo.add_exchange(
                    session_id=session_id,
                    trace_id=state.get("trace_id", ""),
                    user_query=query,
                    assistant_response=final_response,
                    intent=state.get("intent"),
                    confidence=float(state.get("confidence", 0.0)),
                    raw_query=state.get("raw_query"),
                )

                # Batch log pipeline node trace (sampled to reduce DB writes)
                import random
                from core.config import TRACE_SAMPLE_RATE
                trace_repo = PipelineTraceRepository(db)
                from datetime import datetime, timezone
                if random.random() < TRACE_SAMPLE_RATE:
                    node_list = [
                        {"node_name": n, "started_at": datetime.now(timezone.utc)}
                        for n in trace
                    ]
                    if node_list:
                        await trace_repo.log_batch(
                            conversation_id=session_id,
                            trace_id=state.get("trace_id", ""),
                            nodes=node_list,
                        )

        # Await DB persistence instead of fire-and-forget (prevents silent data loss)
        try:
            await asyncio.wait_for(_persist_to_db(), timeout=10.0)
        except asyncio.TimeoutError:
            logger.warning("db_persist_timeout", session_id=session_id)
        except Exception as inner_exc:
            logger.warning("db_persist_inner_error", error=str(inner_exc))
    except Exception as exc:
        logger.warning("db_persist_error", error=str(exc))

    # -- Explainability report -------------------------------------------
    explain_report: dict = {}
    explain_engine = _get("explainability")
    if explain_engine:
        try:
            report = explain_engine.generate_report(state)
            explain_report = explain_engine.report_to_dict(report)
        except Exception as exc:
            logger.warning("explainability_error", error=str(exc))

    # -- Recommendations -------------------------------------------------
    rec_data: dict = {}
    rec_engine = _get("recommendation")
    if rec_engine:
        try:
            rec_set = rec_engine.generate_recommendations(state)
            rec_data = rec_engine.rec_set_to_dict(rec_set)
        except Exception as exc:
            logger.warning("recommendation_error", error=str(exc))

    # -- Knowledge gap detection -----------------------------------------
    gap_list: list[dict] = []
    gap_detector = _get("knowledge_gap")
    if gap_detector:
        try:
            gaps = gap_detector.analyze_interaction(state)
            gap_list = [
                {
                    "gap_id": g.gap_id,
                    "domain": g.domain,
                    "topic": g.topic,
                    "severity": g.severity,
                    "occurrences": g.occurrence_count,
                }
                for g in gaps
            ]
        except Exception as exc:
            logger.warning("knowledge_gap_error", error=str(exc))

    return {
        **state,
        "explainability_report": explain_report,
        "recommendations": rec_data,
        "knowledge_gaps": gap_list,
        "node_trace": trace,
    }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

_NODE_ORDER = [
    ("input_guard", node_input_guard),
    ("context_retrieval", node_context_retrieval),
    ("abductive_reasoning", node_abductive_reasoning),
    ("specialist_dispatch", node_specialist_dispatch),
    ("mcp_enrichment", node_mcp_enrichment),
    ("synthesis", node_synthesis),
    ("self_reflection", node_self_reflection),
    ("hitl_check", node_hitl_check),
    ("output_guard", node_output_guard),
    ("deliver", node_deliver),
]


def build_graph():
    """Construct and compile the LangGraph ``StateGraph``.

    Returns langgraph ``CompiledGraph`` if langgraph is available, else
    falls back to a simple sequential runner.
    """
    try:
        from langgraph.graph import StateGraph, END  # type: ignore[import-untyped]

        sg = StateGraph(GraphState)
        for name, fn in _NODE_ORDER:
            sg.add_node(name, fn)

        # Linear chain:  START → node0 → node1 → … → END
        sg.set_entry_point(_NODE_ORDER[0][0])
        for i in range(len(_NODE_ORDER) - 1):
            sg.add_edge(_NODE_ORDER[i][0], _NODE_ORDER[i + 1][0])
        sg.add_edge(_NODE_ORDER[-1][0], END)

        compiled = sg.compile()
        logger.info("clinical_graph_built", backend="langgraph", nodes=len(_NODE_ORDER))
        return compiled

    except ImportError:
        logger.warning("langgraph_not_installed", fallback="sequential")
        return None


# ---------------------------------------------------------------------------
# Sequential fallback runner
# ---------------------------------------------------------------------------


async def _run_sequential(initial_state: GraphState) -> GraphState:
    """Execute nodes one-by-one when langgraph is unavailable."""
    state = dict(initial_state)
    for name, fn in _NODE_ORDER:
        if not state.get("safe", True) and name != "input_guard":
            # short-circuit: query was blocked
            if name == "deliver":
                state["final_response"] = state.get("blocked_reason", "Query blocked.")
                state.setdefault("node_trace", []).append("deliver")
            continue
        state = await fn(state)  # type: ignore[arg-type]
    return state  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def run_graph(
    query: str,
    session_id: str = "",
    patient_id: str = "",
) -> dict[str, Any]:
    """Run the clinical graph end-to-end.

    Parameters
    ----------
    query : str
        Natural-language clinical question.

    Returns
    -------
    dict
        Final GraphState as a dict.
    """
    initial: GraphState = {
        "raw_query": query,
        "session_id": session_id or str(uuid.uuid4()),
        "patient_id": patient_id,
        "trace_id": str(uuid.uuid4()),
        "node_trace": [],
    }

    graph = build_graph()
    if graph is not None:
        # langgraph compiled graph
        try:
            result = await graph.ainvoke(initial)
            return dict(result)
        except Exception as exc:
            logger.warning("langgraph_invoke_error", error=str(exc))
            # fall through to sequential
            pass

    result = await _run_sequential(initial)
    return dict(result)
