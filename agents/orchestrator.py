"""
L1-L2 Orchestrator – Central Planning Brain.

Contains three classes:

* :class:`LearningAgent` (Layer 1) – loads MedGemma, runs inference,
  exposes LoRA fine-tuning hooks.
* :class:`HumanInLoopAgent` (Layer 2) – monitors confidence and
  escalates low-confidence results to a physician review queue.
* :class:`Orchestrator` – coordinates all 12 agent layers,
  dispatching the incoming query through the pipeline and collecting
  the final answer.

Usage
-----
::

    from agents.orchestrator import Orchestrator
    orch = Orchestrator()
    result = await orch.process_query("What is sepsis?", "session-1")
"""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage
from memory.episodic_memory import EpisodicMemory

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Layer 1 – Learning Agent
# ---------------------------------------------------------------------------


class LearningAgent(BaseAgent):
    """L1: Loads MedGemma, runs inference, has LoRA fine-tuning hooks.

    The LLM is loaded lazily so that the rest of the agent system can be
    imported and tested without requiring the ~8 GB model download.
    """

    def __init__(self) -> None:
        super().__init__("L1_LearningAgent")
        self._llm: Any | None = None
        self._lora_config: Any | None = None
        # Use configurable TTL for LLM response cache (default 1h, was 10min)
        from core.config import LLM_CACHE_TTL_SECONDS
        from memory.working_memory import WorkingMemory
        self._memory = WorkingMemory(self.agent_id, ttl=LLM_CACHE_TTL_SECONDS)

    # -- Lazy model access ------------------------------------------------

    @property
    def llm(self) -> Any:
        """Return LLM (via HF Inference API or local, whichever works)."""
        if self._llm is None:
            from core.model import load_llm

            self._llm = load_llm()
        return self._llm

    @property
    def lora_config(self) -> Any:
        """Return LoRA configuration for fine-tuning."""
        if self._lora_config is None:
            from core.model import prepare_lora_config

            self._lora_config = prepare_lora_config()
        return self._lora_config

    # -- Agent entry-point ------------------------------------------------

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Run MedGemma inference on the query in *message.payload*.

        Parameters
        ----------
        message:
            Must contain ``payload.query`` (str).

        Returns
        -------
        AgentMessage
            With ``payload.response`` (str) and ``payload.reasoning`` (list).
        """
        query = message.payload.get("query", "")
        self.log.info("l1_inference_start", query=query[:120])

        # -- Check WorkingMemory for cached response ----------------------
        cache_key = f"llm_response:{hashlib.sha256(query.encode()).hexdigest()[:16]}"
        cached = self.memory.get(cache_key)
        if cached:
            self.log.info("l1_cache_hit", key=cache_key)
            return AgentMessage(
                sender_agent_id=self.agent_id,
                receiver_agent_id=message.sender_agent_id,
                message_type="result",
                payload=cached,
                trace_id=message.trace_id,
                session_id=message.session_id,
            )

        # Build chain-of-thought prompt
        prompt = (
            f"You are a clinical AI assistant grounded in MIMIC-IV data.\n"
            f"Clinical query: {query}\n"
            f"Reason step-by-step, cite evidence where possible:\n"
        )

        # Attempt LLM invocation; fall back to echo if model unavailable
        try:
            response = self.llm.invoke(prompt)
        except Exception as exc:
            self.log.warning("l1_llm_unavailable", error=str(exc))
            response = (
                f"[LLM unavailable – echo] {query}\n"
                "Please ensure MedGemma model is downloaded and HF_TOKEN is set."
            )

        self.log.info("l1_inference_done", response_len=len(str(response)))

        # Confidence: 0.85 for successful LLM; 0.0 for failure (triggers HITL)
        is_failure = "[LLM unavailable" in response
        result_payload = {
            "query": query,
            "response": response,
            "reasoning": [],
            "confidence": 0.0 if is_failure else 0.85,
        }

        # -- Cache in WorkingMemory ----------------------------------------
        try:
            self.memory.set(cache_key, result_payload)
        except Exception:
            pass  # non-critical

        return AgentMessage(
            sender_agent_id=self.agent_id,
            receiver_agent_id=message.sender_agent_id,
            message_type="result",
            payload=result_payload,
            trace_id=message.trace_id,
            session_id=message.session_id,
        )


# ---------------------------------------------------------------------------
# Layer 2 – Human-in-the-Loop Agent
# ---------------------------------------------------------------------------


class HumanInLoopAgent(BaseAgent):
    """L2: Monitors confidence, escalates to physician queue if below threshold.

    The threshold defaults to ``CONFIDENCE_HITL_THRESHOLD`` from ``.env``
    (0.75).  Any result with ``confidence < threshold`` is appended to
    the in-memory review queue and tagged
    ``requires_physician_review = True``.
    """

    def __init__(self) -> None:
        super().__init__("L2_HumanInLoopAgent")
        from core.config import CONFIDENCE_HITL_THRESHOLD
        self.threshold = CONFIDENCE_HITL_THRESHOLD
        self.queue: list[AgentMessage] = []

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Check confidence and optionally escalate.

        Parameters
        ----------
        message:
            Must contain ``payload.confidence`` (float, 0-1).

        Returns
        -------
        AgentMessage
            Same message, possibly annotated with
            ``requires_physician_review``.
        """
        confidence = message.payload.get("confidence", 1.0)

        if confidence < self.threshold:
            self.queue.append(message)
            self.log.warning(
                "hitl_escalated",
                confidence=confidence,
                threshold=self.threshold,
                queue_len=len(self.queue),
            )
            message.payload["requires_physician_review"] = True
        else:
            message.payload["requires_physician_review"] = False
            self.log.info("hitl_pass", confidence=confidence)

        return message

    def get_queue(self) -> list[AgentMessage]:
        """Return the current physician-review queue."""
        return list(self.queue)

    def clear_queue(self) -> None:
        """Clear the review queue (e.g. after physician review)."""
        self.queue.clear()


# ---------------------------------------------------------------------------
# Orchestrator – main coordinator
# ---------------------------------------------------------------------------


class Orchestrator:
    """Central coordinator that dispatches queries through all 12 agent layers.

    Construction instantiates L1 + L2 immediately.  Other agents are
    registered lazily when their modules are imported (Steps 17-20).
    """

    def __init__(self) -> None:
        self.learning_agent = LearningAgent()
        self.hitl_agent = HumanInLoopAgent()

        # Agents registered in Steps 17-20 ---
        self._coordinator: Any | None = None       # L3
        self._env_state: Any | None = None          # L4
        self._decision_maker: Any | None = None     # L5
        self._reasoning: Any | None = None           # L6
        self._rl_agent: Any | None = None            # L7
        self._ontology: Any | None = None            # L8
        self._dialogue_ctx: Any | None = None        # L9
        self._parallel_task: Any | None = None       # L10
        self._dialogue_mgr: Any | None = None        # L11
        self._p2p_mesh: Any | None = None             # L12

        self.log = structlog.get_logger().bind(component="orchestrator")
        self.log.info("orchestrator_init")

    # -- Lazy agent accessors (populated in Step 20 update) ---------------

    def _ensure_agents(self) -> None:
        """Import and instantiate agents from Steps 17-20 if available.

        Each agent is only instantiated once; subsequent calls skip
        agents that already have an instance.  Failed imports are
        retried on every call so a transient error does not permanently
        lock out an agent.
        """
        if self._coordinator is None:
            try:
                from agents.specialists import MultiAgentCoordinator
                self._coordinator = MultiAgentCoordinator()
            except Exception:
                pass

        if self._env_state is None:
            try:
                from agents.environment_state import EnvironmentStateAgent
                self._env_state = EnvironmentStateAgent()
            except Exception:
                pass

        if self._decision_maker is None:
            try:
                from agents.decision_maker import DecisionMakerAgent
                self._decision_maker = DecisionMakerAgent()
            except Exception:
                pass

        if self._reasoning is None:
            try:
                from agents.reasoning import AbductiveReasoningAgent
                self._reasoning = AbductiveReasoningAgent()
            except Exception:
                pass

        if self._rl_agent is None:
            try:
                from agents.rl_agent import RLFeedbackAgent
                self._rl_agent = RLFeedbackAgent()
            except Exception:
                pass

        if self._ontology is None:
            try:
                from agents.ontology import OntologyAgent
                self._ontology = OntologyAgent()
            except Exception:
                pass

        if self._dialogue_ctx is None:
            try:
                from agents.dialogue_context import DialogueContextAgent
                self._dialogue_ctx = DialogueContextAgent()
            except Exception:
                pass

        if self._parallel_task is None:
            try:
                from agents.parallel_task import ParallelTaskAgent
                self._parallel_task = ParallelTaskAgent()
            except Exception:
                pass

        if self._dialogue_mgr is None:
            try:
                from agents.dialogue_manager import DialogueManagerAgent
                self._dialogue_mgr = DialogueManagerAgent()
            except Exception:
                pass

        if self._p2p_mesh is None:
            try:
                from agents.p2p_mesh import P2PMeshAgent
                self._p2p_mesh = P2PMeshAgent()
            except Exception:
                pass

    # -- Main query pipeline ----------------------------------------------

    async def process_query(
        self,
        query: str,
        session_id: str,
        *,
        patient_id: str | None = None,
    ) -> dict[str, Any]:
        """Run a clinical query through the full agent pipeline.

        Parameters
        ----------
        query:
            Natural-language clinical question.
        session_id:
            Current session identifier.
        patient_id:
            Optional patient context.

        Returns
        -------
        dict
            Final payload with ``response``, ``confidence``,
            ``requires_physician_review``, etc.
        """
        self._ensure_agents()

        trace_id = str(uuid.uuid4())
        self.log.info(
            "pipeline_start",
            query=query[:120],
            session_id=session_id,
            trace_id=trace_id,
        )

        # -- Build initial message ----------------------------------------
        msg = AgentMessage(
            sender_agent_id="user",
            receiver_agent_id="L1_LearningAgent",
            message_type="task",
            payload={
                "query": query,
                "patient_id": patient_id or "",
            },
            trace_id=trace_id,
            session_id=session_id,
        )

        # -- L9: Dialogue Context (enrich with prior history) -------------
        if self._dialogue_ctx:
            try:
                msg = await self._dialogue_ctx.run(msg)
            except Exception as exc:
                self.log.warning("l9_error", error=str(exc))

        # -- L4: Environment State (attach timeline context) --------------
        if self._env_state:
            try:
                msg = await self._env_state.run(msg)
            except Exception as exc:
                self.log.warning("l4_error", error=str(exc))

        # -- L8: Ontology mapping (resolve ICD / SNOMED codes) ------------
        if self._ontology:
            try:
                msg = await self._ontology.run(msg)
            except Exception as exc:
                self.log.warning("l8_error", error=str(exc))

        # -- L3: Multi-Agent Coordinator (parallel specialists) -----------
        if self._coordinator:
            try:
                msg = await self._coordinator.run(msg)
            except Exception as exc:
                self.log.warning("l3_error", error=str(exc))

        # -- L1: Learning Agent (MedGemma inference) ----------------------
        result = await self.learning_agent.run(msg)

        # -- L6: Abductive Reasoning (hypothesis refinement) --------------
        if self._reasoning:
            try:
                result = await self._reasoning.run(result)
            except Exception as exc:
                self.log.warning("l6_error", error=str(exc))

        # -- L5: Decision Maker (select info depth) -----------------------
        if self._decision_maker:
            try:
                result = await self._decision_maker.run(result)
            except Exception as exc:
                self.log.warning("l5_error", error=str(exc))

        # -- L2: HITL confidence check ------------------------------------
        result = await self.hitl_agent.run(result)

        # -- L7: RL Feedback (log for policy update) ----------------------
        if self._rl_agent:
            try:
                result = await self._rl_agent.run(result)
            except Exception as exc:
                self.log.warning("l7_error", error=str(exc))

        # -- L11: Dialogue Manager (turn management) ----------------------
        if self._dialogue_mgr:
            try:
                result = await self._dialogue_mgr.run(result)
            except Exception as exc:
                self.log.warning("l11_error", error=str(exc))

        self.log.info(
            "pipeline_done",
            trace_id=trace_id,
            confidence=result.payload.get("confidence"),
            review=result.payload.get("requires_physician_review"),
        )

        # NOTE: Conversation persistence is handled by node_deliver in the
        # LangGraph pipeline.  When the orchestrator is called as a fallback
        # (without the graph), we persist here.
        if not getattr(self, "_graph_active", False):
            try:
                memory_key = patient_id or session_id
                if memory_key:
                    _episodic_memory = EpisodicMemory()
                    _episodic_memory.store_conversation(
                        session_id=session_id,
                        patient_id=memory_key,
                        messages=[
                            {"role": "user", "content": query},
                            {"role": "assistant", "content": str(result.payload.get("response", ""))},
                        ],
                    )
            except Exception as exc:
                self.log.warning("orch_memory_persist_error", error=str(exc))

        return result.payload
