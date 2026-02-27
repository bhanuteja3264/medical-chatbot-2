"""
L10 – Parallel Task Agent (DAG Decomposer).

.. note::

   **Not yet wired into the LangGraph pipeline.**  This agent is
   instantiated by the Orchestrator but not invoked in ``process_query``
   or any graph node.  It is available for future multi-query support.

Breaks complex clinical queries into **independent sub-tasks** and
executes them **in parallel** using ``asyncio.gather``.  Results are
merged into the final payload.

Task decomposition follows a simple rule-based approach:

1. Identify distinct clinical sub-questions (split by conjunctions,
   question marks, semi-colons).
2. Create independent AgentMessages for each sub-task.
3. Route each sub-task to the appropriate agent (specialist, ontology,
   environment state).
4. Gather results concurrently and merge.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage

logger = structlog.get_logger(__name__)

# Patterns that indicate multi-part queries
_SPLIT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\band\s+also\b", re.I),
    re.compile(r"\badditionally\b", re.I),
    re.compile(r"\bfurthermore\b", re.I),
    re.compile(r";\s*"),
    re.compile(r"\?\s+(?=[A-Z])"),  # question mark followed by new sentence
]


class ParallelTaskAgent(BaseAgent):
    """L10: DAG decomposer for parallel sub-task execution."""

    def __init__(self) -> None:
        super().__init__("L10_ParallelTask")

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Decompose query into sub-tasks and execute in parallel.

        Reads ``payload.query``.

        Writes:
        * ``payload.sub_tasks`` – list of decomposed sub-queries.
        * ``payload.sub_results`` – list of sub-task results.
        * ``payload.was_decomposed`` – bool.
        """
        query = message.payload.get("query", "")
        self.log.info("parallel_task_start", query=query[:100])

        sub_queries = self._decompose(query)

        if len(sub_queries) <= 1:
            # No decomposition needed
            message.payload["sub_tasks"] = [query]
            message.payload["sub_results"] = []
            message.payload["was_decomposed"] = False
            self.log.info("parallel_task_no_decompose")
            return message

        self.log.info(
            "parallel_task_decomposed",
            n_sub_tasks=len(sub_queries),
        )

        # -- Execute sub-tasks in parallel --------------------------------
        sub_results: list[dict[str, Any]] = []

        async def _run_sub(sub_q: str, idx: int) -> dict[str, Any]:
            """Execute a single sub-task."""
            sub_msg = AgentMessage(
                sender_agent_id=self.agent_id,
                receiver_agent_id="L10_SubTask",
                message_type="task",
                payload={"query": sub_q, "sub_task_index": idx},
                trace_id=message.trace_id,
                session_id=message.session_id,
            )
            # Route through ontology for term resolution
            try:
                from agents.ontology import OntologyAgent

                ont = OntologyAgent()
                sub_msg = await ont.run(sub_msg)
            except Exception:
                pass
            return {
                "index": idx,
                "query": sub_q,
                "ontology_icd": sub_msg.payload.get("ontology_icd", []),
                "ontology_snomed": sub_msg.payload.get("ontology_snomed", []),
            }

        results = await asyncio.gather(
            *[_run_sub(sq, i) for i, sq in enumerate(sub_queries)],
            return_exceptions=True,
        )

        for res in results:
            if isinstance(res, Exception):
                self.log.warning("sub_task_error", error=str(res))
                continue
            sub_results.append(res)

        message.payload["sub_tasks"] = sub_queries
        message.payload["sub_results"] = sub_results
        message.payload["was_decomposed"] = True

        self.log.info(
            "parallel_task_done",
            n_results=len(sub_results),
        )
        return message

    # -- Decomposition ----------------------------------------------------

    def _decompose(self, query: str) -> list[str]:
        """Split *query* into independent sub-queries."""
        parts: list[str] = [query]

        for pat in _SPLIT_PATTERNS:
            new_parts: list[str] = []
            for part in parts:
                split = pat.split(part)
                new_parts.extend(s.strip() for s in split if s.strip())
            parts = new_parts

        # Filter out very short fragments
        parts = [p for p in parts if len(p) > 10]

        return parts if parts else [query]
