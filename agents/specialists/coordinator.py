"""
L3 – Multi-Agent Coordinator.

Dispatches incoming queries to relevant specialist agents **in parallel**
using ``asyncio.gather``.  Specialists are chosen dynamically based on
their self-reported ``relevance_score()``.

Usage
-----
::

    coord = MultiAgentCoordinator()
    result = await coord.run(message)
    # result.payload now contains specialist_cardiology, specialist_icu, etc.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage
from agents.specialists.cardiology import CardiologyAgent
from agents.specialists.nephrology import NephrologyAgent
from agents.specialists.hematology import HematologyAgent
from agents.specialists.icu import ICUAgent

logger = structlog.get_logger(__name__)

# Minimum relevance score to dispatch to a specialist
_MIN_RELEVANCE: float = 0.1


class MultiAgentCoordinator(BaseAgent):
    """L3: Routes queries to domain specialists and merges results.

    The coordinator:

    1. Scores the query against each specialist's keyword set.
    2. Dispatches to all specialists with score >= ``_MIN_RELEVANCE``
       **in parallel** via ``asyncio.gather``.
    3. Merges specialist results into the message payload.

    If no specialist is relevant the message passes through unchanged.
    """

    def __init__(self) -> None:
        super().__init__("L3_Coordinator")
        self.specialists: list[BaseAgent] = [
            CardiologyAgent(),
            NephrologyAgent(),
            HematologyAgent(),
            ICUAgent(),
        ]

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Dispatch *message* to relevant specialists in parallel.

        Returns
        -------
        AgentMessage
            Original message enriched with specialist findings in
            ``payload.specialists_consulted`` (list of domain names).
        """
        query = message.payload.get("query", "")
        self.log.info("coordinator_dispatch_start", query=query[:100])

        # -- Score each specialist ----------------------------------------
        scored: list[tuple[float, BaseAgent]] = []
        for spec in self.specialists:
            score = spec.relevance_score(query)  # type: ignore[attr-defined]
            if score >= _MIN_RELEVANCE:
                scored.append((score, spec))

        if not scored:
            # No domain match → still run all specialists with low priority
            scored = [(0.0, s) for s in self.specialists]
            self.log.info("coordinator_no_match", fallback="all")

        # Sort by relevance (highest first) for logging
        scored.sort(key=lambda x: x[0], reverse=True)

        self.log.info(
            "coordinator_dispatching",
            specialists=[s.agent_id for _, s in scored],
            scores=[round(sc, 2) for sc, _ in scored],
        )

        # -- Parallel dispatch --------------------------------------------
        async def _run_specialist(
            spec: BaseAgent, msg: AgentMessage
        ) -> AgentMessage:
            """Run a single specialist with its own copy of the message.

            Wraps in ``asyncio.to_thread`` so that synchronous pandas /
            ChromaDB work actually runs in parallel across threads.
            """
            spec_msg = AgentMessage(
                sender_agent_id=msg.sender_agent_id,
                receiver_agent_id=spec.agent_id,
                message_type=msg.message_type,
                payload=dict(msg.payload),
                trace_id=msg.trace_id,
                session_id=msg.session_id,
            )
            # spec.run is async but internally does sync I/O (pandas, chromadb)
            # Run each specialist in its own thread for true parallelism
            try:
                return await asyncio.to_thread(
                    asyncio.run, spec.run(spec_msg)
                )
            except RuntimeError:
                # Fallback if nested event loops cause issues
                return await spec.run(spec_msg)

        results = await asyncio.gather(
            *[_run_specialist(spec, message) for _, spec in scored],
            return_exceptions=True,
        )

        # -- Merge results into original message --------------------------
        consulted: list[str] = []
        for (_, spec), res in zip(scored, results):
            if isinstance(res, Exception):
                self.log.warning(
                    "specialist_error",
                    agent=spec.agent_id,
                    error=str(res),
                )
                continue
            # Merge specialist payload keys into the main message
            for key, value in res.payload.items():
                if key.startswith("specialist_"):
                    message.payload[key] = value
                    consulted.append(spec.agent_id)

        message.payload["specialists_consulted"] = consulted
        self.log.info(
            "coordinator_dispatch_done",
            consulted=consulted,
        )
        return message
