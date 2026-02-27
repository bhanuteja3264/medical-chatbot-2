"""
Specialist sub-graph – dispatches to domain-specific agents.

This is a thin wrapper around :class:`MultiAgentCoordinator`
exposed as a standalone callable for embedding within the main
clinical graph or invoking independently.
"""

from __future__ import annotations

from typing import Any

import structlog

from agents.base_agent import AgentMessage

logger = structlog.get_logger(__name__)


async def run_specialist_subgraph(
    query: str,
    trace_id: str = "",
    session_id: str = "",
    patient_id: str = "",
) -> dict[str, Any]:
    """Run the specialist coordinator on *query* and return merged results."""
    from agents.specialists import MultiAgentCoordinator

    coord = MultiAgentCoordinator()
    msg = AgentMessage(
        sender_agent_id="specialist_graph",
        receiver_agent_id="L3_Coordinator",
        message_type="task",
        payload={"query": query, "patient_id": patient_id},
        trace_id=trace_id,
        session_id=session_id,
    )
    result = await coord.run(msg)
    return result.payload
