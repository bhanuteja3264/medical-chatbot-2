"""
L12 – Peer-to-Peer Mesh Agent.

.. note::

   **Not yet wired into the LangGraph pipeline.**  This agent is
   instantiated by the Orchestrator but not invoked in ``process_query``
   or any graph node.  The registry starts empty; other agents must
   call ``register()`` to enable P2P messaging.

Enables **direct agent-to-agent communication** without routing
through the Orchestrator.  Useful for:

* Specialist-to-specialist consultations (e.g. ICU agent asks
  Cardiology agent for cardiac context).
* Ontology agent requesting relationship data from Environment State.
* Any ad-hoc agent collaboration that doesn't need central coordination.

Architecture:

* Maintains a registry of all available agents.
* ``send()`` delivers a message directly to the target agent.
* ``broadcast()`` sends to all registered agents in parallel.
* Messages are logged for auditability.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage

logger = structlog.get_logger(__name__)


class P2PMeshAgent(BaseAgent):
    """L12: Direct agent-to-agent messaging without orchestrator.

    Usage
    -----
    ::

        mesh = P2PMeshAgent()
        mesh.register(cardiology_agent)
        mesh.register(icu_agent)
        result = await mesh.send("L3_Cardiology", message)
    """

    def __init__(self) -> None:
        super().__init__("L12_P2PMesh")
        self._registry: dict[str, BaseAgent] = {}
        self._message_log: list[dict[str, Any]] = []

    # -- Registry ---------------------------------------------------------

    def register(self, agent: BaseAgent) -> None:
        """Register an agent for peer-to-peer messaging."""
        self._registry[agent.agent_id] = agent
        self.log.info("p2p_register", agent_id=agent.agent_id)

    def unregister(self, agent_id: str) -> None:
        """Remove an agent from the registry."""
        self._registry.pop(agent_id, None)
        self.log.info("p2p_unregister", agent_id=agent_id)

    def list_agents(self) -> list[str]:
        """Return list of registered agent IDs."""
        return list(self._registry.keys())

    # -- Message delivery -------------------------------------------------

    async def send(
        self,
        target_agent_id: str,
        message: AgentMessage,
    ) -> AgentMessage | None:
        """Send a message directly to the target agent.

        Parameters
        ----------
        target_agent_id:
            The ``agent_id`` of the recipient.
        message:
            The message to deliver.

        Returns
        -------
        AgentMessage | None
            The response from the target agent, or ``None`` if the
            agent is not registered.
        """
        agent = self._registry.get(target_agent_id)
        if agent is None:
            self.log.warning(
                "p2p_send_unknown_target", target=target_agent_id
            )
            return None

        # Update message routing
        message.receiver_agent_id = target_agent_id
        self.log.info(
            "p2p_send",
            from_agent=message.sender_agent_id,
            to_agent=target_agent_id,
        )

        # Log the message
        self._message_log.append(
            {
                "from": message.sender_agent_id,
                "to": target_agent_id,
                "type": message.message_type,
                "trace_id": message.trace_id,
            }
        )

        try:
            result = await agent.run(message)
            return result
        except Exception as exc:
            self.log.error(
                "p2p_send_error",
                target=target_agent_id,
                error=str(exc),
            )
            return None

    async def broadcast(
        self,
        message: AgentMessage,
        *,
        exclude: set[str] | None = None,
    ) -> list[AgentMessage]:
        """Broadcast a message to all registered agents in parallel.

        Parameters
        ----------
        message:
            Message to broadcast.
        exclude:
            Set of agent IDs to skip.

        Returns
        -------
        list[AgentMessage]
            Responses from all agents (errors are filtered out).
        """
        exclude = exclude or set()
        targets = [
            (aid, agent)
            for aid, agent in self._registry.items()
            if aid not in exclude
        ]

        if not targets:
            return []

        self.log.info(
            "p2p_broadcast",
            from_agent=message.sender_agent_id,
            targets=[aid for aid, _ in targets],
        )

        async def _send_one(
            agent: BaseAgent, msg: AgentMessage
        ) -> AgentMessage | None:
            try:
                copy_msg = AgentMessage(
                    sender_agent_id=msg.sender_agent_id,
                    receiver_agent_id=agent.agent_id,
                    message_type=msg.message_type,
                    payload=dict(msg.payload),
                    trace_id=msg.trace_id,
                    session_id=msg.session_id,
                )
                return await agent.run(copy_msg)
            except Exception as exc:
                self.log.warning(
                    "p2p_broadcast_error",
                    agent=agent.agent_id,
                    error=str(exc),
                )
                return None

        results = await asyncio.gather(
            *[_send_one(agent, message) for _, agent in targets],
            return_exceptions=True,
        )

        return [
            r
            for r in results
            if isinstance(r, AgentMessage)
        ]

    # -- Agent entry-point (pass-through) ---------------------------------

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Route message to the target agent via the mesh.

        Uses ``message.receiver_agent_id`` to determine the target.
        """
        target = message.receiver_agent_id
        if target == self.agent_id:
            # Message is for the mesh itself — no-op
            return message

        result = await self.send(target, message)
        return result if result is not None else message

    # -- Analysis ---------------------------------------------------------

    def get_message_log(self) -> list[dict[str, Any]]:
        """Return the full message log for audit."""
        return list(self._message_log)

    def get_stats(self) -> dict[str, Any]:
        """Return mesh statistics."""
        return {
            "registered_agents": len(self._registry),
            "total_messages": len(self._message_log),
            "agent_ids": list(self._registry.keys()),
        }
