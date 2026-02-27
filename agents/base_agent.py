"""
Abstract Base Agent.

Every specialist agent in the system inherits from :class:`BaseAgent`.
It wires up:

* **MimicLoader** – direct access to MIMIC-IV-Ext-CEKG tables.
* **WorkingMemory** – per-session scratchpad (Redis-backed).
* **Structured logging** – every log line carries the ``agent`` id.
* **Citation formatting** – consistent references to MIMIC data sources.

Subclasses only need to implement :meth:`run`.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Any, Literal

import structlog
from pydantic import BaseModel, Field

from data.mimic_loader import MimicLoader

# ---------------------------------------------------------------------------
# Module-level singleton – avoids re-reading CSV headers on every agent init
# ---------------------------------------------------------------------------
_SHARED_LOADER: MimicLoader | None = None


def _get_shared_loader() -> MimicLoader:
    global _SHARED_LOADER
    if _SHARED_LOADER is None:
        _SHARED_LOADER = MimicLoader()
    return _SHARED_LOADER


# ---------------------------------------------------------------------------
# Message schema
# ---------------------------------------------------------------------------


class AgentMessage(BaseModel):
    """Envelope exchanged between agents (via orchestrator or P2P mesh)."""

    sender_agent_id: str
    receiver_agent_id: str
    message_type: Literal["task", "result", "query", "feedback"]
    payload: dict[str, Any] = Field(default_factory=dict)
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = ""


# ---------------------------------------------------------------------------
# Base agent
# ---------------------------------------------------------------------------


class BaseAgent(ABC):
    """Abstract base that every agent inherits from.

    Parameters
    ----------
    agent_id:
        Short, unique identifier for this agent instance
        (e.g. ``"diagnostic_agent"``, ``"icd_specialist"``).
    """

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        self.loader = _get_shared_loader()
        # WorkingMemory is imported lazily to avoid circular deps
        # when memory/ itself imports agents.
        self._memory: Any | None = None
        self._agentkit: Any | None = None
        self.log = structlog.get_logger().bind(agent=agent_id)

    # -- Memory accessor (lazy) ------------------------------------------

    @property
    def memory(self) -> Any:
        """Return the :class:`WorkingMemory` instance for this agent."""
        if self._memory is None:
            from memory.working_memory import WorkingMemory

            self._memory = WorkingMemory(self.agent_id)
        return self._memory

    @property
    def agentkit(self) -> Any:
        """Return the :class:`AgentKitAdapter` (lazy, shared)."""
        if self._agentkit is None:
            try:
                from integrations.adapters import AgentKitAdapter
                self._agentkit = AgentKitAdapter()
            except Exception:
                pass
        return self._agentkit

    # -- Abstract entry-point --------------------------------------------

    @abstractmethod
    async def run(self, message: AgentMessage) -> AgentMessage:
        """Process *message* and return a response message.

        Every concrete agent must override this method.
        """
        ...

    # -- Citation helpers -------------------------------------------------

    def _format_citation(
        self,
        row: dict[str, Any],
        source_type: str,
    ) -> str:
        """Return a bracket-style citation string for *row*.

        Parameters
        ----------
        row:
            A dict (or ``Series.to_dict()``) from a MIMIC table.
        source_type:
            One of ``"EventLog"``, ``"ICD"``, ``"SNOMED"``,
            ``"Entity"``, ``"Activity"``, or a free-form label.

        Returns
        -------
        str
            Human-readable citation, e.g.
            ``[MIMIC-IV | EventLog | Patient:12345 | Activity:Lab | 2024-01-01]``
        """
        if source_type == "EventLog":
            return (
                f"[MIMIC-IV | EventLog"
                f" | Patient:{row.get('Entity1_ID', '?')}"
                f" | Activity:{row.get('Activity', '?')}"
                f" | {row.get('Timestamp', '?')}]"
            )

        if source_type == "ICD":
            return (
                f"[ICD-{row.get('ICD_Version', '?')}:"
                f" {row.get('ICD_Code', '?')}"
                f" | {row.get('ICD_Code_Title', '?')}]"
            )

        if source_type == "SNOMED":
            return (
                f"[SNOMED CT:"
                f" {row.get('SCT_Code', '?')}"
                f" | {row.get('SCT_DescriptionA_Type2', '?')}]"
            )

        if source_type == "Entity":
            return (
                f"[MIMIC-IV | Entity"
                f" | ID:{row.get('ID', '?')}"
                f" | {row.get('Name', '?')}={row.get('Value', '?')}]"
            )

        if source_type == "Activity":
            return (
                f"[MIMIC-IV | Activity"
                f" | {row.get('Activity', '?')}"
                f" | {row.get('Activity_Attribute', '?')}"
                f"={row.get('Activity_Attribute_Value', '?')}]"
            )

        # Fallback for unknown source types
        return f"[MIMIC-IV | {source_type} | {row}]"
