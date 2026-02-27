"""
L9 – Dialogue Context Agent.

Provides **cross-session continuity** by retrieving prior conversation
history from :class:`EpisodicMemory` and injecting relevant context
into the current message payload.

This ensures the system remembers previous interactions with the same
patient / session, enabling follow-up questions, temporal tracking,
and personalized responses.
"""

from __future__ import annotations

from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage
from memory.episodic_memory import EpisodicMemory

logger = structlog.get_logger(__name__)

# Maximum prior messages to inject as context
_MAX_HISTORY_MESSAGES: int = 20


class DialogueContextAgent(BaseAgent):
    """L9: Cross-session continuity via EpisodicMemory."""

    def __init__(self) -> None:
        super().__init__("L9_DialogueContext")
        self.episodic = EpisodicMemory()

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Enrich *message* with prior dialogue context.

        Reads ``payload.patient_id`` and ``payload.session_id``.

        Writes:
        * ``payload.prior_context`` – list of prior messages.
        * ``payload.context_summary`` – short text summary.
        * ``payload.is_followup`` – bool indicating follow-up.
        """
        patient_id = message.payload.get("patient_id", "")
        session_id = message.session_id
        query = message.payload.get("query", "")

        self.log.info(
            "dialogue_ctx_start",
            patient_id=patient_id,
            session_id=session_id,
        )

        prior_context: list[dict[str, Any]] = []
        is_followup = False

        # -- Retrieve prior episodes for this patient or session ---------
        # Use patient_id if available, otherwise fall back to session_id
        memory_key = patient_id or session_id
        if memory_key:
            episodes = self.episodic.retrieve_history(
                memory_key, limit=10
            )
            for ep in episodes:
                for msg in ep.get("messages", []):
                    prior_context.append(
                        {
                            "session_id": ep.get("session_id", ""),
                            "role": msg.get("role", ""),
                            "content": msg.get("content", ""),
                            "timestamp": ep.get("timestamp", ""),
                        }
                    )
            # Limit to most recent messages
            prior_context = prior_context[-_MAX_HISTORY_MESSAGES:]
            is_followup = len(prior_context) > 0

        # -- Build context summary ----------------------------------------
        if prior_context:
            recent = prior_context[-5:]
            summary_lines = [
                f"  {m['role']}: {m['content'][:80]}" for m in recent
            ]
            context_summary = (
                f"Prior context ({len(prior_context)} messages, "
                f"patient {patient_id}):\n" + "\n".join(summary_lines)
            )
        else:
            context_summary = "No prior context available."

        # -- Detect if this is a follow-up question -----------------------
        followup_indicators = {
            "also", "additionally", "furthermore", "what about",
            "and what", "how about", "follow up", "previously",
            "last time", "earlier", "before", "continue",
        }
        query_lower = query.lower()
        for indicator in followup_indicators:
            if indicator in query_lower:
                is_followup = True
                break

        # -- Inject context into payload ----------------------------------
        message.payload["prior_context"] = prior_context
        message.payload["context_summary"] = context_summary
        message.payload["is_followup"] = is_followup

        self.log.info(
            "dialogue_ctx_done",
            prior_messages=len(prior_context),
            is_followup=is_followup,
        )

        # -- Store current query in episodic memory -----------------------
        # Note: Full conversation (user + assistant) is persisted by the
        # graph's node_deliver. Here we only store the user query for
        # immediate cross-session lookups during the pipeline.
        memory_key = patient_id or session_id
        if memory_key and query:
            self.episodic.store_conversation(
                session_id=session_id,
                patient_id=memory_key,
                messages=[{"role": "user", "content": query}],
            )

        return message

    # -- Utility ----------------------------------------------------------

    def get_patient_history(
        self, patient_id: str, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Direct access to patient conversation history."""
        return self.episodic.retrieve_history(patient_id, limit=limit)
