"""
L4 – Environment State Agent.

Observes the **full EventLog timeline** for a given patient and attaches
a chronological summary to the message payload.  This gives downstream
agents (especially L1 and L6) temporal context about what happened to
the patient and when.

Key capabilities:

* Load EventLog rows for a ``patient_id`` via ``MimicLoader.stream()``.
* Build a condensed timeline (activity, timestamp, attributes).
* Detect temporal patterns (repeated labs, escalating interventions).
"""

from __future__ import annotations

from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage

logger = structlog.get_logger(__name__)

# Maximum events to include in the summary to keep payload reasonable
_MAX_TIMELINE_EVENTS: int = 50


class EnvironmentStateAgent(BaseAgent):
    """L4: Attaches patient timeline context from the MIMIC EventLog."""

    def __init__(self) -> None:
        super().__init__("L4_EnvironmentState")

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Enrich *message* with ``payload.timeline`` for the patient.

        If ``patient_id`` is not set in the payload the agent is a no-op.

        Returns
        -------
        AgentMessage
            With ``payload.timeline`` (list[dict]) and
            ``payload.timeline_summary`` (str).
        """
        patient_id = message.payload.get("patient_id", "")
        if not patient_id:
            self.log.debug("env_state_skip", reason="no patient_id")
            return message

        self.log.info("env_state_start", patient_id=patient_id)

        timeline: list[dict[str, Any]] = []

        try:
            # Stream EventLog and filter for this patient
            for chunk in self.loader.stream("EventLog", chunksize=50_000):
                # EventLog has Entity1_ID as the patient identifier
                patient_rows = chunk[
                    chunk["Entity1_ID"].astype(str) == str(patient_id)
                ]
                for _, row in patient_rows.iterrows():
                    timeline.append(
                        {
                            "activity": row.get("Activity", ""),
                            "timestamp": str(row.get("Timestamp", "")),
                            "entity_id": str(row.get("Entity1_ID", "")),
                            "entity2_id": str(row.get("Entity2_ID", "")),
                            "activity_synonym": row.get(
                                "Activity_Synonym", ""
                            ),
                        }
                    )
                # Stop early if we have enough events
                if len(timeline) >= _MAX_TIMELINE_EVENTS:
                    break
        except Exception as exc:
            self.log.warning("env_state_load_error", error=str(exc))

        # Sort by timestamp
        timeline.sort(key=lambda e: e.get("timestamp", ""))
        timeline = timeline[:_MAX_TIMELINE_EVENTS]

        # Build a short text summary
        summary_lines = [
            f"- {e['timestamp']}: {e['activity']}" for e in timeline[:20]
        ]
        summary = (
            f"Patient {patient_id} timeline ({len(timeline)} events):\n"
            + "\n".join(summary_lines)
            if timeline
            else f"No EventLog entries found for patient {patient_id}."
        )

        message.payload["timeline"] = timeline
        message.payload["timeline_summary"] = summary

        self.log.info("env_state_done", events=len(timeline))
        return message

    # -- Utility ----------------------------------------------------------

    def detect_patterns(
        self, timeline: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Detect temporal patterns such as repeated labs or escalation.

        Returns
        -------
        dict
            ``repeated_activities`` (list), ``escalation_markers`` (list).
        """
        from collections import Counter

        activity_counts = Counter(e.get("activity", "") for e in timeline)
        repeated = [
            {"activity": act, "count": cnt}
            for act, cnt in activity_counts.most_common(10)
            if cnt > 1
        ]

        # Simple escalation heuristic: look for ICU transfer or intubation
        escalation_markers: list[str] = []
        escalation_keywords = {"icu", "intubat", "ventilat", "code", "pressors"}
        for event in timeline:
            act = str(event.get("activity", "")).lower()
            for kw in escalation_keywords:
                if kw in act:
                    escalation_markers.append(
                        f"{event.get('timestamp', '?')}: {event.get('activity', '')}"
                    )
                    break

        return {
            "repeated_activities": repeated,
            "escalation_markers": escalation_markers,
        }
