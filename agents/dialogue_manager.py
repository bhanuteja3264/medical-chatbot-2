"""
L11 – Dialogue Manager Agent.

Manages **turn-taking** in multi-turn clinical conversations:

* Tracks conversation turns within a session.
* Determines when to ask clarifying questions vs. provide answers.
* Formats the final response for the user (merges agent outputs into
  a coherent clinical narrative).
* Attaches disclaimers and citation summaries.
"""

from __future__ import annotations

import time
from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage

logger = structlog.get_logger(__name__)


class DialogueManagerAgent(BaseAgent):
    """L11: Turn management and response formatting."""

    def __init__(self) -> None:
        super().__init__("L11_DialogueManager")
        # Session → turn count
        self._turn_counts: dict[str, int] = {}

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Format the final response and manage turn state.

        Reads the full payload (response, hypotheses, specialist data, etc.).

        Writes:
        * ``payload.formatted_response`` – cleaned final text.
        * ``payload.turn_number`` – current turn in session.
        * ``payload.needs_clarification`` – bool.
        * ``payload.clarification_prompt`` – optional follow-up question.
        """
        session_id = message.session_id
        query = message.payload.get("query", "")
        response = str(message.payload.get("response", ""))

        # -- Track turns --------------------------------------------------
        self._turn_counts.setdefault(session_id, 0)
        self._turn_counts[session_id] += 1
        turn = self._turn_counts[session_id]

        self.log.info(
            "dialogue_mgr_start",
            session_id=session_id,
            turn=turn,
        )

        # -- Check if clarification is needed -----------------------------
        needs_clarification, clarification_prompt = self._check_clarification(
            query, message.payload
        )

        # -- Format the final response ------------------------------------
        formatted = self._format_response(message.payload)

        message.payload["formatted_response"] = formatted
        message.payload["turn_number"] = turn
        message.payload["needs_clarification"] = needs_clarification
        if needs_clarification:
            message.payload["clarification_prompt"] = clarification_prompt
        message.payload["timestamp"] = time.time()

        self.log.info(
            "dialogue_mgr_done",
            turn=turn,
            needs_clarification=needs_clarification,
            response_len=len(formatted),
        )
        return message

    # -- Clarification detection ------------------------------------------

    def _check_clarification(
        self, query: str, payload: dict[str, Any]
    ) -> tuple[bool, str]:
        """Determine if the query needs clarification before answering.

        Returns (needs_clarification, clarification_prompt).
        """
        # Very short queries might need clarification
        if len(query.split()) < 3:
            return True, (
                "Your question is quite brief. Could you provide more "
                "clinical context? For example, the patient's symptoms, "
                "relevant lab values, or specific clinical scenario?"
            )

        # Ambiguous pronouns without patient context
        ambiguous = {"it", "this", "that", "they", "them"}
        tokens = set(query.lower().split())
        if (
            tokens & ambiguous
            and not payload.get("patient_id")
            and not payload.get("is_followup")
        ):
            return True, (
                "I'd like to clarify — could you specify what you're "
                "referring to? If this is about a specific patient, "
                "please provide the patient ID for context."
            )

        # No confidence issues → no clarification needed
        return False, ""

    # -- Response formatting ----------------------------------------------

    def _format_response(self, payload: dict[str, Any]) -> str:
        """Merge all agent outputs into a coherent response."""
        sections: list[str] = []

        # Main response
        response = str(payload.get("response", ""))
        if response:
            sections.append(response.strip())

        # If the response already contains structured fallback data,
        # skip appending duplicate sections.
        is_fallback = "MedGemma LLM is not available" in response

        # Hypotheses
        hypotheses = payload.get("hypotheses", [])
        if hypotheses and not is_fallback:
            hyp_lines = ["", "**Diagnostic Hypotheses:**"]
            for i, h in enumerate(hypotheses[:5], 1):
                hyp_text = h.get("hypothesis", "")
                coverage = h.get("coverage", 0)
                hyp_lines.append(
                    f"{i}. {hyp_text} (confidence: {coverage:.0%})"
                )
            sections.append("\n".join(hyp_lines))

        # Ontology mappings
        icd_codes = payload.get("ontology_icd", [])
        if icd_codes:
            icd_lines = ["", "**Relevant ICD-10 Codes:**"]
            for code in icd_codes[:5]:
                icd_lines.append(
                    f"- {code.get('icd_code', '')}: "
                    f"{code.get('title', '')}"
                )
            sections.append("\n".join(icd_lines))

        snomed = payload.get("ontology_snomed", [])
        if snomed:
            sct_lines = ["", "**SNOMED CT Concepts:**"]
            for concept in snomed[:5]:
                sct_lines.append(
                    f"- {concept.get('sct_code', '')}: "
                    f"{concept.get('description', '')}"
                )
            sections.append("\n".join(sct_lines))

        # Specialist summaries
        for key, val in payload.items():
            if key.startswith("specialist_") and isinstance(val, dict):
                domain = val.get("domain", key.replace("specialist_", ""))
                n_icd = len(val.get("icd_matches", []))
                n_snomed = len(val.get("snomed_hits", []))
                if n_icd or n_snomed:
                    sections.append(
                        f"\n*{domain.title()} data: "
                        f"{n_icd} ICD codes, {n_snomed} SNOMED concepts.*"
                    )

        # Info depth note
        depth = payload.get("info_depth", "")
        if depth:
            sections.append(f"\n*Response depth: {depth}*")

        return "\n".join(sections) if sections else response

    # -- Session management -----------------------------------------------

    def reset_session(self, session_id: str) -> None:
        """Reset turn counter for a session."""
        self._turn_counts.pop(session_id, None)

    def get_turn_count(self, session_id: str) -> int:
        """Return current turn number for a session."""
        return self._turn_counts.get(session_id, 0)
