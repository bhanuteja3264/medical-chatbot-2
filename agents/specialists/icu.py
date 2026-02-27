"""
ICU Specialist Agent.

Handles queries related to intensive care: sepsis, ventilation,
vasopressors, sedation, shock, and critical care management
from MIMIC-IV data.
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import BaseAgent, AgentMessage

_ICU_KEYWORDS: set[str] = {
    "icu", "intensive", "critical", "sepsis", "septic", "shock",
    "ventilator", "ventilation", "intubation", "extubation", "peep",
    "fio2", "tidal", "vasopressor", "norepinephrine", "dopamine",
    "dobutamine", "epinephrine", "vasopressin", "sedation", "propofol",
    "midazolam", "fentanyl", "dexmedetomidine", "delirium", "rass",
    "cam-icu", "ards", "respiratory failure", "hemodynamic", "cvp",
    "arterial", "central line", "pressors", "code blue", "resuscitation",
    "cpr", "rosc", "sofa", "apache", "mortality", "multi-organ",
}

_ICU_ICD_PREFIXES: tuple[str, ...] = (
    "A40", "A41",  # Sepsis
    "J96",         # Respiratory failure
    "R65",         # SIRS / sepsis
    "T81",         # Complications of procedures
)


class ICUAgent(BaseAgent):
    """Specialist agent for ICU / critical-care queries."""

    def __init__(self) -> None:
        super().__init__("L3_ICU")

    @staticmethod
    def relevance_score(query: str) -> float:
        """Return 0-1 relevance score for *query* to ICU domain."""
        tokens = set(query.lower().split())
        hits = tokens & _ICU_KEYWORDS
        return min(len(hits) / 3.0, 1.0) if hits else 0.0

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Retrieve ICU-relevant MIMIC data and annotate payload.

        Adds ``specialist_icu`` dict.
        """
        query = message.payload.get("query", "")
        self.log.info("icu_run", query=query[:100])

        results: dict[str, Any] = {
            "domain": "icu",
            "icd_matches": [],
            "snomed_hits": [],
            "event_summary": [],
        }

        try:
            icd_df = self.loader.load("ICD")
            mask = icd_df["ICD_Code"].astype(str).str.startswith(
                _ICU_ICD_PREFIXES
            )
            results["icd_matches"] = icd_df[mask].head(20).to_dict(
                orient="records"
            )
        except Exception as exc:
            self.log.warning("icu_icd_error", error=str(exc))

        try:
            from memory.semantic_memory import get_semantic_memory

            sem = get_semantic_memory()
            results["snomed_hits"] = sem.query(
                "mimic_snomed", f"critical care ICU {query}", top_k=5
            )
        except Exception as exc:
            self.log.warning("icu_snomed_error", error=str(exc))

        try:
            from memory.semantic_memory import get_semantic_memory

            sem = get_semantic_memory()
            results["event_summary"] = sem.query(
                "mimic_eventlog", f"ICU ventilation sepsis {query}", top_k=5
            )
        except Exception as exc:
            self.log.warning("icu_events_error", error=str(exc))

        message.payload["specialist_icu"] = results
        self.log.info(
            "icu_done",
            icd_count=len(results["icd_matches"]),
        )
        return message
