"""
Hematology Specialist Agent.

Handles queries related to blood disorders, coagulation, anemia,
leukemia, lymphoma, and transfusion medicine from MIMIC-IV data.
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import BaseAgent, AgentMessage

_HEMATOLOGY_KEYWORDS: set[str] = {
    "hematology", "blood", "anemia", "hemoglobin", "hematocrit",
    "platelet", "thrombocytopenia", "coagulation", "inr", "ptt", "aptt",
    "fibrinogen", "dimer", "dvt", "embolism", "thrombosis", "leukemia",
    "lymphoma", "myeloma", "neutropenia", "pancytopenia", "transfusion",
    "rbc", "wbc", "cbc", "heparin", "warfarin", "anticoagulant",
    "bleeding", "hemorrhage", "sickle", "thalassemia", "hemophilia",
    "dic", "disseminated", "bone marrow", "biopsy",
}

_HEMATOLOGY_ICD_PREFIXES: tuple[str, ...] = (
    "D5", "D6", "D7", "D8",  # Blood and blood-forming organs
    "C81", "C82", "C83", "C84", "C85", "C90", "C91", "C92", "C93", "C94", "C95",
)


class HematologyAgent(BaseAgent):
    """Specialist agent for hematology/blood-disorder queries."""

    def __init__(self) -> None:
        super().__init__("L3_Hematology")

    @staticmethod
    def relevance_score(query: str) -> float:
        """Return 0-1 relevance score for *query* to hematology domain."""
        tokens = set(query.lower().split())
        hits = tokens & _HEMATOLOGY_KEYWORDS
        return min(len(hits) / 3.0, 1.0) if hits else 0.0

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Retrieve hematology-relevant MIMIC data and annotate payload.

        Adds ``specialist_hematology`` dict.
        """
        query = message.payload.get("query", "")
        self.log.info("hematology_run", query=query[:100])

        results: dict[str, Any] = {
            "domain": "hematology",
            "icd_matches": [],
            "snomed_hits": [],
            "event_summary": [],
        }

        try:
            icd_df = self.loader.load("ICD")
            mask = icd_df["ICD_Code"].astype(str).str.startswith(
                _HEMATOLOGY_ICD_PREFIXES
            )
            results["icd_matches"] = icd_df[mask].head(20).to_dict(
                orient="records"
            )
        except Exception as exc:
            self.log.warning("hematology_icd_error", error=str(exc))

        try:
            from memory.semantic_memory import get_semantic_memory

            sem = get_semantic_memory()
            results["snomed_hits"] = sem.query(
                "mimic_snomed", f"blood hematology {query}", top_k=5
            )
        except Exception as exc:
            self.log.warning("hematology_snomed_error", error=str(exc))

        try:
            from memory.semantic_memory import get_semantic_memory

            sem = get_semantic_memory()
            results["event_summary"] = sem.query(
                "mimic_eventlog", f"transfusion blood {query}", top_k=5
            )
        except Exception as exc:
            self.log.warning("hematology_events_error", error=str(exc))

        message.payload["specialist_hematology"] = results
        self.log.info(
            "hematology_done",
            icd_count=len(results["icd_matches"]),
        )
        return message
