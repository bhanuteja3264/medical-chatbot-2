"""
Nephrology Specialist Agent.

Handles queries related to kidney function, renal failure, dialysis,
electrolyte imbalances, and renal transplant from MIMIC-IV data.
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import BaseAgent, AgentMessage

_RENAL_KEYWORDS: set[str] = {
    "kidney", "renal", "nephrology", "dialysis", "hemodialysis",
    "peritoneal", "creatinine", "bun", "gfr", "egfr", "proteinuria",
    "hematuria", "nephrotic", "nephritic", "glomerulonephritis",
    "pyelonephritis", "ckd", "aki", "acute kidney injury",
    "chronic kidney disease", "transplant", "electrolyte", "potassium",
    "sodium", "hyperkalemia", "hyponatremia", "urea", "oliguria",
    "anuria", "rrt", "crrt", "ultrafiltration",
}

_RENAL_ICD_PREFIXES: tuple[str, ...] = (
    "N0", "N1", "N2", "N3", "N4",  # Diseases of the genitourinary system
)


class NephrologyAgent(BaseAgent):
    """Specialist agent for renal/nephrology queries."""

    def __init__(self) -> None:
        super().__init__("L3_Nephrology")

    @staticmethod
    def relevance_score(query: str) -> float:
        """Return 0-1 relevance score for *query* to nephrology domain."""
        tokens = set(query.lower().split())
        hits = tokens & _RENAL_KEYWORDS
        return min(len(hits) / 3.0, 1.0) if hits else 0.0

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Retrieve nephrology-relevant MIMIC data and annotate payload.

        Adds ``specialist_nephrology`` dict with ``icd_matches``,
        ``snomed_hits``, and ``event_summary``.
        """
        query = message.payload.get("query", "")
        self.log.info("nephrology_run", query=query[:100])

        results: dict[str, Any] = {
            "domain": "nephrology",
            "icd_matches": [],
            "snomed_hits": [],
            "event_summary": [],
        }

        try:
            icd_df = self.loader.load("ICD")
            mask = icd_df["ICD_Code"].astype(str).str.startswith(
                _RENAL_ICD_PREFIXES
            )
            results["icd_matches"] = icd_df[mask].head(20).to_dict(
                orient="records"
            )
        except Exception as exc:
            self.log.warning("nephrology_icd_error", error=str(exc))

        try:
            from memory.semantic_memory import get_semantic_memory

            sem = get_semantic_memory()
            results["snomed_hits"] = sem.query(
                "mimic_snomed", f"renal kidney {query}", top_k=5
            )
        except Exception as exc:
            self.log.warning("nephrology_snomed_error", error=str(exc))

        try:
            from memory.semantic_memory import get_semantic_memory

            sem = get_semantic_memory()
            results["event_summary"] = sem.query(
                "mimic_eventlog", f"dialysis renal {query}", top_k=5
            )
        except Exception as exc:
            self.log.warning("nephrology_events_error", error=str(exc))

        message.payload["specialist_nephrology"] = results
        self.log.info(
            "nephrology_done",
            icd_count=len(results["icd_matches"]),
        )
        return message
