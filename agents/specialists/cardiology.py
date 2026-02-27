"""
Cardiology Specialist Agent.

Handles queries related to cardiac conditions, ECG interpretation,
arrhythmias, heart failure, coronary artery disease, and related
MIMIC-IV event-log activities.

Leverages:
* ``mimic_eventlog`` collection for cardiac procedure timelines.
* ``mimic_icd`` collection for cardiac ICD codes.
* ``mimic_snomed`` collection for SNOMED cardiac concepts.
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import BaseAgent, AgentMessage

# Cardiac-related keywords for relevance scoring
_CARDIAC_KEYWORDS: set[str] = {
    "cardiac", "cardiology", "heart", "ecg", "ekg", "electrocardiogram",
    "arrhythmia", "atrial", "ventricular", "fibrillation", "tachycardia",
    "bradycardia", "myocardial", "infarction", "mi", "stemi", "nstemi",
    "coronary", "angina", "pericarditis", "cardiomyopathy", "valve",
    "murmur", "troponin", "bnp", "ejection", "fraction", "heart failure",
    "chf", "cabg", "pci", "stent", "ablation", "defibrillator", "pacemaker",
}

# Relevant ICD-10 prefixes for cardiology
_CARDIAC_ICD_PREFIXES: tuple[str, ...] = (
    "I0", "I1", "I2", "I3", "I4", "I5",  # Circulatory system diseases
)


class CardiologyAgent(BaseAgent):
    """Specialist agent for cardiac/cardiovascular queries.

    Parameters
    ----------
    None — inherits ``agent_id = "L3_Cardiology"`` from BaseAgent.
    """

    def __init__(self) -> None:
        super().__init__("L3_Cardiology")

    # -- Relevance scoring ------------------------------------------------

    @staticmethod
    def relevance_score(query: str) -> float:
        """Return 0-1 relevance score for *query* to cardiology domain."""
        tokens = set(query.lower().split())
        hits = tokens & _CARDIAC_KEYWORDS
        return min(len(hits) / 3.0, 1.0) if hits else 0.0

    # -- Agent entry-point ------------------------------------------------

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Retrieve cardiac-relevant MIMIC data and annotate the payload.

        Adds ``specialist_cardiology`` dict to ``message.payload`` with:
        * ``icd_matches`` – ICD codes matching cardiac prefixes.
        * ``snomed_hits`` – SNOMED concepts from vector search.
        * ``event_summary`` – relevant event-log entries.
        """
        query = message.payload.get("query", "")
        self.log.info("cardiology_run", query=query[:100])

        results: dict[str, Any] = {
            "domain": "cardiology",
            "icd_matches": [],
            "snomed_hits": [],
            "event_summary": [],
        }

        # --- ICD lookup ---
        try:
            icd_df = self.loader.load("ICD")
            cardiac_mask = icd_df["ICD_Code"].astype(str).str.startswith(
                _CARDIAC_ICD_PREFIXES
            )
            cardiac_codes = icd_df[cardiac_mask].head(20)
            results["icd_matches"] = cardiac_codes.to_dict(orient="records")
        except Exception as exc:
            self.log.warning("cardiology_icd_error", error=str(exc))

        # --- SNOMED vector search ---
        try:
            from memory.semantic_memory import get_semantic_memory

            sem = get_semantic_memory()
            hits = sem.query("mimic_snomed", f"cardiac {query}", top_k=5)
            results["snomed_hits"] = hits
        except Exception as exc:
            self.log.warning("cardiology_snomed_error", error=str(exc))

        # --- Event-log keyword search ---
        try:
            from memory.semantic_memory import get_semantic_memory

            sem = get_semantic_memory()
            events = sem.query(
                "mimic_eventlog", f"cardiac procedure {query}", top_k=5
            )
            results["event_summary"] = events
        except Exception as exc:
            self.log.warning("cardiology_events_error", error=str(exc))

        message.payload["specialist_cardiology"] = results
        self.log.info(
            "cardiology_done",
            icd_count=len(results["icd_matches"]),
            snomed_count=len(results["snomed_hits"]),
        )
        return message
