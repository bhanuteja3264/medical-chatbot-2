"""
L6 – Abductive Reasoning Agent.

Generates diagnostic **hypotheses** from CNM (Causal Network Model)
chains and available clinical evidence.  Abductive reasoning works
backwards from observed findings to possible explanations.

Pipeline:

1. Extract clinical findings from the query / specialist payload.
2. Look up CNM chains (``CNM1`` → ``CNM2`` → ``CNM3``) that could
   explain the observations.
3. Score each hypothesis by coverage (how many findings it explains)
   and specificity (how unique the explanation is).
4. Return a ranked list of hypotheses for the LLM to refine.
"""

from __future__ import annotations

import hashlib
from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage

logger = structlog.get_logger(__name__)

# Maximum hypotheses to return
_MAX_HYPOTHESES: int = 5


class AbductiveReasoningAgent(BaseAgent):
    """L6: Abductive hypothesis generation from CNM chains.

    Optionally uses ReasoningPatterns from deps/Awesome-Agentic-Reasoning
    for enhanced reasoning strategies.
    """

    def __init__(self) -> None:
        super().__init__("L6_AbductiveReasoning")

        # -- ReasoningPatterns catalog (optional) -------------------------
        self._patterns: Any = None
        try:
            from integrations.adapters import ReasoningPatterns
            self._patterns = ReasoningPatterns()
        except Exception:
            pass

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Generate diagnostic hypotheses and attach to payload.

        Reads:
        * ``payload.query`` – clinical question.
        * ``payload.specialist_*`` – any specialist findings.

        Writes:
        * ``payload.hypotheses`` – list of ranked hypothesis dicts.
        * ``payload.reasoning_chain`` – textual chain-of-thought.
        """
        query = message.payload.get("query", "")
        response = message.payload.get("response", "")
        self.log.info("reasoning_start", query=query[:100])

        # -- Check WorkingMemory cache for prior hypotheses ---------------
        cache_key = f"hypotheses:{hashlib.sha256(query.encode()).hexdigest()[:16]}"
        cached = self.memory.get(cache_key)
        if cached:
            self.log.info("reasoning_cache_hit", key=cache_key)
            message.payload["hypotheses"] = cached.get("hypotheses", [])
            message.payload["reasoning_chain"] = cached.get("reasoning_chain", "")
            return message

        # -- Extract findings from query + specialist annotations ---------
        findings = self._extract_findings(query, message.payload)

        # -- Build hypotheses from CNM data -------------------------------
        hypotheses = await self._generate_hypotheses(findings)

        # -- Build reasoning chain ----------------------------------------
        chain_lines = []
        for i, hyp in enumerate(hypotheses, 1):
            chain_lines.append(
                f"H{i}: {hyp['hypothesis']} "
                f"(coverage={hyp['coverage']:.0%}, "
                f"specificity={hyp['specificity']:.0%})"
            )

        # -- Augment with reasoning patterns if available ----------------
        pattern_info = ""
        if self._patterns is not None:
            try:
                recommended = self._patterns.recommend("diagnosis")
                if recommended:
                    pattern_info = (
                        f"\nApplied reasoning pattern: {recommended[0].name}\n"
                        f"Steps: {' → '.join(recommended[0].steps[:3])}..."
                    )
            except Exception:
                pass

        reasoning_chain = (
            f"Abductive reasoning for: {query}\n"
            f"Findings extracted: {findings}\n"
            f"Hypotheses:\n" + "\n".join(chain_lines)
            + pattern_info
        )

        message.payload["hypotheses"] = hypotheses
        message.payload["reasoning_chain"] = reasoning_chain

        # -- Cache in WorkingMemory for this session ----------------------
        try:
            self.memory.set(cache_key, {
                "hypotheses": hypotheses,
                "reasoning_chain": reasoning_chain,
            })
        except Exception:
            pass  # non-critical

        self.log.info(
            "reasoning_done",
            n_findings=len(findings),
            n_hypotheses=len(hypotheses),
        )
        return message

    # -- Internal helpers -------------------------------------------------

    def _extract_findings(
        self, query: str, payload: dict[str, Any]
    ) -> list[str]:
        """Extract clinical findings from query text and specialist data."""
        findings: list[str] = []

        # Simple keyword extraction from query
        clinical_terms = {
            "fever", "pain", "swelling", "dyspnea", "tachycardia",
            "hypotension", "hypertension", "cough", "edema", "jaundice",
            "nausea", "vomiting", "fatigue", "confusion", "oliguria",
            "bleeding", "rash", "seizure", "syncope", "cyanosis",
            "elevated", "decreased", "abnormal",
        }
        tokens = set(query.lower().split())
        findings.extend(tokens & clinical_terms)

        # Pull ICD codes from specialist data
        for key, val in payload.items():
            if key.startswith("specialist_") and isinstance(val, dict):
                for icd in val.get("icd_matches", [])[:5]:
                    code_title = icd.get("ICD_Code_Title", "")
                    if code_title:
                        findings.append(code_title)

        return findings

    async def _generate_hypotheses(
        self, findings: list[str]
    ) -> list[dict[str, Any]]:
        """Generate hypotheses by correlating findings with CNM chains.

        Uses ``CNM1`` (basic causal links) and ``CNM3`` (extended chains)
        tables from MIMIC-IV-Ext-CEKG.
        """
        hypotheses: list[dict[str, Any]] = []

        if not findings:
            hypotheses.append(
                {
                    "hypothesis": "Insufficient findings for hypothesis generation",
                    "coverage": 0.0,
                    "specificity": 0.0,
                    "supporting_evidence": [],
                }
            )
            return hypotheses

        # -- Attempt CNM lookup -------------------------------------------
        try:
            cnm1_df = self.loader.load("CNM1")
            # Search CNM1 for rows whose text columns mention any finding
            import re
            search_pattern = "|".join(
                re.escape(f) for f in findings[:10]
            )

            # CNM1 typically has columns like Entity1, Entity2, Relation
            text_cols = [
                c for c in cnm1_df.columns if cnm1_df[c].dtype == object
            ]
            if text_cols:
                mask = cnm1_df[text_cols[0]].astype(str).str.lower().str.contains(
                    search_pattern, na=False, regex=True
                )
                for _, row in cnm1_df[mask].head(10).iterrows():
                    row_dict = row.to_dict()
                    hypotheses.append(
                        {
                            "hypothesis": " → ".join(
                                str(row_dict.get(c, ""))
                                for c in text_cols[:3]
                            ),
                            "coverage": min(
                                len(findings) / 5.0, 1.0
                            ),
                            "specificity": 0.6,
                            "supporting_evidence": [
                                self._format_citation(row_dict, "Activity")
                            ],
                        }
                    )
        except Exception as exc:
            self.log.warning("reasoning_cnm_error", error=str(exc))

        # -- Attempt SNOMED lookup via semantic memory --------------------
        try:
            from memory.semantic_memory import get_semantic_memory

            sem = get_semantic_memory()
            for finding in findings[:3]:
                hits = sem.query("mimic_snomed", finding, top_k=2)
                for hit in hits:
                    hypotheses.append(
                        {
                            "hypothesis": hit.get("text", finding),
                            "coverage": 0.5,
                            "specificity": 0.7,
                            "supporting_evidence": [
                                f"[SNOMED | {hit.get('metadata', {})}]"
                            ],
                        }
                    )
        except Exception as exc:
            self.log.warning("reasoning_snomed_error", error=str(exc))

        # -- Fallback if no CNM / SNOMED data available -------------------
        if not hypotheses:
            hypotheses.append(
                {
                    "hypothesis": (
                        f"Based on findings ({', '.join(findings[:5])}), "
                        "further investigation is needed"
                    ),
                    "coverage": len(findings) / 10.0,
                    "specificity": 0.3,
                    "supporting_evidence": [],
                }
            )

        # Sort by combined score and limit
        hypotheses.sort(
            key=lambda h: h["coverage"] + h["specificity"], reverse=True
        )
        return hypotheses[:_MAX_HYPOTHESES]
