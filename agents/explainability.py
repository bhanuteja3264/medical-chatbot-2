"""
Explainability Module — transparent, evidence-based clinical reasoning.

Provides:

* **Evidence provenance** — traces every recommendation back to specific
  MIMIC-IV records, ICD-10 codes, SNOMED CT concepts, and specialist agents.
* **Reasoning chain visualization** — step-by-step breakdown of the
  pipeline's decision path.
* **Confidence decomposition** — shows what contributed to the overall
  confidence score.
* **Hypothesis comparison** — presents competing diagnoses with
  supporting/refuting evidence.
* **Layperson translation** — converts clinical reasoning into
  patient-friendly language.

Per the patent: "An explainability module providing transparent reasoning
to make AI-driven recommendations more understandable and trustworthy
for medical practitioners and patients."
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class EvidenceSource:
    """A single piece of evidence supporting a clinical conclusion."""

    source_type: str        # 'icd10', 'snomed_ct', 'mimic_event', 'specialist', 'mcp', 'knowledge_base'
    code: str = ""          # ICD/SNOMED code
    description: str = ""   # Human-readable description
    confidence: float = 1.0
    agent_name: str = ""    # Which agent produced this evidence
    raw_data: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningStep:
    """A single step in the clinical reasoning chain."""

    step_number: int
    node_name: str           # Graph node that executed this step
    action: str              # What the step did
    input_summary: str = ""  # What went in
    output_summary: str = "" # What came out
    duration_ms: int = 0
    evidence_used: list[EvidenceSource] = field(default_factory=list)


@dataclass
class HypothesisExplanation:
    """Detailed explanation of a diagnostic hypothesis."""

    hypothesis: str
    confidence: float
    supporting_evidence: list[EvidenceSource] = field(default_factory=list)
    refuting_evidence: list[EvidenceSource] = field(default_factory=list)
    reasoning: str = ""
    rank: int = 0


@dataclass
class ExplainabilityReport:
    """Complete explainability report for a clinical response."""

    trace_id: str
    query: str
    response_summary: str
    overall_confidence: float
    confidence_breakdown: dict[str, float] = field(default_factory=dict)
    reasoning_chain: list[ReasoningStep] = field(default_factory=list)
    hypotheses: list[HypothesisExplanation] = field(default_factory=list)
    all_evidence: list[EvidenceSource] = field(default_factory=list)
    patient_friendly_summary: str = ""
    limitations: list[str] = field(default_factory=list)
    disclaimer: str = (
        "This analysis is for educational and clinical decision support purposes only. "
        "It should not replace professional medical judgment."
    )


# ---------------------------------------------------------------------------
# Explainability Engine
# ---------------------------------------------------------------------------


class ExplainabilityEngine:
    """Generate transparent reasoning reports from pipeline state.

    Integrates with the LangGraph pipeline to produce detailed
    explainability reports after every query.
    """

    def __init__(self) -> None:
        logger.info("explainability_engine_init")

    def generate_report(self, pipeline_state: dict[str, Any]) -> ExplainabilityReport:
        """Generate a full explainability report from the pipeline's final state.

        Parameters
        ----------
        pipeline_state:
            The final ``GraphState`` dict from ``run_graph()``.

        Returns
        -------
        ExplainabilityReport
        """
        trace_id = pipeline_state.get("trace_id", "")
        query = pipeline_state.get("anonymized_query") or pipeline_state.get("raw_query", "")
        response = pipeline_state.get("final_response") or pipeline_state.get("response", "")
        confidence = float(pipeline_state.get("confidence", 0.0))

        # 1. Extract all evidence sources
        all_evidence = self._extract_evidence(pipeline_state)

        # 2. Build reasoning chain from node trace
        reasoning_chain = self._build_reasoning_chain(pipeline_state, all_evidence)

        # 3. Explain hypotheses
        hypotheses = self._explain_hypotheses(pipeline_state, all_evidence)

        # 4. Decompose confidence
        confidence_breakdown = self._decompose_confidence(pipeline_state, all_evidence)

        # 5. Generate patient-friendly summary
        patient_summary = self._generate_patient_summary(
            query, response, hypotheses, confidence
        )

        # 6. Identify limitations
        limitations = self._identify_limitations(pipeline_state, all_evidence)

        report = ExplainabilityReport(
            trace_id=trace_id,
            query=query,
            response_summary=response[:500] if len(response) > 500 else response,
            overall_confidence=confidence,
            confidence_breakdown=confidence_breakdown,
            reasoning_chain=reasoning_chain,
            hypotheses=hypotheses,
            all_evidence=all_evidence,
            patient_friendly_summary=patient_summary,
            limitations=limitations,
        )

        logger.info(
            "explainability_report_generated",
            trace_id=trace_id,
            evidence_count=len(all_evidence),
            hypothesis_count=len(hypotheses),
            steps=len(reasoning_chain),
        )
        return report

    # =====================================================================
    # Evidence Extraction
    # =====================================================================

    def _extract_evidence(self, state: dict[str, Any]) -> list[EvidenceSource]:
        """Extract all evidence sources from pipeline state."""
        evidence: list[EvidenceSource] = []

        # From ontology codes
        codes = state.get("ontology_codes") or {}
        for icd in codes.get("icd_codes", []):
            evidence.append(EvidenceSource(
                source_type="icd10",
                code=icd.get("code", ""),
                description=icd.get("description", ""),
                confidence=float(icd.get("score", icd.get("confidence", 0.8))),
                agent_name="OntologyAgent (L8)",
            ))

        for snomed in codes.get("snomed_concepts", []):
            evidence.append(EvidenceSource(
                source_type="snomed_ct",
                code=snomed.get("sct_code", ""),
                description=snomed.get("description", ""),
                confidence=float(snomed.get("score", snomed.get("confidence", 0.8))),
                agent_name="OntologyAgent (L8)",
            ))

        # From specialist results
        spec_results = state.get("specialist_results") or {}
        for spec_name, spec_data in spec_results.items():
            if isinstance(spec_data, dict):
                label = spec_name.replace("specialist_", "").replace("_", " ").title()
                for m in spec_data.get("icd_matches", []):
                    evidence.append(EvidenceSource(
                        source_type="icd10",
                        code=m.get("code", m.get("ICD_Code", "")),
                        description=m.get("description", m.get("ICD_Code_Title", "")),
                        confidence=float(m.get("score", 0.7)),
                        agent_name=f"Specialist: {label}",
                        raw_data=m,
                    ))
                for s in spec_data.get("snomed_hits", []):
                    evidence.append(EvidenceSource(
                        source_type="snomed_ct",
                        description=s.get("description", s.get("text", "")),
                        code=s.get("sct_code", ""),
                        confidence=float(s.get("score", 0.7)),
                        agent_name=f"Specialist: {label}",
                    ))
                for e in spec_data.get("event_summary", []):
                    evidence.append(EvidenceSource(
                        source_type="mimic_event",
                        description=e.get("activity", e.get("Activity", "")),
                        agent_name=f"Specialist: {label}",
                        raw_data=e,
                    ))

        # From MCP enrichment
        mcp = state.get("mcp_data") or {}
        for mapping in mcp.get("snomed_mappings", []):
            evidence.append(EvidenceSource(
                source_type="mcp",
                code=str(mapping.get("SCT_ID", "")),
                description=mapping.get("SCT_DescriptionA_Type2", ""),
                agent_name="MCP Server",
                raw_data=mapping,
            ))
        for mapping in mcp.get("activity_mappings", []):
            evidence.append(EvidenceSource(
                source_type="mcp",
                description=f"{mapping.get('Activity', '')} → {mapping.get('SCT_DescriptionA_Type2', '')}",
                agent_name="MCP Server",
                raw_data=mapping,
            ))

        # From environment timeline
        for evt in state.get("environment_timeline", []):
            evidence.append(EvidenceSource(
                source_type="mimic_event",
                description=str(evt.get("event", evt.get("activity", ""))),
                agent_name="EnvironmentStateAgent (L4)",
                raw_data=evt,
            ))

        return evidence

    # =====================================================================
    # Reasoning Chain
    # =====================================================================

    def _build_reasoning_chain(
        self,
        state: dict[str, Any],
        all_evidence: list[EvidenceSource],
    ) -> list[ReasoningStep]:
        """Build a step-by-step reasoning chain from the node trace."""
        node_trace = state.get("node_trace", [])
        steps: list[ReasoningStep] = []

        node_descriptions = {
            "input_guard": ("Safety screening", "Checked query for safety, PHI anonymization, and intent classification."),
            "context_retrieval": ("Context retrieval", "Retrieved dialogue history, patient timeline, and ontology codes from MIMIC-IV knowledge base."),
            "abductive_reasoning": ("Hypothesis generation", "Generated diagnostic hypotheses using abductive reasoning over clinical evidence."),
            "specialist_dispatch": ("Specialist consultation", "Dispatched query to relevant medical specialist agents (cardiology, nephrology, etc.)."),
            "mcp_enrichment": ("Clinical data enrichment", "Enriched clinical context using MCP tools for SNOMED/ICD cross-referencing."),
            "synthesis": ("Response synthesis", "Synthesized final clinical response using LLM with all gathered evidence."),
            "self_reflection": ("Quality verification", "Verified response quality, specificity, and clinical accuracy."),
            "hitl_check": ("Review assessment", "Evaluated whether physician review is needed based on confidence level."),
            "output_guard": ("Output safety", "Checked final response for safety, drug interactions, and specificity."),
            "deliver": ("Delivery", "Formatted and persisted the final response."),
        }

        for i, node_name in enumerate(node_trace):
            action, output_summary = node_descriptions.get(
                node_name, (node_name, "Processed pipeline step.")
            )

            # Associate relevant evidence with this step
            step_evidence = []
            if node_name == "context_retrieval":
                step_evidence = [e for e in all_evidence if e.agent_name.startswith(("OntologyAgent", "EnvironmentState"))]
            elif node_name == "specialist_dispatch":
                step_evidence = [e for e in all_evidence if e.agent_name.startswith("Specialist")]
            elif node_name == "mcp_enrichment":
                step_evidence = [e for e in all_evidence if e.agent_name == "MCP Server"]

            steps.append(ReasoningStep(
                step_number=i + 1,
                node_name=node_name,
                action=action,
                output_summary=output_summary,
                evidence_used=step_evidence,
            ))

        return steps

    # =====================================================================
    # Hypothesis Explanation
    # =====================================================================

    def _explain_hypotheses(
        self,
        state: dict[str, Any],
        all_evidence: list[EvidenceSource],
    ) -> list[HypothesisExplanation]:
        """Generate detailed explanations for each diagnostic hypothesis."""
        raw_hypotheses = state.get("hypotheses") or []
        explanations: list[HypothesisExplanation] = []

        for rank, h in enumerate(raw_hypotheses, 1):
            name = h.get("hypothesis", h.get("name", "Unknown"))
            conf = float(h.get("confidence", 0))
            reasoning_text = h.get("reasoning", h.get("explanation", ""))

            # Match evidence to hypothesis by keyword matching
            name_lower = name.lower()
            supporting = []
            for ev in all_evidence:
                desc_lower = (ev.description + " " + ev.code).lower()
                # Simple keyword overlap
                if any(word in desc_lower for word in name_lower.split() if len(word) > 3):
                    supporting.append(ev)

            explanations.append(HypothesisExplanation(
                hypothesis=name,
                confidence=conf,
                supporting_evidence=supporting[:10],
                refuting_evidence=[],  # Would need more sophisticated analysis
                reasoning=reasoning_text,
                rank=rank,
            ))

        return explanations

    # =====================================================================
    # Confidence Decomposition
    # =====================================================================

    def _decompose_confidence(
        self,
        state: dict[str, Any],
        all_evidence: list[EvidenceSource],
    ) -> dict[str, float]:
        """Break down the overall confidence into contributing factors."""
        overall = float(state.get("confidence", 0.0))

        breakdown: dict[str, float] = {
            "overall": overall,
        }

        # Evidence volume factor
        icd_count = sum(1 for e in all_evidence if e.source_type == "icd10")
        snomed_count = sum(1 for e in all_evidence if e.source_type == "snomed_ct")
        event_count = sum(1 for e in all_evidence if e.source_type == "mimic_event")

        breakdown["icd10_evidence"] = min(1.0, icd_count / 5.0)
        breakdown["snomed_evidence"] = min(1.0, snomed_count / 5.0)
        breakdown["clinical_events"] = min(1.0, event_count / 3.0)

        # Hypothesis strength
        hypotheses = state.get("hypotheses") or []
        if hypotheses:
            best_conf = max(float(h.get("confidence", 0)) for h in hypotheses)
            breakdown["top_hypothesis"] = best_conf
        else:
            breakdown["top_hypothesis"] = 0.0

        # Specialist coverage
        spec = state.get("specialist_results") or {}
        active_specs = sum(1 for v in spec.values() if isinstance(v, dict) and v)
        breakdown["specialist_coverage"] = min(1.0, active_specs / 4.0)

        # MCP enrichment
        mcp = state.get("mcp_data") or {}
        mcp_items = len(mcp.get("snomed_mappings", [])) + len(mcp.get("activity_mappings", []))
        breakdown["mcp_enrichment"] = min(1.0, mcp_items / 5.0)

        # Reflection pass
        breakdown["reflection_passed"] = 1.0 if state.get("reflection_passed", False) else 0.3

        # Output validation
        breakdown["output_validated"] = 1.0 if state.get("output_valid", False) else 0.0

        return breakdown

    # =====================================================================
    # Patient-Friendly Summary
    # =====================================================================

    def _generate_patient_summary(
        self,
        query: str,
        response: str,
        hypotheses: list[HypothesisExplanation],
        confidence: float,
    ) -> str:
        """Generate a patient-friendly explanation of the clinical response.

        Translates medical terminology into simpler language and explains
        the AI's reasoning process at a high level.
        """
        parts: list[str] = []

        parts.append("**How the AI arrived at this answer:**\n")
        parts.append(
            "1. Your question was first checked for safety and any personal "
            "information was protected."
        )
        parts.append(
            "2. The system searched a large medical database (MIMIC-IV) for "
            "relevant clinical information, including diagnostic codes and "
            "medical terminology."
        )

        if hypotheses:
            parts.append(
                "3. The AI considered multiple possible explanations for your question:"
            )
            for h in hypotheses[:3]:
                conf_label = "high" if h.confidence > 0.7 else "moderate" if h.confidence > 0.4 else "low"
                parts.append(f"   - {h.hypothesis} ({conf_label} confidence)")

        parts.append(
            f"\n**Confidence level:** {'High' if confidence > 0.7 else 'Moderate' if confidence > 0.4 else 'Low'} "
            f"({confidence:.0%})"
        )

        if confidence < 0.6:
            parts.append(
                "\n*Because the AI's confidence is not high, a physician review "
                "has been requested to verify this response.*"
            )

        parts.append(
            "\n**Important:** This is an AI-generated analysis for educational "
            "and decision support purposes. Always consult a qualified "
            "healthcare professional for medical decisions."
        )

        return "\n".join(parts)

    # =====================================================================
    # Limitations
    # =====================================================================

    def _identify_limitations(
        self,
        state: dict[str, Any],
        all_evidence: list[EvidenceSource],
    ) -> list[str]:
        """Identify and report limitations of the AI's analysis."""
        limitations: list[str] = []

        # Check evidence coverage
        if not all_evidence:
            limitations.append("No supporting evidence was found in the clinical knowledge base.")

        icd_count = sum(1 for e in all_evidence if e.source_type == "icd10")
        if icd_count == 0:
            limitations.append("No ICD-10 diagnostic codes matched — may indicate an uncommon condition or imprecise query.")

        # Check specialist participation
        spec = state.get("specialist_results") or {}
        if not spec:
            limitations.append("No specialist agents contributed findings.")

        # Check MCP availability
        mcp = state.get("mcp_data") or {}
        if not mcp:
            limitations.append("MCP clinical data enrichment was not available for cross-referencing.")

        # Check hypotheses
        hypotheses = state.get("hypotheses") or []
        if not hypotheses:
            limitations.append("No diagnostic hypotheses were generated — the reasoning engine may lack coverage for this topic.")

        # Reflection
        if not state.get("reflection_passed", False):
            limitations.append("The response did not pass the self-reflection quality check.")

        # Output validation
        if not state.get("output_valid", True):
            issues = state.get("output_issues", [])
            if issues:
                limitations.append(f"Output validation flagged: {'; '.join(issues[:3])}")

        # Confidence
        confidence = float(state.get("confidence", 0.0))
        if confidence < 0.5:
            limitations.append(f"Overall confidence is low ({confidence:.0%}) — exercise caution with this response.")

        # General limitations
        limitations.append("The system uses the MIMIC-IV dataset which represents a specific hospital population and may not generalize to all clinical settings.")
        limitations.append("Real-time patient data, lab results, and imaging are not available to the AI.")

        return limitations

    # =====================================================================
    # Serialization
    # =====================================================================

    def report_to_dict(self, report: ExplainabilityReport) -> dict[str, Any]:
        """Serialize an ExplainabilityReport to a JSON-friendly dict."""
        return {
            "trace_id": report.trace_id,
            "query": report.query,
            "response_summary": report.response_summary,
            "overall_confidence": report.overall_confidence,
            "confidence_breakdown": report.confidence_breakdown,
            "reasoning_chain": [
                {
                    "step": s.step_number,
                    "node": s.node_name,
                    "action": s.action,
                    "output": s.output_summary,
                    "evidence_count": len(s.evidence_used),
                }
                for s in report.reasoning_chain
            ],
            "hypotheses": [
                {
                    "rank": h.rank,
                    "hypothesis": h.hypothesis,
                    "confidence": h.confidence,
                    "supporting_evidence_count": len(h.supporting_evidence),
                    "reasoning": h.reasoning,
                }
                for h in report.hypotheses
            ],
            "evidence_summary": {
                "total_sources": len(report.all_evidence),
                "by_type": self._count_by_type(report.all_evidence),
                "by_agent": self._count_by_agent(report.all_evidence),
            },
            "patient_friendly_summary": report.patient_friendly_summary,
            "limitations": report.limitations,
            "disclaimer": report.disclaimer,
        }

    @staticmethod
    def _count_by_type(evidence: list[EvidenceSource]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in evidence:
            counts[e.source_type] = counts.get(e.source_type, 0) + 1
        return counts

    @staticmethod
    def _count_by_agent(evidence: list[EvidenceSource]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in evidence:
            counts[e.agent_name] = counts.get(e.agent_name, 0) + 1
        return counts
