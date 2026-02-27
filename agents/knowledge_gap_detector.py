"""
Knowledge Gap Detector — identify and analyze gaps in AI knowledge.

Per the patent: "Identify and analyze knowledge gaps... in AI-generated
responses based on these interactions."

Capabilities:

* Tracks domains where the system consistently produces low-confidence answers
* Identifies clinical topics with insufficient knowledge base coverage
* Flags queries where no specialist or evidence was found
* Recommends knowledge base expansion priorities
* Monitors coverage trends over time
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class KnowledgeGap:
    """A single identified knowledge gap."""

    gap_id: str
    domain: str                       # Clinical domain (e.g., "cardiology", "infectious_disease")
    topic: str                        # Specific topic (e.g., "rare arrhythmias")
    severity: str = "medium"          # 'critical', 'high', 'medium', 'low'
    occurrence_count: int = 1
    avg_confidence: float = 0.0
    sample_queries: list[str] = field(default_factory=list)
    missing_evidence_types: list[str] = field(default_factory=list)
    recommended_action: str = ""
    first_seen: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_seen: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class CoverageReport:
    """Knowledge base coverage analysis report."""

    total_queries_analyzed: int = 0
    avg_confidence: float = 0.0
    low_confidence_pct: float = 0.0
    gaps_identified: int = 0
    top_gaps: list[KnowledgeGap] = field(default_factory=list)
    well_covered_domains: list[str] = field(default_factory=list)
    underserved_domains: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# Knowledge Gap Detector
# ---------------------------------------------------------------------------


class KnowledgeGapDetector:
    """Detect and track knowledge gaps from query interactions.

    Analyzes pipeline outputs to find patterns of low confidence,
    missing evidence, and underserved clinical domains.
    """

    def __init__(self, persist_dir: str | None = None) -> None:
        # Domain tracker: { domain -> [confidence_scores] }
        self._domain_scores: dict[str, list[float]] = defaultdict(list)
        # Topic tracker: { topic -> KnowledgeGap }
        self._gaps: dict[str, KnowledgeGap] = {}
        # Raw interaction log (recent only, for trend analysis)
        self._interactions: list[dict[str, Any]] = []
        self._max_interactions = 10_000

        self._persist_dir = Path(persist_dir) if persist_dir else None
        if self._persist_dir:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._load()

        logger.info("knowledge_gap_detector_init", existing_gaps=len(self._gaps))

    # =====================================================================
    # Interaction Analysis
    # =====================================================================

    def analyze_interaction(self, pipeline_state: dict[str, Any]) -> list[KnowledgeGap]:
        """Analyze a completed pipeline interaction for knowledge gaps.

        Parameters
        ----------
        pipeline_state:
            The final ``GraphState`` dict from ``run_graph()``.

        Returns
        -------
        list[KnowledgeGap]
            Any new or updated knowledge gaps detected.
        """
        query = pipeline_state.get("anonymized_query") or pipeline_state.get("raw_query", "")
        confidence = float(pipeline_state.get("confidence", 0.0))
        intent = pipeline_state.get("intent", "educational")

        # Classify the clinical domain
        domain = self._classify_domain(query, pipeline_state)

        # Track domain performance
        self._domain_scores[domain].append(confidence)

        # Identify missing evidence
        missing_types = self._identify_missing_evidence(pipeline_state)

        # Log interaction
        interaction = {
            "query": query[:200],
            "domain": domain,
            "confidence": confidence,
            "intent": intent,
            "missing_evidence": missing_types,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "had_hypotheses": bool(pipeline_state.get("hypotheses")),
            "had_specialists": bool(pipeline_state.get("specialist_results")),
            "had_mcp": bool(pipeline_state.get("mcp_data")),
            "output_valid": pipeline_state.get("output_valid", True),
        }
        self._interactions.append(interaction)
        if len(self._interactions) > self._max_interactions:
            self._interactions = self._interactions[-self._max_interactions:]

        # Detect gaps
        detected_gaps: list[KnowledgeGap] = []

        if confidence < 0.5 or len(missing_types) >= 2:
            gap = self._record_gap(
                domain=domain,
                topic=self._extract_topic(query),
                confidence=confidence,
                query=query,
                missing_types=missing_types,
            )
            detected_gaps.append(gap)

        self._persist()
        return detected_gaps

    # =====================================================================
    # Gap Recording
    # =====================================================================

    def _record_gap(
        self,
        domain: str,
        topic: str,
        confidence: float,
        query: str,
        missing_types: list[str],
    ) -> KnowledgeGap:
        """Record or update a knowledge gap."""
        gap_key = f"{domain}:{topic}"

        if gap_key in self._gaps:
            gap = self._gaps[gap_key]
            gap.occurrence_count += 1
            gap.avg_confidence = (
                (gap.avg_confidence * (gap.occurrence_count - 1) + confidence)
                / gap.occurrence_count
            )
            if len(gap.sample_queries) < 10:
                gap.sample_queries.append(query[:200])
            gap.last_seen = datetime.now(timezone.utc).isoformat()

            # Update severity based on frequency
            if gap.occurrence_count >= 10:
                gap.severity = "critical"
            elif gap.occurrence_count >= 5:
                gap.severity = "high"

            # Merge missing types
            for mt in missing_types:
                if mt not in gap.missing_evidence_types:
                    gap.missing_evidence_types.append(mt)
        else:
            gap_id = f"gap_{int(time.time())}_{len(self._gaps)}"
            severity = "high" if confidence < 0.3 else "medium"

            gap = KnowledgeGap(
                gap_id=gap_id,
                domain=domain,
                topic=topic,
                severity=severity,
                avg_confidence=confidence,
                sample_queries=[query[:200]],
                missing_evidence_types=missing_types,
                recommended_action=self._recommend_action(domain, missing_types),
            )
            self._gaps[gap_key] = gap

        logger.info(
            "knowledge_gap_recorded",
            gap_id=gap.gap_id,
            domain=domain,
            topic=topic,
            severity=gap.severity,
            occurrences=gap.occurrence_count,
        )
        return gap

    # =====================================================================
    # Domain Classification
    # =====================================================================

    _DOMAIN_KEYWORDS: dict[str, list[str]] = {
        "cardiology": ["heart", "cardiac", "ecg", "ekg", "arrhythmia", "myocardial", "coronary", "atrial", "ventricular", "troponin", "chest pain"],
        "nephrology": ["kidney", "renal", "dialysis", "creatinine", "gfr", "nephr", "uremia"],
        "pulmonology": ["lung", "respiratory", "pulmonary", "ventilat", "pneumonia", "copd", "asthma", "oxygen"],
        "neurology": ["brain", "neuro", "stroke", "seizure", "epilepsy", "dementia", "alzheimer", "parkinson"],
        "infectious_disease": ["infection", "sepsis", "antibiotic", "fever", "bacterial", "viral", "fungal", "covid"],
        "oncology": ["cancer", "tumor", "oncolog", "chemotherapy", "radiation", "metasta", "carcinoma", "lymphoma"],
        "endocrinology": ["diabetes", "thyroid", "insulin", "endocrin", "hormone", "adrenal", "pituitary"],
        "gastroenterology": ["liver", "hepat", "gastro", "bowel", "colon", "pancrea", "gi bleed", "cirrhosis"],
        "hematology": ["blood", "anemia", "platelet", "coagul", "hemoglobin", "leukemia", "thrombocyt"],
        "psychiatry": ["depression", "anxiety", "mental", "psychiatric", "bipolar", "schizophr", "ptsd"],
        "dermatology": ["skin", "rash", "dermat", "eczema", "psoriasis", "melanoma"],
        "orthopedics": ["bone", "fracture", "joint", "arthritis", "orthop", "musculoskeletal"],
        "pediatrics": ["child", "pediatr", "neonatal", "infant", "newborn"],
        "emergency": ["emergency", "trauma", "acute", "critical", "icu", "resuscit"],
    }

    def _classify_domain(self, query: str, state: dict[str, Any]) -> str:
        """Classify the clinical domain of a query."""
        query_lower = query.lower()

        # Check intent
        intent = state.get("intent", "")

        # Keyword-based classification
        domain_scores: dict[str, int] = defaultdict(int)
        for domain, keywords in self._DOMAIN_KEYWORDS.items():
            for kw in keywords:
                if kw in query_lower:
                    domain_scores[domain] += 1

        # Also check specialist results
        spec = state.get("specialist_results") or {}
        for name in spec:
            label = name.replace("specialist_", "").lower()
            if label in domain_scores:
                domain_scores[label] += 3  # boost if specialist matched

        if domain_scores:
            return max(domain_scores, key=domain_scores.get)  # type: ignore[arg-type]

        return "general_medicine"

    def _extract_topic(self, query: str) -> str:
        """Extract a concise topic from the query."""
        # Take first 5 meaningful words
        stop_words = {"what", "is", "the", "a", "an", "how", "does", "do", "can", "are", "of", "in", "for", "to", "with", "about", "tell", "me", "explain"}
        words = query.lower().split()
        meaningful = [w for w in words if w not in stop_words and len(w) > 2]
        return " ".join(meaningful[:5]) if meaningful else query[:50]

    # =====================================================================
    # Missing Evidence Detection
    # =====================================================================

    def _identify_missing_evidence(self, state: dict[str, Any]) -> list[str]:
        """Identify what types of evidence are missing from the response."""
        missing: list[str] = []

        codes = state.get("ontology_codes") or {}
        if not codes.get("icd_codes"):
            missing.append("icd10_codes")
        if not codes.get("snomed_concepts"):
            missing.append("snomed_concepts")
        if not state.get("hypotheses"):
            missing.append("diagnostic_hypotheses")
        if not state.get("specialist_results"):
            missing.append("specialist_findings")
        if not state.get("mcp_data"):
            missing.append("mcp_enrichment")
        if not state.get("environment_timeline"):
            missing.append("patient_timeline")
        if not state.get("dialogue_history"):
            missing.append("dialogue_context")
        if not state.get("output_valid", True):
            missing.append("output_validation")

        return missing

    # =====================================================================
    # Recommendations
    # =====================================================================

    def _recommend_action(self, domain: str, missing_types: list[str]) -> str:
        """Generate a recommended action for addressing a knowledge gap."""
        actions: list[str] = []

        if "icd10_codes" in missing_types:
            actions.append(f"Add ICD-10 codes for {domain} to the knowledge base")
        if "snomed_concepts" in missing_types:
            actions.append(f"Index SNOMED CT concepts for {domain}")
        if "specialist_findings" in missing_types:
            actions.append(f"Enhance {domain} specialist agent coverage")
        if "diagnostic_hypotheses" in missing_types:
            actions.append(f"Train reasoning engine on {domain} clinical cases")
        if "mcp_enrichment" in missing_types:
            actions.append("Verify MCP server connectivity and data availability")

        return "; ".join(actions) if actions else f"Review {domain} knowledge base coverage"

    # =====================================================================
    # Coverage Reporting
    # =====================================================================

    def generate_coverage_report(self) -> CoverageReport:
        """Generate a comprehensive knowledge coverage report.

        Returns
        -------
        CoverageReport
            Analysis of knowledge base coverage, gaps, and recommendations.
        """
        total = len(self._interactions)
        if total == 0:
            return CoverageReport(recommendations=["No interactions recorded yet."])

        all_confidences = [i["confidence"] for i in self._interactions]
        avg_conf = statistics.mean(all_confidences)
        low_conf_count = sum(1 for c in all_confidences if c < 0.5)
        low_conf_pct = (low_conf_count / total) * 100

        # Sort gaps by severity and frequency
        sorted_gaps = sorted(
            self._gaps.values(),
            key=lambda g: (
                {"critical": 4, "high": 3, "medium": 2, "low": 1}.get(g.severity, 0),
                g.occurrence_count,
            ),
            reverse=True,
        )

        # Well-covered vs underserved domains
        well_covered: list[str] = []
        underserved: list[str] = []
        for domain, scores in self._domain_scores.items():
            if len(scores) >= 3:
                avg = statistics.mean(scores)
                if avg >= 0.7:
                    well_covered.append(domain)
                elif avg < 0.5:
                    underserved.append(domain)

        # Recommendations
        recs: list[str] = []
        if low_conf_pct > 30:
            recs.append(f"WARNING: {low_conf_pct:.0f}% of queries have low confidence. Consider expanding the knowledge base.")
        for gap in sorted_gaps[:5]:
            recs.append(
                f"[{gap.severity.upper()}] {gap.domain}/{gap.topic}: "
                f"{gap.occurrence_count} occurrences, avg confidence {gap.avg_confidence:.2f}. "
                f"Action: {gap.recommended_action}"
            )
        if underserved:
            recs.append(f"Underserved domains needing attention: {', '.join(underserved)}")

        report = CoverageReport(
            total_queries_analyzed=total,
            avg_confidence=round(avg_conf, 3),
            low_confidence_pct=round(low_conf_pct, 1),
            gaps_identified=len(self._gaps),
            top_gaps=sorted_gaps[:10],
            well_covered_domains=well_covered,
            underserved_domains=underserved,
            recommendations=recs,
        )

        logger.info(
            "coverage_report_generated",
            total=total,
            gaps=len(self._gaps),
            avg_confidence=avg_conf,
        )
        return report

    # =====================================================================
    # Accessors
    # =====================================================================

    def get_gaps(
        self,
        severity: str | None = None,
        domain: str | None = None,
        limit: int = 50,
    ) -> list[KnowledgeGap]:
        """Retrieve knowledge gaps, optionally filtered."""
        gaps = list(self._gaps.values())
        if severity:
            gaps = [g for g in gaps if g.severity == severity]
        if domain:
            gaps = [g for g in gaps if g.domain == domain]
        gaps.sort(key=lambda g: g.occurrence_count, reverse=True)
        return gaps[:limit]

    def get_domain_stats(self) -> dict[str, dict[str, Any]]:
        """Return per-domain statistics."""
        stats: dict[str, dict[str, Any]] = {}
        for domain, scores in self._domain_scores.items():
            stats[domain] = {
                "query_count": len(scores),
                "avg_confidence": round(statistics.mean(scores), 3) if scores else 0,
                "min_confidence": round(min(scores), 3) if scores else 0,
                "max_confidence": round(max(scores), 3) if scores else 0,
            }
        return stats

    # =====================================================================
    # Persistence
    # =====================================================================

    def _persist(self) -> None:
        if not self._persist_dir:
            return
        try:
            gaps_path = self._persist_dir / "knowledge_gaps.json"
            data = {
                key: {
                    "gap_id": g.gap_id,
                    "domain": g.domain,
                    "topic": g.topic,
                    "severity": g.severity,
                    "occurrence_count": g.occurrence_count,
                    "avg_confidence": g.avg_confidence,
                    "sample_queries": g.sample_queries,
                    "missing_evidence_types": g.missing_evidence_types,
                    "recommended_action": g.recommended_action,
                    "first_seen": g.first_seen,
                    "last_seen": g.last_seen,
                }
                for key, g in self._gaps.items()
            }
            gaps_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("knowledge_gap_persist_error", error=str(exc))

    def _load(self) -> None:
        if not self._persist_dir:
            return
        try:
            gaps_path = self._persist_dir / "knowledge_gaps.json"
            if gaps_path.exists():
                data = json.loads(gaps_path.read_text(encoding="utf-8"))
                for key, gdata in data.items():
                    self._gaps[key] = KnowledgeGap(**gdata)
        except Exception as exc:
            logger.warning("knowledge_gap_load_error", error=str(exc))
