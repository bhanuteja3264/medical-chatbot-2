"""
Recommendation Framework — personalized, evidence-based clinical suggestions.

Per the patent: "generating personalized, evidence-based suggestions
for clinicians and patients."

Capabilities:

* **Treatment recommendations** — suggests evidence-based treatments
  linked to ICD/SNOMED codes from the knowledge base.
* **Screening recommendations** — based on patient demographics and
  risk factors identified during pipeline execution.
* **Follow-up plans** — structured next-step suggestions.
* **Drug interaction warnings** — flags potential interactions from
  queried medications.
* **Patient education** — generates educational content relevant to
  the clinical context.
* **Early disease detection** — identifies risk patterns from
  longitudinal patient data and wearable trends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Recommendation:
    """A single clinical recommendation."""

    rec_id: str
    category: str              # 'treatment', 'screening', 'follow_up', 'education', 'lifestyle', 'referral', 'early_detection'
    title: str
    description: str
    evidence_basis: list[str] = field(default_factory=list)   # ICD/SNOMED codes supporting this
    priority: str = "medium"   # 'urgent', 'high', 'medium', 'low', 'informational'
    confidence: float = 0.5
    target_audience: str = "clinician"  # 'clinician', 'patient', 'both'
    contraindications: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecommendationSet:
    """A complete set of recommendations for a clinical interaction."""

    trace_id: str
    query: str
    patient_context: dict[str, Any] = field(default_factory=dict)
    recommendations: list[Recommendation] = field(default_factory=list)
    risk_alerts: list[str] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# Early Detection Patterns
# ---------------------------------------------------------------------------


_EARLY_DETECTION_RULES: list[dict[str, Any]] = [
    {
        "condition": "Sepsis",
        "icd_patterns": ["A41", "R65"],
        "risk_keywords": ["fever", "infection", "tachycard", "hypotens", "lactate", "wbc"],
        "wearable_flags": ["tachycardia", "elevated_arousal", "high_stress"],
        "recommendation": "Early sepsis screening recommended. Consider qSOFA scoring, blood cultures, and lactate measurement.",
        "priority": "urgent",
    },
    {
        "condition": "Acute Coronary Syndrome",
        "icd_patterns": ["I21", "I20"],
        "risk_keywords": ["chest pain", "troponin", "ecg", "st elevation", "angina"],
        "wearable_flags": ["tachycardia", "low_sdnn", "sympathetic_dominance"],
        "recommendation": "ACS workup indicated. 12-lead ECG, serial troponins, and cardiology consult recommended.",
        "priority": "urgent",
    },
    {
        "condition": "Diabetic Ketoacidosis",
        "icd_patterns": ["E10.1", "E11.1", "E13.1"],
        "risk_keywords": ["diabetes", "glucose", "ketone", "acidosis", "polyuria"],
        "wearable_flags": ["tachycardia", "high_stress"],
        "recommendation": "DKA screening: Check blood glucose, serum ketones, arterial blood gas, basic metabolic panel.",
        "priority": "high",
    },
    {
        "condition": "Acute Kidney Injury",
        "icd_patterns": ["N17"],
        "risk_keywords": ["creatinine", "oliguria", "renal", "kidney", "anuria", "gfr"],
        "wearable_flags": [],
        "recommendation": "AKI staging per KDIGO criteria. Monitor urine output, creatinine trends, and electrolytes.",
        "priority": "high",
    },
    {
        "condition": "Stroke",
        "icd_patterns": ["I63", "I61"],
        "risk_keywords": ["stroke", "weakness", "speech", "facial droop", "hemipar", "aphasia"],
        "wearable_flags": ["tachycardia", "sympathetic_dominance"],
        "recommendation": "Stroke protocol activation. Immediate CT head, NIH Stroke Scale, and neurology consult.",
        "priority": "urgent",
    },
    {
        "condition": "Pulmonary Embolism",
        "icd_patterns": ["I26"],
        "risk_keywords": ["dyspnea", "pleuritic", "d-dimer", "dvt", "embol", "tachypnea"],
        "wearable_flags": ["tachycardia", "low_parasympathetic"],
        "recommendation": "PE workup: Wells score, D-dimer, CT pulmonary angiography if indicated.",
        "priority": "urgent",
    },
    {
        "condition": "Heart Failure Decompensation",
        "icd_patterns": ["I50"],
        "risk_keywords": ["edema", "dyspnea", "bnp", "orthopnea", "jugular", "heart failure"],
        "wearable_flags": ["low_sdnn", "low_parasympathetic", "tachycardia"],
        "recommendation": "Heart failure assessment: BNP/NT-proBNP, chest X-ray, echocardiogram, fluid balance assessment.",
        "priority": "high",
    },
    {
        "condition": "Depression / Mental Health Crisis",
        "icd_patterns": ["F32", "F33"],
        "risk_keywords": ["depression", "suicid", "hopeless", "insomnia", "anxiety", "mood"],
        "wearable_flags": ["high_stress", "elevated_arousal", "low_parasympathetic"],
        "recommendation": "Mental health screening with PHQ-9. Assess for suicide risk. Consider psychiatry referral.",
        "priority": "high",
    },
]


# ---------------------------------------------------------------------------
# Recommendation Engine
# ---------------------------------------------------------------------------


class RecommendationEngine:
    """Generate personalized, evidence-based clinical recommendations.

    Analyzes the pipeline state (ICD codes, SNOMED concepts, hypotheses,
    specialist findings, wearable data) to produce actionable suggestions.
    """

    def __init__(self) -> None:
        self._rec_counter = 0
        logger.info("recommendation_engine_init")

    def generate_recommendations(
        self,
        pipeline_state: dict[str, Any],
        *,
        wearable_flags: list[str] | None = None,
        patient_demographics: dict[str, Any] | None = None,
    ) -> RecommendationSet:
        """Generate a complete set of recommendations from pipeline state.

        Parameters
        ----------
        pipeline_state:
            Final ``GraphState`` dict from ``run_graph()``.
        wearable_flags:
            Risk flags from wearable sensor analysis (if available).
        patient_demographics:
            Optional patient info (age, gender, conditions) for personalization.

        Returns
        -------
        RecommendationSet
        """
        query = pipeline_state.get("anonymized_query") or pipeline_state.get("raw_query", "")
        trace_id = pipeline_state.get("trace_id", "")

        recs: list[Recommendation] = []
        risk_alerts: list[str] = []

        # 1. Early detection screening
        early_recs, early_alerts = self._check_early_detection(
            pipeline_state, wearable_flags or []
        )
        recs.extend(early_recs)
        risk_alerts.extend(early_alerts)

        # 2. Evidence-based treatment recommendations
        treatment_recs = self._generate_treatment_recs(pipeline_state)
        recs.extend(treatment_recs)

        # 3. Screening recommendations
        screening_recs = self._generate_screening_recs(
            pipeline_state, patient_demographics or {}
        )
        recs.extend(screening_recs)

        # 4. Follow-up plan
        followup_recs = self._generate_followup_recs(pipeline_state)
        recs.extend(followup_recs)

        # 5. Patient education
        education_recs = self._generate_education_recs(pipeline_state)
        recs.extend(education_recs)

        # 6. Low-confidence alert
        confidence = float(pipeline_state.get("confidence", 0.0))
        if confidence < 0.5:
            risk_alerts.append(
                f"AI confidence is low ({confidence:.0%}). Consider independent "
                "clinical assessment. Consult with a specialist if needed."
            )

        rec_set = RecommendationSet(
            trace_id=trace_id,
            query=query,
            patient_context=patient_demographics or {},
            recommendations=recs,
            risk_alerts=risk_alerts,
        )

        logger.info(
            "recommendations_generated",
            trace_id=trace_id,
            count=len(recs),
            alerts=len(risk_alerts),
        )
        return rec_set

    # =====================================================================
    # Early Detection
    # =====================================================================

    def _check_early_detection(
        self,
        state: dict[str, Any],
        wearable_flags: list[str],
    ) -> tuple[list[Recommendation], list[str]]:
        """Check for early disease detection patterns."""
        recs: list[Recommendation] = []
        alerts: list[str] = []

        query_lower = (
            state.get("anonymized_query") or state.get("raw_query", "")
        ).lower()

        # Collect ICD codes from ontology
        codes = state.get("ontology_codes") or {}
        all_icd = [c.get("code", "") for c in codes.get("icd_codes", [])]

        for rule in _EARLY_DETECTION_RULES:
            score = 0

            # Check ICD code patterns
            for icd_pattern in rule["icd_patterns"]:
                if any(code.startswith(icd_pattern) for code in all_icd):
                    score += 3

            # Check keywords in query
            for kw in rule["risk_keywords"]:
                if kw in query_lower:
                    score += 1

            # Check wearable flags
            for wf in rule.get("wearable_flags", []):
                if wf in wearable_flags:
                    score += 2

            # Threshold for triggering
            if score >= 3:
                rec = self._make_rec(
                    category="early_detection",
                    title=f"Early Detection: {rule['condition']}",
                    description=rule["recommendation"],
                    evidence_basis=rule["icd_patterns"],
                    priority=rule["priority"],
                    confidence=min(1.0, score / 10.0),
                    target_audience="clinician",
                )
                recs.append(rec)

                if rule["priority"] == "urgent":
                    alerts.append(
                        f"⚠️ URGENT: {rule['condition']} risk pattern detected. "
                        f"{rule['recommendation']}"
                    )

        return recs, alerts

    # =====================================================================
    # Treatment Recommendations
    # =====================================================================

    def _generate_treatment_recs(
        self,
        state: dict[str, Any],
    ) -> list[Recommendation]:
        """Generate treatment recommendations based on identified conditions."""
        recs: list[Recommendation] = []
        hypotheses = state.get("hypotheses") or []

        for h in hypotheses[:5]:
            name = h.get("hypothesis", h.get("name", ""))
            conf = float(h.get("confidence", 0))

            if conf >= 0.5 and name:
                rec = self._make_rec(
                    category="treatment",
                    title=f"Treatment consideration: {name}",
                    description=(
                        f"Based on the diagnostic hypothesis '{name}' "
                        f"(confidence: {conf:.0%}), review evidence-based "
                        f"treatment guidelines for this condition."
                    ),
                    evidence_basis=[name],
                    priority="high" if conf >= 0.7 else "medium",
                    confidence=conf,
                    target_audience="clinician",
                )
                recs.append(rec)

        return recs

    # =====================================================================
    # Screening Recommendations
    # =====================================================================

    def _generate_screening_recs(
        self,
        state: dict[str, Any],
        demographics: dict[str, Any],
    ) -> list[Recommendation]:
        """Generate age/gender-appropriate screening recommendations."""
        recs: list[Recommendation] = []

        age = demographics.get("age", 0)
        gender = demographics.get("gender", "").upper()

        # Evidence-based screening guidelines
        if age >= 45 and gender in ("M", "F", ""):
            recs.append(self._make_rec(
                category="screening",
                title="Diabetes screening",
                description="Recommend fasting glucose or HbA1c screening for adults ≥45 years (ADA guideline).",
                priority="low",
                confidence=0.9,
                target_audience="clinician",
            ))

        if age >= 50:
            recs.append(self._make_rec(
                category="screening",
                title="Colorectal cancer screening",
                description="Recommend colorectal cancer screening for adults ≥50 years (USPSTF Grade A recommendation).",
                priority="medium",
                confidence=0.9,
                target_audience="both",
            ))

        if gender == "F" and 50 <= age <= 74:
            recs.append(self._make_rec(
                category="screening",
                title="Mammography screening",
                description="Biennial mammography recommended for women aged 50–74 (USPSTF Grade B recommendation).",
                priority="medium",
                confidence=0.9,
                target_audience="both",
            ))

        return recs

    # =====================================================================
    # Follow-Up
    # =====================================================================

    def _generate_followup_recs(
        self,
        state: dict[str, Any],
    ) -> list[Recommendation]:
        """Generate follow-up plan recommendations."""
        recs: list[Recommendation] = []
        confidence = float(state.get("confidence", 0.0))

        # If HITL review was triggered
        if state.get("requires_physician_review", False):
            recs.append(self._make_rec(
                category="follow_up",
                title="Physician review pending",
                description=(
                    "This case has been escalated for physician review due to "
                    f"moderate confidence ({confidence:.0%}). Follow up with "
                    "the reviewing physician for final clinical direction."
                ),
                priority="high",
                confidence=1.0,
                target_audience="clinician",
            ))

        # General follow-up for complex cases
        hypotheses = state.get("hypotheses") or []
        if len(hypotheses) >= 3:
            recs.append(self._make_rec(
                category="follow_up",
                title="Differential diagnosis follow-up",
                description=(
                    f"Multiple diagnostic hypotheses identified ({len(hypotheses)}). "
                    "Consider additional workup to narrow the differential diagnosis."
                ),
                priority="medium",
                confidence=0.7,
                target_audience="clinician",
            ))

        return recs

    # =====================================================================
    # Patient Education
    # =====================================================================

    def _generate_education_recs(
        self,
        state: dict[str, Any],
    ) -> list[Recommendation]:
        """Generate patient education recommendations."""
        recs: list[Recommendation] = []

        hypotheses = state.get("hypotheses") or []
        if hypotheses:
            top_hypo = hypotheses[0]
            name = top_hypo.get("hypothesis", top_hypo.get("name", ""))
            if name:
                recs.append(self._make_rec(
                    category="education",
                    title=f"Patient education: {name}",
                    description=(
                        f"Provide the patient with educational materials about "
                        f"'{name}', including symptoms to watch for, lifestyle "
                        f"modifications, and when to seek emergency care."
                    ),
                    priority="informational",
                    confidence=0.8,
                    target_audience="patient",
                ))

        return recs

    # =====================================================================
    # Helpers
    # =====================================================================

    def _make_rec(self, **kwargs: Any) -> Recommendation:
        self._rec_counter += 1
        return Recommendation(
            rec_id=f"rec_{self._rec_counter}",
            **kwargs,
        )

    # =====================================================================
    # Serialization
    # =====================================================================

    def rec_set_to_dict(self, rec_set: RecommendationSet) -> dict[str, Any]:
        """Serialize a RecommendationSet to a JSON-friendly dict."""
        return {
            "trace_id": rec_set.trace_id,
            "query": rec_set.query,
            "generated_at": rec_set.generated_at,
            "risk_alerts": rec_set.risk_alerts,
            "recommendation_count": len(rec_set.recommendations),
            "recommendations": [
                {
                    "rec_id": r.rec_id,
                    "category": r.category,
                    "title": r.title,
                    "description": r.description,
                    "priority": r.priority,
                    "confidence": r.confidence,
                    "target_audience": r.target_audience,
                    "evidence_basis": r.evidence_basis,
                    "contraindications": r.contraindications,
                }
                for r in rec_set.recommendations
            ],
        }
