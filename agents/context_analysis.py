"""
Context Analysis Module — pattern recognition from patient-reported outcomes
and wearable behavioral trends.

Per the patent: "The context analysis module is configured to recognize patterns
from patient-reported outcomes, wearable-related behavioral trends."

Capabilities:

* **PRO (Patient-Reported Outcome) analysis** — extracts symptoms,
  severity ratings, and functional status from patient narratives.
* **Wearable behavioral trends** — integrates HRV/EDA data with clinical
  queries to detect stress, sleep disruption, and activity patterns.
* **Longitudinal context** — tracks how patient conditions evolve across
  multiple interactions.
* **Environmental context** — considers temporal patterns (time of day,
  seasonality) and their clinical relevance.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SymptomExtraction:
    """A symptom extracted from patient-reported text."""

    symptom: str
    severity: str = "moderate"    # 'mild', 'moderate', 'severe'
    duration: str = ""             # e.g., "3 days", "2 weeks"
    frequency: str = ""            # e.g., "daily", "intermittent"
    location: str = ""             # body part/region
    aggravating_factors: list[str] = field(default_factory=list)
    alleviating_factors: list[str] = field(default_factory=list)
    confidence: float = 0.5


@dataclass
class BehavioralPattern:
    """A behavioral pattern identified from wearable/PRO data."""

    pattern_type: str          # 'stress', 'sleep_disruption', 'activity_decline', 'autonomic_imbalance'
    description: str
    severity: str = "moderate"
    data_sources: list[str] = field(default_factory=list)  # 'hrv', 'eda', 'pro', 'activity'
    trend_direction: str = "stable"  # 'improving', 'worsening', 'stable', 'fluctuating'
    clinical_significance: str = ""
    confidence: float = 0.5


@dataclass
class ContextAnalysisResult:
    """Complete context analysis for a clinical interaction."""

    query: str
    symptoms: list[SymptomExtraction] = field(default_factory=list)
    behavioral_patterns: list[BehavioralPattern] = field(default_factory=list)
    risk_factors: list[str] = field(default_factory=list)
    clinical_urgency: str = "routine"  # 'emergency', 'urgent', 'semi_urgent', 'routine'
    temporal_context: dict[str, Any] = field(default_factory=dict)
    longitudinal_summary: str = ""
    recommendations_context: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Symptom patterns for NLP extraction
# ---------------------------------------------------------------------------


_SEVERITY_MARKERS = {
    "severe": ["severe", "intense", "unbearable", "worst", "excruciating", "sharp", "10/10", "9/10", "8/10"],
    "moderate": ["moderate", "significant", "noticeable", "5/10", "6/10", "7/10", "bothersome"],
    "mild": ["mild", "slight", "minor", "dull", "1/10", "2/10", "3/10", "4/10", "minimal"],
}

_DURATION_PATTERNS = [
    (r"(\d+)\s*(day|days)", "days"),
    (r"(\d+)\s*(week|weeks)", "weeks"),
    (r"(\d+)\s*(month|months)", "months"),
    (r"(\d+)\s*(hour|hours|hr|hrs)", "hours"),
    (r"(\d+)\s*(year|years)", "years"),
    (r"since\s+(yesterday|last\s+week|last\s+month)", None),
]

_SYMPTOM_KEYWORDS = [
    "pain", "headache", "nausea", "vomiting", "fever", "cough", "fatigue",
    "dizziness", "shortness of breath", "dyspnea", "chest pain", "palpitations",
    "swelling", "edema", "bleeding", "rash", "itching", "numbness", "tingling",
    "weakness", "weight loss", "weight gain", "insomnia", "anxiety", "depression",
    "confusion", "memory loss", "seizure", "tremor", "vision change", "hearing loss",
    "abdominal pain", "diarrhea", "constipation", "urinary frequency", "back pain",
    "joint pain", "muscle pain", "sore throat", "runny nose", "ear pain",
]

_URGENCY_KEYWORDS = {
    "emergency": ["unconscious", "not breathing", "cardiac arrest", "seizure now", "severe bleeding", "stroke symptoms", "anaphylaxis"],
    "urgent": ["chest pain", "sudden", "severe pain", "difficulty breathing", "high fever", "severe headache", "sudden weakness"],
    "semi_urgent": ["worsening", "persistent", "new symptom", "blood in"],
}


# ---------------------------------------------------------------------------
# Context Analysis Engine
# ---------------------------------------------------------------------------


class ContextAnalysisEngine:
    """Analyze patient context from reported outcomes, wearable data,
    and longitudinal interaction history.
    """

    def __init__(self) -> None:
        # Track longitudinal data per patient
        self._patient_history: dict[str, list[dict[str, Any]]] = {}
        logger.info("context_analysis_engine_init")

    def analyze(
        self,
        query: str,
        *,
        wearable_data: dict[str, Any] | None = None,
        patient_id: str = "",
        pipeline_state: dict[str, Any] | None = None,
    ) -> ContextAnalysisResult:
        """Perform comprehensive context analysis.

        Parameters
        ----------
        query:
            The patient/clinician's natural language input.
        wearable_data:
            Optional wearable analysis results (HRV, EDA, trends).
        patient_id:
            Patient identifier for longitudinal tracking.
        pipeline_state:
            If available, the current pipeline state for enrichment.

        Returns
        -------
        ContextAnalysisResult
        """
        # 1. Extract symptoms from text
        symptoms = self._extract_symptoms(query)

        # 2. Analyze behavioral patterns from wearables
        behavioral_patterns = self._analyze_behavioral_patterns(wearable_data or {})

        # 3. Identify risk factors
        risk_factors = self._identify_risk_factors(query, symptoms, behavioral_patterns)

        # 4. Assess clinical urgency
        urgency = self._assess_urgency(query, symptoms, behavioral_patterns)

        # 5. Temporal context
        temporal = self._extract_temporal_context(query)

        # 6. Longitudinal tracking
        longitudinal = ""
        if patient_id:
            longitudinal = self._update_longitudinal(
                patient_id, query, symptoms, behavioral_patterns
            )

        # 7. Context-specific recommendations
        rec_context = self._generate_context_recommendations(
            symptoms, behavioral_patterns, urgency
        )

        result = ContextAnalysisResult(
            query=query,
            symptoms=symptoms,
            behavioral_patterns=behavioral_patterns,
            risk_factors=risk_factors,
            clinical_urgency=urgency,
            temporal_context=temporal,
            longitudinal_summary=longitudinal,
            recommendations_context=rec_context,
        )

        logger.info(
            "context_analysis_done",
            symptoms_found=len(symptoms),
            patterns=len(behavioral_patterns),
            urgency=urgency,
        )
        return result

    # =====================================================================
    # Symptom Extraction
    # =====================================================================

    def _extract_symptoms(self, text: str) -> list[SymptomExtraction]:
        """Extract symptoms from patient-reported text using NLP patterns."""
        text_lower = text.lower()
        symptoms: list[SymptomExtraction] = []
        found_symptoms: set[str] = set()

        for keyword in _SYMPTOM_KEYWORDS:
            if keyword in text_lower and keyword not in found_symptoms:
                found_symptoms.add(keyword)

                severity = self._detect_severity(text_lower, keyword)
                duration = self._detect_duration(text_lower)
                location = self._detect_location(text_lower, keyword)

                symptoms.append(SymptomExtraction(
                    symptom=keyword,
                    severity=severity,
                    duration=duration,
                    location=location,
                    confidence=0.7 if keyword in text_lower.split() else 0.5,
                ))

        return symptoms

    def _detect_severity(self, text: str, symptom: str) -> str:
        """Detect severity from context around the symptom mention."""
        # Check within 50 chars of symptom mention
        idx = text.find(symptom)
        if idx < 0:
            return "moderate"

        context = text[max(0, idx - 50):idx + len(symptom) + 50]
        for severity, markers in _SEVERITY_MARKERS.items():
            for marker in markers:
                if marker in context:
                    return severity
        return "moderate"

    def _detect_duration(self, text: str) -> str:
        """Detect duration from text."""
        for pattern, unit in _DURATION_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                if unit:
                    return f"{match.group(1)} {unit}"
                return match.group(1)
        return ""

    def _detect_location(self, text: str, symptom: str) -> str:
        """Detect body location mentioned near the symptom."""
        locations = [
            "chest", "abdomen", "head", "back", "neck", "arm", "leg",
            "left", "right", "upper", "lower", "stomach", "throat",
            "eye", "ear", "shoulder", "knee", "hip", "foot", "hand",
        ]
        idx = text.find(symptom)
        if idx < 0:
            return ""

        context = text[max(0, idx - 40):idx + len(symptom) + 40]
        found = [loc for loc in locations if loc in context]
        return " ".join(found[:2]) if found else ""

    # =====================================================================
    # Behavioral Pattern Analysis
    # =====================================================================

    def _analyze_behavioral_patterns(
        self,
        wearable_data: dict[str, Any],
    ) -> list[BehavioralPattern]:
        """Analyze wearable data for behavioral patterns."""
        patterns: list[BehavioralPattern] = []

        # HRV-based patterns
        hrv = wearable_data.get("hrv")
        if hrv:
            risk_flags = hrv.get("risk_flags", [])

            if "sympathetic_dominance" in risk_flags or "low_sdnn" in risk_flags:
                patterns.append(BehavioralPattern(
                    pattern_type="autonomic_imbalance",
                    description="Heart rate variability analysis indicates sympathetic dominance, suggesting chronic stress or autonomic dysfunction.",
                    severity="moderate" if "low_sdnn" not in risk_flags else "severe",
                    data_sources=["hrv"],
                    clinical_significance="Reduced HRV is associated with increased cardiovascular risk and chronic stress.",
                    confidence=0.7,
                ))

            if "bradycardia" in risk_flags or "tachycardia" in risk_flags:
                hr_issue = "bradycardia" if "bradycardia" in risk_flags else "tachycardia"
                patterns.append(BehavioralPattern(
                    pattern_type="heart_rate_abnormality",
                    description=f"Wearable data shows {hr_issue}. This may indicate an underlying cardiac condition or medication effect.",
                    severity="moderate",
                    data_sources=["hrv"],
                    clinical_significance=f"{hr_issue.title()} detected in resting heart rate data.",
                    confidence=0.8,
                ))

        # EDA-based patterns
        eda = wearable_data.get("eda")
        if eda:
            stress_index = eda.get("stress_index", 0)
            if stress_index > 0.7:
                patterns.append(BehavioralPattern(
                    pattern_type="stress",
                    description=f"Electrodermal activity shows high stress index ({stress_index:.2f}), indicating significant sympathetic nervous system activation.",
                    severity="severe" if stress_index > 0.85 else "moderate",
                    data_sources=["eda"],
                    clinical_significance="Chronic high stress is associated with cardiovascular disease, mental health conditions, and immune suppression.",
                    confidence=0.7,
                ))

        # Trend-based patterns
        trends = wearable_data.get("trends", [])
        for trend in trends:
            if isinstance(trend, dict):
                direction = trend.get("trend_direction", "stable")
                metric = trend.get("metric", "")

                if direction in ("declining", "decreasing") and metric in ("hrv_sdnn", "hrv_rmssd"):
                    patterns.append(BehavioralPattern(
                        pattern_type="activity_decline",
                        description=f"Declining {metric} trend over {trend.get('period_days', '?')} days suggests worsening autonomic function.",
                        severity="moderate",
                        data_sources=["hrv"],
                        trend_direction="worsening",
                        clinical_significance="Progressive decline in HRV metrics may indicate developing health issues.",
                        confidence=0.6,
                    ))

        return patterns

    # =====================================================================
    # Risk Factor Identification
    # =====================================================================

    def _identify_risk_factors(
        self,
        query: str,
        symptoms: list[SymptomExtraction],
        patterns: list[BehavioralPattern],
    ) -> list[str]:
        """Identify clinical risk factors from all available context."""
        risk_factors: list[str] = []
        query_lower = query.lower()

        # Symptom-based risk
        severe_symptoms = [s for s in symptoms if s.severity == "severe"]
        if severe_symptoms:
            risk_factors.append(
                f"Severe symptoms reported: {', '.join(s.symptom for s in severe_symptoms)}"
            )

        # Multiple symptoms
        if len(symptoms) >= 3:
            risk_factors.append(
                f"Multiple symptoms ({len(symptoms)}) may indicate systemic condition"
            )

        # Wearable risk flags
        for p in patterns:
            if p.severity in ("severe", "moderate"):
                risk_factors.append(f"Wearable: {p.pattern_type} ({p.severity})")

        # Lifestyle risk factors from query
        lifestyle_risks = {
            "smoking": ["smoke", "cigarette", "tobacco", "nicotine"],
            "alcohol": ["alcohol", "drinking", "beer", "wine"],
            "sedentary": ["sedentary", "no exercise", "inactive"],
            "obesity": ["obese", "overweight", "bmi"],
            "stress": ["stress", "burnout", "overwork"],
        }
        for risk, keywords in lifestyle_risks.items():
            if any(kw in query_lower for kw in keywords):
                risk_factors.append(f"Lifestyle risk: {risk}")

        return risk_factors

    # =====================================================================
    # Urgency Assessment
    # =====================================================================

    def _assess_urgency(
        self,
        query: str,
        symptoms: list[SymptomExtraction],
        patterns: list[BehavioralPattern],
    ) -> str:
        """Assess clinical urgency level."""
        query_lower = query.lower()

        # Check emergency keywords
        for level, keywords in _URGENCY_KEYWORDS.items():
            for kw in keywords:
                if kw in query_lower:
                    return level

        # Severe symptoms
        severe_count = sum(1 for s in symptoms if s.severity == "severe")
        if severe_count >= 2:
            return "urgent"
        if severe_count >= 1:
            return "semi_urgent"

        # Wearable alerts
        severe_patterns = [p for p in patterns if p.severity == "severe"]
        if severe_patterns:
            return "semi_urgent"

        return "routine"

    # =====================================================================
    # Temporal Context
    # =====================================================================

    def _extract_temporal_context(self, query: str) -> dict[str, Any]:
        """Extract temporal context from query."""
        context: dict[str, Any] = {
            "query_time": datetime.now(timezone.utc).isoformat(),
        }

        # Detect onset timing
        duration = self._detect_duration(query.lower())
        if duration:
            context["symptom_duration"] = duration

        # Detect time-related patterns
        if any(w in query.lower() for w in ["morning", "wake up", "waking"]):
            context["timing_pattern"] = "morning"
        elif any(w in query.lower() for w in ["night", "sleep", "bedtime"]):
            context["timing_pattern"] = "nocturnal"
        elif any(w in query.lower() for w in ["after eating", "postprandial", "meal"]):
            context["timing_pattern"] = "postprandial"
        elif any(w in query.lower() for w in ["exercise", "exertion", "physical"]):
            context["timing_pattern"] = "exertional"

        return context

    # =====================================================================
    # Longitudinal Tracking
    # =====================================================================

    def _update_longitudinal(
        self,
        patient_id: str,
        query: str,
        symptoms: list[SymptomExtraction],
        patterns: list[BehavioralPattern],
    ) -> str:
        """Update longitudinal patient context and generate summary."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query[:200],
            "symptoms": [s.symptom for s in symptoms],
            "severity_max": max((s.severity for s in symptoms), default="none"),
            "pattern_count": len(patterns),
        }

        history = self._patient_history.setdefault(patient_id, [])
        history.append(entry)

        # Keep last 100 interactions
        if len(history) > 100:
            self._patient_history[patient_id] = history[-100:]

        # Generate longitudinal summary
        if len(history) < 2:
            return "First interaction — no longitudinal data yet."

        # Track recurring symptoms
        all_symptoms: dict[str, int] = {}
        for h in history:
            for s in h.get("symptoms", []):
                all_symptoms[s] = all_symptoms.get(s, 0) + 1

        recurring = {s: c for s, c in all_symptoms.items() if c >= 2}
        parts: list[str] = [
            f"Patient has {len(history)} recorded interactions.",
        ]
        if recurring:
            top = sorted(recurring.items(), key=lambda x: x[1], reverse=True)[:5]
            parts.append(
                "Recurring symptoms: " + ", ".join(f"{s} ({c}x)" for s, c in top)
            )

        return " ".join(parts)

    # =====================================================================
    # Context-Based Recommendations
    # =====================================================================

    def _generate_context_recommendations(
        self,
        symptoms: list[SymptomExtraction],
        patterns: list[BehavioralPattern],
        urgency: str,
    ) -> list[str]:
        """Generate context-specific recommendations."""
        recs: list[str] = []

        if urgency == "emergency":
            recs.append("EMERGENCY: Seek immediate medical attention. Call emergency services.")
        elif urgency == "urgent":
            recs.append("URGENT: Prompt medical evaluation recommended within hours.")

        # Symptom-specific
        for s in symptoms:
            if s.severity == "severe" and s.symptom == "chest pain":
                recs.append("Chest pain evaluation: ECG, troponin, and cardiac workup recommended.")
            elif s.symptom == "shortness of breath":
                recs.append("Consider pulse oximetry, chest X-ray, and respiratory assessment.")

        # Wearable-based
        for p in patterns:
            if p.pattern_type == "stress" and p.severity in ("severe", "moderate"):
                recs.append("High stress detected from wearable data. Consider stress management strategies and mental health screening.")
            elif p.pattern_type == "autonomic_imbalance":
                recs.append("Autonomic imbalance detected. Consider cardiovascular risk assessment.")

        return recs

    # =====================================================================
    # Serialization
    # =====================================================================

    def result_to_dict(self, result: ContextAnalysisResult) -> dict[str, Any]:
        """Serialize a ContextAnalysisResult to a JSON-friendly dict."""
        return {
            "query": result.query,
            "clinical_urgency": result.clinical_urgency,
            "symptoms": [
                {
                    "symptom": s.symptom,
                    "severity": s.severity,
                    "duration": s.duration,
                    "location": s.location,
                    "confidence": s.confidence,
                }
                for s in result.symptoms
            ],
            "behavioral_patterns": [
                {
                    "type": p.pattern_type,
                    "description": p.description,
                    "severity": p.severity,
                    "trend": p.trend_direction,
                    "clinical_significance": p.clinical_significance,
                }
                for p in result.behavioral_patterns
            ],
            "risk_factors": result.risk_factors,
            "temporal_context": result.temporal_context,
            "longitudinal_summary": result.longitudinal_summary,
            "recommendations": result.recommendations_context,
        }
