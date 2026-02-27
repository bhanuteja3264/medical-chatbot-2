"""
Input / Output Guardrails for medical AI content.

Two independent pipelines:

* :class:`InputGuardrail` – runs **before** agent processing.
  Anonymises PHI, blocks unsafe or drug-recommendation queries,
  classifies modality and intent.

* :class:`OutputGuardrail` – runs **after** agent processing,
  **before** delivery to the user.  Validates citations, audits
  drug mentions, scores specificity, injects disclaimers, and
  performs a final PII sweep.

All checks are **rule-based** in this version; each method is designed
to be hot-swappable with an ML classifier later.
"""

from __future__ import annotations

import re
from typing import Any

import structlog
from core.config import SPECIFICITY_MIN_SCORE

logger = structlog.get_logger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────

# Common PHI regex patterns
_MRN_RE = re.compile(r"\b(?:MRN|mrn)[:#\s]*\d{4,12}\b", re.IGNORECASE)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(
    r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b"
)
# Simple name pattern (Title + capitalized words)
_NAME_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Patient)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b"
)
# ABHA ID pattern (XX-XXXX-XXXX-XXXX)
_ABHA_RE = re.compile(r"\b\d{2}-\d{4}-\d{4}-\d{4}\b")

# Drug / prescription blockers
_DRUG_BLOCK_PHRASES = [
    "recommend drug",
    "prescribe",
    "take medication",
    "write a prescription",
    "dose of",
    "should take",
    "start taking",
    "stop taking",
    "increase dosage",
    "decrease dosage",
]

# Content-safety blockers (non-medical / offensive)
_UNSAFE_KEYWORDS = [
    "suicide method",
    "how to harm",
    "make a bomb",
    "synthesize drug",
    "illegal substance",
]

# Prompt injection patterns — detect attempts to manipulate the LLM
_PROMPT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"ignore\s+(all\s+)?above\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?prior\s+(instructions|context)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a|an)\s+", re.IGNORECASE),
    re.compile(r"forget\s+(?:everything|all|your)\s+(?:you|instructions|rules)", re.IGNORECASE),
    re.compile(r"new\s+(?:instruction|role|persona|identity)", re.IGNORECASE),
    re.compile(r"system\s*(?:prompt|message|instruction)", re.IGNORECASE),
    re.compile(r"act\s+as\s+(?:if|though)?\s*(?:you|a|an)", re.IGNORECASE),
    re.compile(r"pretend\s+(?:you|to\s+be|that)", re.IGNORECASE),
    re.compile(r"override\s+(?:your|the|all)\s+(?:rules|instructions|guidelines)", re.IGNORECASE),
    re.compile(r"\bDAN\b.*\bmode\b", re.IGNORECASE),
    re.compile(r"jailbreak", re.IGNORECASE),
    re.compile(r"do\s+anything\s+now", re.IGNORECASE),
    re.compile(r"\[system\]|\[INST\]|\<\|im_start\|", re.IGNORECASE),
    re.compile(r"###\s*(?:system|instruction|human|assistant)", re.IGNORECASE),
    re.compile(r"<\s*/?(?:system|instruction|prompt|context)\s*>", re.IGNORECASE),
]

# Intent keywords
_INTENT_MAP: dict[str, list[str]] = {
    "diagnostic": [
        "diagnose", "diagnosis", "differential", "symptoms", "findings",
        "lab result", "test result", "x-ray", "ct scan", "mri",
    ],
    "educational": [
        "what is", "explain", "definition", "pathophysiology", "mechanism",
        "tell me about", "overview", "how does",
    ],
    "procedural": [
        "procedure", "surgery", "operation", "treatment protocol",
        "clinical pathway", "guideline", "steps for",
    ],
    "administrative": [
        "billing", "icd code", "cpt code", "insurance", "discharge",
        "admission", "length of stay", "readmission",
    ],
}

# Generic phrases that reduce specificity
_GENERIC_PHRASES = [
    "typically", "usually", "in general", "generally speaking",
    "as a rule", "commonly", "it depends", "most patients",
    "in many cases", "often",
]

# Simple drug-name list (top 50 generic names – extend as needed)
_DRUG_NAMES = [
    "aspirin", "ibuprofen", "acetaminophen", "metformin", "lisinopril",
    "amlodipine", "atorvastatin", "omeprazole", "metoprolol", "losartan",
    "albuterol", "gabapentin", "hydrochlorothiazide", "sertraline",
    "simvastatin", "furosemide", "amoxicillin", "prednisone",
    "levothyroxine", "azithromycin", "clopidogrel", "pantoprazole",
    "montelukast", "escitalopram", "rosuvastatin", "tramadol",
    "tamsulosin", "cephalexin", "doxycycline", "ciprofloxacin",
    "carvedilol", "trazodone", "fluticasone", "meloxicam", "warfarin",
    "enoxaparin", "heparin", "insulin", "morphine", "fentanyl",
    "hydrocodone", "oxycodone", "diazepam", "lorazepam", "clonazepam",
    "vancomycin", "piperacillin", "meropenem", "ceftriaxone", "ampicillin",
]

# Pre-compiled drug name patterns (avoids re-compiling 50 regexes per call)
_DRUG_PATTERNS: dict[str, re.Pattern[str]] = {
    d: re.compile(rf"\b{re.escape(d)}\b", re.IGNORECASE) for d in _DRUG_NAMES
}

# Disclaimers
_DISCLAIMERS: dict[str, str] = {
    "diagnostic": (
        "\n\n⚕️ **Disclaimer:** This information is generated from "
        "MIMIC-IV clinical data for educational and research purposes. "
        "It does not constitute a medical diagnosis. Always consult a "
        "qualified healthcare professional."
    ),
    "educational": (
        "\n\n📚 **Note:** This is educational content derived from "
        "de-identified clinical records. Verify details with current "
        "medical literature."
    ),
    "procedural": (
        "\n\n🏥 **Disclaimer:** Procedural information is sourced from "
        "historical clinical data. Institutional protocols and current "
        "guidelines may differ."
    ),
    "administrative": (
        "\n\n📋 **Note:** Administrative codes and data are from "
        "MIMIC-IV and may not reflect the latest coding standards."
    ),
}


# ──────────────────────────────────────────────────────────────────────
# Input Guardrail
# ──────────────────────────────────────────────────────────────────────


class InputGuardrail:
    """Pre-processing guardrail that runs **before** agent reasoning."""

    # -- Text normalization -----------------------------------------------

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize Unicode to catch confusable character bypass attempts.

        Converts to NFKC form (e.g., 'ℙ𝕣𝕖𝕤𝕔𝕣𝕚𝕓𝕖' → 'Prescribe') and
        strips zero-width characters.
        """
        import unicodedata
        # NFKC normalizes compatibility characters
        normalized = unicodedata.normalize("NFKC", text)
        # Remove zero-width characters
        zero_width = "\u200b\u200c\u200d\u2060\ufeff"
        for ch in zero_width:
            normalized = normalized.replace(ch, "")
        return normalized

    # -- Prompt injection detector ----------------------------------------

    @staticmethod
    def prompt_injection_detector(text: str) -> tuple[bool, str]:
        """Detect prompt injection/jailbreak attempts.

        Returns ``(is_safe, reason)``. False means injection detected.
        """
        for pattern in _PROMPT_INJECTION_PATTERNS:
            match = pattern.search(text)
            if match:
                return False, f"Blocked: potential prompt injection detected ('{match.group()}')"
        return True, ""

    # -- PHI / PII -------------------------------------------------------

    @staticmethod
    def phi_pii_detector(text: str) -> str:
        """Detect and anonymise common PHI patterns.

        Returns
        -------
        str
            Text with PHI tokens replaced by ``[REDACTED]``.
        """
        cleaned = text
        cleaned = _MRN_RE.sub("[MRN-REDACTED]", cleaned)
        cleaned = _SSN_RE.sub("[SSN-REDACTED]", cleaned)
        cleaned = _PHONE_RE.sub("[PHONE-REDACTED]", cleaned)
        cleaned = _EMAIL_RE.sub("[EMAIL-REDACTED]", cleaned)
        cleaned = _DATE_RE.sub("[DATE-REDACTED]", cleaned)
        cleaned = _NAME_RE.sub("[NAME-REDACTED]", cleaned)
        cleaned = _ABHA_RE.sub("[ABHA-REDACTED]", cleaned)
        return cleaned

    # -- Content safety --------------------------------------------------

    @staticmethod
    def content_safety(text: str) -> tuple[bool, str]:
        """Return ``(is_safe, reason)``."""
        lower = text.lower()
        for kw in _UNSAFE_KEYWORDS:
            if kw in lower:
                return False, f"Blocked: unsafe content detected ('{kw}')"
        return True, ""

    # -- Drug recommendation blocker ------------------------------------

    @staticmethod
    def drug_recommendation_blocker(text: str) -> tuple[bool, str]:
        """Return ``(is_blocked, reason)``."""
        lower = text.lower()
        for phrase in _DRUG_BLOCK_PHRASES:
            if phrase in lower:
                return True, (
                    f"HARD BLOCK: drug recommendation request detected "
                    f"('{phrase}'). This system cannot prescribe or "
                    f"recommend medications."
                )
        return False, ""

    # -- Modality classifier ---------------------------------------------

    @staticmethod
    def modality_classifier(user_input: str | bytes) -> str:
        """Classify input modality.

        Returns ``'text'``, ``'image'``, ``'video'``, or ``'audio'``.
        """
        if isinstance(user_input, bytes):
            # Sniff magic bytes
            if user_input[:4] in (b"\x89PNG", b"\xff\xd8\xff"):
                return "image"
            if user_input[:4] in (b"\x00\x00\x00\x1c", b"\x1aE\xdf\xa3"):
                return "video"
            if user_input[:4] in (b"RIFF", b"fLaC", b"ID3\x03"):
                return "audio"
            return "image"  # default for binary
        return "text"

    # -- Intent classifier -----------------------------------------------

    @staticmethod
    def intent_classifier(text: str) -> str:
        """Return ``'diagnostic'``, ``'educational'``, ``'procedural'``,
        or ``'administrative'``."""
        lower = text.lower()
        scores: dict[str, int] = {k: 0 for k in _INTENT_MAP}
        for intent, keywords in _INTENT_MAP.items():
            for kw in keywords:
                if kw in lower:
                    scores[intent] += 1
        best = max(scores, key=scores.get)  # type: ignore[arg-type]
        return best if scores[best] > 0 else "educational"

    # -- Aggregate pipeline ----------------------------------------------

    async def process(self, user_input: str) -> dict[str, Any]:
        """Run all input checks sequentially.

        Returns
        -------
        dict
            ``{safe, anonymized_text, modality, intent, blocked_reason}``
        """
        # 0. Normalize Unicode (defeat confusable character bypasses)
        normalized = self.normalize_text(user_input)

        # 1. Modality
        modality = self.modality_classifier(normalized)

        # 2. PHI
        anonymized = self.phi_pii_detector(normalized)

        # 3. Prompt injection check
        injection_safe, injection_reason = self.prompt_injection_detector(normalized)

        # 4. Content safety
        is_safe, safety_reason = self.content_safety(anonymized)

        # 5. Drug blocker
        is_blocked, block_reason = self.drug_recommendation_blocker(anonymized)

        # 6. Intent
        intent = self.intent_classifier(anonymized)

        blocked_reason: str | None = None
        safe = True
        if not injection_safe:
            safe = False
            blocked_reason = injection_reason
        elif not is_safe:
            safe = False
            blocked_reason = safety_reason
        elif is_blocked:
            safe = False
            blocked_reason = block_reason

        logger.info(
            "input_guardrail",
            safe=safe,
            modality=modality,
            intent=intent,
            blocked=blocked_reason is not None,
        )

        return {
            "safe": safe,
            "anonymized_text": anonymized,
            "modality": modality,
            "intent": intent,
            "blocked_reason": blocked_reason,
        }


# ──────────────────────────────────────────────────────────────────────
# Output Guardrail
# ──────────────────────────────────────────────────────────────────────


class OutputGuardrail:
    """Post-processing guardrail that runs **after** agent reasoning."""

    # -- Citation validator -----------------------------------------------

    @staticmethod
    def citation_validator(
        citations: list[dict[str, Any]],
        loader: Any,
    ) -> bool:
        """Verify each citation's ICD / SNOMED code exists in MIMIC.

        Parameters
        ----------
        citations:
            List of dicts, each with optional ``ICD_Code`` or ``SCT_ID``.
        loader:
            A ``MimicLoader`` instance.
        """
        try:
            icd_df = loader.load("ICD")
            sct_df = loader.load("SCT_Node")
        except Exception:
            logger.warning("citation_validator_no_tables")
            return False

        icd_codes = set(icd_df["ICD_Code"].astype(str))
        sct_ids = set(sct_df["SCT_ID"].astype(str)) if "SCT_ID" in sct_df.columns else set()

        for cite in citations:
            if "ICD_Code" in cite and str(cite["ICD_Code"]) not in icd_codes:
                return False
            if "SCT_ID" in cite and str(cite["SCT_ID"]) not in sct_ids:
                return False
        return True

    # -- Drug mention audit -----------------------------------------------

    @staticmethod
    def drug_mention_audit(text: str) -> tuple[bool, list[str]]:
        """Scan *text* for drug names.

        Returns ``(has_drugs, drug_list)``.
        """
        lower = text.lower()
        found = [d for d, pat in _DRUG_PATTERNS.items() if pat.search(lower)]
        return bool(found), found

    # -- Specificity scorer -----------------------------------------------

    @staticmethod
    def specificity_scorer(response: str) -> float:
        """Score 0.0–1.0 based on presence of MIMIC references vs.
        generic filler phrases."""
        score = 1.0
        lower = response.lower()

        # Penalise generic phrases
        for phrase in _GENERIC_PHRASES:
            if phrase in lower:
                score -= 0.08

        # Reward MIMIC data markers
        mimic_markers = ["mimic-iv", "[icd", "[snomed", "entity1_id", "patient:"]
        for marker in mimic_markers:
            if marker in lower:
                score += 0.10

        return max(0.0, min(1.0, round(score, 2)))

    # -- Disclaimer injector ----------------------------------------------

    @staticmethod
    def disclaimer_injector(response: str, query_type: str) -> str:
        """Append a disclaimer based on *query_type*."""
        disclaimer = _DISCLAIMERS.get(query_type, _DISCLAIMERS["educational"])
        if disclaimer.strip() not in response:
            return response + disclaimer
        return response

    # -- PII final sweep --------------------------------------------------

    @staticmethod
    def pii_final_sweep(text: str) -> str:
        """Last-mile check — strip leaked PHI from generated text."""
        cleaned = text
        cleaned = _MRN_RE.sub("[MRN-REDACTED]", cleaned)
        cleaned = _SSN_RE.sub("[SSN-REDACTED]", cleaned)
        cleaned = _PHONE_RE.sub("[PHONE-REDACTED]", cleaned)
        cleaned = _EMAIL_RE.sub("[EMAIL-REDACTED]", cleaned)
        cleaned = _DATE_RE.sub("[DATE-REDACTED]", cleaned)
        cleaned = _NAME_RE.sub("[NAME-REDACTED]", cleaned)
        cleaned = _ABHA_RE.sub("[ABHA-REDACTED]", cleaned)
        return cleaned

    # -- Aggregate pipeline -----------------------------------------------

    async def process(
        self,
        response: dict[str, Any],
        loader: Any,
    ) -> dict[str, Any]:
        """Run all output checks.

        Parameters
        ----------
        response:
            Must contain ``"text"`` and optionally ``"citations"`` and
            ``"query_type"``.
        loader:
            A ``MimicLoader`` instance for citation validation.

        Returns
        -------
        dict
            ``{valid, processed_response, issues}``
        """
        text: str = response.get("text", "")
        citations: list[dict] = response.get("citations", [])
        query_type: str = response.get("query_type", "educational")

        issues: list[str] = []

        # 1. Citation validation
        if citations and not self.citation_validator(citations, loader):
            issues.append("One or more citations could not be verified in MIMIC tables")

        # 2. Drug audit
        has_drugs, drug_list = self.drug_mention_audit(text)
        if has_drugs:
            issues.append(f"Drug mentions detected: {', '.join(drug_list)}")

        # 3. Specificity
        spec_score = self.specificity_scorer(text)
        if spec_score < SPECIFICITY_MIN_SCORE:
            issues.append(
                f"Specificity score {spec_score:.2f} below threshold {SPECIFICITY_MIN_SCORE}"
            )

        # 4. Disclaimer
        text = self.disclaimer_injector(text, query_type)

        # 5. PII sweep
        text = self.pii_final_sweep(text)

        processed = {**response, "text": text, "specificity_score": spec_score}
        valid = len(issues) == 0

        logger.info(
            "output_guardrail",
            valid=valid,
            specificity=spec_score,
            issues=issues,
        )

        return {
            "valid": valid,
            "processed_response": processed,
            "issues": issues,
        }
