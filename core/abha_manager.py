"""
ABHA ID Patient Identification Module.

Implements the patient identification system described in the patent:
- Generate and assign unique ABHA (Ayushman Bharat Health Account) IDs
- 14-digit numeric identifier per Indian healthcare standards
- Link all patient data (conversations, wearables, reports) under ABHA ID
- Validate ABHA format
- Search & retrieve patient records by ABHA ID

References:
    National Digital Health Mission (NDHM) — ABHA Specification
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import structlog

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ABHA_PATTERN = re.compile(r"^\d{2}-\d{4}-\d{4}-\d{4}$")
ABHA_RAW_PATTERN = re.compile(r"^\d{14}$")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ABHAProfile:
    """Patient profile linked to an ABHA ID."""

    abha_id: str                              # 14-digit formatted: XX-XXXX-XXXX-XXXX
    display_name: str = ""
    date_of_birth: str = ""                    # ISO-8601 date string
    gender: str = ""                           # 'M', 'F', 'O'
    phone_hash: str = ""                       # SHA-256 hash of phone number (privacy)
    email_hash: str = ""                       # SHA-256 hash of email
    address_district: str = ""
    address_state: str = ""
    blood_group: str = ""
    emergency_contact_hash: str = ""
    consent_given: bool = False
    consent_timestamp: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ABHAHealthRecord:
    """A single health record linked to an ABHA ID."""

    record_id: str
    abha_id: str
    record_type: str          # 'conversation', 'lab_report', 'prescription', 'wearable', 'imaging'
    source_system: str = ""   # 'medical_ai_assistant', 'ehr', 'hospital_X'
    summary: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# ABHA ID Manager
# ---------------------------------------------------------------------------


class ABHAManager:
    """Manage ABHA ID generation, validation, and patient data linkage.

    This module can operate with:
    - In-memory store (default, for development)
    - Database backend (via db.repositories.PatientRepository)
    """

    def __init__(self, persist_dir: str | None = None) -> None:
        self._profiles: dict[str, ABHAProfile] = {}  # abha_id -> profile
        self._records: dict[str, list[ABHAHealthRecord]] = {}  # abha_id -> records
        self._persist_dir = Path(persist_dir) if persist_dir else None
        if self._persist_dir:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._load_from_disk()
        logger.info("abha_manager_init", profiles_loaded=len(self._profiles))

    # =====================================================================
    # ABHA ID Generation & Validation
    # =====================================================================

    @staticmethod
    def generate_abha_id() -> str:
        """Generate a new unique 14-digit ABHA ID.

        Format: XX-XXXX-XXXX-XXXX where X is a digit.
        The first two digits represent a state/region code (randomized here).
        Includes a Luhn check digit as the last digit.
        """
        # Generate 13 random digits
        prefix = random.randint(10, 99)  # state code
        middle = random.randint(0, 99999999999)
        raw_13 = f"{prefix}{middle:011d}"

        # Calculate Luhn check digit
        check = ABHAManager._luhn_check_digit(raw_13)
        raw_14 = raw_13 + str(check)

        # Format as XX-XXXX-XXXX-XXXX
        formatted = f"{raw_14[:2]}-{raw_14[2:6]}-{raw_14[6:10]}-{raw_14[10:14]}"
        return formatted

    @staticmethod
    def validate_abha_id(abha_id: str) -> tuple[bool, str]:
        """Validate an ABHA ID format and check digit.

        Returns
        -------
        tuple[bool, str]
            (is_valid, error_message)
        """
        # Strip formatting
        raw = abha_id.replace("-", "").replace(" ", "")

        if not ABHA_RAW_PATTERN.match(raw):
            return False, "ABHA ID must be exactly 14 digits."

        # Verify Luhn check digit
        expected_check = ABHAManager._luhn_check_digit(raw[:13])
        if int(raw[13]) != expected_check:
            return False, "Invalid ABHA ID check digit."

        return True, ""

    @staticmethod
    def format_abha_id(raw: str) -> str:
        """Format a raw 14-digit ABHA ID into XX-XXXX-XXXX-XXXX."""
        raw = raw.replace("-", "").replace(" ", "")
        if len(raw) != 14:
            raise ValueError(f"Expected 14 digits, got {len(raw)}")
        return f"{raw[:2]}-{raw[2:6]}-{raw[6:10]}-{raw[10:14]}"

    @staticmethod
    def _luhn_check_digit(digits_13: str) -> int:
        """Calculate the Luhn check digit for a 13-digit string."""
        total = 0
        for i, ch in enumerate(reversed(digits_13)):
            d = int(ch)
            if i % 2 == 0:
                d *= 2
                if d > 9:
                    d -= 9
            total += d
        return (10 - (total % 10)) % 10

    # =====================================================================
    # Patient Registration
    # =====================================================================

    def register_patient(
        self,
        *,
        display_name: str,
        date_of_birth: str = "",
        gender: str = "",
        phone: str = "",
        email: str = "",
        address_district: str = "",
        address_state: str = "",
        blood_group: str = "",
        emergency_contact: str = "",
        abha_id: str | None = None,
        consent: bool = False,
    ) -> ABHAProfile:
        """Register a new patient and assign an ABHA ID.

        Parameters
        ----------
        display_name:
            Patient's display name.
        abha_id:
            Optional pre-existing ABHA ID. If ``None``, a new one is generated.
        consent:
            Whether the patient has given explicit consent for data processing.

        Returns
        -------
        ABHAProfile
            The created patient profile.
        """
        if abha_id:
            valid, err = self.validate_abha_id(abha_id)
            if not valid:
                raise ValueError(f"Invalid ABHA ID: {err}")
            if abha_id in self._profiles:
                raise ValueError(f"ABHA ID {abha_id} already registered.")
        else:
            abha_id = self.generate_abha_id()
            # Ensure uniqueness
            while abha_id in self._profiles:
                abha_id = self.generate_abha_id()

        profile = ABHAProfile(
            abha_id=abha_id,
            display_name=display_name,
            date_of_birth=date_of_birth,
            gender=gender,
            phone_hash=hashlib.sha256(phone.encode()).hexdigest() if phone else "",
            email_hash=hashlib.sha256(email.encode()).hexdigest() if email else "",
            address_district=address_district,
            address_state=address_state,
            blood_group=blood_group,
            emergency_contact_hash=(
                hashlib.sha256(emergency_contact.encode()).hexdigest()
                if emergency_contact else ""
            ),
            consent_given=consent,
            consent_timestamp=datetime.now(timezone.utc).isoformat() if consent else "",
        )

        self._profiles[abha_id] = profile
        self._records[abha_id] = []
        self._persist()

        logger.info("patient_registered", abha_id=abha_id, name=display_name)
        return profile

    # =====================================================================
    # Consent Management
    # =====================================================================

    def grant_consent(self, abha_id: str) -> None:
        """Record explicit user consent for data processing."""
        profile = self._get_profile(abha_id)
        profile.consent_given = True
        profile.consent_timestamp = datetime.now(timezone.utc).isoformat()
        self._persist()
        logger.info("consent_granted", abha_id=abha_id)

    def revoke_consent(self, abha_id: str) -> None:
        """Revoke patient consent. Data remains but processing is blocked."""
        profile = self._get_profile(abha_id)
        profile.consent_given = False
        self._persist()
        logger.info("consent_revoked", abha_id=abha_id)

    def check_consent(self, abha_id: str) -> bool:
        """Check if patient has active consent."""
        profile = self._profiles.get(abha_id)
        if profile is None:
            return False
        return profile.consent_given

    # =====================================================================
    # Health Records
    # =====================================================================

    def add_health_record(
        self,
        abha_id: str,
        record_type: str,
        summary: str,
        data: dict[str, Any] | None = None,
        source_system: str = "medical_ai_assistant",
    ) -> ABHAHealthRecord:
        """Link a health record to a patient's ABHA ID.

        Parameters
        ----------
        abha_id:
            The patient's ABHA ID.
        record_type:
            Type of record: 'conversation', 'lab_report', 'prescription',
            'wearable', 'imaging', 'ehr_import'.
        summary:
            Brief human-readable summary.
        data:
            Structured data payload.

        Returns
        -------
        ABHAHealthRecord
        """
        self._get_profile(abha_id)  # validate existence

        record_id = f"rec_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"
        record = ABHAHealthRecord(
            record_id=record_id,
            abha_id=abha_id,
            record_type=record_type,
            source_system=source_system,
            summary=summary,
            data=data or {},
        )

        self._records.setdefault(abha_id, []).append(record)
        self._persist()

        logger.info(
            "health_record_added",
            abha_id=abha_id,
            record_type=record_type,
            record_id=record_id,
        )
        return record

    def get_health_records(
        self,
        abha_id: str,
        record_type: str | None = None,
        limit: int = 50,
    ) -> list[ABHAHealthRecord]:
        """Retrieve health records for a patient.

        Parameters
        ----------
        abha_id:
            Patient identifier.
        record_type:
            Optional filter by record type.
        limit:
            Maximum records to return.
        """
        records = self._records.get(abha_id, [])
        if record_type:
            records = [r for r in records if r.record_type == record_type]
        return records[-limit:]

    # =====================================================================
    # Patient Lookup
    # =====================================================================

    def get_profile(self, abha_id: str) -> ABHAProfile | None:
        """Retrieve a patient profile by ABHA ID."""
        return self._profiles.get(abha_id)

    def search_patients(self, query: str, limit: int = 10) -> list[ABHAProfile]:
        """Search patients by name or ABHA ID prefix."""
        query_lower = query.lower().replace("-", "")
        results: list[ABHAProfile] = []
        for profile in self._profiles.values():
            abha_raw = profile.abha_id.replace("-", "")
            if (
                query_lower in profile.display_name.lower()
                or query_lower in abha_raw
            ):
                results.append(profile)
                if len(results) >= limit:
                    break
        return results

    def list_patients(self, limit: int = 100) -> list[ABHAProfile]:
        """List all registered patients."""
        return list(self._profiles.values())[:limit]

    def get_patient_summary(self, abha_id: str) -> dict[str, Any]:
        """Get a comprehensive summary of a patient's data.

        Returns a dict with profile info, record counts by type,
        latest records, and consent status.
        """
        profile = self._get_profile(abha_id)
        records = self._records.get(abha_id, [])

        # Count records by type
        type_counts: dict[str, int] = {}
        for r in records:
            type_counts[r.record_type] = type_counts.get(r.record_type, 0) + 1

        return {
            "abha_id": profile.abha_id,
            "display_name": profile.display_name,
            "date_of_birth": profile.date_of_birth,
            "gender": profile.gender,
            "blood_group": profile.blood_group,
            "consent_given": profile.consent_given,
            "consent_timestamp": profile.consent_timestamp,
            "total_records": len(records),
            "records_by_type": type_counts,
            "latest_records": [
                {
                    "record_id": r.record_id,
                    "record_type": r.record_type,
                    "summary": r.summary,
                    "created_at": r.created_at,
                }
                for r in records[-5:]
            ],
            "created_at": profile.created_at,
        }

    # =====================================================================
    # Internals
    # =====================================================================

    def _get_profile(self, abha_id: str) -> ABHAProfile:
        """Get a profile or raise ValueError."""
        profile = self._profiles.get(abha_id)
        if profile is None:
            raise ValueError(f"Patient with ABHA ID {abha_id} not found.")
        return profile

    def _persist(self) -> None:
        """Persist profiles and records to disk (if persist_dir is set)."""
        if not self._persist_dir:
            return
        try:
            profiles_path = self._persist_dir / "abha_profiles.json"
            data = {
                aid: {
                    "abha_id": p.abha_id,
                    "display_name": p.display_name,
                    "date_of_birth": p.date_of_birth,
                    "gender": p.gender,
                    "phone_hash": p.phone_hash,
                    "email_hash": p.email_hash,
                    "address_district": p.address_district,
                    "address_state": p.address_state,
                    "blood_group": p.blood_group,
                    "emergency_contact_hash": p.emergency_contact_hash,
                    "consent_given": p.consent_given,
                    "consent_timestamp": p.consent_timestamp,
                    "created_at": p.created_at,
                    "metadata": p.metadata,
                }
                for aid, p in self._profiles.items()
            }
            profiles_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

            records_path = self._persist_dir / "abha_records.json"
            rec_data: dict[str, list[dict]] = {}
            for aid, recs in self._records.items():
                rec_data[aid] = [
                    {
                        "record_id": r.record_id,
                        "abha_id": r.abha_id,
                        "record_type": r.record_type,
                        "source_system": r.source_system,
                        "summary": r.summary,
                        "data": r.data,
                        "created_at": r.created_at,
                    }
                    for r in recs
                ]
            records_path.write_text(json.dumps(rec_data, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("abha_persist_error", error=str(exc))

    def _load_from_disk(self) -> None:
        """Load profiles and records from disk."""
        if not self._persist_dir:
            return
        try:
            profiles_path = self._persist_dir / "abha_profiles.json"
            if profiles_path.exists():
                data = json.loads(profiles_path.read_text(encoding="utf-8"))
                for aid, pdata in data.items():
                    self._profiles[aid] = ABHAProfile(**pdata)

            records_path = self._persist_dir / "abha_records.json"
            if records_path.exists():
                rec_data = json.loads(records_path.read_text(encoding="utf-8"))
                for aid, recs in rec_data.items():
                    self._records[aid] = [ABHAHealthRecord(**r) for r in recs]
        except Exception as exc:
            logger.warning("abha_load_error", error=str(exc))
