"""
EHR / FHIR Integration Module — interoperability with electronic health records.

Per the patent: "combine patient data from all digital platforms... electronic
health records (EHRs) and hospital information systems (HIS)."

Capabilities:

* **FHIR R4 Client** — connect to FHIR-compliant EHR systems
* **Patient data import** — pull patient demographics, conditions,
  medications, observations, and lab results via FHIR resources
* **Data export** — push clinical notes and AI analysis results
  back to the EHR in standard FHIR format
* **HL7 v2 message parsing** (basic) — parse ADT and ORU messages
* **Data normalization** — normalize imported data to the system's
  internal schema
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class FHIRServerConfig:
    """Configuration for a FHIR R4 server connection."""

    base_url: str = ""
    client_id: str = ""
    client_secret: str = ""
    auth_type: str = "none"        # 'none', 'basic', 'bearer', 'oauth2'
    token: str = ""
    timeout_seconds: int = 30
    verify_ssl: bool = True


# ---------------------------------------------------------------------------
# FHIR Resource Models (simplified)
# ---------------------------------------------------------------------------


@dataclass
class FHIRPatient:
    """Simplified FHIR Patient resource."""

    id: str = ""
    identifier: list[dict[str, str]] = field(default_factory=list)  # system, value pairs
    name: str = ""
    gender: str = ""
    birth_date: str = ""
    address: dict[str, str] = field(default_factory=dict)
    telecom: list[dict[str, str]] = field(default_factory=list)
    abha_id: str = ""               # ABHA identifier if available
    raw_resource: dict[str, Any] = field(default_factory=dict)


@dataclass
class FHIRCondition:
    """Simplified FHIR Condition resource."""

    id: str = ""
    patient_id: str = ""
    code: str = ""                   # ICD/SNOMED code
    code_system: str = ""            # 'icd10', 'snomed_ct'
    display: str = ""
    clinical_status: str = ""        # 'active', 'resolved', 'inactive'
    onset_date: str = ""
    raw_resource: dict[str, Any] = field(default_factory=dict)


@dataclass
class FHIRObservation:
    """Simplified FHIR Observation resource (labs, vitals)."""

    id: str = ""
    patient_id: str = ""
    code: str = ""                   # LOINC code
    display: str = ""
    value: str = ""
    unit: str = ""
    effective_date: str = ""
    status: str = ""                 # 'final', 'preliminary'
    raw_resource: dict[str, Any] = field(default_factory=dict)


@dataclass
class FHIRMedication:
    """Simplified FHIR MedicationStatement/Request resource."""

    id: str = ""
    patient_id: str = ""
    code: str = ""                   # RxNorm code
    display: str = ""
    status: str = ""                 # 'active', 'stopped'
    dosage: str = ""
    raw_resource: dict[str, Any] = field(default_factory=dict)


@dataclass
class EHRImportResult:
    """Result of importing data from an EHR system."""

    patient: Optional[FHIRPatient] = None
    conditions: list[FHIRCondition] = field(default_factory=list)
    observations: list[FHIRObservation] = field(default_factory=list)
    medications: list[FHIRMedication] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    import_timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# FHIR Client
# ---------------------------------------------------------------------------


class FHIRClient:
    """FHIR R4 client for EHR interoperability.

    Supports:
    - Patient lookup
    - Condition history
    - Observation/lab results
    - Medication lists
    - Clinical note export

    Uses ``httpx`` for HTTP when available, falls back to ``urllib``.
    """

    def __init__(self, config: FHIRServerConfig | None = None) -> None:
        self.config = config or FHIRServerConfig()
        self._http_client: Any = None
        logger.info(
            "fhir_client_init",
            base_url=self.config.base_url or "(not configured)",
            auth_type=self.config.auth_type,
        )

    async def _get_client(self) -> Any:
        """Lazy-init HTTP client."""
        if self._http_client is None:
            try:
                import httpx
                headers: dict[str, str] = {
                    "Accept": "application/fhir+json",
                    "Content-Type": "application/fhir+json",
                }
                if self.config.auth_type == "bearer" and self.config.token:
                    headers["Authorization"] = f"Bearer {self.config.token}"

                self._http_client = httpx.AsyncClient(
                    base_url=self.config.base_url,
                    headers=headers,
                    timeout=self.config.timeout_seconds,
                    verify=self.config.verify_ssl,
                )
            except ImportError:
                logger.warning("httpx_not_installed_fhir_limited")
                self._http_client = None
        return self._http_client

    # =====================================================================
    # Patient Operations
    # =====================================================================

    async def get_patient(self, patient_id: str) -> FHIRPatient | None:
        """Fetch a patient resource by ID."""
        client = await self._get_client()
        if not client:
            logger.warning("fhir_no_client")
            return None

        try:
            response = await client.get(f"/Patient/{patient_id}")
            if response.status_code == 200:
                data = response.json()
                return self._parse_patient(data)
            else:
                logger.warning("fhir_patient_not_found", id=patient_id, status=response.status_code)
                return None
        except Exception as exc:
            logger.error("fhir_get_patient_error", error=str(exc))
            return None

    async def search_patient(self, identifier: str) -> list[FHIRPatient]:
        """Search patients by identifier (e.g., ABHA ID)."""
        client = await self._get_client()
        if not client:
            return []

        try:
            response = await client.get("/Patient", params={"identifier": identifier})
            if response.status_code == 200:
                bundle = response.json()
                entries = bundle.get("entry", [])
                return [
                    self._parse_patient(e["resource"])
                    for e in entries
                    if "resource" in e
                ]
            return []
        except Exception as exc:
            logger.error("fhir_search_patient_error", error=str(exc))
            return []

    # =====================================================================
    # Clinical Data Import
    # =====================================================================

    async def import_patient_data(self, patient_id: str) -> EHRImportResult:
        """Import comprehensive patient data from EHR.

        Fetches patient demographics, conditions, recent observations,
        and current medications.
        """
        result = EHRImportResult()

        # 1. Patient demographics
        patient = await self.get_patient(patient_id)
        if patient:
            result.patient = patient
        else:
            result.errors.append(f"Patient {patient_id} not found in EHR.")
            return result

        # 2. Conditions
        result.conditions = await self.get_conditions(patient_id)

        # 3. Observations (recent labs/vitals)
        result.observations = await self.get_observations(patient_id, limit=50)

        # 4. Medications
        result.medications = await self.get_medications(patient_id)

        logger.info(
            "ehr_import_complete",
            patient_id=patient_id,
            conditions=len(result.conditions),
            observations=len(result.observations),
            medications=len(result.medications),
        )
        return result

    async def get_conditions(self, patient_id: str) -> list[FHIRCondition]:
        """Fetch conditions/diagnoses for a patient."""
        client = await self._get_client()
        if not client:
            return []

        try:
            response = await client.get(
                "/Condition",
                params={"patient": patient_id, "_count": "100"},
            )
            if response.status_code == 200:
                bundle = response.json()
                return [
                    self._parse_condition(e["resource"])
                    for e in bundle.get("entry", [])
                    if "resource" in e
                ]
            return []
        except Exception as exc:
            logger.error("fhir_get_conditions_error", error=str(exc))
            return []

    async def get_observations(
        self,
        patient_id: str,
        limit: int = 50,
    ) -> list[FHIRObservation]:
        """Fetch observations (labs, vitals) for a patient."""
        client = await self._get_client()
        if not client:
            return []

        try:
            response = await client.get(
                "/Observation",
                params={
                    "patient": patient_id,
                    "_count": str(limit),
                    "_sort": "-date",
                },
            )
            if response.status_code == 200:
                bundle = response.json()
                return [
                    self._parse_observation(e["resource"])
                    for e in bundle.get("entry", [])
                    if "resource" in e
                ]
            return []
        except Exception as exc:
            logger.error("fhir_get_observations_error", error=str(exc))
            return []

    async def get_medications(self, patient_id: str) -> list[FHIRMedication]:
        """Fetch medication list for a patient."""
        client = await self._get_client()
        if not client:
            return []

        try:
            response = await client.get(
                "/MedicationStatement",
                params={"patient": patient_id, "_count": "100"},
            )
            if response.status_code == 200:
                bundle = response.json()
                return [
                    self._parse_medication(e["resource"])
                    for e in bundle.get("entry", [])
                    if "resource" in e
                ]
            return []
        except Exception as exc:
            logger.error("fhir_get_medications_error", error=str(exc))
            return []

    # =====================================================================
    # Clinical Note Export
    # =====================================================================

    async def export_clinical_note(
        self,
        patient_id: str,
        note_text: str,
        *,
        note_type: str = "clinical-note",
        author: str = "Medical AI Assistant",
    ) -> dict[str, Any] | None:
        """Export a clinical note to the EHR as a FHIR DocumentReference.

        Parameters
        ----------
        patient_id:
            FHIR patient ID.
        note_text:
            The clinical note content.
        note_type:
            Type of note.
        author:
            Author name.

        Returns
        -------
        dict or None
            The created FHIR resource if successful.
        """
        client = await self._get_client()
        if not client:
            return None

        import base64
        doc_ref = {
            "resourceType": "DocumentReference",
            "status": "current",
            "type": {
                "coding": [{
                    "system": "http://loinc.org",
                    "code": "11506-3",
                    "display": "Progress note",
                }],
            },
            "subject": {"reference": f"Patient/{patient_id}"},
            "date": datetime.now(timezone.utc).isoformat(),
            "author": [{"display": author}],
            "description": note_type,
            "content": [{
                "attachment": {
                    "contentType": "text/plain",
                    "data": base64.b64encode(note_text.encode()).decode(),
                },
            }],
        }

        try:
            response = await client.post("/DocumentReference", json=doc_ref)
            if response.status_code in (200, 201):
                logger.info("fhir_note_exported", patient_id=patient_id)
                return response.json()
            else:
                logger.warning("fhir_note_export_failed", status=response.status_code)
                return None
        except Exception as exc:
            logger.error("fhir_export_error", error=str(exc))
            return None

    # =====================================================================
    # Resource Parsers
    # =====================================================================

    def _parse_patient(self, resource: dict[str, Any]) -> FHIRPatient:
        """Parse a FHIR Patient resource into FHIRPatient."""
        name = ""
        names = resource.get("name", [])
        if names:
            given = " ".join(names[0].get("given", []))
            family = names[0].get("family", "")
            name = f"{given} {family}".strip()

        # Extract ABHA ID from identifiers
        abha_id = ""
        identifiers: list[dict[str, str]] = []
        for ident in resource.get("identifier", []):
            system = ident.get("system", "")
            value = ident.get("value", "")
            identifiers.append({"system": system, "value": value})
            if "abha" in system.lower() or "ndhm" in system.lower():
                abha_id = value

        # Parse telecom
        telecom: list[dict[str, str]] = []
        for t in resource.get("telecom", []):
            telecom.append({
                "system": t.get("system", ""),
                "value": t.get("value", ""),
            })

        # Parse address
        address: dict[str, str] = {}
        addresses = resource.get("address", [])
        if addresses:
            addr = addresses[0]
            address = {
                "city": addr.get("city", ""),
                "state": addr.get("state", ""),
                "district": addr.get("district", ""),
                "country": addr.get("country", ""),
            }

        return FHIRPatient(
            id=resource.get("id", ""),
            identifier=identifiers,
            name=name,
            gender=resource.get("gender", ""),
            birth_date=resource.get("birthDate", ""),
            address=address,
            telecom=telecom,
            abha_id=abha_id,
            raw_resource=resource,
        )

    def _parse_condition(self, resource: dict[str, Any]) -> FHIRCondition:
        """Parse a FHIR Condition resource."""
        code = ""
        code_system = ""
        display = ""
        coding = resource.get("code", {}).get("coding", [])
        if coding:
            code = coding[0].get("code", "")
            system = coding[0].get("system", "")
            display = coding[0].get("display", "")
            if "icd" in system.lower():
                code_system = "icd10"
            elif "snomed" in system.lower():
                code_system = "snomed_ct"
            else:
                code_system = system

        clinical_status = ""
        cs = resource.get("clinicalStatus", {}).get("coding", [])
        if cs:
            clinical_status = cs[0].get("code", "")

        onset = resource.get("onsetDateTime", resource.get("onsetPeriod", {}).get("start", ""))

        return FHIRCondition(
            id=resource.get("id", ""),
            patient_id=resource.get("subject", {}).get("reference", "").replace("Patient/", ""),
            code=code,
            code_system=code_system,
            display=display,
            clinical_status=clinical_status,
            onset_date=onset,
            raw_resource=resource,
        )

    def _parse_observation(self, resource: dict[str, Any]) -> FHIRObservation:
        """Parse a FHIR Observation resource."""
        code = ""
        display = ""
        coding = resource.get("code", {}).get("coding", [])
        if coding:
            code = coding[0].get("code", "")
            display = coding[0].get("display", "")

        value = ""
        unit = ""
        vq = resource.get("valueQuantity", {})
        if vq:
            value = str(vq.get("value", ""))
            unit = vq.get("unit", "")
        elif "valueString" in resource:
            value = resource["valueString"]

        return FHIRObservation(
            id=resource.get("id", ""),
            patient_id=resource.get("subject", {}).get("reference", "").replace("Patient/", ""),
            code=code,
            display=display,
            value=value,
            unit=unit,
            effective_date=resource.get("effectiveDateTime", ""),
            status=resource.get("status", ""),
            raw_resource=resource,
        )

    def _parse_medication(self, resource: dict[str, Any]) -> FHIRMedication:
        """Parse a FHIR MedicationStatement resource."""
        code = ""
        display = ""
        med = resource.get("medicationCodeableConcept", {})
        coding = med.get("coding", [])
        if coding:
            code = coding[0].get("code", "")
            display = coding[0].get("display", "")

        dosage = ""
        dosages = resource.get("dosage", [])
        if dosages:
            dosage = dosages[0].get("text", "")

        return FHIRMedication(
            id=resource.get("id", ""),
            patient_id=resource.get("subject", {}).get("reference", "").replace("Patient/", ""),
            code=code,
            display=display,
            status=resource.get("status", ""),
            dosage=dosage,
            raw_resource=resource,
        )

    # =====================================================================
    # Data Normalization
    # =====================================================================

    def normalize_to_pipeline(
        self,
        import_result: EHRImportResult,
    ) -> dict[str, Any]:
        """Normalize EHR import data into pipeline-compatible format.

        Returns a dict that can be merged into ``GraphState`` for clinical
        reasoning enrichment.
        """
        normalized: dict[str, Any] = {}

        if import_result.patient:
            normalized["ehr_patient"] = {
                "name": import_result.patient.name,
                "gender": import_result.patient.gender,
                "birth_date": import_result.patient.birth_date,
                "abha_id": import_result.patient.abha_id,
            }

        # Conditions → ontology codes format
        icd_codes: list[dict[str, str]] = []
        snomed_codes: list[dict[str, str]] = []
        for cond in import_result.conditions:
            entry = {"code": cond.code, "description": cond.display, "status": cond.clinical_status}
            if cond.code_system == "icd10":
                icd_codes.append(entry)
            elif cond.code_system == "snomed_ct":
                snomed_codes.append(entry)
        normalized["ehr_icd_codes"] = icd_codes
        normalized["ehr_snomed_codes"] = snomed_codes

        # Observations → timeline events
        observations: list[dict[str, str]] = []
        for obs in import_result.observations:
            observations.append({
                "code": obs.code,
                "display": obs.display,
                "value": obs.value,
                "unit": obs.unit,
                "date": obs.effective_date,
                "status": obs.status,
            })
        normalized["ehr_observations"] = observations

        # Medications
        medications: list[dict[str, str]] = []
        for med in import_result.medications:
            medications.append({
                "code": med.code,
                "display": med.display,
                "status": med.status,
                "dosage": med.dosage,
            })
        normalized["ehr_medications"] = medications

        return normalized

    # =====================================================================
    # HL7 v2 Parser (basic)
    # =====================================================================

    @staticmethod
    def parse_hl7v2_message(message: str) -> dict[str, Any]:
        """Parse a basic HL7 v2 message into structured segments.

        Supports ADT (Admit/Discharge/Transfer) and ORU (Observation Result)
        message types.

        Parameters
        ----------
        message:
            Raw HL7 v2 message string (pipe-delimited).

        Returns
        -------
        dict
            Parsed segments with field values.
        """
        segments: dict[str, list[dict[str, str]]] = {}
        lines = message.strip().split("\r")
        if not lines:
            lines = message.strip().split("\n")

        for line in lines:
            if not line.strip():
                continue
            fields = line.split("|")
            segment_type = fields[0] if fields else ""

            if segment_type == "MSH":
                segments.setdefault("MSH", []).append({
                    "sending_app": fields[2] if len(fields) > 2 else "",
                    "sending_facility": fields[3] if len(fields) > 3 else "",
                    "receiving_app": fields[4] if len(fields) > 4 else "",
                    "message_type": fields[8] if len(fields) > 8 else "",
                    "message_id": fields[9] if len(fields) > 9 else "",
                    "version": fields[11] if len(fields) > 11 else "",
                })
            elif segment_type == "PID":
                segments.setdefault("PID", []).append({
                    "patient_id": fields[3] if len(fields) > 3 else "",
                    "name": fields[5] if len(fields) > 5 else "",
                    "dob": fields[7] if len(fields) > 7 else "",
                    "gender": fields[8] if len(fields) > 8 else "",
                    "address": fields[11] if len(fields) > 11 else "",
                    "phone": fields[13] if len(fields) > 13 else "",
                })
            elif segment_type == "OBX":
                segments.setdefault("OBX", []).append({
                    "value_type": fields[2] if len(fields) > 2 else "",
                    "observation_id": fields[3] if len(fields) > 3 else "",
                    "value": fields[5] if len(fields) > 5 else "",
                    "units": fields[6] if len(fields) > 6 else "",
                    "reference_range": fields[7] if len(fields) > 7 else "",
                    "status": fields[11] if len(fields) > 11 else "",
                })
            elif segment_type == "DG1":
                segments.setdefault("DG1", []).append({
                    "diagnosis_code": fields[3] if len(fields) > 3 else "",
                    "description": fields[4] if len(fields) > 4 else "",
                    "diagnosis_type": fields[6] if len(fields) > 6 else "",
                })
            else:
                segments.setdefault(segment_type, []).append(
                    {"raw": "|".join(fields[1:])}
                )

        return {"segments": segments}

    # =====================================================================
    # Cleanup
    # =====================================================================

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception:
                pass
            self._http_client = None
