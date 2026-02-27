"""
Patient management routes with ABHA ID support.

Provides patient registration, lookup, consent management, and health records.
All endpoints require authentication; write operations require manage_patients permission.
"""

from __future__ import annotations

import re

import structlog
from fastapi import APIRouter, HTTPException, Depends
from typing import Any

from api.schemas import (
    ABHARegisterRequest,
    ABHAPatientResponse,
    ConsentRequest,
    HealthRecordRequest,
)
from api.dependencies import get_current_user, require_permission

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/patients", tags=["patients"])

# ABHA ID format validation
_ABHA_ID_RE = re.compile(r"^\d{2}-\d{4}-\d{4}-\d{4}$")

# ---------------------------------------------------------------------------
# Singleton ABHAManager
# ---------------------------------------------------------------------------

_abha_mgr = None


def _get_abha_manager():
    global _abha_mgr
    if _abha_mgr is None:
        from core.abha_manager import ABHAManager
        _abha_mgr = ABHAManager(persist_dir="data/abha")
    return _abha_mgr


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("", response_model=ABHAPatientResponse)
async def register_patient(
    req: ABHARegisterRequest,
    user: dict = Depends(require_permission("manage_patients")),
):
    """Register a new patient and generate ABHA ID. Requires manage_patients permission."""
    mgr = _get_abha_manager()
    profile = mgr.register_patient(
        display_name=req.name,
        date_of_birth=req.date_of_birth,
        gender=req.gender.value,
        phone=req.phone,
        email=req.email,
        address_district=req.address,
    )
    return ABHAPatientResponse(
        abha_id=profile.abha_id,
        name=profile.display_name,
        date_of_birth=profile.date_of_birth,
        gender=profile.gender,
        registered_at=profile.created_at,
    )


@router.get("/{abha_id}", response_model=ABHAPatientResponse)
async def get_patient(abha_id: str, user: dict = Depends(require_permission("view_patients"))):
    """Lookup a patient by ABHA ID. Requires view_patients permission."""
    if not _ABHA_ID_RE.match(abha_id):
        raise HTTPException(status_code=400, detail="Invalid ABHA ID format (expected XX-XXXX-XXXX-XXXX)")
    mgr = _get_abha_manager()
    profile = mgr.get_profile(abha_id)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Patient {abha_id} not found")
    return ABHAPatientResponse(
        abha_id=profile.abha_id,
        name=profile.display_name,
        date_of_birth=profile.date_of_birth,
        gender=profile.gender,
        registered_at=profile.created_at,
        consent_granted=mgr.check_consent(abha_id),
    )


@router.get("/{abha_id}/summary")
async def get_patient_summary(abha_id: str, user: dict = Depends(require_permission("view_patients"))):
    """Get a comprehensive patient summary including records and consent."""
    if not _ABHA_ID_RE.match(abha_id):
        raise HTTPException(status_code=400, detail="Invalid ABHA ID format")
    mgr = _get_abha_manager()
    profile = mgr.get_profile(abha_id)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Patient {abha_id} not found")
    summary = mgr.get_patient_summary(abha_id)
    return summary


@router.get("/{abha_id}/records")
async def get_health_records(
    abha_id: str,
    record_type: str = "",
    user: dict = Depends(require_permission("view_patients")),
):
    """Get health records for a patient, optionally filtered by type."""
    if not _ABHA_ID_RE.match(abha_id):
        raise HTTPException(status_code=400, detail="Invalid ABHA ID format")
    mgr = _get_abha_manager()
    profile = mgr.get_profile(abha_id)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Patient {abha_id} not found")
    records = mgr.get_health_records(abha_id, record_type=record_type or None)
    return {"abha_id": abha_id, "count": len(records), "records": [r.__dict__ for r in records]}


@router.post("/{abha_id}/records")
async def add_health_record(
    abha_id: str,
    req: HealthRecordRequest,
    user: dict = Depends(require_permission("manage_patients")),
):
    """Add a health record for a patient. Requires manage_patients permission."""
    if not _ABHA_ID_RE.match(abha_id):
        raise HTTPException(status_code=400, detail="Invalid ABHA ID format")
    mgr = _get_abha_manager()
    profile = mgr.get_profile(abha_id)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Patient {abha_id} not found")
    record = mgr.add_health_record(
        abha_id=abha_id,
        record_type=req.record_type.value,
        summary=req.description,
        data=req.data,
        source_system=req.source,
    )
    return {"status": "created", "record_id": record.record_id}


@router.post("/{abha_id}/consent")
async def manage_consent(
    abha_id: str,
    req: ConsentRequest,
    user: dict = Depends(require_permission("manage_patients")),
):
    """Grant or revoke consent for a patient. Requires manage_patients permission."""
    if not _ABHA_ID_RE.match(abha_id):
        raise HTTPException(status_code=400, detail="Invalid ABHA ID format")
    mgr = _get_abha_manager()
    profile = mgr.get_profile(abha_id)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Patient {abha_id} not found")
    if req.grant:
        mgr.grant_consent(abha_id)
        return {"status": "consent_granted", "abha_id": abha_id, "purpose": req.purpose}
    else:
        mgr.revoke_consent(abha_id)
        return {"status": "consent_revoked", "abha_id": abha_id}


@router.get("/search/query")
async def search_patients(q: str = "", user: dict = Depends(require_permission("view_patients"))):
    """Search patients by name or ABHA ID. Requires view_patients permission."""
    mgr = _get_abha_manager()
    if not q:
        results = mgr.list_patients(limit=50)
    else:
        results = mgr.search_patients(query=q)
    return {
        "count": len(results),
        "patients": [
            ABHAPatientResponse(
                abha_id=p.abha_id,
                name=p.display_name,
                date_of_birth=p.date_of_birth,
                gender=p.gender,
                registered_at=p.created_at,
                consent_granted=mgr.check_consent(p.abha_id),
            ).model_dump()
            for p in results
        ],
    }
