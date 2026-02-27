"""
Custom MIMIC MCP Tools.

Defines 8 tools that agents use to query MIMIC-IV-Ext-CEKG data.
These tools are the **only** way agents access MIMIC tables — agents
never call ``MimicLoader`` directly.

Each tool:
- Has a Pydantic input model for validation.
- Delegates to ``MimicLoader`` methods from Step 6.
- Returns a plain ``dict`` (JSON-serialisable) so the MCP server can
  return it as-is.
- Logs every call via *structlog*.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import structlog
from pydantic import BaseModel, Field

from data.mimic_loader import MimicLoader

logger = structlog.get_logger(__name__)

# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

# Lazily initialised singleton — avoids re-validating paths on every call.
_loader: MimicLoader | None = None


def _get_loader() -> MimicLoader:
    """Return (or create) the singleton ``MimicLoader``."""
    global _loader  # noqa: PLW0603
    if _loader is None:
        _loader = MimicLoader()
    return _loader


def _df_to_records(df: pd.DataFrame, limit: int = 500) -> list[dict[str, Any]]:
    """Convert a DataFrame to a list of dicts, capping at *limit* rows.

    NaN values are replaced with ``None`` so the result is JSON-safe.
    """
    if len(df) > limit:
        df = df.head(limit)
    return df.where(df.notna(), None).to_dict("records")


# --------------------------------------------------------------------------- #
# Input schemas
# --------------------------------------------------------------------------- #

class EventLogQueryInput(BaseModel):
    """Input for ``eventlog_query``."""
    entity1_id: int | None = Field(None, description="Patient subject_id (Entity1_ID)")
    entity2_id: int | None = Field(None, description="Admission hadm_id (Entity2_ID)")
    activity: str | None = Field(None, description="Filter by Activity name (substring)")
    start_date: str | None = Field(None, description="Start date filter (ISO format)")
    end_date: str | None = Field(None, description="End date filter (ISO format)")
    limit: int = Field(500, description="Max rows to return")


class PatientTimelineInput(BaseModel):
    """Input for ``patient_timeline``."""
    entity1_id: int = Field(..., description="Patient subject_id (Entity1_ID)")
    limit: int = Field(500, description="Max events to return")


class AdmissionContextInput(BaseModel):
    """Input for ``admission_context``."""
    entity2_id: int = Field(..., description="Admission hadm_id (Entity2_ID)")
    limit: int = Field(500, description="Max events to return")


class ActivityAttributesInput(BaseModel):
    """Input for ``activity_attributes``."""
    activity: str | None = Field(None, description="Activity name (substring match)")
    instance_id: str | None = Field(None, description="Exact Activity_Instance_ID")
    limit: int = Field(500, description="Max rows to return")


class DisorderICDLookupInput(BaseModel):
    """Input for ``disorder_icd_lookup``."""
    disorder_id: int = Field(..., description="Disorder_ID from CNM5_class")


class ICDSnomedMappingInput(BaseModel):
    """Input for ``icd_snomed_mapping``."""
    icd_code: str = Field(..., description="ICD code to map to SNOMED CT")


class ActivitySnomedMappingInput(BaseModel):
    """Input for ``activity_snomed_mapping``."""
    activity: str = Field(..., description="Activity name to map to SNOMED CT")


class EntityAttributesInput(BaseModel):
    """Input for ``entity_attributes``."""
    origin: str = Field(..., description="Entity origin (e.g. 'Patients', 'Admission')")
    entity_id: int = Field(..., description="Entity ID (subject_id or hadm_id)")
    limit: int = Field(500, description="Max rows to return")


# --------------------------------------------------------------------------- #
# Tool implementations
# --------------------------------------------------------------------------- #

def eventlog_query(
    entity1_id: int | None = None,
    entity2_id: int | None = None,
    activity: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 500,
) -> dict[str, Any]:
    """Query EventLog with optional filters.

    At least one of ``entity1_id`` or ``entity2_id`` must be provided
    to avoid scanning the full 21.5 M-row table unfiltered.

    Args:
        entity1_id: Patient subject_id.
        entity2_id: Admission hadm_id.
        activity: Substring filter on the Activity column.
        start_date: ISO date lower bound for Timestamp.
        end_date: ISO date upper bound for Timestamp.
        limit: Maximum rows returned.

    Returns:
        ``{"events": [...], "count": N, "truncated": bool}``
    """
    logger.info(
        "tool.eventlog_query",
        entity1_id=entity1_id,
        entity2_id=entity2_id,
        activity=activity,
    )
    loader = _get_loader()

    if entity1_id is not None:
        df = loader.load_patient_events(entity1_id)
    elif entity2_id is not None:
        df = loader.load_admission_events(entity2_id)
    else:
        raise ValueError("Must provide at least entity1_id or entity2_id")

    # Optional secondary filters
    if activity:
        df = df[df["Activity"].str.contains(activity, case=False, na=False)]
    if start_date:
        if "Timestamp" in df.columns:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
            df = df[df["Timestamp"] >= pd.Timestamp(start_date)]
    if end_date:
        if "Timestamp" in df.columns:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
            df = df[df["Timestamp"] <= pd.Timestamp(end_date)]

    total = len(df)
    return {
        "events": _df_to_records(df, limit),
        "count": total,
        "truncated": total > limit,
    }


def patient_timeline(
    entity1_id: int,
    limit: int = 500,
) -> dict[str, Any]:
    """Full chronological event history for a patient.

    Args:
        entity1_id: Patient subject_id (Entity1_ID).
        limit: Maximum events returned.

    Returns:
        ``{"timeline": [...], "count": N, "truncated": bool}``
    """
    logger.info("tool.patient_timeline", entity1_id=entity1_id)
    loader = _get_loader()
    df = loader.load_patient_events(entity1_id)
    total = len(df)
    return {
        "timeline": _df_to_records(df, limit),
        "count": total,
        "truncated": total > limit,
    }


def admission_context(
    entity2_id: int,
    limit: int = 500,
) -> dict[str, Any]:
    """All events within a single admission.

    Args:
        entity2_id: Admission hadm_id (Entity2_ID).
        limit: Maximum events returned.

    Returns:
        ``{"events": [...], "count": N, "truncated": bool}``
    """
    logger.info("tool.admission_context", entity2_id=entity2_id)
    loader = _get_loader()
    df = loader.load_admission_events(entity2_id)
    total = len(df)
    return {
        "events": _df_to_records(df, limit),
        "count": total,
        "truncated": total > limit,
    }


def activity_attributes(
    activity: str | None = None,
    instance_id: str | None = None,
    limit: int = 500,
) -> dict[str, Any]:
    """Get features for an activity or Activity_Instance_ID.

    Args:
        activity: Substring filter on Activity name.
        instance_id: Exact Activity_Instance_ID.
        limit: Maximum rows returned.

    Returns:
        ``{"features": [...], "count": N, "truncated": bool}``
    """
    logger.info(
        "tool.activity_attributes",
        activity=activity,
        instance_id=instance_id,
    )
    loader = _get_loader()
    df = loader.load_activity_features(activity=activity, instance_id=instance_id)
    total = len(df)
    return {
        "features": _df_to_records(df, limit),
        "count": total,
        "truncated": total > limit,
    }


def disorder_icd_lookup(
    disorder_id: int,
) -> dict[str, Any]:
    """CNM1: Map Disorder_ID to ICD codes.

    Args:
        disorder_id: The Disorder_ID from CNM5_class.

    Returns:
        ``{"icd_codes": [...], "count": N}``
    """
    logger.info("tool.disorder_icd_lookup", disorder_id=disorder_id)
    loader = _get_loader()
    cnm1 = loader.load("CNM1")
    matches = cnm1[cnm1["Disorder_ID"] == disorder_id]
    return {
        "icd_codes": _df_to_records(matches, limit=1000),
        "count": len(matches),
    }


def icd_snomed_mapping(
    icd_code: str,
) -> dict[str, Any]:
    """CNM2: Map an ICD code to SNOMED CT concepts.

    Args:
        icd_code: The ICD code string.

    Returns:
        ``{"mappings": [...], "count": N}`` — each mapping includes
        SCT_ID and SCT_Node descriptions.
    """
    logger.info("tool.icd_snomed_mapping", icd_code=icd_code)
    loader = _get_loader()
    cnm2 = loader.load("CNM2")
    matches = cnm2[cnm2["ICD_Code"] == icd_code]
    if matches.empty:
        return {"mappings": [], "count": 0}

    sct = loader.load("SCT_Node")
    result = matches.merge(sct, on="SCT_ID", how="left")
    return {
        "mappings": _df_to_records(result, limit=1000),
        "count": len(result),
    }


def activity_snomed_mapping(
    activity: str,
) -> dict[str, Any]:
    """CNM3: Map an activity name to SNOMED CT concepts.

    Args:
        activity: Activity name (case-insensitive substring match).

    Returns:
        ``{"mappings": [...], "count": N}``
    """
    logger.info("tool.activity_snomed_mapping", activity=activity)
    loader = _get_loader()
    cnm3 = loader.load("CNM3")
    matches = cnm3[cnm3["Activity"].str.contains(activity, case=False, na=False)]
    if matches.empty:
        return {"mappings": [], "count": 0}

    sct = loader.load("SCT_Node")
    result = matches.merge(sct, on="SCT_ID", how="left")
    return {
        "mappings": _df_to_records(result, limit=1000),
        "count": len(result),
    }


def entity_attributes(
    origin: str,
    entity_id: int,
    limit: int = 500,
) -> dict[str, Any]:
    """Retrieve attributes for any entity (patient, admission, etc.).

    Args:
        origin: Entity origin — e.g. ``'Patients'``, ``'Admission'``.
        entity_id: The entity's ID (subject_id, hadm_id, …).
        limit: Maximum rows returned.

    Returns:
        ``{"attributes": [...], "count": N, "truncated": bool}``
    """
    logger.info(
        "tool.entity_attributes",
        origin=origin,
        entity_id=entity_id,
    )
    loader = _get_loader()

    # EntitiesAttributes is moderately large; stream and filter.
    parts: list[pd.DataFrame] = []
    for chunk in loader.stream("EntitiesAttributes"):
        mask = (chunk["Origin"] == origin) & (chunk["ID"] == entity_id)
        if mask.any():
            parts.append(chunk.loc[mask])

    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    total = len(df)
    return {
        "attributes": _df_to_records(df, limit),
        "count": total,
        "truncated": total > limit,
    }


# --------------------------------------------------------------------------- #
# Tool registry — maps name -> (function, input_model, description)
# --------------------------------------------------------------------------- #

MIMIC_MCP_TOOLS: dict[str, dict[str, Any]] = {
    "eventlog_query": {
        "func": eventlog_query,
        "input_model": EventLogQueryInput,
        "description": (
            "Query the MIMIC EventLog by patient (entity1_id), "
            "admission (entity2_id), activity, or date range."
        ),
    },
    "patient_timeline": {
        "func": patient_timeline,
        "input_model": PatientTimelineInput,
        "description": "Get the full chronological event timeline for a patient.",
    },
    "admission_context": {
        "func": admission_context,
        "input_model": AdmissionContextInput,
        "description": "Get all clinical events within a single hospital admission.",
    },
    "activity_attributes": {
        "func": activity_attributes,
        "input_model": ActivityAttributesInput,
        "description": (
            "Get clinical features / attributes for an activity or "
            "Activity_Instance_ID from CNM5 features tables."
        ),
    },
    "disorder_icd_lookup": {
        "func": disorder_icd_lookup,
        "input_model": DisorderICDLookupInput,
        "description": "Map a Disorder_ID to its ICD codes via CNM1.",
    },
    "icd_snomed_mapping": {
        "func": icd_snomed_mapping,
        "input_model": ICDSnomedMappingInput,
        "description": "Map an ICD code to SNOMED CT concepts via CNM2 + SCT_Node.",
    },
    "activity_snomed_mapping": {
        "func": activity_snomed_mapping,
        "input_model": ActivitySnomedMappingInput,
        "description": "Map an activity name to SNOMED CT concepts via CNM3 + SCT_Node.",
    },
    "entity_attributes": {
        "func": entity_attributes,
        "input_model": EntityAttributesInput,
        "description": (
            "Retrieve attributes for any entity (patient, admission) "
            "from the EntitiesAttributes table."
        ),
    },
}

# Convenience: list of tool names
TOOL_NAMES: list[str] = list(MIMIC_MCP_TOOLS.keys())
