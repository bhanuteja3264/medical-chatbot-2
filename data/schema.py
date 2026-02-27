"""
Pydantic v2 schemas for all MIMIC-IV-Ext-CEKG tables.

Each model matches the actual CSV column names exactly.
Fields with temp_patient_id / temp_encounter_id are deliberately excluded
from validation (they exist in the CSV but are filtered out during loading).

Column definitions sourced from the MIMIC-IV-Ext-CEKG Data Description
and verified against the actual .csv.gz files.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


# ──────────────────────────────────────────────────────────────────────
# Columns to always exclude when loading tables
# ──────────────────────────────────────────────────────────────────────
CEKG_EXCLUDE_COLS: set[str] = {"temp_patient_id", "temp_encounter_id"}


# ──────────────────────────────────────────────────────────────────────
# B — Event Log
# ──────────────────────────────────────────────────────────────────────
class EventLogRow(BaseModel):
    """One row from B_EventLog.csv.gz — core clinical event."""

    model_config = ConfigDict(from_attributes=True)

    Event_ID: str
    Timestamp: str                    # ISO timestamp string
    Activity: str                     # Clinical activity name
    Activity_Synonym: str             # Standardized synonym
    Activity_Attributes_ID: str       # FK → ActivityAttributes
    Activity_Instance_ID: str         # FK → CNM5
    Entity1_origin: str               # Always 'Patients'
    Entity1_ID: int                   # subject_id
    Entity2_origin: str               # 'Admission'
    Entity2_ID: int | None = None     # hadm_id (null for outpatient)
    Entity3_origin: float | None = None  # 'Outpatient' or NaN
    Entity3_ID: float | None = None   # null for admissions
    Entity4_origin: str               # 'Admission_Sequence'
    Entity4_ID: int | None = None     # 1-238 (null for outpatient)
    Entity5_origin: float | None = None  # 'Outpatient_Sequence' or NaN
    Entity5_ID: float | None = None   # 1-114 (null for admissions)


# ──────────────────────────────────────────────────────────────────────
# C — Entities Attributes
# ──────────────────────────────────────────────────────────────────────
class EntitiesAttributesRow(BaseModel):
    """One row from C_EntitiesAttributes.csv.gz."""

    model_config = ConfigDict(from_attributes=True)

    Origin: str          # Entity origin (e.g., 'Patients', 'Admission')
    ID: int              # Entity ID (subject_id or hadm_id)
    Name: str            # Attribute name
    Value: str           # Attribute value
    Category: str        # Attribute category


# ──────────────────────────────────────────────────────────────────────
# D — Entities Attribute Relations
# ──────────────────────────────────────────────────────────────────────
class EntitiesAttributeRelRow(BaseModel):
    """One row from D_EntitiesAttributeRel.csv.gz."""

    model_config = ConfigDict(from_attributes=True)

    Origin1: str         # First entity origin
    ID1: int             # First entity ID
    Origin2: str         # Second entity origin
    ID2: int             # Second entity ID


# ──────────────────────────────────────────────────────────────────────
# E — Activity Attributes
# ──────────────────────────────────────────────────────────────────────
class ActivityAttributesRow(BaseModel):
    """One row from E_ActivityAttributes.csv.gz."""

    model_config = ConfigDict(from_attributes=True)

    Activity_Attributes_ID: str       # Unique attribute ID
    Activity: str                     # Activity name
    Activity_Synonym: str             # Standardized synonym
    Activity_Attribute: str           # Attribute name (e.g., 'charttime')
    Activity_Attribute_Value: str     # Attribute value


# ──────────────────────────────────────────────────────────────────────
# F — Activities Domain
# ──────────────────────────────────────────────────────────────────────
class ActivitiesDomainRow(BaseModel):
    """One row from F_ActivitiesDomain.csv.gz."""

    model_config = ConfigDict(from_attributes=True)

    Activity_Domain: str              # Domain name (e.g., 'Laboratory', 'Medication')


# ──────────────────────────────────────────────────────────────────────
# G — ICD Codes
# ──────────────────────────────────────────────────────────────────────
class ICDRow(BaseModel):
    """One row from G_ICD.csv.gz — ICD-9/ICD-10 code reference."""

    model_config = ConfigDict(from_attributes=True)

    ICD_Origin: str          # 'diagnoses_icd' or 'procedures_icd'
    ICD_Code: str            # The ICD code
    ICD_Version: int         # 9 or 10
    ICD_Code_Title: str      # Human-readable title


# ──────────────────────────────────────────────────────────────────────
# H — SNOMED CT Nodes
# ──────────────────────────────────────────────────────────────────────
class SCTNodeRow(BaseModel):
    """One row from H_SCT_Node.csv.gz — SNOMED-CT concept node."""

    model_config = ConfigDict(from_attributes=True)

    SCT_ID: int                  # Unique SNOMED concept ID
    SCT_Code: str                # SNOMED code string
    SCT_DescriptionA_Type1: str  # Primary description
    SCT_DescriptionA_Type2: str  # Secondary description
    SCT_DescriptionB: str | None = None  # Optional tertiary description
    SCT_Semantic_Tags: str       # Semantic tag (e.g., 'disorder', 'procedure')
    SCT_Type: str                # 'root' | 'top-level concept' | 'concept'
    SCT_Level: int               # Hierarchy level (0 = root)


# ──────────────────────────────────────────────────────────────────────
# H — SNOMED CT Relations
# ──────────────────────────────────────────────────────────────────────
class SCTRelRow(BaseModel):
    """One row from H_SCT_REL.csv.gz — SNOMED-CT relationship."""

    model_config = ConfigDict(from_attributes=True)

    SCT_ID_1: int            # Parent concept ID
    SCT_Code_1: str          # Parent concept code
    SCT_ID_2: int            # Child concept ID
    SCT_Code_2: str          # Child concept code


# ──────────────────────────────────────────────────────────────────────
# I — CNM1: Disorder → ICD
# ──────────────────────────────────────────────────────────────────────
class CNM1Row(BaseModel):
    """One row from I_CNM1.csv.gz — Disorder to ICD mapping."""

    model_config = ConfigDict(from_attributes=True)

    Disorder_ID: int         # FK → CNM5_class.Disorder_ID
    ICD_Code: str            # FK → ICD.ICD_Code


# ──────────────────────────────────────────────────────────────────────
# J — CNM2: ICD → SNOMED
# ──────────────────────────────────────────────────────────────────────
class CNM2Row(BaseModel):
    """One row from J_CNM2.csv.gz — ICD to SNOMED mapping."""

    model_config = ConfigDict(from_attributes=True)

    ICD_Code: str            # FK → ICD.ICD_Code
    SCT_ID: int              # FK → SCT_Node.SCT_ID


# ──────────────────────────────────────────────────────────────────────
# K — CNM3: Activity → SNOMED
# ──────────────────────────────────────────────────────────────────────
class CNM3Row(BaseModel):
    """One row from K_CNM3.csv.gz — Activity to SNOMED mapping."""

    model_config = ConfigDict(from_attributes=True)

    Activity: str            # Activity name
    Activity_Synonym: str    # Standardized synonym
    SCT_ID: int              # FK → SCT_Node.SCT_ID
    SCT_Code: str            # SNOMED code string


# ──────────────────────────────────────────────────────────────────────
# L — CNM4_1: Activity → Domain
# ──────────────────────────────────────────────────────────────────────
class CNM4_1Row(BaseModel):
    """One row from L_CNM4_1.csv.gz — Activity to Domain mapping."""

    model_config = ConfigDict(from_attributes=True)

    Activity: str            # Activity name
    Activity_Synonym: str    # Standardized synonym
    Activity_Domain: str     # FK → ActivitiesDomain


# ──────────────────────────────────────────────────────────────────────
# L — CNM4_2: Domain → SNOMED
# ──────────────────────────────────────────────────────────────────────
class CNM4_2Row(BaseModel):
    """One row from L_CNM4_2.csv.gz — Domain to SNOMED mapping."""

    model_config = ConfigDict(from_attributes=True)

    Activity_Domain: str     # FK → ActivitiesDomain
    SCT_ID: int              # FK → SCT_Node.SCT_ID
    SCT_Code: str            # SNOMED code string


# ──────────────────────────────────────────────────────────────────────
# M — CNM5: Activity Instance ID
# ──────────────────────────────────────────────────────────────────────
class CNM5ActivityInstanceIDRow(BaseModel):
    """One row from M_CNM5_Activity_Instance_ID.csv.gz."""

    model_config = ConfigDict(from_attributes=True)

    Activity_Instance_ID: str  # Unique activity instance identifier


# ──────────────────────────────────────────────────────────────────────
# M — CNM5: Activity Instance with Class (parts 1-3)
# ──────────────────────────────────────────────────────────────────────
class CNM5WithClassRow(BaseModel):
    """One row from M_CNM5_Activity_Instance_ID_with_class_partN.csv.gz."""

    model_config = ConfigDict(from_attributes=True)

    Activity_Instance_ID: str       # FK → CNM5_Activity_Instance_ID
    Disorders_Name: str             # Disorder classification label


# ──────────────────────────────────────────────────────────────────────
# M — CNM5: Activity Instance with Features (parts 1-4)
# ──────────────────────────────────────────────────────────────────────
class CNM5WithFeaturesRow(BaseModel):
    """One row from M_CNM5_Activity_Instance_ID_with_features_partN.csv.gz."""

    model_config = ConfigDict(from_attributes=True)

    Activity_Instance_ID: str       # FK → CNM5_Activity_Instance_ID
    Activity: str                   # Activity name
    Activity_Synonym: str           # Standardized synonym
    Activity_Attribute: str         # Attribute name
    Activity_Attribute_Value: str   # Attribute value
    Timestamp: str                  # Timestamp of the activity


# ──────────────────────────────────────────────────────────────────────
# M — CNM5 Class Lookup
# ──────────────────────────────────────────────────────────────────────
class CNM5ClassRow(BaseModel):
    """One row from M_CNM5_class.csv.gz — disorder class lookup."""

    model_config = ConfigDict(from_attributes=True)

    Disorder_Name: str       # Disorder name
    Disorder_ID: int         # Unique disorder identifier


# ──────────────────────────────────────────────────────────────────────
# N — Cluster Reference 1 (Patient-level)
# ──────────────────────────────────────────────────────────────────────
class ClusterReference1Row(BaseModel):
    """One row from N_ClusterReference1.csv.gz — patient demographics."""

    model_config = ConfigDict(from_attributes=True)

    # Note: temp_patient_id is present in CSV but excluded during loading.
    # These fields are from the non-excluded columns:
    Morbid_num: int          # Number of morbidities
    Admission_num: int       # Number of admissions
    gender: str              # Patient gender
    anchor_age: int          # Anchor age
    dod: str | None = None   # Date of death (null if alive)


# ──────────────────────────────────────────────────────────────────────
# N — Cluster Reference 2 (Encounter-level)
# ──────────────────────────────────────────────────────────────────────
class ClusterReference2Row(BaseModel):
    """One row from N_ClusterReference2.csv.gz — encounter ICD codes."""

    model_config = ConfigDict(from_attributes=True)

    # Note: temp_patient_id & temp_encounter_id excluded during loading.
    ICD10_Code: str              # ICD-10 code
    ICD10_Code_Root: str         # Root ICD-10 code (3-char)
    ICD10_Code_title: str        # ICD-10 title
    ICD10_Code_Root_title: str   # Root code title
    Morbid_num: int              # Number of morbidities
    Admission_num: int           # Number of admissions


# ──────────────────────────────────────────────────────────────────────
# Schema registry — maps table names to their Pydantic model
# ──────────────────────────────────────────────────────────────────────
SCHEMA_REGISTRY: dict[str, type[BaseModel]] = {
    "EventLog": EventLogRow,
    "EntitiesAttributes": EntitiesAttributesRow,
    "EntitiesAttributeRel": EntitiesAttributeRelRow,
    "ActivityAttributes": ActivityAttributesRow,
    "ActivitiesDomain": ActivitiesDomainRow,
    "ICD": ICDRow,
    "SCT_Node": SCTNodeRow,
    "SCT_REL": SCTRelRow,
    "CNM1": CNM1Row,
    "CNM2": CNM2Row,
    "CNM3": CNM3Row,
    "CNM4_1": CNM4_1Row,
    "CNM4_2": CNM4_2Row,
    "CNM5_Activity_Instance_ID": CNM5ActivityInstanceIDRow,
    "CNM5_with_class_part1": CNM5WithClassRow,
    "CNM5_with_class_part2": CNM5WithClassRow,
    "CNM5_with_class_part3": CNM5WithClassRow,
    "CNM5_with_features_part1": CNM5WithFeaturesRow,
    "CNM5_with_features_part2": CNM5WithFeaturesRow,
    "CNM5_with_features_part3": CNM5WithFeaturesRow,
    "CNM5_with_features_part4": CNM5WithFeaturesRow,
    "CNM5_class": CNM5ClassRow,
    "ClusterReference1": ClusterReference1Row,
    "ClusterReference2": ClusterReference2Row,
}
