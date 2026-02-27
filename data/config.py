"""
MIMIC-IV-Ext-CEKG path resolver and data configuration.

Resolves paths for all 25 MIMIC .csv.gz files and validates their existence.
All files are read directly as .csv.gz (no extraction needed).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------
MIMIC_ROOT: Path = Path(os.getenv(
    "MIMIC_DATA_ROOT",
    r"D:\Medical Project\MyDownloads\physionet.org\MIMIC-IV-Ext-CEKG",
))

CDM_ROOT: Path = Path(os.getenv(
    "CDM_DATA_ROOT",
    r"D:\Medical Project\MyDownloads\mimic-iv-ext-clinical-decision-making"
    r"\mimic-iv-ext-clinical-decision-making-a-mimic-iv-derived-dataset-for"
    r"-evaluation-of-large-language-models-on-the-task-of-clinical-decision"
    r"-making-for-abdominal-pathologies-1.1",
))

CHROMA_DIR: Path = Path(os.getenv(
    "CHROMA_PERSIST_DIR",
    r"D:\Medical Project\MyDownloads\physionet.org\chroma_index",
))

LLAMA_DIR: Path = Path(os.getenv(
    "LLAMA_INDEX_STORAGE_DIR",
    r"D:\Medical Project\MyDownloads\physionet.org\llama_index_storage",
))

# ---------------------------------------------------------------------------
# Columns to exclude from all tables (per CEKG data description)
# ---------------------------------------------------------------------------
CEKG_EXCLUDE_COLS: set[str] = {"temp_patient_id", "temp_encounter_id"}

# ---------------------------------------------------------------------------
# MIMIC-IV-Ext-CEKG table paths (25 .csv.gz files)
# Keys are logical table names, values are (filename, description)
# ---------------------------------------------------------------------------
TABLE_PATHS: dict[str, dict[str, str | Path]] = {
    # B — Event Log
    "EventLog": {
        "file": MIMIC_ROOT / "B_EventLog.csv.gz",
        "desc": "Core event log with all clinical events, timestamps, and entity references",
    },
    # C — Entities Attributes
    "EntitiesAttributes": {
        "file": MIMIC_ROOT / "C_EntitiesAttributes.csv.gz",
        "desc": "Attributes for entities (patients, admissions, etc.)",
    },
    # D — Entities Attribute Relations
    "EntitiesAttributeRel": {
        "file": MIMIC_ROOT / "D_EntitiesAttributeRel.csv.gz",
        "desc": "Relationships between entity pairs",
    },
    # E — Activity Attributes
    "ActivityAttributes": {
        "file": MIMIC_ROOT / "E_ActivityAttributes.csv.gz",
        "desc": "Attributes for clinical activities (labs, vitals, meds, etc.)",
    },
    # F — Activities Domain
    "ActivitiesDomain": {
        "file": MIMIC_ROOT / "F_ActivitiesDomain.csv.gz",
        "desc": "Domain classification of activities",
    },
    # G — ICD Codes
    "ICD": {
        "file": MIMIC_ROOT / "G_ICD.csv.gz",
        "desc": "ICD-9 and ICD-10 diagnosis/procedure codes with titles",
    },
    # H — SNOMED CT Nodes
    "SCT_Node": {
        "file": MIMIC_ROOT / "H_SCT_Node.csv.gz",
        "desc": "SNOMED-CT concept nodes with descriptions and hierarchy levels",
    },
    # H — SNOMED CT Relations
    "SCT_REL": {
        "file": MIMIC_ROOT / "H_SCT_REL.csv.gz",
        "desc": "SNOMED-CT concept relationships (is-a hierarchy)",
    },
    # I — CNM1: Disorder → ICD mapping
    "CNM1": {
        "file": MIMIC_ROOT / "I_CNM1.csv.gz",
        "desc": "Concept Normalization Map 1: Disorder_ID → ICD_Code",
    },
    # J — CNM2: ICD → SNOMED mapping
    "CNM2": {
        "file": MIMIC_ROOT / "J_CNM2.csv.gz",
        "desc": "Concept Normalization Map 2: ICD_Code → SCT_ID",
    },
    # K — CNM3: Activity → SNOMED mapping
    "CNM3": {
        "file": MIMIC_ROOT / "K_CNM3.csv.gz",
        "desc": "Concept Normalization Map 3: Activity → SCT_ID/SCT_Code",
    },
    # L — CNM4_1: Activity → Domain mapping
    "CNM4_1": {
        "file": MIMIC_ROOT / "L_CNM4_1.csv.gz",
        "desc": "Concept Normalization Map 4.1: Activity → Activity_Domain",
    },
    # L — CNM4_2: Domain → SNOMED mapping
    "CNM4_2": {
        "file": MIMIC_ROOT / "L_CNM4_2.csv.gz",
        "desc": "Concept Normalization Map 4.2: Activity_Domain → SCT_ID/SCT_Code",
    },
    # M — CNM5: Activity Instance ID
    "CNM5_Activity_Instance_ID": {
        "file": MIMIC_ROOT / "M_CNM5_Activity_Instance_ID.csv.gz",
        "desc": "Unique activity instance identifiers",
    },
    # M — CNM5: Activity Instance with class (3 parts)
    "CNM5_with_class_part1": {
        "file": MIMIC_ROOT / "M_CNM5_Activity_Instance_ID_with_class_part1.csv.gz",
        "desc": "Activity instances with disorder class labels (part 1/3)",
    },
    "CNM5_with_class_part2": {
        "file": MIMIC_ROOT / "M_CNM5_Activity_Instance_ID_with_class_part2.csv.gz",
        "desc": "Activity instances with disorder class labels (part 2/3)",
    },
    "CNM5_with_class_part3": {
        "file": MIMIC_ROOT / "M_CNM5_Activity_Instance_ID_with_class_part3.csv.gz",
        "desc": "Activity instances with disorder class labels (part 3/3)",
    },
    # M — CNM5: Activity Instance with features (4 parts)
    "CNM5_with_features_part1": {
        "file": MIMIC_ROOT / "M_CNM5_Activity_Instance_ID_with_features_part1.csv.gz",
        "desc": "Activity instances with clinical features (part 1/4)",
    },
    "CNM5_with_features_part2": {
        "file": MIMIC_ROOT / "M_CNM5_Activity_Instance_ID_with_features_part2.csv.gz",
        "desc": "Activity instances with clinical features (part 2/4)",
    },
    "CNM5_with_features_part3": {
        "file": MIMIC_ROOT / "M_CNM5_Activity_Instance_ID_with_features_part3.csv.gz",
        "desc": "Activity instances with clinical features (part 3/4)",
    },
    "CNM5_with_features_part4": {
        "file": MIMIC_ROOT / "M_CNM5_Activity_Instance_ID_with_features_part4.csv.gz",
        "desc": "Activity instances with clinical features (part 4/4)",
    },
    # M — CNM5 class lookup
    "CNM5_class": {
        "file": MIMIC_ROOT / "M_CNM5_class.csv.gz",
        "desc": "Disorder class lookup table (Disorder_Name → Disorder_ID)",
    },
    # N — Cluster References
    "ClusterReference1": {
        "file": MIMIC_ROOT / "N_ClusterReference1.csv.gz",
        "desc": "Patient-level cluster reference (demographics, morbidity count)",
    },
    "ClusterReference2": {
        "file": MIMIC_ROOT / "N_ClusterReference2.csv.gz",
        "desc": "Encounter-level cluster reference (ICD-10 codes per admission)",
    },
}

# ---------------------------------------------------------------------------
# Clinical Decision Making dataset paths
# ---------------------------------------------------------------------------
CDM_FILES: dict[str, Path] = {
    "discharge_diagnosis": CDM_ROOT / "discharge_diagnosis.csv",
    "discharge_procedures": CDM_ROOT / "discharge_procedures.csv",
    "history_of_present_illness": CDM_ROOT / "history_of_present_illness.csv",
    "icd_diagnosis": CDM_ROOT / "icd_diagnosis.csv",
    "icd_procedures": CDM_ROOT / "icd_procedures.csv",
    "laboratory_tests": CDM_ROOT / "laboratory_tests.csv",
    "lab_test_mapping": CDM_ROOT / "lab_test_mapping.csv",
    "microbiology": CDM_ROOT / "microbiology.csv",
    "pathology_ids": CDM_ROOT / "pathology_ids.json",
    "physical_examination": CDM_ROOT / "physical_examination.csv",
    "radiology_reports": CDM_ROOT / "radiology_reports.csv",
}


def validate_paths() -> list[str]:
    """
    Validate that all expected data files exist on disk.

    Returns:
        List of missing file paths (empty list = all files found).
    """
    missing: list[str] = []

    # Check MIMIC-IV-Ext-CEKG tables
    for table_name, info in TABLE_PATHS.items():
        file_path = Path(info["file"])
        if not file_path.exists():
            missing.append(f"[CEKG] {table_name}: {file_path}")

    # Check Clinical Decision Making files
    for name, file_path in CDM_FILES.items():
        if not file_path.exists():
            missing.append(f"[CDM] {name}: {file_path}")

    return missing


def get_table_path(table_name: str) -> Path:
    """
    Get the file path for a MIMIC-IV-Ext-CEKG table.

    Args:
        table_name: Logical table name (e.g., 'EventLog', 'ICD', 'CNM1').

    Returns:
        Path to the .csv.gz file.

    Raises:
        KeyError: If table_name is not recognized.
    """
    if table_name not in TABLE_PATHS:
        available = ", ".join(sorted(TABLE_PATHS.keys()))
        raise KeyError(f"Unknown table '{table_name}'. Available: {available}")
    return Path(TABLE_PATHS[table_name]["file"])


def get_table_description(table_name: str) -> str:
    """Get the description for a MIMIC-IV-Ext-CEKG table."""
    if table_name not in TABLE_PATHS:
        raise KeyError(f"Unknown table '{table_name}'.")
    return str(TABLE_PATHS[table_name]["desc"])


def list_tables() -> dict[str, str]:
    """Return a dict of {table_name: description} for all CEKG tables."""
    return {name: str(info["desc"]) for name, info in TABLE_PATHS.items()}


if __name__ == "__main__":
    # Quick validation when run directly
    missing = validate_paths()
    if missing:
        print(f"⚠ {len(missing)} missing file(s):")
        for m in missing:
            print(f"  - {m}")
    else:
        print(f"✓ All {len(TABLE_PATHS)} CEKG tables + {len(CDM_FILES)} CDM files found.")
    print(f"\nMIMIC root: {MIMIC_ROOT}")
    print(f"CDM root:   {CDM_ROOT}")
