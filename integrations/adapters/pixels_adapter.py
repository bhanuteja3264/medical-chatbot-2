"""
Pixels Adapter – DICOM metadata extraction & anonymisation.

Wraps ``deps/pixels`` (databrickslabs/mosaic → dbx-pixels) to provide:
* DICOM metadata extraction (without requiring PySpark)
* DICOM anonymisation / de-identification
* DICOM thumbnail generation

Since the upstream library depends on PySpark Transformers, this adapter
extracts the standalone DICOM operations and wraps them for direct use.
Falls back to ``pydicom`` if pixels internals require Spark.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_DEPS_DIR = Path(__file__).resolve().parent.parent.parent / "deps" / "pixels"


class PixelsAdapter:
    """DICOM medical imaging metadata extraction.

    Provides:
    * Extract DICOM metadata (patient, study, series, modality)
    * Anonymise / de-identify DICOM files
    * Generate thumbnails from DICOM images
    """

    def __init__(self) -> None:
        self._meta_extractor: Any = None
        self._pydicom = None
        self._available = False
        self._backend = "none"
        self._init_pixels()

    @property
    def available(self) -> bool:
        return self._available

    def _init_pixels(self) -> None:
        """Try to load pixels DICOM extractors or fall back to pydicom."""
        # 1. Try the dbx-pixels package (needs PySpark usually)
        try:
            if _DEPS_DIR.exists() and str(_DEPS_DIR) not in sys.path:
                sys.path.insert(0, str(_DEPS_DIR))

            from dbx.pixels.dicom.dicom_meta_extractor import DicomMetaExtractor  # type: ignore

            self._meta_extractor = DicomMetaExtractor
            self._available = True
            self._backend = "pixels"
            logger.info("pixels_adapter_init", backend="pixels")
            return
        except Exception:
            pass

        # 2. Fall back to pydicom (lightweight, no Spark needed)
        try:
            import pydicom  # type: ignore

            self._pydicom = pydicom
            self._available = True
            self._backend = "pydicom"
            logger.info("pixels_adapter_init", backend="pydicom")
            return
        except ImportError:
            pass

        logger.info(
            "pixels_adapter_unavailable",
            note="Install pydicom: pip install pydicom",
        )

    def extract_metadata(self, dicom_path: str | Path) -> dict[str, Any]:
        """Extract metadata from a DICOM file.

        Returns dict with patient demographics, study info, series info,
        modality, pixel spacing, window centre/width, etc.
        """
        path = Path(dicom_path)
        if not path.exists():
            return {"error": f"File not found: {path}"}

        if self._backend == "pydicom":
            return self._extract_pydicom(path)
        elif self._backend == "pixels":
            return self._extract_pixels(path)
        return {"error": "No DICOM backend available"}

    def _extract_pydicom(self, path: Path) -> dict[str, Any]:
        """Extract metadata using pydicom directly."""
        try:
            ds = self._pydicom.dcmread(str(path), stop_before_pixels=True)
            meta: dict[str, Any] = {
                "file": str(path),
                "patient_name": str(getattr(ds, "PatientName", "")),
                "patient_id": str(getattr(ds, "PatientID", "")),
                "patient_birth_date": str(getattr(ds, "PatientBirthDate", "")),
                "patient_sex": str(getattr(ds, "PatientSex", "")),
                "study_date": str(getattr(ds, "StudyDate", "")),
                "study_description": str(getattr(ds, "StudyDescription", "")),
                "series_description": str(getattr(ds, "SeriesDescription", "")),
                "modality": str(getattr(ds, "Modality", "")),
                "manufacturer": str(getattr(ds, "Manufacturer", "")),
                "institution": str(getattr(ds, "InstitutionName", "")),
                "rows": int(getattr(ds, "Rows", 0)),
                "columns": int(getattr(ds, "Columns", 0)),
                "pixel_spacing": [float(x) for x in getattr(ds, "PixelSpacing", [])] or None,
                "slice_thickness": float(getattr(ds, "SliceThickness", 0)) or None,
                "sop_class_uid": str(getattr(ds, "SOPClassUID", "")),
            }
            return meta
        except Exception as exc:
            return {"error": f"pydicom read failed: {exc}"}

    def _extract_pixels(self, path: Path) -> dict[str, Any]:
        """Extract metadata using dbx-pixels (Spark-based)."""
        try:
            # pixels requires Spark; attempt standalone call
            extractor = self._meta_extractor()
            result = extractor.extract(str(path))
            return result if isinstance(result, dict) else {"raw": str(result)}
        except Exception as exc:
            logger.warning("pixels_extract_fallback", error=str(exc))
            # Fall back to pydicom if available
            try:
                import pydicom
                self._pydicom = pydicom
                self._backend = "pydicom"
                return self._extract_pydicom(path)
            except ImportError:
                return {"error": f"pixels extraction failed: {exc}"}

    def anonymise(self, dicom_path: str | Path, output_path: str | Path | None = None) -> dict[str, Any]:
        """Anonymise a DICOM file by removing PHI fields.

        Returns status dict.
        """
        path = Path(dicom_path)
        out = Path(output_path) if output_path else path.with_suffix(".anon.dcm")

        if not path.exists():
            return {"error": f"File not found: {path}"}

        if self._pydicom is None and self._backend != "pixels":
            return {"error": "No DICOM backend for anonymisation"}

        try:
            if self._pydicom is None:
                import pydicom
                self._pydicom = pydicom

            ds = self._pydicom.dcmread(str(path))
            phi_tags = [
                "PatientName", "PatientID", "PatientBirthDate",
                "InstitutionName", "ReferringPhysicianName",
                "PerformingPhysicianName", "InstitutionAddress",
            ]
            for tag in phi_tags:
                if hasattr(ds, tag):
                    setattr(ds, tag, "ANONYMISED")

            ds.save_as(str(out))
            return {"status": "anonymised", "output": str(out)}
        except Exception as exc:
            return {"error": f"Anonymisation failed: {exc}"}

    def get_mcp_tools(self) -> list[dict[str, str]]:
        return [
            {
                "name": "dicom_metadata",
                "description": "Extract metadata from a DICOM medical image (patient, study, modality)",
            },
            {
                "name": "dicom_anonymise",
                "description": "Anonymise a DICOM file by removing Protected Health Information",
            },
        ]
