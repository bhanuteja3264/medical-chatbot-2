"""
MIMIC-IV-Ext-CEKG Data Loader.

Provides ``MimicLoader`` — the single entry-point for reading the 25
MIMIC .csv.gz tables with full-table and streaming (chunked) modes.

Design decisions
----------------
* **No extraction** — pandas reads ``.csv.gz`` directly via
  ``compression='gzip'``, keeping disk usage minimal.
* **Streaming** — large tables (EventLog ≈ 21.5 M rows,
  ActivityAttributes ≈ 190 M rows) are loaded in configurable chunks so
  RAM never exceeds one chunk's footprint.
* **Temp-column exclusion** — ``temp_patient_id`` /
  ``temp_encounter_id`` are stripped by default so downstream code never
  accidentally leaks them.
* **Structured logging** — every load / stream call is logged via
  *structlog* with table name, row counts, and elapsed time.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import pandas as pd
import structlog

from data.config import (
    TABLE_PATHS,
    get_table_path,
    validate_paths,
)
from data.schema import CEKG_EXCLUDE_COLS

logger = structlog.get_logger(__name__)

# Tables known to be small enough for a full in-memory load (< 1 M rows).
_SMALL_TABLES: set[str] = {
    "ActivitiesDomain",
    "ICD",
    "SCT_Node",
    "SCT_REL",
    "CNM1",
    "CNM2",
    "CNM3",
    "CNM4_1",
    "CNM4_2",
    "CNM5_Activity_Instance_ID",
    "CNM5_class",
    "ClusterReference1",
}

# Default chunk size for streaming large tables.
DEFAULT_CHUNKSIZE: int = 100_000


class MimicLoader:
    """Lazy, streaming-capable loader for every MIMIC-IV-Ext-CEKG table.

    Usage
    -----
    >>> loader = MimicLoader()
    >>> icd_df = loader.load("ICD")               # small table -> full load
    >>> for chunk in loader.stream("EventLog"):    # big table -> chunked
    ...     process(chunk)
    """

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def __init__(self) -> None:
        """Validate data paths on first use and warn about any missing files."""
        self._cache: dict[str, pd.DataFrame] = {}
        missing = validate_paths()
        if missing:
            for m in missing:
                logger.warning("missing_data_file", path=m)
        else:
            logger.info(
                "mimic_loader_init",
                tables=len(TABLE_PATHS),
                status="all_paths_valid",
            )

    # ------------------------------------------------------------------ #
    # Full load
    # ------------------------------------------------------------------ #
    def load(
        self,
        table: str,
        *,
        exclude_temp_cols: bool = True,
        parse_dates: bool = False,
    ) -> pd.DataFrame:
        """Load an entire MIMIC table into a DataFrame.

        Best for small / medium tables (ICD, SCT_Node, CNMs, Cluster*).
        For tables with millions of rows use :meth:`stream` instead.

        Parameters
        ----------
        table:
            Logical table name as it appears in ``TABLE_PATHS``
            (e.g. ``"ICD"``, ``"EventLog"``).
        exclude_temp_cols:
            If *True* (default), drop ``temp_patient_id`` and
            ``temp_encounter_id`` before returning.
        parse_dates:
            If *True*, attempt to parse the ``Timestamp`` column as
            ``datetime64``.  Only relevant for tables that have one.

        Returns
        -------
        pd.DataFrame
        """
        # -- Return cached copy if available (only for default settings) --
        cache_key = f"{table}:{exclude_temp_cols}:{parse_dates}"
        if cache_key in self._cache:
            logger.debug("load_cache_hit", table=table)
            return self._cache[cache_key].copy()

        path = get_table_path(table)
        t0 = time.perf_counter()
        logger.info("load_start", table=table, path=str(path))

        parse_dates_cols: list[str] | bool = (
            ["Timestamp"] if parse_dates else False
        )

        df: pd.DataFrame = pd.read_csv(
            path,
            compression="gzip",
            parse_dates=parse_dates_cols,
            low_memory=False,
        )

        if exclude_temp_cols:
            cols_to_drop = list(CEKG_EXCLUDE_COLS & set(df.columns))
            if cols_to_drop:
                df.drop(columns=cols_to_drop, inplace=True)

        elapsed = round(time.perf_counter() - t0, 2)
        logger.info(
            "load_done",
            table=table,
            rows=len(df),
            cols=len(df.columns),
            elapsed_s=elapsed,
        )

        # Cache small tables to avoid re-reading CSV/gzip
        if table in _SMALL_TABLES:
            self._cache[cache_key] = df

        return df

    # ------------------------------------------------------------------ #
    # Streaming / chunked load
    # ------------------------------------------------------------------ #
    def stream(
        self,
        table: str,
        *,
        chunksize: int = DEFAULT_CHUNKSIZE,
        exclude_temp_cols: bool = True,
    ) -> Iterator[pd.DataFrame]:
        """Yield DataFrames of *chunksize* rows from a (possibly huge) table.

        Parameters
        ----------
        table:
            Logical table name.
        chunksize:
            Number of rows per chunk.  Default ``100_000``.
        exclude_temp_cols:
            Drop temp columns from every chunk.

        Yields
        ------
        pd.DataFrame
            One chunk at a time.
        """
        path = get_table_path(table)
        logger.info(
            "stream_start",
            table=table,
            chunksize=chunksize,
            path=str(path),
        )
        chunk_idx = 0
        with pd.read_csv(
            path,
            compression="gzip",
            chunksize=chunksize,
            low_memory=False,
        ) as reader:
            for chunk in reader:
                if exclude_temp_cols:
                    cols_to_drop = list(CEKG_EXCLUDE_COLS & set(chunk.columns))
                    if cols_to_drop:
                        chunk.drop(columns=cols_to_drop, inplace=True)
                chunk_idx += 1
                if chunk_idx % 50 == 0:
                    logger.debug(
                        "stream_progress",
                        table=table,
                        chunks=chunk_idx,
                        rows_so_far=chunk_idx * chunksize,
                    )
                yield chunk

        logger.info(
            "stream_done",
            table=table,
            total_chunks=chunk_idx,
            total_rows_approx=chunk_idx * chunksize,
        )

    # ------------------------------------------------------------------ #
    # Convenience: patient events
    # ------------------------------------------------------------------ #
    def load_patient_events(
        self,
        entity1_id: int,
        *,
        chunksize: int = DEFAULT_CHUNKSIZE,
        parse_dates: bool = True,
    ) -> pd.DataFrame:
        """Return all EventLog rows for a given patient (``Entity1_ID``).

        Streams the EventLog internally and filters each chunk so that
        only one patient's data is ever held in memory.

        The result is sorted by ``Timestamp`` ascending.

        Parameters
        ----------
        entity1_id:
            The patient's ``Entity1_ID`` (equivalent to ``subject_id``).
        chunksize:
            Chunk size for internal streaming.
        parse_dates:
            Parse the ``Timestamp`` column. Default *True* so the sort
            reflects chronological order.

        Returns
        -------
        pd.DataFrame
            Filtered and sorted events for the patient.
        """
        logger.info("load_patient_events", entity1_id=entity1_id)
        parts: list[pd.DataFrame] = []
        for chunk in self.stream("EventLog", chunksize=chunksize):
            mask = chunk["Entity1_ID"] == entity1_id
            if mask.any():
                parts.append(chunk.loc[mask])

        if not parts:
            logger.warning("patient_not_found", entity1_id=entity1_id)
            return pd.DataFrame()

        df = pd.concat(parts, ignore_index=True)
        if parse_dates and "Timestamp" in df.columns:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df.sort_values("Timestamp", inplace=True, ignore_index=True)
        logger.info(
            "load_patient_events_done",
            entity1_id=entity1_id,
            rows=len(df),
        )
        return df

    # ------------------------------------------------------------------ #
    # Convenience: admission events
    # ------------------------------------------------------------------ #
    def load_admission_events(
        self,
        hadm_id: int,
        *,
        chunksize: int = DEFAULT_CHUNKSIZE,
        parse_dates: bool = True,
    ) -> pd.DataFrame:
        """Return all EventLog rows for a given admission (``Entity2_ID``).

        Parameters
        ----------
        hadm_id:
            The admission's ``Entity2_ID`` (equivalent to ``hadm_id``).

        Returns
        -------
        pd.DataFrame
            Filtered and sorted events for the admission.
        """
        logger.info("load_admission_events", hadm_id=hadm_id)
        parts: list[pd.DataFrame] = []
        for chunk in self.stream("EventLog", chunksize=chunksize):
            mask = chunk["Entity2_ID"] == hadm_id
            if mask.any():
                parts.append(chunk.loc[mask])

        if not parts:
            logger.warning("admission_not_found", hadm_id=hadm_id)
            return pd.DataFrame()

        df = pd.concat(parts, ignore_index=True)
        if parse_dates and "Timestamp" in df.columns:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df.sort_values("Timestamp", inplace=True, ignore_index=True)
        logger.info(
            "load_admission_events_done",
            hadm_id=hadm_id,
            rows=len(df),
        )
        return df

    # ------------------------------------------------------------------ #
    # Convenience: activity features
    # ------------------------------------------------------------------ #
    def load_activity_features(
        self,
        *,
        activity: str | None = None,
        instance_id: str | None = None,
    ) -> pd.DataFrame:
        """Load CNM5-with-features data, optionally filtered.

        Concatenates all four ``CNM5_with_features_part{1-4}`` files and
        filters by *activity* name or *instance_id* when provided.

        Parameters
        ----------
        activity:
            Filter by ``Activity`` column (case-insensitive substring).
        instance_id:
            Filter by exact ``Activity_Instance_ID``.

        Returns
        -------
        pd.DataFrame
        """
        logger.info(
            "load_activity_features",
            activity=activity,
            instance_id=instance_id,
        )
        parts: list[pd.DataFrame] = []
        for suffix in range(1, 5):
            table = f"CNM5_with_features_part{suffix}"
            for chunk in self.stream(table, chunksize=DEFAULT_CHUNKSIZE):
                if instance_id is not None:
                    chunk = chunk[chunk["Activity_Instance_ID"] == instance_id]
                if activity is not None:
                    chunk = chunk[
                        chunk["Activity"]
                        .str.contains(activity, case=False, na=False)
                    ]
                if not chunk.empty:
                    parts.append(chunk)

        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        logger.info("load_activity_features_done", rows=len(df))
        return df

    # ------------------------------------------------------------------ #
    # Convenience: disorder -> SNOMED mapping
    # ------------------------------------------------------------------ #
    def disorder_to_snomed(self, disorder_id: int) -> pd.DataFrame:
        """Map a disorder ID through CNM1 -> CNM2 -> SCT_Node.

        Returns a DataFrame with columns from all three tables joined.

        Pipeline::

            CNM1  (Disorder_ID -> ICD_Code)
            CNM2  (ICD_Code    -> SCT_ID)
            SCT_Node (SCT_ID   -> descriptions)

        Parameters
        ----------
        disorder_id:
            The ``Disorder_ID`` to look up (FK in ``CNM5_class``).

        Returns
        -------
        pd.DataFrame
            Joined result with ICD codes, SNOMED IDs, and concept
            descriptions.
        """
        logger.info("disorder_to_snomed", disorder_id=disorder_id)

        # Step 1: Disorder_ID -> ICD_Code(s)
        cnm1 = self.load("CNM1")
        icd_matches = cnm1[cnm1["Disorder_ID"] == disorder_id]
        if icd_matches.empty:
            logger.warning("no_icd_for_disorder", disorder_id=disorder_id)
            return pd.DataFrame()

        # Step 2: ICD_Code -> SCT_ID
        cnm2 = self.load("CNM2")
        merged = icd_matches.merge(cnm2, on="ICD_Code", how="inner")
        if merged.empty:
            logger.warning(
                "no_snomed_for_icd",
                disorder_id=disorder_id,
                icd_codes=icd_matches["ICD_Code"].tolist(),
            )
            return merged

        # Step 3: SCT_ID -> full description
        sct = self.load("SCT_Node")
        result = merged.merge(sct, on="SCT_ID", how="left")
        logger.info(
            "disorder_to_snomed_done",
            disorder_id=disorder_id,
            rows=len(result),
        )
        return result

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def available_tables() -> list[str]:
        """Return sorted list of all table names."""
        return sorted(TABLE_PATHS.keys())

    def table_info(self, table: str) -> dict[str, Any]:
        """Return metadata about a table (path, description, file size)."""
        path = get_table_path(table)
        info: dict[str, Any] = {
            "table": table,
            "path": str(path),
            "description": TABLE_PATHS[table]["desc"],
            "exists": path.exists(),
        }
        if path.exists():
            info["size_mb"] = round(path.stat().st_size / (1024 * 1024), 2)
        return info


# ---------------------------------------------------------------------- #
# Quick smoke-test when run directly
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    loader = MimicLoader()

    # Smoke-test: load a small table
    icd = loader.load("ICD")
    print(f"ICD table: {len(icd)} rows x {len(icd.columns)} cols")
    print(icd.head(3).to_string())

    # Smoke-test: stream one chunk of EventLog
    print("\nStreaming EventLog (1 chunk of 1 000 rows):")
    for chunk in loader.stream("EventLog", chunksize=1_000):
        print(f"  chunk shape: {chunk.shape}")
        break
