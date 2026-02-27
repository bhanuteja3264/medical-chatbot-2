"""
Wearable Sensor Processor – HRV and EDA signal analysis.

Capabilities:

* **HRV (Heart Rate Variability)** analysis from RR-interval data:
  - Time-domain: SDNN, RMSSD, pNN50, mean HR
  - Frequency-domain: LF/HF ratio (placeholder for full spectral)
  - Clinical interpretation of autonomic nervous system balance

* **EDA (Electrodermal Activity)** analysis:
  - Skin conductance level (SCL) tonic component
  - Skin conductance response (SCR) phasic peaks
  - Stress index estimation

* **Trend detection**: identifies behavioral patterns over
  multi-day wearable data (sleep, stress, activity).

Data format: accepts CSV, JSON arrays, or dict-based time-series.

References:
    Shaffer & Ginsberg (2017) — HRV metrics overview
    Boucsein (2012) — Electrodermal Activity
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class HRVResult:
    """Heart Rate Variability analysis result."""

    mean_hr_bpm: float = 0.0
    sdnn_ms: float = 0.0           # Standard deviation of NN intervals
    rmssd_ms: float = 0.0          # Root mean square of successive differences
    pnn50_pct: float = 0.0         # % of successive differences > 50ms
    lf_hf_ratio: float | None = None  # Low-freq / High-freq power ratio
    total_beats: int = 0
    duration_seconds: float = 0.0
    interpretation: str = ""
    risk_flags: list[str] = field(default_factory=list)


@dataclass
class EDAResult:
    """Electrodermal Activity analysis result."""

    mean_scl_us: float = 0.0       # Mean skin conductance level (microsiemens)
    scl_std: float = 0.0           # SCL standard deviation
    scr_count: int = 0             # Number of phasic peaks (skin conductance responses)
    scr_amplitude_mean: float = 0.0
    stress_index: float = 0.0     # Normalized 0-1 stress estimate
    duration_seconds: float = 0.0
    interpretation: str = ""
    risk_flags: list[str] = field(default_factory=list)


@dataclass
class WearableTrend:
    """Multi-day behavioral trend summary."""

    metric: str                    # 'hrv', 'eda', 'heart_rate', etc.
    period_days: int = 7
    trend_direction: str = "stable"  # 'improving', 'declining', 'stable'
    slope: float = 0.0
    mean_value: float = 0.0
    std_value: float = 0.0
    anomaly_days: list[int] = field(default_factory=list)  # 0-indexed day numbers
    summary: str = ""


# ---------------------------------------------------------------------------
# Wearable Sensor Processor
# ---------------------------------------------------------------------------


class WearableSensorProcessor:
    """Process HRV and EDA wearable sensor data for clinical insights."""

    def __init__(self) -> None:
        logger.info("wearable_sensor_processor_init")

    # =====================================================================
    # HRV Analysis
    # =====================================================================

    def analyze_hrv(
        self,
        rr_intervals_ms: Sequence[float],
        *,
        sample_rate_hz: float | None = None,
    ) -> HRVResult:
        """Analyze heart rate variability from RR intervals.

        Parameters
        ----------
        rr_intervals_ms:
            List of RR intervals in milliseconds (e.g., [800, 750, 820, ...]).
            Can also be read from CSV/JSON via ``load_hrv_data()``.
        sample_rate_hz:
            If provided, used to compute duration. Otherwise estimated
            from cumulative RR intervals.

        Returns
        -------
        HRVResult
            Time-domain HRV metrics with clinical interpretation.
        """
        if len(rr_intervals_ms) < 10:
            return HRVResult(
                interpretation="Insufficient data — need at least 10 RR intervals.",
                risk_flags=["insufficient_data"],
            )

        rr = list(rr_intervals_ms)
        n = len(rr)
        duration_s = sum(rr) / 1000.0

        # --- Time-domain metrics ---
        mean_rr = statistics.mean(rr)
        mean_hr = 60000.0 / mean_rr if mean_rr > 0 else 0

        # SDNN: standard deviation of all NN intervals
        sdnn = statistics.stdev(rr) if n > 1 else 0.0

        # RMSSD: root mean square of successive differences
        successive_diffs = [rr[i + 1] - rr[i] for i in range(n - 1)]
        rmssd = math.sqrt(
            sum(d ** 2 for d in successive_diffs) / len(successive_diffs)
        ) if successive_diffs else 0.0

        # pNN50: % of successive differences > 50ms
        nn50_count = sum(1 for d in successive_diffs if abs(d) > 50)
        pnn50 = (nn50_count / len(successive_diffs)) * 100 if successive_diffs else 0.0

        # --- LF/HF ratio approximation (simplified) ---
        # Full spectral analysis requires scipy.signal — use simplified ratio
        lf_hf = self._estimate_lf_hf_ratio(rr) if n >= 120 else None

        # --- Clinical interpretation ---
        interpretation, risk_flags = self._interpret_hrv(
            mean_hr, sdnn, rmssd, pnn50, lf_hf
        )

        result = HRVResult(
            mean_hr_bpm=round(mean_hr, 1),
            sdnn_ms=round(sdnn, 2),
            rmssd_ms=round(rmssd, 2),
            pnn50_pct=round(pnn50, 2),
            lf_hf_ratio=round(lf_hf, 3) if lf_hf is not None else None,
            total_beats=n,
            duration_seconds=round(duration_s, 1),
            interpretation=interpretation,
            risk_flags=risk_flags,
        )

        logger.info(
            "hrv_analysis_done",
            beats=n,
            mean_hr=result.mean_hr_bpm,
            sdnn=result.sdnn_ms,
            rmssd=result.rmssd_ms,
        )
        return result

    def _estimate_lf_hf_ratio(self, rr: list[float]) -> float:
        """Simplified LF/HF estimation using variance of short vs long windows.

        True spectral analysis requires FFT / Welch PSD. This is a
        practical approximation for real-time wearable data.
        """
        # Short-term variability (proxy for HF: parasympathetic)
        short_diffs = [abs(rr[i + 1] - rr[i]) for i in range(len(rr) - 1)]
        hf_proxy = statistics.variance(short_diffs) if len(short_diffs) > 1 else 1.0

        # Longer-term variability (proxy for LF: sympathetic + parasympathetic)
        window = min(30, len(rr) // 4)
        if window < 2:
            return 1.0
        window_means = []
        for i in range(0, len(rr) - window, window):
            window_means.append(statistics.mean(rr[i:i + window]))
        lf_proxy = statistics.variance(window_means) if len(window_means) > 1 else 1.0

        return lf_proxy / hf_proxy if hf_proxy > 0 else 1.0

    def _interpret_hrv(
        self,
        mean_hr: float,
        sdnn: float,
        rmssd: float,
        pnn50: float,
        lf_hf: float | None,
    ) -> tuple[str, list[str]]:
        """Generate clinical interpretation of HRV metrics."""
        parts: list[str] = []
        flags: list[str] = []

        # Heart rate assessment
        if mean_hr < 50:
            parts.append(f"Bradycardia detected (mean HR: {mean_hr:.0f} bpm).")
            flags.append("bradycardia")
        elif mean_hr > 100:
            parts.append(f"Tachycardia detected (mean HR: {mean_hr:.0f} bpm).")
            flags.append("tachycardia")
        else:
            parts.append(f"Heart rate within normal range ({mean_hr:.0f} bpm).")

        # SDNN interpretation (overall HRV)
        if sdnn < 50:
            parts.append(f"Low SDNN ({sdnn:.1f} ms) indicates reduced overall HRV — associated with increased cardiovascular risk.")
            flags.append("low_sdnn")
        elif sdnn > 100:
            parts.append(f"High SDNN ({sdnn:.1f} ms) — good overall heart rate variability.")
        else:
            parts.append(f"SDNN ({sdnn:.1f} ms) within normal range.")

        # RMSSD interpretation (parasympathetic activity)
        if rmssd < 20:
            parts.append(f"Low RMSSD ({rmssd:.1f} ms) suggests reduced parasympathetic tone.")
            flags.append("low_parasympathetic")
        elif rmssd > 50:
            parts.append(f"RMSSD ({rmssd:.1f} ms) indicates healthy parasympathetic activity.")

        # pNN50
        if pnn50 < 3:
            parts.append(f"Low pNN50 ({pnn50:.1f}%) — reduced vagal modulation.")
            flags.append("low_vagal")

        # LF/HF ratio
        if lf_hf is not None:
            if lf_hf > 2.0:
                parts.append(f"Elevated LF/HF ratio ({lf_hf:.2f}) — sympathetic dominance, possible stress response.")
                flags.append("sympathetic_dominance")
            elif lf_hf < 0.5:
                parts.append(f"Low LF/HF ratio ({lf_hf:.2f}) — parasympathetic dominance.")

        return " ".join(parts), flags

    # =====================================================================
    # EDA Analysis
    # =====================================================================

    def analyze_eda(
        self,
        eda_values_us: Sequence[float],
        *,
        sample_rate_hz: float = 4.0,
    ) -> EDAResult:
        """Analyze electrodermal activity data.

        Parameters
        ----------
        eda_values_us:
            Skin conductance measurements in microsiemens (μS).
            Typical range: 0.5 – 20 μS.
        sample_rate_hz:
            Sampling rate in Hz (typical wearable: 4 Hz).

        Returns
        -------
        EDAResult
            Tonic/phasic analysis with stress index.
        """
        if len(eda_values_us) < 20:
            return EDAResult(
                interpretation="Insufficient EDA data — need at least 20 samples.",
                risk_flags=["insufficient_data"],
            )

        vals = list(eda_values_us)
        n = len(vals)
        duration_s = n / sample_rate_hz

        # --- Tonic component (SCL: Skin Conductance Level) ---
        mean_scl = statistics.mean(vals)
        scl_std = statistics.stdev(vals) if n > 1 else 0.0

        # --- Phasic component (SCR: Skin Conductance Response) ---
        # Simple peak detection: find local maxima rising > 0.05 μS above baseline
        scr_peaks = self._detect_scr_peaks(vals, threshold=0.05)
        scr_count = len(scr_peaks)
        scr_amp_mean = (
            statistics.mean([p["amplitude"] for p in scr_peaks])
            if scr_peaks else 0.0
        )

        # --- Stress index (normalized 0-1) ---
        # Based on SCL level and SCR frequency
        scr_rate = scr_count / (duration_s / 60) if duration_s > 0 else 0  # SCR/min
        stress_index = min(1.0, (mean_scl / 15.0) * 0.4 + (scr_rate / 20.0) * 0.6)

        # --- Interpretation ---
        interpretation, risk_flags = self._interpret_eda(
            mean_scl, scr_count, scr_rate, stress_index, duration_s
        )

        result = EDAResult(
            mean_scl_us=round(mean_scl, 3),
            scl_std=round(scl_std, 3),
            scr_count=scr_count,
            scr_amplitude_mean=round(scr_amp_mean, 4),
            stress_index=round(stress_index, 3),
            duration_seconds=round(duration_s, 1),
            interpretation=interpretation,
            risk_flags=risk_flags,
        )

        logger.info(
            "eda_analysis_done",
            samples=n,
            mean_scl=result.mean_scl_us,
            scr_count=scr_count,
            stress_index=result.stress_index,
        )
        return result

    def _detect_scr_peaks(
        self,
        values: list[float],
        threshold: float = 0.05,
    ) -> list[dict[str, Any]]:
        """Simple SCR peak detection using first derivative."""
        peaks: list[dict[str, Any]] = []
        if len(values) < 3:
            return peaks

        # Compute moving average baseline (window = 10% of data)
        window = max(3, len(values) // 10)
        for i in range(window, len(values) - 1):
            baseline = statistics.mean(values[max(0, i - window):i])
            # Rising edge above threshold
            if (
                values[i] > baseline + threshold
                and values[i] > values[i - 1]
                and values[i] >= values[i + 1]
            ):
                peaks.append({
                    "index": i,
                    "amplitude": values[i] - baseline,
                    "value": values[i],
                })

        return peaks

    def _interpret_eda(
        self,
        mean_scl: float,
        scr_count: int,
        scr_rate: float,
        stress_index: float,
        duration_s: float,
    ) -> tuple[str, list[str]]:
        """Generate clinical interpretation of EDA data."""
        parts: list[str] = []
        flags: list[str] = []

        minutes = duration_s / 60.0

        if mean_scl < 1.0:
            parts.append(f"Low baseline skin conductance ({mean_scl:.2f} μS) — may indicate low arousal or sensor placement issue.")
        elif mean_scl > 10.0:
            parts.append(f"Elevated baseline skin conductance ({mean_scl:.2f} μS) — suggests heightened autonomic arousal.")
            flags.append("elevated_arousal")
        else:
            parts.append(f"Baseline skin conductance within normal range ({mean_scl:.2f} μS).")

        parts.append(f"Detected {scr_count} skin conductance responses ({scr_rate:.1f}/min) over {minutes:.1f} minutes.")

        if stress_index > 0.7:
            parts.append(f"High stress index ({stress_index:.2f}) — significant sympathetic nervous system activation.")
            flags.append("high_stress")
        elif stress_index > 0.4:
            parts.append(f"Moderate stress index ({stress_index:.2f}).")
        else:
            parts.append(f"Low stress index ({stress_index:.2f}) — relaxed state.")

        return " ".join(parts), flags

    # =====================================================================
    # Trend Analysis (multi-day)
    # =====================================================================

    def analyze_trend(
        self,
        daily_values: Sequence[float],
        metric_name: str = "hrv_sdnn",
    ) -> WearableTrend:
        """Analyze multi-day trends for a wearable metric.

        Parameters
        ----------
        daily_values:
            One value per day (e.g., daily mean SDNN, daily stress index).
        metric_name:
            Name of the metric being tracked.

        Returns
        -------
        WearableTrend
            Trend direction, slope, anomaly days.
        """
        n = len(daily_values)
        if n < 3:
            return WearableTrend(
                metric=metric_name,
                period_days=n,
                summary="Insufficient data for trend analysis (need >= 3 days).",
            )

        vals = list(daily_values)
        mean_val = statistics.mean(vals)
        std_val = statistics.stdev(vals) if n > 1 else 0.0

        # Linear regression slope (simple least squares)
        x_mean = (n - 1) / 2.0
        numerator = sum((i - x_mean) * (vals[i] - mean_val) for i in range(n))
        denominator = sum((i - x_mean) ** 2 for i in range(n))
        slope = numerator / denominator if denominator > 0 else 0.0

        # Trend direction
        relative_change = abs(slope * n) / mean_val if mean_val > 0 else 0
        if relative_change < 0.05:
            direction = "stable"
        elif slope > 0:
            direction = "improving" if metric_name in ("hrv_sdnn", "hrv_rmssd") else "increasing"
        else:
            direction = "declining" if metric_name in ("hrv_sdnn", "hrv_rmssd") else "decreasing"

        # Anomaly detection: days > 2 SD from mean
        anomaly_days = [
            i for i, v in enumerate(vals)
            if std_val > 0 and abs(v - mean_val) > 2 * std_val
        ]

        summary_parts = [
            f"{metric_name} trend over {n} days: {direction} (slope: {slope:+.3f}/day).",
            f"Mean: {mean_val:.2f} ± {std_val:.2f}.",
        ]
        if anomaly_days:
            summary_parts.append(f"Anomalies detected on day(s): {anomaly_days}.")

        trend = WearableTrend(
            metric=metric_name,
            period_days=n,
            trend_direction=direction,
            slope=round(slope, 4),
            mean_value=round(mean_val, 3),
            std_value=round(std_val, 3),
            anomaly_days=anomaly_days,
            summary=" ".join(summary_parts),
        )

        logger.info(
            "wearable_trend_analyzed",
            metric=metric_name,
            days=n,
            direction=direction,
            slope=slope,
        )
        return trend

    # =====================================================================
    # Data Loading Helpers
    # =====================================================================

    @staticmethod
    def load_rr_from_csv(csv_path: str, column: str = "rr_ms") -> list[float]:
        """Load RR intervals from a CSV file."""
        import csv
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"RR data file not found: {csv_path}")

        rr: list[float] = []
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if column in row:
                    try:
                        rr.append(float(row[column]))
                    except (ValueError, TypeError):
                        continue
        return rr

    @staticmethod
    def load_eda_from_csv(csv_path: str, column: str = "eda_us") -> list[float]:
        """Load EDA values from a CSV file."""
        import csv
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"EDA data file not found: {csv_path}")

        eda: list[float] = []
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if column in row:
                    try:
                        eda.append(float(row[column]))
                    except (ValueError, TypeError):
                        continue
        return eda

    @staticmethod
    def load_from_json(json_path: str) -> dict[str, list[float]]:
        """Load wearable data from JSON.

        Expected format::

            {
                "hrv_rr_ms": [800, 750, 820, ...],
                "eda_us": [2.1, 2.3, 2.5, ...],
                "sample_rate_hz": 4.0
            }
        """
        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(f"Wearable JSON not found: {json_path}")

        with open(path, encoding="utf-8") as f:
            return json.load(f)
