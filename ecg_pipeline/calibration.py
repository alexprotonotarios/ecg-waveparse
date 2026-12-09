"""Rectified-page physical calibration detection (paper speed & voltage gain).

Combines two independent, reference-free signals on the TPS-rectified canonical
1700x2200 ECG page (7.874016 px/mm):
  1. Direct physical calibration pulse geometry on rows 0..3 (height -> mm/mV,
     width -> mm/s for standard 200 ms pulses), robust to both colour red-grid
     images and monochrome dark-grid scans.
  2. Local printed setting OCR (`ecg_pipeline.printed_calibration.read_printed_settings`),
     which extracts only matched mm/s and mm/mV tokens (never patient PII).

Follows clinical fail-safe rules:
  - Standard (25 mm/s, 10 mm/mV) is preserved as exact 1.0x identity scaling.
  - Non-standard gains (5 mm/mV, 20 mm/mV) scale exported voltages by (10 / gain).
  - Non-standard speeds (50 mm/s) update `effectiveSampleRateHz` to 500 * (speed / 25).
  - Contradictions between physical pulse and printed text set `conflict=True`
    so clinical quality flags `review_required`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from ecg_pipeline.printed_calibration import read_printed_settings

REF_IMG_H = 1700
REF_IMG_W = 2200
PX_PER_MM = (1700.0 / 21.59) / 10.0  # 7.874015748 px/mm
ROW_YMIDS = (708, 992, 1275, 1535)

SUPPORTED_SPEEDS = (25.0, 50.0)
SUPPORTED_GAINS = (5.0, 10.0, 20.0)


@dataclass
class CalibrationResult:
    paper_speed_mm_per_s: float = 25.0
    gain_mm_per_mv: float = 10.0
    effective_sample_rate_hz: float = 500.0
    calibration_source: str = "default_25_10_unconfirmed"
    confidence: float = 0.5
    pulse_detected_rows: int = 0
    pulse_height_mm: float | None = None
    pulse_width_mm: float | None = None
    pulse_gain_mm_per_mv: float | None = None
    pulse_speed_mm_per_s: float | None = None
    printed_speed_values: list[float] = field(default_factory=list)
    printed_gain_values: list[float] = field(default_factory=list)
    ocr_state: str = "skipped"
    ocr_engine: str | None = None
    conflict: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "paperSpeedMmPerSecond": self.paper_speed_mm_per_s,
            "gainMmPerMv": self.gain_mm_per_mv,
            "effectiveSampleRateHz": self.effective_sample_rate_hz,
            "calibrationSource": self.calibration_source,
            "confidence": round(float(self.confidence), 4),
            "pulseDetectedRows": int(self.pulse_detected_rows),
            "pulseHeightMm": self.pulse_height_mm,
            "pulseWidthMm": self.pulse_width_mm,
            "pulseGainMmPerMv": self.pulse_gain_mm_per_mv,
            "pulseSpeedMmPerSecond": self.pulse_speed_mm_per_s,
            "printedSpeedValues": list(self.printed_speed_values),
            "printedGainValues": list(self.printed_gain_values),
            "ocrState": self.ocr_state,
            "ocrEngine": self.ocr_engine,
            "conflict": bool(self.conflict),
            "warnings": list(self.warnings),
        }


def _quantize_gain_mm(height_mm: float | None) -> float | None:
    if height_mm is None:
        return None
    if 3.8 <= height_mm <= 6.2:
        return 5.0
    if 8.2 <= height_mm <= 11.8:
        return 10.0
    if 17.0 <= height_mm <= 23.0:
        return 20.0
    return None


def _quantize_speed_mm(width_mm: float | None) -> float | None:
    if width_mm is None:
        return None
    if 3.8 <= width_mm <= 6.2:
        return 25.0
    if 8.2 <= width_mm <= 11.8:
        return 50.0
    return None


def render_canonical_rectified_rgb(rect: Any) -> np.ndarray:
    """Warp untouched original RGB image into the exact canonical 1700x2200 TPS grid."""
    xs = np.arange(REF_IMG_W, dtype=np.float64)
    ys = np.arange(REF_IMG_H, dtype=np.float64)
    mx = rect._spline_x_orig(ys, xs, grid=True).astype(np.float32)
    my = rect._spline_y_orig(ys, xs, grid=True).astype(np.float32)
    return cv2.remap(
        rect.orig_rgb,
        mx,
        my,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def measure_calibration_pulses(rect_rgb: np.ndarray) -> dict[str, Any]:
    """Measure physical calibration pulses on rows 0..3 of a canonical 1700x2200 rectified RGB image.

    Immune to both colour red gridlines (uses red channel) and monochrome dark
    vertical gridlines (uses top-bar + row-baseline geometry and higher contrast
    threshold on achromatic scans).
    """
    r_ch = rect_rgb[:, :, 0].astype(np.float32)
    g_ch = rect_rgb[:, :, 1].astype(np.float32)
    is_monochrome = float(np.mean(np.abs(r_ch - g_ch))) < 6.0

    hs: list[float] = []
    ws: list[float] = []

    for ymid in ROW_YMIDS:
        y0 = max(0, ymid - 190)
        y1 = min(rect_rgb.shape[0], ymid + 35)
        x0 = 30
        x1 = 128
        if y1 - y0 < 60 or x1 - x0 < 40:
            continue
        patch = r_ch[y0:y1, x0:x1]
        bg = float(np.percentile(patch, 92))
        if bg < 40.0:
            continue
        # On monochrome scans, major gridlines can be 40-65 gray levels darker than paper
        # while calibration pulse ink is much darker; use a stricter threshold.
        thresh = max(65.0, 0.42 * bg) if is_monochrome else max(35.0, 0.25 * bg)
        ink = (bg - patch) > thresh

        # Row baseline sits near ymid (local index y_base_nom = ymid - y0)
        y_base_nom = ymid - y0

        # Find vertical stroke columns that contain ink within the pulse vertical span
        # (from at most 23 mm above baseline down to baseline + 1.5 mm)
        span_top = max(0, y_base_nom - int(round(23.0 * PX_PER_MM)))
        span_bot = min(ink.shape[0], y_base_nom + int(round(2.0 * PX_PER_MM)))
        sub_ink = ink[span_top:span_bot, :]

        # Count ink pixels per column inside [span_top..span_bot]
        col_counts = sub_ink.sum(axis=0)
        edge_cols = np.flatnonzero(col_counts >= int(round(3.4 * PX_PER_MM)))
        if edge_cols.size < 2:
            continue

        splits = np.flatnonzero(np.diff(edge_cols) > 3) + 1
        clusters = np.split(edge_cols, splits)
        if len(clusters) < 2:
            continue

        best_pair: tuple[float, float, float] | None = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                xl = int(np.round(np.mean(clusters[i])))
                xr = int(np.round(np.mean(clusters[j])))
                w_mm = (xr - xl) / PX_PER_MM
                if not (3.5 <= w_mm <= 11.8):
                    continue

                # Search for the strongest horizontal top bar connecting xl..xr
                # between 3.5 mm and 22.5 mm above the nominal row baseline
                bar_y_min = max(0, y_base_nom - int(round(22.5 * PX_PER_MM)))
                bar_y_max = max(bar_y_min + 1, y_base_nom - int(round(3.5 * PX_PER_MM)))
                interior_x0 = xl + 1
                interior_x1 = xr
                if interior_x1 - interior_x0 < 12:
                    continue

                # Compute horizontal bar score for every candidate row y in [bar_y_min..bar_y_max].
                # A true pulse top bar is dark INSIDE [xl..xr] and LIGHT immediately OUTSIDE
                # (left of xl-3 and right of xr+3), which cleanly rejects monochrome horizontal
                # major gridlines that span continuously across the entire strip!
                best_top_y = None
                best_bar_score = 0.0
                pad_l0, pad_l1 = max(0, xl - 18), max(0, xl - 4)
                pad_r0, pad_r1 = min(ink.shape[1], xr + 5), min(ink.shape[1], xr + 19)
                for cand_y in range(bar_y_min, bar_y_max):
                    y_lo = max(0, cand_y - 1)
                    y_hi = min(ink.shape[0], cand_y + 2)
                    band_in = patch[y_lo:y_hi, interior_x0:interior_x1]
                    ink_in = ink[y_lo:y_hi, interior_x0:interior_x1]
                    cov = float(ink_in.any(axis=0).mean())
                    if cov < 0.72:
                        continue
                    # Compare darkness (bg - min_intensity) inside pulse top vs outside same row
                    in_dark = float(np.median(bg - band_in.min(axis=0)))
                    out_slices = []
                    if pad_l1 - pad_l0 >= 4:
                        out_slices.append(patch[y_lo:y_hi, pad_l0:pad_l1].min(axis=0))
                    if pad_r1 - pad_r0 >= 4:
                        out_slices.append(patch[y_lo:y_hi, pad_r0:pad_r1].min(axis=0))
                    if out_slices:
                        out_dark = float(np.median(bg - np.concatenate(out_slices)))
                    else:
                        out_dark = 0.0
                    # True pulse top bar must be substantially darker inside [xl..xr] than outside
                    contrast_over_grid = in_dark - out_dark
                    if contrast_over_grid < max(22.0, 0.30 * in_dark):
                        continue
                    above = ink[max(0, cand_y - 10) : max(0, cand_y - 2), interior_x0 + 3 : max(interior_x0 + 4, interior_x1 - 3)]
                    below = ink[min(ink.shape[0], cand_y + 4) : min(ink.shape[0], cand_y + 14), interior_x0 + 3 : max(interior_x0 + 4, interior_x1 - 3)]
                    above_clear = 1.0 - float(above.mean()) if above.size else 1.0
                    below_clear = 1.0 - float(below.mean()) if below.size else 1.0
                    if above_clear >= 0.70 and below_clear >= 0.70:
                        bar_score = cov * contrast_over_grid
                        if bar_score > best_bar_score:
                            best_top_y = cand_y
                            best_bar_score = bar_score

                if best_top_y is None:
                    continue

                # Refine local baseline near y_base_nom using horizontal ink just outside/inside edges
                base_band_y0 = max(best_top_y + 20, y_base_nom - 14)
                base_band_y1 = min(ink.shape[0], y_base_nom + 14)
                # Look at short horizontal stubs immediately left of xl and right of xr
                stub_l = ink[base_band_y0:base_band_y1, max(0, xl - 12) : max(1, xl - 1)]
                stub_r = ink[base_band_y0:base_band_y1, min(ink.shape[1] - 1, xr + 2) : min(ink.shape[1], xr + 14)]
                row_stub_score = (
                    (stub_l.mean(axis=1) if stub_l.size else np.zeros(base_band_y1 - base_band_y0))
                    + (stub_r.mean(axis=1) if stub_r.size else np.zeros(base_band_y1 - base_band_y0))
                )
                if row_stub_score.size and float(row_stub_score.max()) > 0.35:
                    y_base = base_band_y0 + int(np.argmax(row_stub_score))
                else:
                    y_base = y_base_nom

                # Verify both vertical walls actually span from best_top_y down to y_base
                left_wall = ink[best_top_y : y_base + 1, max(0, xl - 2) : min(ink.shape[1], xl + 3)].any(axis=1)
                right_wall = ink[best_top_y : y_base + 1, max(0, xr - 2) : min(ink.shape[1], xr + 3)].any(axis=1)
                if float(left_wall.mean()) < 0.75 or float(right_wall.mean()) < 0.75:
                    continue

                h_mm = (y_base - best_top_y) / PX_PER_MM
                if not (3.5 <= h_mm <= 23.0):
                    continue

                score = best_bar_score * (float(left_wall.mean()) + float(right_wall.mean()))
                if best_pair is None or score > best_pair[0]:
                    best_pair = (score, h_mm, w_mm)

        if best_pair is not None:
            hs.append(best_pair[1])
            ws.append(best_pair[2])

    h_med = round(float(np.median(hs)), 2) if hs else None
    w_med = round(float(np.median(ws)), 2) if ws else None
    return {
        "pulseDetectedRows": len(hs),
        "pulseHeightMm": h_med,
        "pulseWidthMm": w_med,
        "pulseGainMmPerMv": _quantize_gain_mm(h_med),
        "pulseSpeedMmPerSecond": _quantize_speed_mm(w_med),
        "isMonochrome": is_monochrome,
    }


def detect_rectified_calibration(
    rect_or_rgb: Any,
    *,
    override_speed_mm_s: float | None = None,
    override_gain_mm_mv: float | None = None,
    enable_ocr: bool = True,
    ocr_runner: Any | None = None,
) -> CalibrationResult:
    """Detect paper speed (mm/s) and voltage gain (mm/mV) from a rectified ECG page.

    Accepts either a `RectificationResult` or an already-rectified `(1700, 2200, 3)` RGB array.
    """
    if isinstance(rect_or_rgb, np.ndarray):
        rect_rgb = rect_or_rgb
    else:
        rect_rgb = render_canonical_rectified_rgb(rect_or_rgb)

    pulse = measure_calibration_pulses(rect_rgb)
    p_gain = pulse["pulseGainMmPerMv"]
    p_speed = pulse["pulseSpeedMmPerSecond"]
    p_rows = pulse["pulseDetectedRows"]

    ocr_state = "skipped"
    ocr_engine = None
    printed_speeds: list[float] = []
    printed_gains: list[float] = []
    if enable_ocr:
        try:
            rect_bgr = cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2BGR)
            printed = read_printed_settings(rect_bgr, ocr_runner=ocr_runner)
            ocr_state = str(printed.get("state", "unresolved"))
            ocr_engine = printed.get("engine")
            vals = printed.get("values") or {}
            printed_speeds = [float(v) for v in vals.get("speed") or []]
            printed_gains = [float(v) for v in vals.get("gain") or []]
        except Exception:
            ocr_state = "error"

    if override_speed_mm_s is not None or override_gain_mm_mv is not None:
        spd = float(override_speed_mm_s if override_speed_mm_s is not None else 25.0)
        gn = float(override_gain_mm_mv if override_gain_mm_mv is not None else 10.0)
        return CalibrationResult(
            paper_speed_mm_per_s=spd,
            gain_mm_per_mv=gn,
            effective_sample_rate_hz=round(500.0 * (spd / 25.0), 4),
            calibration_source="explicit_override",
            confidence=1.0,
            pulse_detected_rows=p_rows,
            pulse_height_mm=pulse["pulseHeightMm"],
            pulse_width_mm=pulse["pulseWidthMm"],
            pulse_gain_mm_per_mv=p_gain,
            pulse_speed_mm_per_s=p_speed,
            printed_speed_values=printed_speeds,
            printed_gain_values=printed_gains,
            ocr_state=ocr_state,
            ocr_engine=ocr_engine,
            conflict=False,
            warnings=[],
        )

    warnings: list[str] = []
    conflict = False

    # Reconcile gain (mm/mV)
    ocr_gain: float | None = None
    if len(printed_gains) > 1:
        conflict = True
        warnings.append(f"calibration_gain_ocr_conflict:{printed_gains}")
    elif len(printed_gains) == 1:
        g_val = printed_gains[0]
        if g_val in SUPPORTED_GAINS:
            ocr_gain = g_val
        else:
            conflict = True
            warnings.append(f"unsupported_printed_gain_mm_per_mv:{g_val}")

    if ocr_gain is not None and p_gain is not None and p_rows >= 2:
        if abs(ocr_gain - p_gain) > 0.5:
            conflict = True
            warnings.append(f"calibration_gain_conflict:ocr={ocr_gain}:pulse={p_gain}")
        final_gain = ocr_gain
    elif ocr_gain is not None:
        final_gain = ocr_gain
    elif p_gain is not None and p_rows >= 2:
        final_gain = p_gain
    else:
        final_gain = 10.0

    # Reconcile paper speed (mm/s)
    # Note: Many 50 mm/s clinical ECG machines still print a 5 mm (100 ms) calibration
    # pulse, so ocr=50 + pulse_width=5mm is valid and NOT a conflict. Conversely,
    # ocr=25 + pulse_width=10mm IS a conflict.
    ocr_speed: float | None = None
    if len(printed_speeds) > 1:
        conflict = True
        warnings.append(f"calibration_speed_ocr_conflict:{printed_speeds}")
    elif len(printed_speeds) == 1:
        s_val = printed_speeds[0]
        if s_val in SUPPORTED_SPEEDS:
            ocr_speed = s_val
        else:
            conflict = True
            warnings.append(f"unsupported_printed_speed_mm_per_s:{s_val}")

    if ocr_speed is not None and p_speed is not None and p_rows >= 2:
        if ocr_speed == 25.0 and p_speed == 50.0:
            conflict = True
            warnings.append(f"calibration_speed_conflict:ocr={ocr_speed}:pulse={p_speed}")
        final_speed = ocr_speed
    elif ocr_speed is not None:
        final_speed = ocr_speed
    elif p_speed is not None and p_rows >= 2:
        final_speed = p_speed
    else:
        final_speed = 25.0

    if conflict:
        source = "conflict"
        conf = 0.2
    elif ocr_gain is not None and ocr_speed is not None and p_rows >= 2:
        source = "corroborated_pulse_and_text"
        conf = 0.98
    elif ocr_gain is not None or ocr_speed is not None:
        source = "printed_text_only"
        conf = 0.88
    elif p_rows >= 2 and p_gain is not None:
        source = "pulse_measured_only"
        conf = 0.82
    else:
        source = "default_25_10_unconfirmed"
        conf = 0.55

    if final_gain != 10.0:
        warnings.append(f"non_standard_gain_applied:{final_gain:g}mm_per_mV")
    if final_speed != 25.0:
        warnings.append(f"non_standard_speed_applied:{final_speed:g}mm_per_s")

    return CalibrationResult(
        paper_speed_mm_per_s=final_speed,
        gain_mm_per_mv=final_gain,
        effective_sample_rate_hz=round(500.0 * (final_speed / 25.0), 4),
        calibration_source=source,
        confidence=conf,
        pulse_detected_rows=p_rows,
        pulse_height_mm=pulse["pulseHeightMm"],
        pulse_width_mm=pulse["pulseWidthMm"],
        pulse_gain_mm_per_mv=p_gain,
        pulse_speed_mm_per_s=p_speed,
        printed_speed_values=printed_speeds,
        printed_gain_values=printed_gains,
        ocr_state=ocr_state,
        ocr_engine=ocr_engine,
        conflict=conflict,
        warnings=warnings,
    )


def apply_calibration_to_output(output: Any, calibration: CalibrationResult) -> Any:
    """Apply physical voltage gain scaling (relative to 10 mm/mV) and record calibration metadata.

    Exact no-op on waveform values when gain == 10.0 mm/mV.
    """
    gain_scale = 10.0 / float(calibration.gain_mm_per_mv)
    if abs(gain_scale - 1.0) > 1e-9:
        for lead, arr in output.leads_uv.items():
            output.leads_uv[lead] = arr * gain_scale
        if output.short_ii_uv is not None:
            output.short_ii_uv = output.short_ii_uv * gain_scale
    output.metadata["calibration"] = calibration.to_dict()
    return output
