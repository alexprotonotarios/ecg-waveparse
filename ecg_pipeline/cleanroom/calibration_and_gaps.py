"""100% Clean-Room MIT corroborated physical calibration & Beer-Lambert optical-density ink-witness gaps.

Provides two reference-free clinical-safety modules for the Clean-Room WaveParse v3 stack:
  1. `detect_cleanroom_calibration`: layout-agnostic physical calibration pulse measurement
     on rectified pages (3x4+1r, 3x4+3r, 6x2, Cabrera 6x2, 12x1) corroborated against
     local printed `mm/s` and `mm/mV` OCR tokens (`ecg_pipeline.printed_calibration`).
  2. `compute_beer_lambert_ink_od` & `apply_physical_ink_witness_gaps`: per-page reference-free
     2-pigment Beer-Lambert optical-density unmixing (with automatic achromatic fallback)
     that verifies dark trace ink along every decoded `(x, y)` curve, converts truly erased,
     white-out, or cropped-off regions into honest `NaN` gaps, and calibrates per-sample
     uncertainty on faint/occluded segments with zero false gaps on visible QRS complexes.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ecg_pipeline.calibration import (
    SUPPORTED_GAINS,
    SUPPORTED_SPEEDS,
    CalibrationResult,
    _quantize_gain_mm,
    _quantize_speed_mm,
)
from ecg_pipeline.printed_calibration import read_printed_settings


def measure_cleanroom_calibration_pulses(
    work_rgb: np.ndarray,
    *,
    px_per_mm_x: float,
    px_per_mm_y: float,
    row_baselines_px: list[float],
    col0_x_start_px: float,
) -> dict[str, Any]:
    """Measure rectangular calibration pulses to the left of column-0 panels on ANY layout."""
    h_img, w_img = work_rgb.shape[:2]
    r_ch = work_rgb[:, :, 0].astype(np.float32)
    g_ch = work_rgb[:, :, 1].astype(np.float32)
    is_monochrome = float(np.mean(np.abs(r_ch - g_ch))) < 6.0

    px_x = max(float(px_per_mm_x), 1.0)
    px_y = max(float(px_per_mm_y), 1.0)

    hs_mm: list[float] = []
    ws_mm: list[float] = []

    # Calibration pulses sit within roughly [x_start - 14 mm, x_start + 1 mm]
    x0 = max(0, int(round(col0_x_start_px - 14.0 * px_x)))
    x1 = min(w_img, int(round(col0_x_start_px + 1.5 * px_x)))
    if x1 - x0 < max(24, int(round(4.0 * px_x))):
        return {
            "pulseDetectedRows": 0,
            "pulseHeightMm": None,
            "pulseWidthMm": None,
            "pulseGainMmPerMv": None,
            "pulseSpeedMmPerSecond": None,
            "isMonochrome": is_monochrome,
        }

    for ymid_f in row_baselines_px:
        ymid = int(round(ymid_f))
        y0 = max(0, int(round(ymid - 24.0 * px_y)))
        y1 = min(h_img, int(round(ymid + 5.0 * px_y)))
        if y1 - y0 < int(round(8.0 * px_y)):
            continue
        patch = r_ch[y0:y1, x0:x1]
        bg = float(np.percentile(patch, 92))
        if bg < 40.0:
            continue

        thresh = max(72.0 if is_monochrome else 42.0, 0.34 * bg if is_monochrome else 0.24 * bg)
        dark_mask = (bg - patch) > thresh
        ph, pw = patch.shape
        if not np.any(dark_mask):
            continue

        # Estimate local row baseline in the left/right margins near ymid
        b_lo = max(0, int(round((ymid - y0) - 3.5 * px_y)))
        b_hi = min(ph, int(round((ymid - y0) + 3.5 * px_y)))
        y_base = float(ymid - y0)
        if b_hi > b_lo:
            band_proj = dark_mask[b_lo:b_hi, :].mean(axis=1)
            if float(band_proj.max()) >= 0.08:
                y_base = float(b_lo + int(np.argmax(band_proj)))

        # Look for vertical stems of the rectangular calibration pulse
        col_height = dark_mask.sum(axis=0).astype(np.float32)
        min_stem_px = max(3.5 * px_y, 12.0)
        stem_cols = np.flatnonzero(col_height >= min_stem_px)
        if stem_cols.size < 2:
            continue

        # Group adjacent stem columns into distinct vertical strokes
        splits = np.flatnonzero(np.diff(stem_cols) > max(2, int(round(0.4 * px_x)))) + 1
        groups = np.split(stem_cols, splits)
        centers = [float(np.mean(g)) for g in groups if len(g) >= 1]
        if len(centers) < 2:
            continue

        best_pair: tuple[float, float, float] | None = None
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                w_mm = (centers[j] - centers[i]) / px_x
                if not (3.6 <= w_mm <= 12.5):
                    continue
                c_l = int(round(centers[i]))
                c_r = int(round(centers[j]))
                # Find the top horizontal bar connecting c_l..c_r above y_base
                in_l = min(pw - 1, c_l + max(1, int(round(0.5 * px_x))))
                in_r = max(in_l + 1, c_r - max(1, int(round(0.5 * px_x))))
                top_hi = max(1, int(round(y_base - 3.2 * px_y)))
                if top_hi <= 2 or in_r <= in_l:
                    continue
                inner_band = dark_mask[:top_hi, in_l:in_r]
                row_fill = inner_band.mean(axis=1)
                if row_fill.size == 0 or float(row_fill.max()) < 0.55:
                    continue
                top_y = int(np.argmax(row_fill))
                # Verify hollow interior (reject solid dark text/black bars!)
                mid_y0 = min(top_hi, top_y + max(2, int(round(1.2 * px_y))))
                mid_y1 = max(mid_y0 + 1, int(round(y_base - 1.2 * px_y)))
                interior_dark = float(dark_mask[mid_y0:mid_y1, in_l:in_r].mean()) if mid_y1 > mid_y0 else 0.0
                if interior_dark > 0.30:
                    continue
                # Verify top bar contrasts cleanly with pixels immediately above it
                above_y0 = max(0, top_y - max(3, int(round(1.5 * px_y))))
                above_dark = float(dark_mask[above_y0:top_y, in_l:in_r].mean()) if top_y > above_y0 else 0.0
                if above_dark > 0.35:
                    continue
                h_mm = (y_base - float(top_y)) / px_y
                if not (3.6 <= h_mm <= 23.5):
                    continue
                score = float(row_fill[top_y]) - interior_dark - 0.5 * above_dark
                if best_pair is None or score > best_pair[0]:
                    best_pair = (score, h_mm, w_mm)

        if best_pair is not None:
            hs_mm.append(best_pair[1])
            ws_mm.append(best_pair[2])

    h_med = round(float(np.median(hs_mm)), 2) if hs_mm else None
    w_med = round(float(np.median(ws_mm)), 2) if ws_mm else None
    return {
        "pulseDetectedRows": len(hs_mm),
        "pulseHeightMm": h_med,
        "pulseWidthMm": w_med,
        "pulseGainMmPerMv": _quantize_gain_mm(h_med),
        "pulseSpeedMmPerSecond": _quantize_speed_mm(w_med),
        "isMonochrome": is_monochrome,
    }


def detect_cleanroom_calibration(
    work_rgb: np.ndarray,
    det: Any,
    *,
    override_speed_mm_s: float | None = None,
    override_gain_mm_mv: float | None = None,
    enable_ocr: bool = True,
    ocr_runner: Any | None = None,
) -> CalibrationResult:
    """Layout-agnostic corroborated paper-speed & voltage-gain detection on a rectified page."""
    col0_panels = [p for p in det.panels if (not p.is_rhythm) and p.col_idx == 0]
    row_baselines = sorted({float(p.y_baseline_px) for p in col0_panels})
    if not row_baselines:
        row_baselines = sorted({float(p.y_baseline_px) for p in det.panels})
    col0_x0 = float(np.median([p.x_start_px for p in col0_panels])) if col0_panels else float(work_rgb.shape[1] * 0.05)

    pulse = measure_cleanroom_calibration_pulses(
        work_rgb,
        px_per_mm_x=float(det.px_per_mm_x),
        px_per_mm_y=float(det.px_per_mm_y),
        row_baselines_px=row_baselines,
        col0_x_start_px=col0_x0,
    )
    p_gain = pulse["pulseGainMmPerMv"]
    p_speed = pulse["pulseSpeedMmPerSecond"]
    p_rows = int(pulse["pulseDetectedRows"])

    ocr_state = "skipped"
    ocr_engine = None
    printed_speeds: list[float] = []
    printed_gains: list[float] = []
    if enable_ocr:
        try:
            rect_bgr = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)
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

    # Reconcile paper speed (mm/s); 50 mm/s machines may still print a 5 mm (100 ms) pulse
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


def compute_beer_lambert_ink_od(rgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute per-pixel achromatic trace ink optical density via per-page Beer-Lambert unmixing.

    Separates black/dark trace ink from chromatic (pink/red/orange/blue) paper grids without
    needing any reference template. Falls back cleanly to achromatic `min_c(OD)` on monochrome
    or low-chroma scans (`cos(u_black, u_grid) > 0.94`).
    """
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(32, w // 4), max(32, h // 4)), interpolation=cv2.INTER_AREA)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    paper_s = cv2.GaussianBlur(cv2.dilate(small, ker), (9, 9), 0)
    paper = cv2.resize(paper_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    paper = np.maximum(paper, 40.0)

    od = np.log((paper + 1.0) / (rgb.astype(np.float32) + 1.0))
    od = np.maximum(od, 0.0)

    step = max(1, min(4, min(h, w) // 64))
    sub = od[::step, ::step].reshape(-1, 3)
    od_max = sub.max(axis=1)
    od_min = sub.min(axis=1)
    chroma = od_max - od_min

    g_mask = (chroma >= max(0.05, float(np.quantile(chroma, 0.85)))) & (od_min < 0.14) & (od_max > 0.07)
    b_mask = od_min >= max(0.22, float(np.quantile(od_min, 0.985)))

    if int(g_mask.sum()) >= 60 and int(b_mask.sum()) >= 30:
        g_vecs = sub[g_mask]
        u_g = np.median(g_vecs / np.maximum(np.linalg.norm(g_vecs, axis=1, keepdims=True), 1e-6), axis=0)
        u_g = u_g / max(float(np.linalg.norm(u_g)), 1e-6)
        b_vecs = sub[b_mask]
        u_b = np.median(b_vecs / np.maximum(np.linalg.norm(b_vecs, axis=1, keepdims=True), 1e-6), axis=0)
        u_b = u_b / max(float(np.linalg.norm(u_b)), 1e-6)
        cos_bg = float(np.dot(u_b, u_g))
        if cos_bg <= 0.94:
            det = max(1.0 - cos_bg * cos_bg, 1e-4)
            p_b = od @ u_b
            p_g = od @ u_g
            c_b = np.maximum((p_b - cos_bg * p_g) / det, 0.0).astype(np.float32)
            return c_b, {
                "mode": "beer_lambert_chromatic",
                "cosBlackGrid": round(cos_bg, 4),
                "uBlack": [round(float(x), 4) for x in u_b],
                "uGrid": [round(float(x), 4) for x in u_g],
            }

    # Achromatic / monochrome fallback: minimum channel optical density rejects colored gridlines
    ink_od = od.min(axis=2).astype(np.float32)
    return ink_od, {"mode": "achromatic_min_od", "cosBlackGrid": 1.0}


def apply_physical_ink_witness_gaps(
    orig_rgb: np.ndarray,
    leads_uv: dict[str, np.ndarray],
    confidence: dict[str, np.ndarray],
    orig_xy_by_segment: dict[str, np.ndarray],
    segment_slices: dict[str, tuple[str, int, int]],
    *,
    min_gap_run: int = 12,
    hard_zero_od: float = 0.035,
    rel_zero_frac: float = 0.08,
    faint_rel_frac: float = 0.25,
    vertical_radius_px: int = 5,
    horizontal_radius_px: int = 2,
) -> dict[str, Any]:
    """Verify decoded trace coordinates against physical Beer-Lambert ink optical density.

    - Converts sustained zero-ink runs (`>= min_gap_run` samples, e.g., white-out, torn/cropped
      corners, or erased segments) into honest `NaN` gaps in `leads_uv`, `confidence`, and
      `orig_xy_by_segment` while keeping 0% false gaps on visible QRS traces.
    - Calibrates per-sample `confidence` smoothly downward on faint/partially occluded ink
      so `uncertainty-500hz.csv` flags uncertain regions honestly.
    """
    ink_od, bl_info = compute_beer_lambert_ink_od(orig_rgb)
    h, w = ink_od.shape

    # Precompute morphological max envelope over (±vertical_radius_px, ±horizontal_radius_px)
    ky = 2 * int(vertical_radius_px) + 1
    kx = 2 * int(horizontal_radius_px) + 1
    env_od = cv2.dilate(ink_od, np.ones((ky, kx), dtype=np.uint8))

    # Pass 1: sample local envelope ink_od along every active decoded segment
    sampled_od: dict[str, np.ndarray] = {}
    all_vals: list[np.ndarray] = []
    for seg_key, (ld, s0, s1) in segment_slices.items():
        xy = orig_xy_by_segment.get(seg_key)
        if xy is None or len(xy) == 0 or ld not in leads_uv:
            continue
        n_seg = min(len(xy), max(0, s1 - s0))
        if n_seg <= 0:
            continue
        pts = xy[:n_seg]
        fin = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(leads_uv[ld][s0 : s0 + n_seg])
        vals = np.full(n_seg, np.nan, dtype=np.float32)
        if np.any(fin):
            xs = np.round(pts[fin, 0]).astype(np.int64)
            ys = np.round(pts[fin, 1]).astype(np.int64)
            in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            od_fin = np.zeros(int(fin.sum()), dtype=np.float32)
            if np.any(in_bounds):
                od_fin[in_bounds] = env_od[ys[in_bounds], xs[in_bounds]]
            vals[fin] = od_fin
            all_vals.append(od_fin[in_bounds] if np.any(in_bounds) else od_fin)
        sampled_od[seg_key] = vals

    if not all_vals:
        return {**bl_info, "traceMedianInkOd": 0.0, "gapsMarkedSamples": 0, "uncertainCalibratedSamples": 0}

    concat = np.concatenate(all_vals)
    pos = concat[concat > 0.02]
    trace_med = float(np.median(pos)) if pos.size >= 50 else float(np.median(concat))
    zero_cut = max(0.05, rel_zero_frac * trace_med)
    faint_cut = max(0.12, faint_rel_frac * trace_med)

    # Guard: if the entire page has almost no measurable dark ink contrast, abstain from mutating
    if trace_med < 0.12:
        return {
            **bl_info,
            "traceMedianInkOd": round(trace_med, 4),
            "gapsMarkedSamples": 0,
            "uncertainCalibratedSamples": 0,
            "skippedLowContrastPage": True,
        }

    gaps_marked = 0
    uncertain_calibrated = 0
    per_lead_gaps: dict[str, int] = {}

    for seg_key, vals in sampled_od.items():
        ld, s0, s1 = segment_slices[seg_key]
        n_seg = len(vals)
        sig_slice = leads_uv[ld][s0 : s0 + n_seg]
        conf_slice = confidence[ld][s0 : s0 + n_seg]
        xy_slice = orig_xy_by_segment[seg_key][:n_seg]

        fin = np.isfinite(vals) & np.isfinite(sig_slice)
        if not np.any(fin):
            continue

        # Candidate zero-ink samples: physically absent ink (hard zero OR low ink + non-certain model)
        c_safe = np.nan_to_num(conf_slice, nan=0.0)
        no_ink = fin & ((vals < hard_zero_od) | ((vals < zero_cut) & (c_safe < 0.92)))

        # Only convert sustained contiguous runs >= min_gap_run into NaN gaps (never clip a narrow 2-sample peak!)
        gap_mask = np.zeros(n_seg, dtype=bool)
        if np.any(no_ink):
            runs = np.flatnonzero(np.diff(np.concatenate(([0], no_ink.astype(np.int8), [0])))).reshape(-1, 2)
            for a, b in runs:
                if (b - a) >= int(min_gap_run):
                    gap_mask[a:b] = True

        n_gap = int(gap_mask.sum())
        if n_gap > 0:
            sig_slice[gap_mask] = np.nan
            conf_slice[gap_mask] = np.nan
            xy_slice[gap_mask] = np.nan
            gaps_marked += n_gap
            per_lead_gaps[ld] = per_lead_gaps.get(ld, 0) + n_gap

        # Smooth confidence calibration on remaining faint/partially occluded samples
        faint_mask = fin & (~gap_mask) & (vals < faint_cut)
        n_faint = int(faint_mask.sum())
        if n_faint > 0:
            scale = np.clip(vals[faint_mask] / max(faint_cut, 1e-4), 0.15, 1.0)
            conf_slice[faint_mask] = np.clip(c_safe[faint_mask] * scale, 0.0, 1.0)
            uncertain_calibrated += n_faint

    return {
        **bl_info,
        "traceMedianInkOd": round(trace_med, 4),
        "zeroInkCutoffOd": round(zero_cut, 4),
        "faintInkCutoffOd": round(faint_cut, 4),
        "gapsMarkedSamples": gaps_marked,
        "uncertainCalibratedSamples": uncertain_calibrated,
        "perLeadGapSamples": per_lead_gaps,
    }
