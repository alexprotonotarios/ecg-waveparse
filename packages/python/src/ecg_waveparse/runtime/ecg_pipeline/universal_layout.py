"""Evergreen layout-agnostic ECG detector & universal per-lead neural digitizer.

Works on ANY standard clinical 12-lead ECG layout without hardcoded 3x4 geometry:
  - standard_3x4, standard_3x4_with_r1, standard_3x4_with_r3
  - standard_6x2, cabrera_6x2 (automatically inverts -aVR -> aVR)
  - standard_12x1, cabrera_12x1

Architecture (Hybrid Whole-Page Frame -> Per-Lead Parallel Decode -> Canonical Reassembly):
  1. Whole-page physical scale (`px_per_mm_x`, `px_per_mm_y`) via 2D grid FFT / autocorrelation.
  2. Local lead-label OCR (`ecg_pipeline.lead_label_identity.read_local_text`: Apple Vision / RapidOCR)
     locating every printed lead token (`I..V6`, `-aVR`) and clustering rows/columns automatically.
  3. Per-panel baseline & span estimation `[x_start, x_end, y_baseline]` for every detected panel.
  4. Universal per-lead chunking into 2.5 s (62.5 mm) x ±3.2 mV (64.0 mm) 1024x1024 crops fed into
     `CoatVggHeatmapDecoder` with a lead-agnostic blank-grid template (zero lead-name bias).
  5. Canonical reassembly into `{lead: uv_array}` + untouched-source overlay coordinates + clinical QA.
"""
from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ecg_pipeline.cleanroom.io_utils import (
    ALL_12_LEADS,
    DigitizationOutput,
    _subpixel_peak_1d,
)

# Normalized lead-label mapping (handles OCR casing/punctuation variants and Cabrera -aVR)
_LEAD_REGEX = re.compile(
    r"^(?P<neg>[-−–])?\s*(?P<tok>aVR|aVL|aVF|AVR|AVL|AVF|V[1-6]|III|II|I)$",
    re.IGNORECASE,
)


def _normalize_lead_token(raw: str) -> tuple[str, bool] | None:
    stripped = raw.strip()
    if stripped in ("|", "||", "|||", "l", "ll", "lll"):
        s = stripped.replace("|", "I").replace("l", "I")
    else:
        # Strip harmless adjacent box/bracket/separator punctuation (e.g. '[aVR', '|V1', 'aVL:', '(V2)')
        # without ever matching arbitrary prose words.
        s = stripped
        if len(s) <= 8:
            s_clean = s.strip("[](){}:;.,'\"`")
            if s_clean.startswith("|") and len(s_clean) >= 2 and s_clean[1:].upper() in (
                "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6", "-AVR"
            ):
                s_clean = s_clean[1:]
            s = s_clean.strip()
    m = _LEAD_REGEX.match(s)
    if not m:
        return None
    neg = bool(m.group("neg"))
    tok = m.group("tok").upper()
    canon_map = {
        "I": "I",
        "II": "II",
        "III": "III",
        "AVR": "aVR",
        "AVL": "aVL",
        "AVF": "aVF",
        "V1": "V1",
        "V2": "V2",
        "V3": "V3",
        "V4": "V4",
        "V5": "V5",
        "V6": "V6",
    }
    canon = canon_map.get(tok)
    if canon is None:
        return None
    # Only -aVR is standard Cabrera; reject spurious dashes on other leads unless aVR
    if neg and canon != "aVR":
        neg = False
    return canon, neg


@dataclass
class DetectedPanel:
    lead: str
    inverted: bool  # True for Cabrera -aVR
    row_idx: int
    col_idx: int
    is_rhythm: bool
    x_start_px: float
    x_end_px: float
    y_baseline_px: float
    duration_s: float
    label_box: tuple[float, float, float, float]


@dataclass
class UniversalLayoutDetection:
    layout_name: str
    px_per_mm_x: float
    px_per_mm_y: float
    n_rows: int
    n_cols: int
    n_rhythm_rows: int
    is_cabrera: bool
    panels: list[DetectedPanel]
    metadata: dict[str, Any] = field(default_factory=dict)


def estimate_grid_px_per_mm(rgb: np.ndarray) -> tuple[float, float]:
    """Estimate physical 1-mm grid spacing (px_per_mm_x, px_per_mm_y) via 1D FFT on grid-enhanced signal.

    Works on both pink/red/blue/green grids (chrominance channel) and monochrome grids (grayscale).
    Searches for the 5-mm major grid fundamental (most reliable across DPIs) and refines with the
    1-mm harmonic when visible.
    """
    h, w = rgb.shape[:2]
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    chroma = np.abs(r - g) + np.abs(r - b)
    if float(np.mean(chroma)) > 4.0:
        # Colour grid: green/blue deficit relative to red isolates pink/red rulings cleanly
        grid_img = np.clip(r - 0.5 * (g + b), 0.0, 255.0)
        # Also support blue/green grids where red is lower than green/blue
        if float(np.percentile(grid_img, 95)) < 8.0:
            grid_img = np.abs(r - g) + np.abs(g - b)
    else:
        grid_img = 255.0 - cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Crop central 80% to exclude outer scanner border margins
    y0, y1 = int(0.10 * h), int(0.90 * h)
    x0, x1 = int(0.08 * w), int(0.92 * w)
    roi = grid_img[y0:y1, x0:x1]

    def _axis_px_per_mm(profile: np.ndarray, total_len_px: int, is_x: bool) -> float:
        p = profile.astype(np.float64) - np.mean(profile)
        k = max(5, int(round(len(p) / 25)) | 1)
        trend = cv2.GaussianBlur(p.reshape(1, -1), (k, 1), 0).ravel()
        p = p - trend
        # 16x zero-padded FFT + parabolic peak interpolation -> <0.01% scale error even when 1-mm lines are faint!
        n_fft = 1 << int(np.ceil(np.log2(max(len(p) * 16, 1024))))
        win = np.hanning(len(p))
        spec = np.abs(np.fft.rfft(p * win, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=1.0)  # cycles per pixel

        # Standard ECG sheet width is ~230..300 mm (46..60 major squares -> P_5mm in [W/72, W/32]).
        # Height varies by layout (160..320 mm -> P_5mm in [H/75, H/25]).
        # Lower floor to 6.0 px so low-resolution (~500-900 px) messaging images are not clamped;
        # bit-exact with 14.0 px for all normal-resolution sheets (W >= 1008 px).
        p5_min = max(6.0, total_len_px / (72.0 if is_x else 80.0))
        p5_max = min(140.0, total_len_px / (32.0 if is_x else 24.0))
        valid = (freqs >= 1.0 / p5_max) & (freqs <= 1.0 / p5_min)
        if not valid.any():
            return total_len_px / 250.0
        idxs = np.flatnonzero(valid)
        best_score = -1.0
        best_idx = int(idxs[0])
        for idx in idxs:
            s1 = float(spec[idx])
            s2 = float(spec[idx * 2]) if idx * 2 < len(spec) else 0.0
            s5 = float(spec[idx * 5]) if idx * 5 < len(spec) else 0.0
            score = s1 + 0.35 * s2 + 0.55 * s5
            if score > best_score:
                best_score = score
                best_idx = int(idx)

        if 1 <= best_idx < len(spec) - 1:
            y_l, y_c, y_r = spec[best_idx - 1], spec[best_idx], spec[best_idx + 1]
            denom = y_l - 2.0 * y_c + y_r
            delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-12 else 0.0
            best_f5 = (best_idx + float(np.clip(delta, -0.5, 0.5))) / float(n_fft)
        else:
            best_f5 = float(freqs[best_idx])

        p5 = 1.0 / max(best_f5, 1e-9)
        px_mm = p5 / 5.0
        f1_nom = 5.0 * best_f5
        if f1_nom < 0.48:
            c_idx = int(round(f1_nom * n_fft))
            lo, hi = max(1, c_idx - 32), min(len(spec) - 2, c_idx + 33)
            if hi > lo:
                sub_idx = lo + int(np.argmax(spec[lo:hi]))
                if spec[sub_idx] > 0.25 * spec[best_idx]:
                    y_l, y_c, y_r = spec[sub_idx - 1], spec[sub_idx], spec[sub_idx + 1]
                    denom = y_l - 2.0 * y_c + y_r
                    delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-12 else 0.0
                    f1_ref = (sub_idx + float(np.clip(delta, -0.5, 0.5))) / float(n_fft)
                    if f1_ref > 0:
                        px_mm = 1.0 / f1_ref
        return float(px_mm)

    px_mm_x = _axis_px_per_mm(roi.mean(axis=0), w, is_x=True)
    px_mm_y = _axis_px_per_mm(roi.mean(axis=1), h, is_x=False)
    if abs(px_mm_x - px_mm_y) / max(px_mm_x, px_mm_y) > 0.08:
        px_mm_y = px_mm_x
    return px_mm_x, px_mm_y


def _is_red_dominant_grid(rgb: np.ndarray) -> bool:
    """True for pink/red ECG paper (including faint pink-dot scans); False for green/olive/blue/B&W grids."""
    # Subsample 4x4 for speed (~0.2 ms on 2400x1600)
    sub = rgb[::4, ::4].astype(np.float32)
    red_excess = sub[:, :, 0] - 0.5 * (sub[:, :, 1] + sub[:, :, 2])
    return float(np.mean(red_excess)) > 1.0 and float(np.percentile(red_excess, 98)) >= 8.0


def _clean_grid_for_ocr(rgb: np.ndarray, px_mm: float) -> np.ndarray:
    """Color-agnostic grid cancellation for OCR and ink geometry (red, green, olive, blue, B&W, moiré).

    Combines brightest-channel (`max(R,G,B)`) luminance, chroma suppression (colored gridlines have
    high saturation while black ECG ink is achromatic), local illumination normalization (removing
    cast shadows and 3D crumple lighting gradients), and strip-wise column/row percentile
    subtraction (cancelling straight full-span major/minor gridlines while leaving compact text
    and waveforms intact on pure white paper).
    """
    f = rgb.astype(np.float32)
    v = np.max(f, axis=2)
    chroma = v - np.min(f, axis=2)
    sig = max(16.0, 4.5 * float(px_mm))
    bg = cv2.GaussianBlur(v, (0, 0), sigmaX=sig, sigmaY=sig)
    dark = np.clip((bg - v) - 0.65 * chroma, 0.0, 255.0)

    h, w = dark.shape
    band_h = max(48, h // 4)
    for y0 in range(0, h, band_h):
        y1 = min(h, y0 + band_h)
        if y1 - y0 >= 24:
            col_grid = np.percentile(dark[y0:y1, :], 45, axis=0, keepdims=True)
            dark[y0:y1, :] = np.clip(dark[y0:y1, :] - col_grid, 0.0, 255.0)
    band_w = max(80, w // 6)
    for x0 in range(0, w, band_w):
        x1 = min(w, x0 + band_w)
        if x1 - x0 >= 32:
            row_grid = np.percentile(dark[:, x0:x1], 40, axis=1, keepdims=True)
            dark[:, x0:x1] = np.clip(dark[:, x0:x1] - row_grid, 0.0, 255.0)

    p995 = float(np.percentile(dark, 99.5))
    floor = max(18.0, 0.18 * p995)
    scale = 255.0 / max(45.0, p995 - floor)
    ink = np.clip((dark - floor) * scale, 0.0, 255.0)
    gray = np.clip(255.0 - ink, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _isolate_text_from_clean(clean_rgb: np.ndarray, px_mm: float) -> np.ndarray:
    """Isolate compact text-sized components on an already grid-cancelled clean image."""
    gray = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2GRAY)
    ink = (gray < 185).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    out = np.full_like(clean_rgb, 255)
    min_h = max(4, int(round(0.75 * px_mm)))
    max_h = int(round(9.5 * px_mm))
    max_w = int(round(16.0 * px_mm))
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if min_h <= bh <= max_h and 1 <= bw <= max_w and area >= 5:
            mask = labels[y : y + bh, x : x + bw] == i
            out[y : y + bh, x : x + bw][mask] = clean_rgb[y : y + bh, x : x + bw][mask]
    return out


def _red_channel_enhanced_rgb(rgb: np.ndarray, px_mm: float) -> np.ndarray:
    """Suppress pink/red ECG grid via local illumination normalization, keeping dark/slate-gray ink crisp."""
    r = rgb[:, :, 0].astype(np.float32)
    sigma = max(12.0, 3.5 * px_mm)
    local_bg = cv2.GaussianBlur(r, (0, 0), sigmaX=sigma, sigmaY=sigma)
    diff = np.clip(local_bg - r, 0.0, 255.0)
    # Boost contrast so slate-gray hospital ink (diff ~ 40..80) becomes sharp dark text on pure white
    gray = np.clip(255.0 - diff * 2.6, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _isolate_text_only(rgb: np.ndarray, px_mm: float) -> np.ndarray:
    """Erase red/pink ECG grid and long connected ECG waveforms using local adaptive contrast."""
    r = rgb[:, :, 0].astype(np.float32)
    sigma = max(12.0, 3.5 * px_mm)
    local_bg = cv2.GaussianBlur(r, (0, 0), sigmaX=sigma, sigmaY=sigma)
    ink = ((local_bg - r) > np.maximum(22.0, 0.14 * local_bg)).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    clean = np.full_like(rgb, 255)
    min_h = max(4, int(round(0.8 * px_mm)))
    max_h = int(round(9.5 * px_mm))
    max_w = int(round(16.0 * px_mm))
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if min_h <= bh <= max_h and 1 <= bw <= max_w and area >= 5:
            mask = labels[y : y + bh, x : x + bw] == i
            clean[y : y + bh, x : x + bw][mask] = 0
    return clean


def _collect_ocr_lead_hits(
    all_obs: list[dict[str, Any]],
    *,
    x_off: float,
    y_off: float,
    region_w: float,
    region_h: float,
    full_h: int,
    px_mm: float,
    hits: list[dict[str, Any]],
    min_conf: float = 0.30,
) -> None:
    """Parse normalized OCR observations from a full page or tile into deduplicated lead hits."""
    for obs in all_obs:
        try:
            x, y, bw, bh = float(obs["x"]), float(obs["y"]), float(obs["width"]), float(obs["height"])
        except Exception:
            continue
        left = x_off + x * region_w
        right = x_off + (x + bw) * region_w
        top = y_off + max(0.0, (1.0 - y - bh) * region_h)
        bottom = y_off + min(float(region_h), (1.0 - y) * region_h)
        if top < 0.04 * full_h:
            continue
        box_w_px = max(0.0, right - left)
        box_h_px = max(0.0, bottom - top)
        # Reject grossly oversized non-label OCR boxes (e.g. entire waveform traces misread as 'I')
        if box_h_px > 14.0 * px_mm or box_w_px > 50.0 * px_mm:
            continue
        for cand in obs.get("candidates") or []:
            txt = str(cand.get("text") or "").strip()
            conf = float(cand.get("confidence") or 0.0)
            if conf < min_conf:
                continue
            if " " not in txt and box_w_px > 26.0 * px_mm:
                continue
            parsed = _normalize_lead_token(txt)
            if parsed is None and " " in txt:
                parsed = _normalize_lead_token(txt.split()[0])
            if parsed is not None:
                lead, inverted = parsed
                cx, cy = 0.5 * (left + right), 0.5 * (top + bottom)
                # Deduplicate overlapping detections from RapidOCR & Vision across passes/tiles
                dup = False
                for prev in hits:
                    if abs(prev["cx"] - cx) < 4.0 * px_mm and abs(prev["cy"] - cy) < 4.0 * px_mm:
                        if conf > prev["confidence"]:
                            prev.update(lead=lead, inverted=inverted, confidence=conf)
                        dup = True
                        break
                if not dup:
                    hits.append(
                        {
                            "lead": lead,
                            "inverted": inverted,
                            "confidence": conf,
                            "left": left,
                            "top": top,
                            "right": right,
                            "bottom": bottom,
                            "cx": cx,
                            "cy": cy,
                        }
                    )
                break


def _detect_lead_labels_ocr(
    rgb: np.ndarray,
    px_mm: float,
    *,
    enable_tiled: bool | str = True,
) -> list[dict[str, Any]]:
    """Detect printed lead label boxes via fast full-page pass + color-agnostic grid-cancelled tiled rescue."""
    from ecg_pipeline.lead_label_identity import (
        LABEL_OCR_ENGINE_ENV,
        _rapidocr_ocr_runner,
        read_local_text,
    )

    requested_ocr = os.environ.get(LABEL_OCR_ENGINE_ENV, "auto").strip().casefold()
    use_apple_vision = (requested_ocr == "apple-vision") or (
        requested_ocr == "auto" and sys.platform == "darwin"
    )
    ocr_runners = (
        (_rapidocr_ocr_runner, read_local_text)
        if use_apple_vision
        else (_rapidocr_ocr_runner,)
    )

    h, w = rgb.shape[:2]
    hits: list[dict[str, Any]] = []

    # Stage 1 (Fast path — preserves bit-exact behavior & speed on standard pink/red ECG sheets)
    text_only = _isolate_text_only(rgb, px_mm)
    enhanced = _red_channel_enhanced_rgb(rgb, px_mm)
    bgr_variants = [
        cv2.cvtColor(text_only, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
    ]
    stage1_obs: list[dict[str, Any]] = []
    if len(ocr_runners) > 1:
        # Run independent Apple Vision osascript subprocesses in parallel while main thread runs RapidOCR,
        # preserving exact original deterministic (variant, runner) observation order.
        from concurrent.futures import ThreadPoolExecutor

        vision_futs: list[Any] = []
        rapid_outs: list[list[dict[str, Any]]] = []
        with ThreadPoolExecutor(max_workers=len(bgr_variants)) as pool:
            for bgr_im in bgr_variants:
                vision_futs.append(pool.submit(read_local_text, bgr_im))
            for bgr_im in bgr_variants:
                try:
                    out_r = _rapidocr_ocr_runner(bgr_im)
                    rapid_outs.append(list(out_r.get("observations") or []))
                except Exception:
                    rapid_outs.append([])
            for r_obs, v_fut in zip(rapid_outs, vision_futs):
                stage1_obs.extend(r_obs)
                try:
                    out_v = v_fut.result()
                    stage1_obs.extend(out_v.get("observations") or [])
                except Exception:
                    continue
    else:
        for bgr_im in bgr_variants:
            for runner in ocr_runners:
                try:
                    out = runner(bgr_im)
                    stage1_obs.extend(out.get("observations") or [])
                except Exception:
                    continue
    _collect_ocr_lead_hits(
        stage1_obs,
        x_off=0.0,
        y_off=0.0,
        region_w=float(w),
        region_h=float(h),
        full_h=h,
        px_mm=px_mm,
        hits=hits,
        min_conf=0.30,
    )
    if len({ht["lead"] for ht in hits}) >= 6:
        return hits

    # Stage 2 (Color-agnostic grid-cancelled full-page pass for green/blue/olive/B&W/moiré/crumpled sheets)
    clean_rgb = _clean_grid_for_ocr(rgb, px_mm)
    clean_txt = _isolate_text_from_clean(clean_rgb, px_mm)
    stage2_bgrs = [cv2.cvtColor(var_rgb, cv2.COLOR_RGB2BGR) for var_rgb in (clean_txt, clean_rgb)]
    stage2_obs: list[dict[str, Any]] = []
    if len(ocr_runners) > 1:
        from concurrent.futures import ThreadPoolExecutor

        vision_futs_2: list[Any] = []
        rapid_outs_2: list[list[dict[str, Any]]] = []
        with ThreadPoolExecutor(max_workers=len(stage2_bgrs)) as pool:
            for bgr_im in stage2_bgrs:
                vision_futs_2.append(pool.submit(read_local_text, bgr_im))
            for bgr_im in stage2_bgrs:
                try:
                    out_r = _rapidocr_ocr_runner(bgr_im)
                    rapid_outs_2.append(list(out_r.get("observations") or []))
                except Exception:
                    rapid_outs_2.append([])
            for r_obs, v_fut in zip(rapid_outs_2, vision_futs_2):
                stage2_obs.extend(r_obs)
                try:
                    out_v = v_fut.result()
                    stage2_obs.extend(out_v.get("observations") or [])
                except Exception:
                    continue
    else:
        for bgr_im in stage2_bgrs:
            for runner in ocr_runners:
                try:
                    out = runner(bgr_im)
                    stage2_obs.extend(out.get("observations") or [])
                except Exception:
                    continue
    _collect_ocr_lead_hits(
        stage2_obs,
        x_off=0.0,
        y_off=0.0,
        region_w=float(w),
        region_h=float(h),
        full_h=h,
        px_mm=px_mm,
        hits=hits,
        min_conf=0.28,
    )
    if len({ht["lead"] for ht in hits}) >= 6:
        return hits

    run_tiled = (enable_tiled is True) or (enable_tiled == "auto" and len(hits) >= 1)
    if not run_tiled:
        return hits

    # Stage 3 (Tiled, resolution-normalized strip OCR for small/trace-touching/high-res/low-res labels)
    # Resize tiles toward ~11.5 px/mm so 2-3 mm labels sit at ~22-35 px tall in RapidOCR/Vision's sweet spot.
    target_px_mm = 11.5
    tile_scale = float(np.clip(target_px_mm / max(float(px_mm), 1.5), 1.0, 2.0))
    tile_configs = (
        (clean_rgb, 2, 3, tile_scale),
        (clean_txt, 2, 2, min(tile_scale, 1.5)),
    )
    for src_rgb, n_tr, n_tc, sc in tile_configs:
        ov_y = int(round(0.16 * h / n_tr))
        ov_x = int(round(0.16 * w / n_tc))
        for tr in range(n_tr):
            y0 = max(0, int(round(tr * h / n_tr)) - ov_y)
            y1 = min(h, int(round((tr + 1) * h / n_tr)) + ov_y)
            for tc in range(n_tc):
                x0 = max(0, int(round(tc * w / n_tc)) - ov_x)
                x1 = min(w, int(round((tc + 1) * w / n_tc)) + ov_x)
                if (y1 - y0) < 32 or (x1 - x0) < 32:
                    continue
                tile = src_rgb[y0:y1, x0:x1]
                # Skip blank white tiles with no ink to avoid redundant OCR calls
                if int((tile[:, :, 0] < 220).sum()) < 20:
                    continue
                if sc > 1.05:
                    tile = cv2.resize(tile, (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
                bgr_tile = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
                tile_obs: list[dict[str, Any]] = []
                for runner in ocr_runners:
                    try:
                        out = runner(bgr_tile)
                        tile_obs.extend(out.get("observations") or [])
                    except Exception:
                        continue
                _collect_ocr_lead_hits(
                    tile_obs,
                    x_off=float(x0),
                    y_off=float(y0),
                    region_w=float(x1 - x0),
                    region_h=float(y1 - y0),
                    full_h=h,
                    px_mm=px_mm,
                    hits=hits,
                    min_conf=0.25,
                )
        if len({ht["lead"] for ht in hits}) >= 5:
            break
    return hits


def _cluster_1d(values: list[float], tol: float) -> list[list[int]]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    clusters: list[list[int]] = []
    for idx in order:
        v = values[idx]
        if not clusters or abs(v - float(np.mean([values[j] for j in clusters[-1]]))) > tol:
            clusters.append([idx])
        else:
            clusters[-1].append(idx)
    return clusters


def _estimate_panel_baseline_y(
    rgb: np.ndarray,
    x0: float,
    x1: float,
    y_hint: float,
    px_per_mm_y: float,
    row_step_px: float,
    *,
    clean_gray: np.ndarray | None = None,
) -> float:
    """Locate the exact horizontal ECG trace baseline near a lead label via dark-ink row projection."""
    h, w = rgb.shape[:2]
    # Search within ±0.45 * row_step_px around label center (label sits either just above or just below baseline)
    search_rad = min(int(round(0.42 * row_step_px)), int(round(18.0 * px_per_mm_y)))
    ya = max(0, int(round(y_hint - search_rad)))
    yb = min(h, int(round(y_hint + search_rad)))
    xa = max(0, int(round(x0 + 3.0 * px_per_mm_y)))  # skip label text itself on far left
    xb = min(w, int(round(x1 - 2.0 * px_per_mm_y)))
    if yb - ya < 10 or xb - xa < 20:
        return float(y_hint)

    if clean_gray is not None:
        ink = clean_gray[ya:yb, xa:xb] < 195
    else:
        # Red channel suppresses pink/red grid while preserving black ECG ink (bit-exact on pink/red sheets)
        r_ch = rgb[ya:yb, xa:xb, 0].astype(np.float32)
        bg = float(np.percentile(r_ch, 90))
        ink = (bg - r_ch) > max(35.0, 0.25 * bg)
    # Mask out solid horizontal page-border / rule lines ONLY on wide full-width strips (>=120 mm)
    # where no real ECG trace stays on a single pixel row for >62% of 10 seconds (avoids ever
    # masking low-amplitude flat short panels such as 2.5s aVL!).
    if ink.shape[1] >= int(round(120.0 * px_per_mm_y)):
        row_fill = ink.mean(axis=1)
        border_rows = row_fill > 0.62
        if border_rows.any():
            border_dil = cv2.dilate(border_rows.astype(np.uint8).reshape(-1, 1), np.ones((9, 1), np.uint8)).ravel() > 0
            ink[border_dil, :] = False
    # Per-column dark-ink y-centroid, then take the median across all columns (robust to QRS spikes!)
    ys = []
    for c in range(0, ink.shape[1], 2):
        rows = np.flatnonzero(ink[:, c])
        if 1 <= rows.size <= int(round(6.0 * px_per_mm_y)):
            ys.append(float(np.median(rows)))
    if len(ys) >= 15:
        return float(ya + np.median(ys))
    return float(y_hint)


_CANONICAL_LAYOUT_GRIDS: dict[str, tuple[list[list[str]], bool]] = {
    "standard_3x4": ([["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]], False),
    "standard_6x2": ([["I", "V1"], ["II", "V2"], ["III", "V3"], ["aVR", "V4"], ["aVL", "V5"], ["aVF", "V6"]], False),
    "cabrera_6x2": ([["aVL", "V1"], ["I", "V2"], ["-aVR", "V3"], ["II", "V4"], ["aVF", "V5"], ["III", "V6"]], True),
    "standard_12x1": ([[l] for l in ALL_12_LEADS], False),
    "cabrera_12x1": ([[l] for l in ["aVL", "I", "-aVR", "II", "aVF", "III", "V1", "V2", "V3", "V4", "V5", "V6"]], True),
}


def _anchor_x_after_cal_pulse(
    ink_mask: np.ndarray,
    pulse_right_x: float,
    row_ys: list[float],
    px_mm_x: float,
    px_mm_y: float,
) -> float:
    """Compute exact physiological trace start `x0` after a verified calibration pulse's falling stem.

    Handles both:
      1. Blank white gap between the post-pulse horizontal foot and trace onset (e.g., `~1.0 mm` foot
         + `~1.8 mm` blank gap before trace starts -> anchors right on trace onset).
      2. Continuous trace immediately following the short `~1.65 mm` post-pulse horizontal foot.
    """
    h_img, w_img = ink_mask.shape[:2]
    xa = max(0, int(round(pulse_right_x + 0.5 * px_mm_x)))
    xb = min(w_img, int(round(pulse_right_x + 5.5 * px_mm_x)))
    if xb - xa >= 6 and row_ys:
        rad_y = max(3, int(round(3.5 * px_mm_y)))
        row_hits = np.zeros(xb - xa, dtype=np.float32)
        for yb in row_ys:
            ya = max(0, int(round(yb - rad_y)))
            yb2 = min(h_img, int(round(yb + rad_y + 1)))
            if yb2 > ya:
                row_hits += ink_mask[ya:yb2, xa:xb].any(axis=0).astype(np.float32)
        frac = row_hits / float(len(row_ys))
        # Look for a clean blank gap (>= 3 contiguous columns with < 25% of rows having ink)
        # followed by trace onset (>= 45% of rows having ink)
        gap_cols = frac < 0.25
        min_gap_px = max(3, int(round(0.45 * px_mm_x)))
        run = 0
        gap_end: int | None = None
        for idx_c in range(len(gap_cols)):
            if gap_cols[idx_c]:
                run += 1
            else:
                if run >= min_gap_px:
                    gap_end = idx_c
                    break
                run = 0
        if gap_end is not None:
            onset = np.flatnonzero(frac[gap_end:] >= 0.45)
            if onset.size > 0:
                return float(xa + gap_end + int(onset[0]))
    return float(pulse_right_x + 1.65 * px_mm_x)


def _detect_layout_geometry_fallback(
    rgb: np.ndarray,
    px_mm_x: float,
    px_mm_y: float,
    hits: list[dict[str, Any]],
    *,
    paper_speed_mm_s: float = 25.0,
    clean_gray: np.ndarray | None = None,
) -> UniversalLayoutDetection:
    """Geometry-first layout fallback when OCR recovers fewer than 3 canonical grid labels.

    Infers horizontal trace rows, active ECG bounding box, column dividers / calibration pulses,
    and reconciles against any 1-2 surviving OCR anchor hits so low-resolution, blurry, non-red,
    or heavily degraded sheets still produce a valid universal layout with explicit fallback metadata.
    """
    h_img, w_img = rgb.shape[:2]
    if clean_gray is None:
        clean_rgb = _clean_grid_for_ocr(rgb, 0.5 * (px_mm_x + px_mm_y))
        clean_gray = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2GRAY)

    trace_ink = (clean_gray < 195).astype(np.uint8)
    # Suppress thin full-width horizontal border lines (>75% of page width on a single row)
    full_row_fill = trace_ink.mean(axis=1)
    if (full_row_fill > 0.75).any():
        b_rows = cv2.dilate((full_row_fill > 0.75).astype(np.uint8).reshape(-1, 1), np.ones((7, 1), np.uint8)).ravel() > 0
        trace_ink[b_rows, :] = 0
    # Suppress top/bottom 2.5% page edge artifacts (bezels, footers, QR codes)
    y_guard = max(2, int(round(0.025 * h_img)))
    x_guard = max(2, int(round(0.01 * w_img)))
    roi_mask = np.zeros_like(trace_ink)
    roi_mask[y_guard : h_img - y_guard, x_guard : w_img - x_guard] = 1
    trace_ink = trace_ink & roi_mask

    # Identify active horizontal ECG rows by requiring substantial horizontal trace coverage (>=80 mm).
    # Smooth vertically with a narrow baseline kernel (~1.8 mm) so each ECG baseline forms one sharp peak.
    sig_y = max(2.0, 1.8 * px_mm_y)
    # Count per-y horizontal span using 5-mm vertical bands to robustly measure active trace width
    band_k = max(3, int(round(4.5 * px_mm_y)) | 1)
    dil_v = cv2.dilate(trace_ink, np.ones((band_k, 1), np.uint8))
    # Horizontal coverage of each y-band across the central 92% width
    row_cov = dil_v.mean(axis=1).astype(np.float32)
    # Require a row to cover at least 35% of image width (excludes QR codes / compact headers / footers!)
    active_y = np.flatnonzero(row_cov >= 0.35)
    if active_y.size < int(round(12.0 * px_mm_y)):
        # Relax slightly for very faint / sparse traces (still require >= 22% width coverage)
        active_y = np.flatnonzero(row_cov >= 0.22)
    if active_y.size < int(round(8.0 * px_mm_y)):
        raise RuntimeError(f"Universal layout geometry fallback found no active ECG trace rows (ocrHits={len(hits)})")

    ya_ecg = max(0, int(active_y[0]) - int(round(4.0 * px_mm_y)))
    yb_ecg = min(h_img, int(active_y[-1]) + int(round(4.0 * px_mm_y)))

    # Active horizontal trace span [x_left, x_right] across the ECG vertical band
    col_any = trace_ink[ya_ecg:yb_ecg, :].sum(axis=0).astype(np.float32)
    col_smooth = cv2.GaussianBlur(col_any.reshape(1, -1), (0, 0), sigmaX=max(2.0, 1.5 * px_mm_x)).ravel()
    active_x = np.flatnonzero(col_smooth >= max(0.5, 0.08 * float(np.percentile(col_smooth, 95))))
    if active_x.size < int(round(120.0 * px_mm_x)):
        x_left_ink = float(0.03 * w_img)
        x_right_ink = float(0.95 * w_img)
    else:
        x_left_ink = float(active_x[0])
        x_right_ink = float(active_x[-1])

    # Detect individual horizontal trace-row baseline centers within [ya_ecg, yb_ecg]
    xa_i, xb_i = int(round(x_left_ink)), min(w_img, int(round(x_right_ink)) + 1)

    def _find_row_peaks(ink_mask: np.ndarray, min_span_cov: float) -> list[int]:
        rp = ink_mask[:, xa_i:xb_i].mean(axis=1).astype(np.float32)
        rp[:ya_ecg] = 0.0
        rp[yb_ecg:] = 0.0
        rs = cv2.GaussianBlur(rp.reshape(-1, 1), (1, 0), sigmaX=0.0, sigmaY=sig_y).ravel()
        pmax = float(rs.max())
        if pmax < 1e-4:
            return []
        msep = max(6, int(round(8.2 * px_mm_y)))
        th = max(0.010, 0.22 * pmax)
        cands: list[tuple[float, int]] = []
        for y in range(max(1, ya_ecg), min(h_img - 1, yb_ecg)):
            v = float(rs[y])
            if v >= th and v >= float(rs[y - 1]) and v >= float(rs[y + 1]):
                y0b = max(0, y - int(round(3.0 * px_mm_y)))
                y1b = min(h_img, y + int(round(3.0 * px_mm_y)) + 1)
                scov = float(ink_mask[y0b:y1b, xa_i:xb_i].any(axis=0).mean())
                if scov >= min_span_cov:
                    cands.append((v, y))
        cands.sort(key=lambda t: t[0], reverse=True)
        picked: list[int] = []
        for _, py in cands:
            if all(abs(py - oy) >= msep for oy in picked):
                picked.append(py)
        picked.sort()
        # Reject spurious shadow/QRS secondary peaks when >7 peaks are found with irregular spacing:
        # true 12x1 layouts have tight, quasi-uniform vertical spacing (<=18 mm, spacing CV < 0.30).
        if len(picked) >= 8:
            gaps = np.diff(picked).astype(np.float64)
            med_gap = float(np.median(gaps))
            cv_gap = float(np.std(gaps) / max(med_gap, 1e-6))
            if med_gap > 18.0 * px_mm_y or cv_gap > 0.30:
                # Re-pick with stronger prominence + wider 13-mm separation to drop crease/QRS shoulders
                msep_wide = max(10, int(round(13.5 * px_mm_y)))
                th_hi = max(0.015, 0.34 * pmax)
                wide: list[int] = []
                for v, py in cands:
                    if v >= th_hi and all(abs(py - oy) >= msep_wide for oy in wide):
                        wide.append(py)
                wide.sort()
                if len(wide) >= 3:
                    picked = wide
        if len(picked) > 12:
            picked = sorted(sorted(picked, key=lambda y: float(rs[y]), reverse=True)[:12])
        return picked

    chosen_ys = _find_row_peaks(trace_ink, min_span_cov=0.40)
    if len(chosen_ys) < 3:
        # Fallback for faint/heavily blurred low-res scans where thin baselines drop below dark threshold
        faint_ink = ((clean_gray < 222).astype(np.uint8)) & roi_mask
        if (full_row_fill > 0.75).any():
            faint_ink[b_rows, :] = 0
        chosen_ys = _find_row_peaks(faint_ink, min_span_cov=0.22)
        if len(chosen_ys) >= 3:
            trace_ink = faint_ink

    n_rows_obs = len(chosen_ys)
    if n_rows_obs < 3:
        raise RuntimeError(f"Universal layout geometry fallback detected too few trace rows ({n_rows_obs}, ocrHits={len(hits)})")

    # Estimate nominal col-0 start (check if left-edge 5-mm calibration pulse sits before 250-mm active traces)
    full_w_px = 250.0 * px_mm_x
    span_ink_mm = (x_right_ink - x_left_ink) / max(px_mm_x, 1e-6)
    if 254.0 <= span_ink_mm <= 272.0:
        # Active ECG + ~5-12 mm left calibration pulse: right end of trace is cleanly at x0 + 250 mm
        x0_est = x_right_ink - full_w_px
    elif span_ink_mm > 272.0:
        # Extra right/left margins (e.g. 6x2 dual cal pulses or right margin text): offset ~6 mm past left ink
        x0_est = x_left_ink + 6.0 * px_mm_x
    else:
        x0_est = x_left_ink
    x0_est = float(np.clip(x0_est, 0.0, max(0.0, float(w_img) - 200.0 * px_mm_x)))

    row_step_est = float(np.median(np.diff(chosen_ys))) if n_rows_obs >= 2 else 30.0 * px_mm_y

    # Determine canonical layout family (preferring any valid 1-2 OCR anchor hits when compatible with n_rows_obs)
    chosen_base: str | None = None
    chosen_n_rhy: int = 0
    matched_ocr_count = 0

    if hits:
        best_ocr_fb: tuple[tuple[int, float], str, int, float] | None = None
        compat_cands: list[tuple[str, int]] = []
        if 3 <= n_rows_obs <= 6:
            compat_cands.append(("standard_3x4", max(0, min(3, n_rows_obs - 3))))
        if 6 <= n_rows_obs <= 7:
            compat_cands.append(("standard_6x2", max(0, min(1, n_rows_obs - 6))))
            compat_cands.append(("cabrera_6x2", max(0, min(1, n_rows_obs - 6))))
        if n_rows_obs >= 10:
            compat_cands.append(("standard_12x1", 0))
            compat_cands.append(("cabrera_12x1", 0))

        for cname, n_rhy_c in compat_cands:
            gspec, _ = _CANONICAL_LAYOUT_GRIDS[cname]
            Rc, Cc = len(gspec), len(gspec[0])
            if n_rows_obs < Rc:
                continue
            col_step_c = (250.0 / Cc) * px_mm_x
            lead_to_rc = {}
            for ri in range(Rc):
                for ci in range(Cc):
                    tok = gspec[ri][ci]
                    lead_to_rc[tok[1:] if tok.startswith("-") else tok] = (ri, ci)
            x_tol = max(22.0, 0.26 * col_step_c)
            y_tol = max(16.0, 0.42 * row_step_est)
            x_fits: list[float] = []
            errs: list[float] = []
            used_cells: set[tuple[int, int]] = set()
            for ht in hits:
                ld = ht["lead"]
                if ld not in lead_to_rc:
                    continue
                ri, ci = lead_to_rc[ld]
                if (ri, ci) in used_cells:
                    continue
                ey = abs(ht["cy"] - float(chosen_ys[ri]))
                ex = abs(ht["left"] - (x0_est + ci * col_step_c))
                if ey <= y_tol and ex <= x_tol:
                    used_cells.add((ri, ci))
                    x_fits.append(ht["left"] - ci * col_step_c)
                    errs.append(ex + ey)
            if used_cells:
                x0_fit = float(np.median(x_fits))
                # mild penalty for Cabrera unless -aVR explicitly seen
                is_cab = cname.startswith("cabrera")
                has_neg = any(ht["lead"] == "aVR" and ht["inverted"] for ht in hits)
                sc = (len(used_cells), (0.5 if (is_cab and has_neg) else (-0.5 if is_cab else 0.0)) - 1e-4 * float(np.mean(errs)))
                if best_ocr_fb is None or sc > best_ocr_fb[0]:
                    best_ocr_fb = (sc, cname, n_rhy_c, x0_fit)
        if best_ocr_fb is not None:
            matched_ocr_count = int(best_ocr_fb[0][0])
            chosen_base = best_ocr_fb[1]
            chosen_n_rhy = best_ocr_fb[2]
            if abs(best_ocr_fb[3] - x0_est) <= 20.0 * px_mm_x:
                x0_est = max(0.0, best_ocr_fb[3] - 0.8 * px_mm_x)

    if chosen_base is None:
        if n_rows_obs >= 10:
            chosen_base, chosen_n_rhy = "standard_12x1", 0
        elif n_rows_obs == 7:
            chosen_base, chosen_n_rhy = "standard_6x2", 1
        elif n_rows_obs == 6:
            # Distinguish standard_6x2 vs standard_3x4_with_r3 via 4-column boundary activity on rows 0..2 vs 3..5.
            # On 3x4+3R, cols 1 & 3 (62.5 mm & 187.5 mm) have vertical dividers/label gaps on rows 0..2 but NOT rows 3..5;
            # on 6x2, all 6 rows have a break/label/cal-pulse at 125 mm and continuous traces across 62.5 & 187.5 mm.
            def _boundary_activity(y_list: list[int], x_mm_list: tuple[float, ...]) -> float:
                score_b = 0.0
                rad_x = max(2, int(round(2.5 * px_mm_x)))
                rad_y = max(4, int(round(5.5 * px_mm_y)))
                for xm in x_mm_list:
                    xc = int(round(x0_est + xm * px_mm_x))
                    xl = max(0, xc - rad_x)
                    xr = min(w_img, xc + rad_x + 1)
                    if xr <= xl + 1:
                        continue
                    for yb in y_list:
                        y0b = max(0, yb - rad_y)
                        y1b = min(h_img, yb + rad_y + 1)
                        patch = trace_ink[y0b:y1b, xl:xr]
                        # Vertical tall ink (separator/label/cal-pulse) vs background trace
                        score_b += float(patch.mean(axis=0).max())
                return score_b / max(1, len(y_list) * len(x_mm_list))

            top3_4col = _boundary_activity(chosen_ys[:3], (62.5, 187.5))
            bot3_4col = _boundary_activity(chosen_ys[3:6], (62.5, 187.5))
            all6_mid = _boundary_activity(chosen_ys[:6], (125.0,))
            # Check gap between row 2 and row 3 (3x4+3R sometimes adds a slight extra gap before rhythm strips)
            gaps = np.diff(chosen_ys)
            mid_gap_ratio = float(gaps[2]) / max(1.0, float(np.median([gaps[0], gaps[1], gaps[3], gaps[4]])))
            is_3x4_r3 = ((top3_4col - bot3_4col) > 0.08 and top3_4col > all6_mid * 0.90) or (mid_gap_ratio > 1.28)
            if is_3x4_r3:
                chosen_base, chosen_n_rhy = "standard_3x4", 3
            else:
                chosen_base, chosen_n_rhy = "standard_6x2", 0
        elif n_rows_obs == 5:
            chosen_base, chosen_n_rhy = "standard_3x4", 2
        elif n_rows_obs == 4:
            chosen_base, chosen_n_rhy = "standard_3x4", 1
        else:
            chosen_base, chosen_n_rhy = "standard_3x4", 0

    grid_spec, is_cabrera = _CANONICAL_LAYOUT_GRIDS[chosen_base]
    R, C = len(grid_spec), len(grid_spec[0])
    # If n_rows_obs < R (e.g. 10-11 rows detected for 12x1), interpolate full R rows cleanly
    if n_rows_obs >= R:
        main_row_ys = [float(y) for y in chosen_ys[:R]]
        rhy_row_ys = [float(y) for y in chosen_ys[R : R + chosen_n_rhy]]
    else:
        y0_f = float(chosen_ys[0])
        step_f = (float(chosen_ys[-1]) - y0_f) / max(1, R - 1)
        main_row_ys = [y0_f + r * step_f for r in range(R)]
        rhy_row_ys = []
        chosen_n_rhy = 0

    panel_dur_s = (10.0 / float(C)) * (25.0 / paper_speed_mm_s)
    panel_w_px = (250.0 / float(C)) * px_mm_x
    row_step_px = float(np.median(np.diff(main_row_ys))) if len(main_row_ys) >= 2 else row_step_est

    # Trim left-edge (and mid-page 6x2 Col-1) calibration pulses deterministically when present
    col_starts_fb = [x0_est + c_idx * panel_w_px for c_idx in range(C)]
    try:
        from ecg_pipeline.cleanroom.calibration_and_gaps import measure_cleanroom_calibration_pulses

        cal_fb0 = measure_cleanroom_calibration_pulses(
            rgb,
            px_per_mm_x=px_mm_x,
            px_per_mm_y=px_mm_y,
            row_baselines_px=main_row_ys,
            col0_x_start_px=x0_est,
            search_left_mm=16.0,
            search_right_mm=14.0,
            clean_gray=clean_gray,
        )
        if cal_fb0["pulseDetectedRows"] >= max(2, R // 2) and cal_fb0["pulseRightXpx"] is not None:
            x0_cal_fb = _anchor_x_after_cal_pulse(
                trace_ink > 0, float(cal_fb0["pulseRightXpx"]), main_row_ys, px_mm_x, px_mm_y
            )
            if 0.0 <= x0_cal_fb <= float(w_img) - 180.0 * px_mm_x:
                x0_est = x0_cal_fb
                col_starts_fb = [x0_est + c_idx * panel_w_px for c_idx in range(C)]
        if C == 2:
            cal_fb1 = measure_cleanroom_calibration_pulses(
                rgb,
                px_per_mm_x=px_mm_x,
                px_per_mm_y=px_mm_y,
                row_baselines_px=main_row_ys,
                col0_x_start_px=col_starts_fb[0] + panel_w_px,
                search_left_mm=6.0,
                search_right_mm=24.0,
                clean_gray=clean_gray,
            )
            if cal_fb1["pulseDetectedRows"] >= max(2, R // 2) and cal_fb1["pulseRightXpx"] is not None:
                x1_cal_fb = _anchor_x_after_cal_pulse(
                    trace_ink > 0, float(cal_fb1["pulseRightXpx"]), main_row_ys, px_mm_x, px_mm_y
                )
                if col_starts_fb[0] + panel_w_px - 2.0 * px_mm_x <= x1_cal_fb <= float(w_img) - 80.0 * px_mm_x:
                    col_starts_fb[1] = x1_cal_fb
    except Exception:
        pass

    panels: list[DetectedPanel] = []
    for r_idx in range(R):
        y_hint = main_row_ys[r_idx]
        row_panels: list[DetectedPanel] = []
        for c_idx in range(C):
            spec_tok = grid_spec[r_idx][c_idx]
            inv = spec_tok.startswith("-")
            lead = spec_tok[1:] if inv else spec_tok
            x0 = col_starts_fb[c_idx]
            x1 = x0 + panel_w_px
            y_base = _estimate_panel_baseline_y(
                rgb, x0, x1, y_hint, px_mm_y, row_step_px, clean_gray=clean_gray
            )
            row_panels.append(
                DetectedPanel(
                    lead=lead,
                    inverted=inv,
                    row_idx=r_idx,
                    col_idx=c_idx,
                    is_rhythm=False,
                    x_start_px=x0,
                    x_end_px=x1,
                    y_baseline_px=y_base,
                    duration_s=panel_dur_s,
                    label_box=(x0, y_hint - 10, x0 + 30, y_hint + 10),
                )
            )
        if len(row_panels) >= 2:
            row_med_y = float(np.median([p.y_baseline_px for p in row_panels]))
            for p in row_panels:
                if abs(p.y_baseline_px - row_med_y) > 4.0 * px_mm_y:
                    p.y_baseline_px = row_med_y
        panels.extend(row_panels)

    default_rhy_leads = ["II", "V1", "V5"] if chosen_n_rhy >= 3 else ["II", "V1", "V5"]
    for ri, yr in enumerate(rhy_row_ys):
        r_lead = default_rhy_leads[ri] if ri < len(default_rhy_leads) else "II"
        x0 = x0_est
        x1 = x0 + full_w_px
        y_base = _estimate_panel_baseline_y(
            rgb, x0, x1, yr, px_mm_y, row_step_px, clean_gray=clean_gray
        )
        panels.append(
            DetectedPanel(
                lead=r_lead,
                inverted=False,
                row_idx=R + ri,
                col_idx=0,
                is_rhythm=True,
                x_start_px=x0,
                x_end_px=x1,
                y_baseline_px=y_base,
                duration_s=10.0 * (25.0 / paper_speed_mm_s),
                label_box=(x0, yr - 10, x0 + 30, yr + 10),
            )
        )

    n_rhy = len(rhy_row_ys)
    lname = f"{chosen_base}_with_r{n_rhy}" if n_rhy > 0 else chosen_base
    return UniversalLayoutDetection(
        layout_name=lname,
        px_per_mm_x=px_mm_x,
        px_per_mm_y=px_mm_y,
        n_rows=R,
        n_cols=C,
        n_rhythm_rows=n_rhy,
        is_cabrera=is_cabrera,
        panels=panels,
        metadata={
            "pxPerMmX": round(px_mm_x, 4),
            "pxPerMmY": round(px_mm_y, 4),
            "labelsDetected": len(hits),
            "matchedGridLabels": matched_ocr_count,
            "layoutName": lname,
            "layoutFallback": True,
            "layoutConfidence": "geometry_fallback",
            "fallbackRowCount": n_rows_obs,
        },
    )


def detect_universal_layout(
    rgb: np.ndarray,
    *,
    paper_speed_mm_s: float = 25.0,
    allow_geometry_fallback: bool = True,
    enable_tiled_ocr: bool | str = True,
    precomputed_hits: list[dict[str, Any]] | None = None,
) -> UniversalLayoutDetection:
    """Detect arbitrary ECG layout (3x4+1r, 3x4+3r, 6x2, 12x1, Cabrera) and every lead panel."""
    px_mm_x, px_mm_y = estimate_grid_px_per_mm(rgb)
    if precomputed_hits is not None:
        hits = precomputed_hits
    elif enable_tiled_ocr is True:
        hits = _detect_lead_labels_ocr(rgb, px_mm_x)
    else:
        hits = _detect_lead_labels_ocr(rgb, px_mm_x, enable_tiled=enable_tiled_ocr)
    is_red_grid = _is_red_dominant_grid(rgb)
    clean_gray_nonred: np.ndarray | None = None
    if not is_red_grid:
        clean_gray_nonred = cv2.cvtColor(_clean_grid_for_ocr(rgb, 0.5 * (px_mm_x + px_mm_y)), cv2.COLOR_RGB2GRAY)

    if len(hits) < 3:
        if allow_geometry_fallback:
            return _detect_layout_geometry_fallback(
                rgb,
                px_mm_x,
                px_mm_y,
                hits,
                paper_speed_mm_s=paper_speed_mm_s,
                clean_gray=clean_gray_nonred,
            )
        raise RuntimeError(f"Universal layout detector found too few lead labels ({len(hits)})")

    # Robust RANSAC/Hough canonical grid matching over ALL OCR hits.
    # Immune to spurious header/footer text, missed columns (e.g. thin 'I/II/III'), or missed rows!
    h_img, w_img = rgb.shape[:2]
    if clean_gray_nonred is not None:
        dark_ink_pre = clean_gray_nonred < 195
    else:
        r_pre = rgb[:, :, 0].astype(np.float32)
        sigma_pre = max(12.0, 3.5 * px_mm_x)
        bg_pre = cv2.GaussianBlur(r_pre, (0, 0), sigmaX=sigma_pre, sigmaY=sigma_pre)
        dark_ink_pre = (bg_pre - r_pre) > np.maximum(38.0, 0.25 * bg_pre)

    best_match = None
    row_mm_bounds = {3: (18.0, 58.0), 6: (12.0, 44.0), 12: (7.5, 28.0)}
    for cand_name, (grid_spec, cand_cabrera) in _CANONICAL_LAYOUT_GRIDS.items():
        R, C = len(grid_spec), len(grid_spec[0])
        col_mm_nom = 250.0 / C
        col_step_nom = col_mm_nom * px_mm_x
        r_min_px = row_mm_bounds[R][0] * px_mm_y
        r_max_px = row_mm_bounds[R][1] * px_mm_y

        lead_to_rc: dict[str, tuple[int, int]] = {}
        for r_i in range(R):
            for c_i in range(C):
                tok = grid_spec[r_i][c_i]
                lead_to_rc[tok[1:] if tok.startswith("-") else tok] = (r_i, c_i)

        cand_hits = [(hi, hits[hi], lead_to_rc[hits[hi]["lead"]]) for hi in range(len(hits)) if hits[hi]["lead"] in lead_to_rc]
        if len(cand_hits) < 3:
            continue

        # Collect candidate x-origins (quantized to ~2 mm to avoid redundant scoring)
        x_orig_cands: list[float] = []
        seen_x: set[int] = set()
        for _, ht, (_, c_i) in cand_hits:
            xo = ht["left"] - c_i * col_step_nom
            q = int(round(xo / max(1.0, 2.0 * px_mm_x)))
            if q not in seen_x:
                seen_x.add(q)
                x_orig_cands.append(xo)

        # Collect candidate (y_origin, row_step) pairs from any two hits in different canonical rows
        yr_cands: list[tuple[float, float]] = []
        seen_yr: set[tuple[int, int]] = set()
        for idx_a in range(len(cand_hits)):
            _, ha, (ra, _) = cand_hits[idx_a]
            for idx_b in range(idx_a + 1, len(cand_hits)):
                _, hb, (rb, _) = cand_hits[idx_b]
                if ra == rb:
                    continue
                rstep = (hb["cy"] - ha["cy"]) / float(rb - ra)
                if not (r_min_px <= rstep <= r_max_px):
                    continue
                yo = ha["cy"] - ra * rstep
                qy = int(round(yo / max(1.0, 2.0 * px_mm_y)))
                qr = int(round(rstep / max(1.0, 1.5 * px_mm_y)))
                if (qy, qr) not in seen_yr:
                    seen_yr.add((qy, qr))
                    yr_cands.append((yo, rstep))

        # Fallback single-row step hypothesis if only one canonical row had OCR hits
        if not yr_cands:
            def_step = (36.0 if R == 3 else (28.0 if R == 6 else 18.0)) * px_mm_y
            for _, ha, (ra, _) in cand_hits:
                yr_cands.append((ha["cy"] - ra * def_step, def_step))

        x_tol = max(18.0, 0.24 * col_step_nom)
        for xo in x_orig_cands:
            # Physical horizontal page-bounds check: reject layouts shifted far off left/right edges
            # (prevents 6x2 matching cols 1&3 of a 3x4 sheet while hanging ~300 px past the right edge).
            if xo < -12.0 * px_mm_x or (xo + C * col_step_nom) > (w_img + 20.0 * px_mm_x):
                continue
            # Pre-filter hits matching x within x_tol
            x_ok = [
                (hi, ht, rc)
                for hi, ht, rc in cand_hits
                if abs(ht["left"] - (xo + rc[1] * col_step_nom)) <= x_tol
            ]
            if len(x_ok) < 3:
                continue
            for yo, rstep in yr_cands:
                # Physical vertical page-bounds check: all R canonical rows must fit inside the page!
                if yo < -3.5 * px_mm_y or (yo + (R - 1) * rstep) > (h_img + 3.5 * px_mm_y):
                    continue
                y_tol = max(14.0, 0.28 * rstep)
                matched_cells: dict[tuple[int, int], tuple[float, int, dict[str, Any]]] = {}
                for hi, ht, (r_i, c_i) in x_ok:
                    err_y = abs(ht["cy"] - (yo + r_i * rstep))
                    if err_y <= y_tol:
                        err_x = abs(ht["left"] - (xo + c_i * col_step_nom))
                        err = err_x + err_y
                        prev = matched_cells.get((r_i, c_i))
                        if prev is None or err < prev[0]:
                            matched_cells[(r_i, c_i)] = (err, hi, ht)
                n_m = len(matched_cells)
                if n_m < 3:
                    continue
                matched_his = {hi for _, hi, _ in matched_cells.values()}
                has_neg_avr = any(ht["lead"] == "aVR" and ht["inverted"] for _, _, ht in matched_cells.values())
                cab_bonus = 0.5 if (cand_cabrera and has_neg_avr) else (0.0 if not cand_cabrera else -0.25)
                # Mild tie-breaker (< 0.5, never overrides an extra matched grid lead):
                # reward consistent rhythm-strip OCR labels below row R-1 near xo, and penalize
                # layouts that leave a wide ECG column of real traces sitting to the left of xo.
                rhy_bonus = 0.0
                if R == 3 and C == 4:
                    n_rhy_hits = sum(
                        1
                        for hi, ht in enumerate(hits)
                        if hi not in matched_his
                        and ht["cy"] > yo + (R - 0.35) * rstep
                        and abs(ht["left"] - xo) <= max(25.0, 0.35 * col_step_nom)
                    )
                    rhy_bonus = min(0.35, 0.20 * n_rhy_hits)
                left_orphan_pen = 0.0
                if xo > 35.0 * px_mm_x:
                    ya_o = max(0, int(round(yo - 0.3 * rstep)))
                    yb_o = min(h_img, int(round(yo + (R - 0.5) * rstep)))
                    xa_o = max(0, int(round(xo - 40.0 * px_mm_x)))
                    xb_o = max(xa_o + 1, int(round(xo - 8.0 * px_mm_x)))
                    if yb_o > ya_o + 10 and xb_o > xa_o + 20:
                        if float(dark_ink_pre[ya_o:yb_o, xa_o:xb_o].any(axis=0).mean()) > 0.45:
                            left_orphan_pen = 0.35
                mean_err = float(np.mean([e for e, _, _ in matched_cells.values()]))
                score_key = (n_m + cab_bonus + rhy_bonus - left_orphan_pen, -mean_err)
                if best_match is None or score_key > best_match[0]:
                    y_anchors = [(r_i, ht["cy"]) for (r_i, _), (_, _, ht) in matched_cells.items()]
                    x_anchors = [(c_i, ht["left"]) for (_, c_i), (_, _, ht) in matched_cells.items()]
                    best_match = (
                        score_key,
                        n_m,
                        cand_name,
                        grid_spec,
                        cand_cabrera,
                        y_anchors,
                        x_anchors,
                        col_step_nom,
                        rstep,
                        yo,
                        matched_his,
                    )

    if best_match is None or best_match[1] < 3:
        if allow_geometry_fallback:
            return _detect_layout_geometry_fallback(
                rgb,
                px_mm_x,
                px_mm_y,
                hits,
                paper_speed_mm_s=paper_speed_mm_s,
                clean_gray=clean_gray_nonred,
            )
        raise RuntimeError(f"Could not match detected labels ({len(hits)}) to any standard ECG grid")

    (_, n_matched, base_layout, grid_spec, is_cabrera, y_anchors, x_anchors, col_step_nom, row_step_px, y_origin, matched_his) = best_match
    R, C = len(grid_spec), len(grid_spec[0])
    # Reconstruct all C column x-positions cleanly from matched x_anchors + exact FFT col_step_nom!
    x_origin_fit = float(np.median([lx - c * col_step_nom for c, lx in x_anchors]))
    col_xs = [x_origin_fit + c * col_step_nom for c in range(C)]
    # Fit exact linear row_y(r) = y_origin + r * row_step_px from matched anchors
    if len(y_anchors) >= 2:
        rs_arr = np.array([a[0] for a in y_anchors], dtype=np.float64)
        ys_arr = np.array([a[1] for a in y_anchors], dtype=np.float64)
        if np.std(rs_arr) > 1e-6:
            slope, intercept = np.polyfit(rs_arr, ys_arr, 1)
            row_step_px = float(slope)
            y_origin = float(intercept)
        else:
            y_origin = float(np.median(ys_arr) - rs_arr[0] * row_step_px)

    # Identify OCR-detected rhythm strips sitting below the main R rows near col 0.
    # Cluster overlapping/same-row hits within 0.45 * row_step_px so two detections on one
    # physical rhythm strip (e.g. a spurious waveform box + the true 'II' label) never
    # manufacture a second phantom off-page rhythm row!
    rhy_cand_his = [
        hi
        for hi, ht in enumerate(hits)
        if hi not in matched_his
        and ht["cy"] > y_origin + (R - 0.35) * row_step_px
        and abs(ht["left"] - x_origin_fit) <= max(25.0, 0.35 * col_step_nom)
        and (float(ht["bottom"]) - float(ht["top"])) <= 14.0 * px_mm_y
        and (float(ht["right"]) - float(ht["left"])) <= 50.0 * px_mm_x
    ]
    rhythm_rc: list[list[int]] = []
    if rhy_cand_his:
        rhy_clusters = _cluster_1d([float(hits[hi]["cy"]) for hi in rhy_cand_his], tol=0.45 * row_step_px)
        for cl in rhy_clusters:
            best_hi = max(
                (rhy_cand_his[j] for j in cl),
                key=lambda hi: (
                    float(hits[hi].get("confidence", 0.0)),
                    -max(0.0, float(hits[hi]["right"]) - float(hits[hi]["left"]))
                    * max(0.0, float(hits[hi]["bottom"]) - float(hits[hi]["top"])),
                ),
            )
            rhythm_rc.append([best_hi])

    # Panel physical duration & width
    if C == 4:
        col_step_px = float(np.median(np.diff(col_xs)))
        panel_dur_s = 2.5 * (25.0 / paper_speed_mm_s)
    elif C == 2:
        col_step_px = float(np.median(np.diff(col_xs)))
        panel_dur_s = 5.0 * (25.0 / paper_speed_mm_s)
    else:
        col_step_px = 250.0 * px_mm_x
        panel_dur_s = 10.0 * (25.0 / paper_speed_mm_s)

    expected_col_mm = panel_dur_s * paper_speed_mm_s
    # Keep the sub-pixel-accurate 2D grid FFT scale when it agrees with OCR column spacing;
    # only fall back to OCR column spacing on gridless paper where FFT disagrees substantially.
    if C in (2, 4):
        col_px_mm = col_step_px / expected_col_mm
        if abs(col_px_mm - px_mm_x) / max(px_mm_x, 1e-6) > 0.08 and col_px_mm > 2.0:
            px_mm_x = col_px_mm
            if abs(px_mm_x - px_mm_y) / max(px_mm_x, px_mm_y) > 0.08:
                px_mm_y = px_mm_x

    panel_w_px = expected_col_mm * px_mm_x
    full_w_px = 250.0 * px_mm_x

    # Preserve genuine inter-column horizontal gaps (e.g. +5 mm blank gaps on 3x4 or +15 mm mid-page
    # Col-1 calibration pulses on 6x2) when >=2 distinct OCR columns agree linearly, while keeping
    # zero-gap standard sheets (|gap_mm| < 2.5 mm, including Emory Dev-40 & All-7) 100% bit-exact!
    col_step_use = panel_w_px
    if C in (2, 4):
        col_med_xs: dict[int, float] = {}
        for c_i in range(C):
            c_vals = [lx for c, lx in x_anchors if c == c_i]
            if c_vals:
                col_med_xs[c_i] = float(np.median(c_vals))
        if len(col_med_xs) >= 2:
            cs_obs = np.array(sorted(col_med_xs.keys()), dtype=np.float64)
            xs_obs = np.array([col_med_xs[int(c)] for c in cs_obs], dtype=np.float64)
            slope_x, inter_x = np.polyfit(cs_obs, xs_obs, 1)
            max_res_mm = float(np.max(np.abs(xs_obs - (inter_x + slope_x * cs_obs)))) / max(px_mm_x, 1e-6)
            gap_mm = (float(slope_x) - panel_w_px) / max(px_mm_x, 1e-6)
            max_gap_mm = 24.0 if C == 2 else 14.0
            if (
                2.5 <= gap_mm <= max_gap_mm
                and max_res_mm <= 2.5
                and inter_x >= -8.0 * px_mm_x
                and (inter_x + (C - 1) * float(slope_x) + panel_w_px) <= (float(rgb.shape[1]) + 15.0 * px_mm_x)
            ):
                col_step_use = float(slope_x)
                x_origin_fit = float(inter_x)
                col_xs = [x_origin_fit + c * col_step_use for c in range(C)]

    # Refine col 0 x_start:
    # For 4-column ECGs (3x4), col 1..3 have NO calibration pulse (only clean lead starts/separators),
    # so anchor x0_col0 from col 1..3 labels/separators first to avoid snapping onto col 0's cal pulse!
    if clean_gray_nonred is not None:
        ink_full = clean_gray_nonred < 195
        sep_ink_full = clean_gray_nonred < 170
    else:
        r_ch_full = rgb[:, :, 0].astype(np.float32)
        sigma_bg = max(12.0, 3.5 * px_mm_x)
        local_bg_full = cv2.GaussianBlur(r_ch_full, (0, 0), sigmaX=sigma_bg, sigmaY=sigma_bg)
        ink_full = (local_bg_full - r_ch_full) > np.maximum(22.0, 0.14 * local_bg_full)
        sep_ink_full = (local_bg_full - r_ch_full) > np.maximum(38.0, 0.25 * local_bg_full)

    row_y_bases_rough = [
        _estimate_panel_baseline_y(
            rgb,
            col_xs[0],
            col_xs[0] + panel_w_px,
            y_origin + r * row_step_px,
            px_mm_y,
            row_step_px,
            clean_gray=clean_gray_nonred,
        )
        for r in range(R)
    ]

    x0_col0: float | None = None
    has_verified_sep = False
    sep_by_col: dict[int, float] = {}
    if C == 4 and len(col_xs) >= 4:
        # Look for crisp black vertical separator ticks just left of col 1, 2, 3 label boxes.
        # Use strict dark-ink thresholding AND subtract the inter-row vertical profile so
        # continuous 5-mm red/dark gridlines on shadowed phone photos can never masquerade as
        # local baseline separator ticks!
        sep_ink = sep_ink_full
        gap_bands: list[tuple[int, int]] = []
        for r_i in range(len(row_y_bases_rough) - 1):
            gy0 = int(round(row_y_bases_rough[r_i] + 0.34 * row_step_px))
            gy1 = int(round(row_y_bases_rough[r_i + 1] - 0.34 * row_step_px))
            gy0 = max(0, gy0)
            gy1 = min(rgb.shape[0], gy1)
            if gy1 - gy0 >= max(6, int(round(2.0 * px_mm_y))):
                gap_bands.append((gy0, gy1))

        inter_sep_by_col: dict[int, float] = {}
        margin_top_y1 = max(0, int(round(row_y_bases_rough[0] - 0.55 * row_step_px)))
        margin_top_y0 = max(0, int(round(margin_top_y1 - 8.0 * px_mm_y)))
        for c_i in (1, 2, 3):
            sx_lo = max(0, int(round(col_xs[c_i] - 3.5 * px_mm_x)))
            sx_hi = min(rgb.shape[1] - 1, int(round(col_xs[c_i] + 2.0 * px_mm_x)))
            if sx_hi > sx_lo + 2:
                fg_prof = np.zeros(sx_hi - sx_lo, dtype=np.float32)
                for yb in row_y_bases_rough:
                    ya = max(0, int(round(yb - 5.5 * px_mm_y)))
                    yb2 = min(rgb.shape[0], int(round(yb + 5.5 * px_mm_y)))
                    fg_prof += sep_ink[ya:yb2, sx_lo:sx_hi].mean(axis=0)
                if gap_bands:
                    bg_prof = np.zeros(sx_hi - sx_lo, dtype=np.float32)
                    for gy0, gy1 in gap_bands:
                        bg_prof += sep_ink[gy0:gy1, sx_lo:sx_hi].mean(axis=0)
                    bg_prof_scaled = bg_prof * (float(len(row_y_bases_rough)) / float(len(gap_bands)))
                    vert_prof = np.maximum(0.0, fg_prof - bg_prof_scaled)
                    # Also check inter-row separator bars (e.g. digital vendors drawing bars between rows,
                    # verified absent in the top page margin so full-height gridlines are rejected!)
                    margin_prof = (
                        sep_ink[margin_top_y0:margin_top_y1, sx_lo:sx_hi].mean(axis=0)
                        if margin_top_y1 - margin_top_y0 >= 6
                        else np.zeros(sx_hi - sx_lo, dtype=np.float32)
                    )
                    inter_prof = np.maximum(0.0, (bg_prof / float(len(gap_bands))) - margin_prof)
                    if float(inter_prof.max()) > 0.55:
                        inter_sep_by_col[c_i] = float(sx_lo + int(np.argmax(inter_prof)))
                else:
                    vert_prof = fg_prof
                if float(vert_prof.max()) > 0.65:  # crisp baseline-local vertical separator ticks across >=2 rows!
                    pk_i = int(np.argmax(vert_prof))
                    sub_d = 0.0
                    if 0 < pk_i < len(vert_prof) - 1:
                        yl, yc, yr = float(vert_prof[pk_i - 1]), float(vert_prof[pk_i]), float(vert_prof[pk_i + 1])
                        den = yl - 2.0 * yc + yr
                        if abs(den) > 1e-6:
                            sub_d = float(np.clip(0.5 * (yl - yr) / den, -0.5, 0.5))
                    sep_x = float(sx_lo + pk_i) + sub_d
                    sep_by_col[c_i] = sep_x
        # Anchor horizontal start x0_col0 to detected vertical separator ticks when >=2 columns agree
        # (prevents false separator hits on separator-free sheets while keeping exact FFT panel_w_px!).
        if len(sep_by_col) >= 2:
            offsets = [sep_x - c_i * col_step_use for c_i, sep_x in sep_by_col.items()]
            if float(np.max(offsets) - np.min(offsets)) < 3.5 * px_mm_x:
                x0_col0 = float(np.median(offsets))
                has_verified_sep = True
        if x0_col0 is None and len(inter_sep_by_col) >= 2:
            offsets_i = [sep_x - c_i * col_step_use for c_i, sep_x in inter_sep_by_col.items()]
            if float(np.max(offsets_i) - np.min(offsets_i)) < 3.5 * px_mm_x:
                x0_col0 = float(np.median(offsets_i))
                has_verified_sep = True

    # Deterministic calibration-pulse falling-edge anchoring when no verified vertical separators exist
    # (never touches baseline-separator Emory Dev-40 sheets or pulse-free All-7 sheets!).
    cal_p0_meta: dict[str, Any] | None = None
    if not has_verified_sep:
        try:
            from ecg_pipeline.cleanroom.calibration_and_gaps import measure_cleanroom_calibration_pulses

            cal_p0 = measure_cleanroom_calibration_pulses(
                rgb,
                px_per_mm_x=px_mm_x,
                px_per_mm_y=px_mm_y,
                row_baselines_px=row_y_bases_rough,
                col0_x_start_px=col_xs[0],
                search_left_mm=20.0,
                search_right_mm=10.0,
                clean_gray=clean_gray_nonred,
            )
            cal_p0_meta = cal_p0
            if cal_p0["pulseDetectedRows"] >= max(2, R // 2) and cal_p0["pulseRightXpx"] is not None:
                x0_cal = _anchor_x_after_cal_pulse(
                    sep_ink_full, float(cal_p0["pulseRightXpx"]), row_y_bases_rough, px_mm_x, px_mm_y
                )
                if (
                    abs(x0_cal - col_xs[0]) <= 18.0 * px_mm_x
                    and 0.0 <= x0_cal <= float(rgb.shape[1]) - 180.0 * px_mm_x
                ):
                    x0_col0 = x0_cal
        except Exception:
            pass

    if x0_col0 is None and C == 4 and len(col_xs) >= 4:
        col_anchors = [col_xs[c_i] - 0.8 * px_mm_x - c_i * col_step_use for c_i in (1, 2, 3)]
        if col_anchors:
            x0_col0 = float(np.median(col_anchors))

    if x0_col0 is None:
        # Guard against cropped left-edge calibration pulse stems (left stem cropped off at x=0, e.g. scans_48):
        # detect a tall vertical stem across >= R//2 rows sitting immediately left of col_xs[0] so row_starts
        # never snaps backward onto the calibration pulse!
        stem_x_crop: float | None = None
        if col_xs[0] >= 1.5 * px_mm_x:
            cs_lo = max(0, int(round(col_xs[0] - 5.5 * px_mm_x)))
            cs_hi = max(cs_lo + 1, int(round(col_xs[0] - 0.35 * px_mm_x)))
            stem_hits_x: list[float] = []
            min_h_stem = max(5.5 * px_mm_y, 20.0)
            for yb in row_y_bases_rough:
                ya = max(0, int(round(yb - 12.0 * px_mm_y)))
                yb2 = min(rgb.shape[0], int(round(yb + 12.0 * px_mm_y)))
                if yb2 - ya < int(round(min_h_stem)):
                    continue
                patch_s = sep_ink_full[ya:yb2, cs_lo:cs_hi]
                col_h = patch_s.sum(axis=0)
                tall = np.flatnonzero(col_h >= min_h_stem)
                if tall.size > 0:
                    stem_hits_x.append(float(cs_lo + int(tall[-1])))
            if len(stem_hits_x) >= max(2, R // 2):
                med_sx = float(np.median(stem_hits_x))
                if float(np.max(stem_hits_x) - np.min(stem_hits_x)) <= 3.0 * px_mm_x:
                    stem_x_crop = med_sx

        if stem_x_crop is not None:
            x0_col0 = _anchor_x_after_cal_pulse(sep_ink_full, stem_x_crop, row_y_bases_rough, px_mm_x, px_mm_y)
        else:
            x_search_lo = max(0, int(round(col_xs[0] - 4.0 * px_mm_x)))
            x_search_hi = min(rgb.shape[1] - 1, int(round(col_xs[0] + 4.0 * px_mm_x)))
            row_starts = []
            for yb in row_y_bases_rough:
                ya = max(0, int(round(yb - 5.0 * px_mm_y)))
                yb2 = min(rgb.shape[0], int(round(yb + 5.0 * px_mm_y)))
                strip = ink_full[ya:yb2, x_search_lo:x_search_hi]
                col_hit = np.flatnonzero(strip.any(axis=0))
                if col_hit.size > 0:
                    row_starts.append(float(x_search_lo + int(col_hit[0])))
            if len(row_starts) >= max(2, R // 2):
                x0_col0 = float(np.median(row_starts))
            else:
                x0_col0 = col_xs[0] - 0.5 * px_mm_x

    col_starts = [x0_col0 + c_idx * col_step_use for c_idx in range(C)]
    # For 6x2 layouts, also check for an independent mid-page Col-1 calibration pulse (e.g. screens_99)
    if C == 2:
        try:
            from ecg_pipeline.cleanroom.calibration_and_gaps import measure_cleanroom_calibration_pulses

            cal_p1 = measure_cleanroom_calibration_pulses(
                rgb,
                px_per_mm_x=px_mm_x,
                px_per_mm_y=px_mm_y,
                row_baselines_px=row_y_bases_rough,
                col0_x_start_px=col_starts[0] + panel_w_px,
                search_left_mm=6.0,
                search_right_mm=24.0,
                clean_gray=clean_gray_nonred,
            )
            if cal_p1["pulseDetectedRows"] >= max(2, R // 2) and cal_p1["pulseRightXpx"] is not None:
                x1_cal = _anchor_x_after_cal_pulse(
                    sep_ink_full, float(cal_p1["pulseRightXpx"]), row_y_bases_rough, px_mm_x, px_mm_y
                )
                if col_starts[0] + panel_w_px - 2.0 * px_mm_x <= x1_cal <= float(rgb.shape[1]) - 80.0 * px_mm_x:
                    col_starts[1] = x1_cal
        except Exception:
            pass

    panels: list[DetectedPanel] = []
    for r_idx in range(R):
        y_hint = y_origin + r_idx * row_step_px
        row_panels: list[DetectedPanel] = []
        for c_idx in range(C):
            spec_tok = grid_spec[r_idx][c_idx]
            inv = spec_tok.startswith("-")
            lead = spec_tok[1:] if inv else spec_tok
            x0 = col_starts[c_idx]
            x1 = x0 + panel_w_px
            y_base = _estimate_panel_baseline_y(
                rgb, x0, x1, y_hint, px_mm_y, row_step_px, clean_gray=clean_gray_nonred
            )
            row_panels.append(
                DetectedPanel(
                    lead=lead,
                    inverted=inv,
                    row_idx=r_idx,
                    col_idx=c_idx,
                    is_rhythm=False,
                    x_start_px=x0,
                    x_end_px=x1,
                    y_baseline_px=y_base,
                    duration_s=panel_dur_s,
                    label_box=(x0, y_hint - 10, x0 + 30, y_hint + 10),
                )
            )
        # All panels in the same horizontal ECG row share the same physical baseline (±3 mm tolerance);
        # clamp any outlier panel (e.g. tall QRS or faint flat lead) back to the row median baseline.
        if len(row_panels) >= 2:
            row_med_y = float(np.median([p.y_baseline_px for p in row_panels]))
            for p in row_panels:
                if abs(p.y_baseline_px - row_med_y) > 4.0 * px_mm_y:
                    p.y_baseline_px = row_med_y
        panels.extend(row_panels)

    # Collect OCR-detected rhythm strips AND recover any missed rhythm strips (e.g. thin 'II' bars!)
    # by checking horizontal trace continuity at y_origin + (R + k) * row_step_px below 3x4 grids.
    rhythm_entries: list[tuple[float, str, tuple[float, float, float, float]]] = []
    for rc in rhythm_rc:
        ht = hits[rc[0]]
        rhythm_entries.append((ht["cy"], ht["lead"], (ht["left"], ht["top"], ht["right"], ht["bottom"])))

    if (R == 3 and C == 4) or (R == 6 and C == 2):
        main_last_base = float(np.median([p.y_baseline_px for p in panels if p.row_idx == R - 1]))
        h_img, w_img = rgb.shape[:2]
        xa_r = max(0, int(round(x0_col0 + 5.0 * px_mm_x)))
        xb_r = min(w_img, int(round(x0_col0 + full_w_px - 5.0 * px_mm_x)))
        max_rhy_scan = 3 if (R == 3 and C == 4) else 1
        for k_r in range(max_rhy_scan):
            y_cand = main_last_base + (k_r + 1) * row_step_px
            if y_cand > h_img - 6.0 * px_mm_y:
                break
            # Skip if already matched by an OCR rhythm label within 0.45 * row_step_px
            if any(abs(cy - y_cand) < 0.45 * row_step_px for cy, _, _ in rhythm_entries):
                continue
            ya = max(0, int(round(y_cand - 0.35 * row_step_px)))
            yb = min(h_img, int(round(y_cand + 0.35 * row_step_px)))
            if yb - ya < 12 or xb_r - xa_r < 200:
                continue
            strip = ink_full[ya:yb, xa_r:xb_r]
            col_cov = float(strip.any(axis=0).mean())
            if col_cov > 0.55:
                # Genuine full-width rhythm strip whose short label ('II') was missed by OCR!
                default_rhy_lead = "II" if (k_r == 0 or not any(l == "II" for _, l, _ in rhythm_entries)) else ("V1" if k_r == 0 else "V5")
                rhythm_entries.append((y_cand, default_rhy_lead, (x0_col0, y_cand - 10, x0_col0 + 30, y_cand + 10)))

    rhythm_entries.sort(key=lambda e: e[0])
    h_img_r = int(rgb.shape[0])
    main_last_row_base = (
        float(np.median([p.y_baseline_px for p in panels if p.row_idx == R - 1]))
        if any(p.row_idx == R - 1 for p in panels)
        else (y_origin + (R - 1) * row_step_px)
    )
    emitted_rhy = 0
    for cy_r, r_lead, lbox in rhythm_entries:
        x0 = x0_col0
        x1 = x0 + full_w_px
        y_expected = main_last_row_base + (emitted_rhy + 1) * row_step_px
        # Never emit a phantom rhythm row whose expected baseline sits off the bottom of the page!
        if y_expected > float(h_img_r) - 4.0 * px_mm_y:
            break
        y_hint_r = cy_r if abs(cy_r - y_expected) <= 0.35 * row_step_px else y_expected
        y_base = _estimate_panel_baseline_y(
            rgb, x0, x1, y_hint_r, px_mm_y, row_step_px, clean_gray=clean_gray_nonred
        )
        # Guard against bottom page borders pulling rhythm baseline >0.30 * row_step away from expected row
        if abs(y_base - y_expected) > 0.30 * row_step_px:
            y_base = _estimate_panel_baseline_y(
                rgb, x0, x1, y_expected, px_mm_y, 0.55 * row_step_px, clean_gray=clean_gray_nonred
            )
        if y_base >= float(h_img_r) - 2.0 * px_mm_y:
            continue
        panels.append(
            DetectedPanel(
                lead=r_lead,
                inverted=False,
                row_idx=R + emitted_rhy,
                col_idx=0,
                is_rhythm=True,
                x_start_px=x0,
                x_end_px=x1,
                y_baseline_px=y_base,
                duration_s=10.0 * (25.0 / paper_speed_mm_s),
                label_box=lbox,
            )
        )
        emitted_rhy += 1

    n_rhy = emitted_rhy
    lname = f"{base_layout}_with_r{n_rhy}" if n_rhy > 0 else base_layout

    return UniversalLayoutDetection(
        layout_name=lname,
        px_per_mm_x=px_mm_x,
        px_per_mm_y=px_mm_y,
        n_rows=R,
        n_cols=C,
        n_rhythm_rows=n_rhy,
        is_cabrera=is_cabrera,
        panels=panels,
        metadata={
            "pxPerMmX": round(px_mm_x, 4),
            "pxPerMmY": round(px_mm_y, 4),
            "labelsDetected": len(hits),
            "matchedGridLabels": n_matched,
            "layoutName": lname,
            "layoutFallback": False,
            "layoutConfidence": "ocr_ransac",
        },
    )


def detect_universal_layout_with_orientation(
    work_rgb: np.ndarray,
    *,
    paper_speed_mm_s: float = 25.0,
) -> tuple[UniversalLayoutDetection, int]:
    """4-way self-correcting orientation search + zero-duplicate-OCR geometry-first fallback.

    Runs full tiled OCR on the primary landscape orientation (`cand_ks[0]`, aligned with RectV5's
    upright prediction), stops immediately on `>= 4` RANSAC-matched leads (never wasting extra rotations
    on upright images), checks secondary rotations fast (`enable_tiled_ocr="auto"`), and invokes
    geometry-first fallback on `cand_ks[0]` (reusing its cached OCR hits!) only if all 4 orientations
    yield fewer than 3 RANSAC-matched grid labels.
    """
    h_w, w_w = work_rgb.shape[:2]
    cand_ks = (1, 3, 0, 2) if (h_w > w_w * 1.08) else (0, 2, 1, 3)
    det: UniversalLayoutDetection | None = None
    chosen_k = 0
    best_m_lbl = -1
    last_exc: Exception | None = None
    primary_hits: list[dict[str, Any]] | None = None

    for idx_k, k_rot in enumerate(cand_ks):
        img_try = work_rgb if k_rot == 0 else np.ascontiguousarray(np.rot90(work_rgb, k=k_rot))
        try:
            px_x, _ = estimate_grid_px_per_mm(img_try)
            mode = True if idx_k == 0 else "auto"
            hits_k = _detect_lead_labels_ocr(img_try, px_x, enable_tiled=mode) if mode != True else _detect_lead_labels_ocr(img_try, px_x)
            if idx_k == 0:
                primary_hits = hits_k
            det_try = detect_universal_layout(
                img_try,
                paper_speed_mm_s=paper_speed_mm_s,
                allow_geometry_fallback=False,
                precomputed_hits=hits_k,
            )
            m_lbl = int(det_try.metadata.get("matchedGridLabels", 0))
            if det is None or m_lbl > best_m_lbl:
                det = det_try
                chosen_k = k_rot
                best_m_lbl = m_lbl
                if m_lbl >= (4 if idx_k == 0 else 6):
                    break
        except Exception as exc:
            last_exc = exc

    if det is None:
        fb_k = cand_ks[0]
        img_fb = work_rgb if fb_k == 0 else np.ascontiguousarray(np.rot90(work_rgb, k=fb_k))
        det = detect_universal_layout(
            img_fb,
            paper_speed_mm_s=paper_speed_mm_s,
            allow_geometry_fallback=True,
            precomputed_hits=primary_hits if primary_hits is not None else [],
        )
        chosen_k = fb_k

    return det, chosen_k


def _build_generic_blank_grid_template() -> np.ndarray:
    """Build a seamless 1024x1024 periodic 80x80 blank ECG grid base (major gridlines at 0, 80, 160...).

    Aligned per-crop via `_align_template_to_crop` so CoaT+VGG19 receives exact zero-phase-shift
    grid conditioning regardless of layout or chunk offset.
    """
    from ecg_pipeline.neural_digitizer import HEATMAP_TEMPLATES_DIR

    tpl = cv2.imread(str(HEATMAP_TEMPLATES_DIR / "V4.png"), cv2.IMREAD_GRAYSCALE)
    if tpl is None or tpl.shape != (1024, 1024):
        raise RuntimeError("Missing V4.png template for generic grid synthesis")
    vx = np.flatnonzero((tpl < 200).mean(axis=0) > 0.5)
    v_centers = [int(round(np.mean(c))) for c in np.split(vx, np.flatnonzero(np.diff(vx) > 5) + 1)]
    hy = np.flatnonzero((tpl < 200).mean(axis=1) > 0.5)
    h_centers = [int(round(np.mean(c))) for c in np.split(hy, np.flatnonzero(np.diff(hy) > 5) + 1)]
    x0_t, y0_t = v_centers[4], h_centers[2]
    tile = tpl[y0_t : y0_t + 80, x0_t : x0_t + 80]
    return np.tile(tile, (1024 // 80 + 2, 1024 // 80 + 2))[:1024, :1024].copy()


def _align_template_to_crop(crop_rgb: np.ndarray, base_grid: np.ndarray) -> np.ndarray:
    """Shift the 80x80 periodic blank grid template to match the exact major-grid phase of crop_rgb."""
    r = crop_rgb[:, :, 0].astype(np.float32)
    gb = 0.5 * (crop_rgb[:, :, 1].astype(np.float32) + crop_rgb[:, :, 2].astype(np.float32))
    g_map = np.clip(r - gb, 0.0, 255.0)
    if float(np.percentile(g_map, 95)) < 6.0:
        g_map = 255.0 - cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    px_prof = g_map.mean(axis=0)
    py_prof = g_map.mean(axis=1)
    dx = int(np.argmax([px_prof[i::80].mean() for i in range(80)]))
    dy = int(np.argmax([py_prof[i::80].mean() for i in range(80)]))
    return np.roll(np.roll(base_grid, dy, axis=0), dx, axis=1)


class UniversalPerLeadDigitizer:
    """Layout-agnostic per-lead digitizer powered by CoaT+VGG19 1024x1024 chunk decoding."""

    def __init__(self, decoder: Any | None = None, device: str = "auto") -> None:
        if decoder is None:
            from ecg_pipeline.neural_digitizer import CoatVggHeatmapDecoder

            decoder = CoatVggHeatmapDecoder(device=device, use_fp16=True, amp_dtype="bfloat16")
        self.decoder = decoder
        self.generic_template = _build_generic_blank_grid_template()

    def _decode_chunk_2p5s(
        self,
        rgb: np.ndarray,
        x0_px: float,
        y_base_px: float,
        px_per_mm_x: float,
        px_per_mm_y: float,
        gain_mm_mv: float = 10.0,
        row_step_mm: float = 36.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract one 62.5 mm (2.5 s) x 64.0 mm (±3.2 mV) chunk via Lanczos remap and decode with CoaT+VGG19."""
        H, W, L = self.decoder.H, self.decoder.W, self.decoder.L
        pad = self.decoder.pad  # 12
        # Active 1000 px spans 62.5 mm horizontally; full 1024 px spans 64.0 mm horizontally & vertically
        span_x_mm = 62.5 * (W / L)  # 64.0 mm
        span_y_mm = 64.0
        pad_x_mm = (span_x_mm - 62.5) / 2.0  # 0.75 mm

        x_left_px = x0_px - pad_x_mm * px_per_mm_x
        y_top_px = y_base_px - (span_y_mm / 2.0) * px_per_mm_y

        xs = x_left_px + (np.arange(W, dtype=np.float64) + 0.5) * (span_x_mm * px_per_mm_x / W)
        ys = y_top_px + (np.arange(H, dtype=np.float64) + 0.5) * (span_y_mm * px_per_mm_y / H)
        map_x = np.broadcast_to(xs[None, :], (H, W)).astype(np.float32)
        map_y = np.broadcast_to(ys[:, None], (H, W)).astype(np.float32)

        crop_rgb = cv2.remap(
            rgb,
            map_x,
            map_y,
            interpolation=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        aligned_tpl = _align_template_to_crop(crop_rgb, self.generic_template)
        logits = self.decoder._infer_crop_logits(crop_rgb, aligned_tpl)
        roi_logits = logits[:, pad : pad + L].copy()
        # Prevent adjacent-row jumps on dense layouts (e.g. 6x2 at 30mm or 12x1 at 22mm) by
        # staying ~6.5 mm clear of the adjacent row baseline while preserving tall R-waves.
        half_allowed_mm = min(31.5, max(12.0, row_step_mm - 6.5))
        px_per_mm_crop = H / span_y_mm  # 16 px/mm
        y_min_ok = max(0, int(round(H / 2.0 - half_allowed_mm * px_per_mm_crop)))
        y_max_ok = min(H, int(round(H / 2.0 + half_allowed_mm * px_per_mm_crop)))
        if y_min_ok > 0:
            roi_logits[:y_min_ok, :] = -1e4
        if y_max_ok < H:
            roi_logits[y_max_ok:, :] = -1e4

        roi_shifted = roi_logits - roi_logits.max(axis=0, keepdims=True)
        exp_l = np.exp(roi_shifted)
        prob = exp_l / np.maximum(exp_l.sum(axis=0, keepdims=True), 1e-12)

        y_sub_idx, _ = _subpixel_peak_1d(prob, half_window=6, power=1.0)
        # Suppress isolated 1-3 column vertical row-hop glitches via 5-sample median spike check
        y_med5 = cv2.medianBlur(y_sub_idx.astype(np.float32).reshape(1, -1), 5).ravel().astype(np.float64)
        spike = np.abs(y_sub_idx - y_med5) > (12.0 * px_per_mm_crop)  # > 1.2 mV single-column jump
        if spike.any():
            y_sub_idx = np.where(spike, y_med5, y_sub_idx)
        peak_int = np.argmax(prob, axis=0)
        offsets = np.arange(-6, 7, dtype=np.int64)[:, None]
        rows = np.clip(peak_int[None, :] + offsets, 0, H - 1)
        cols = np.broadcast_to(np.arange(L, dtype=np.int64)[None, :], rows.shape)
        local_mass = prob[rows, cols].sum(axis=0)

        # Convert continuous y coordinate to physical uV (scaled by 10 / gain_mm_mv)
        y_cont = y_sub_idx + 0.5
        sig_mv = (H / 2.0 - y_cont) / self.decoder.signal_scale_factor
        sig_uv_1000 = sig_mv * 1000.0 * (10.0 / gain_mm_mv)
        gap = local_mass < self.decoder.min_peak_mass
        sig_uv_1000[gap] = np.nan

        # Resample 1000 -> 1250 samples
        t_src = np.linspace(0.0, 1.0, L, endpoint=False)
        t_dst = np.linspace(0.0, 1.0, 1250, endpoint=False)
        if np.isfinite(sig_uv_1000).all():
            sig_1250 = np.interp(t_dst, t_src, sig_uv_1000)
            conf_1250 = np.interp(t_dst, t_src, local_mass)
        else:
            valid = np.isfinite(sig_uv_1000)
            if valid.sum() >= 2:
                sig_1250 = np.interp(t_dst, t_src[valid], sig_uv_1000[valid])
                nearest = np.clip(np.round(t_dst * L).astype(np.int64), 0, L - 1)
                sig_1250[~valid[nearest]] = np.nan
                conf_1250 = np.interp(t_dst, t_src, local_mass)
            else:
                sig_1250 = np.full(1250, np.nan, dtype=np.float64)
                conf_1250 = np.zeros(1250, dtype=np.float64)

        # Project back onto untouched original coordinates
        y_clamp = np.clip(np.round(y_sub_idx).astype(np.int64), 0, H - 1)
        col_idx = np.arange(pad, pad + L, dtype=np.int64)
        xy = np.stack([map_x[y_clamp, col_idx], map_y[y_clamp, col_idx]], axis=-1).astype(np.float64)
        xy[gap] = np.nan
        return sig_1250, conf_1250, xy

    def digitize(
        self,
        rgb: np.ndarray,
        *,
        paper_speed_mm_s: float = 25.0,
        gain_mm_mv: float = 10.0,
    ) -> tuple[UniversalLayoutDetection, DigitizationOutput]:
        t0 = time.monotonic()
        det = detect_universal_layout(rgb, paper_speed_mm_s=paper_speed_mm_s)

        eff_fs = 500.0 * (paper_speed_mm_s / 25.0)
        leads_uv = {l: np.full(5000, np.nan, dtype=np.float64) for l in ALL_12_LEADS}
        confidence = {l: np.full(5000, np.nan, dtype=np.float64) for l in ALL_12_LEADS}
        orig_xy: dict[str, np.ndarray] = {}
        short_ii_uv: np.ndarray | None = None
        rhythm_strips: dict[str, np.ndarray] = {}

        chunk_mm = 62.5
        chunk_w_px = chunk_mm * det.px_per_mm_x
        row_medians = [
            float(np.median([p.y_baseline_px for p in det.panels if p.row_idx == r]))
            for r in sorted({p.row_idx for p in det.panels})
        ]
        row_step_mm = (
            float(np.median(np.diff(row_medians))) / det.px_per_mm_y
            if len(row_medians) >= 2
            else 36.0
        )

        for p in det.panels:
            n_chunks = max(1, int(round((p.x_end_px - p.x_start_px) / chunk_w_px)))
            segs, confs, xys = [], [], []
            for k in range(n_chunks):
                s_k, c_k, xy_k = self._decode_chunk_2p5s(
                    rgb,
                    x0_px=p.x_start_px + k * chunk_w_px,
                    y_base_px=p.y_baseline_px,
                    px_per_mm_x=det.px_per_mm_x,
                    px_per_mm_y=det.px_per_mm_y,
                    gain_mm_mv=gain_mm_mv,
                    row_step_mm=row_step_mm,
                )
                segs.append(s_k)
                confs.append(c_k)
                xys.append(xy_k)
            full_sig = np.concatenate(segs)
            full_conf = np.concatenate(confs)
            full_xy = np.concatenate(xys, axis=0)

            # Invert Cabrera -aVR back into canonical aVR!
            if p.inverted:
                full_sig = -full_sig

            if np.isfinite(full_sig).any():
                full_sig = full_sig - float(np.nanmedian(full_sig))

            seg_key = f"{p.lead}_rhythm_{p.row_idx}" if p.is_rhythm else f"{p.lead}_r{p.row_idx}_c{p.col_idx}"
            orig_xy[seg_key] = full_xy

            if p.is_rhythm:
                rhythm_strips[p.lead] = full_sig[:5000]
                # Full 10s rhythm strip supersedes 2.5s panel for that lead (e.g. II, V1, V5 in 3x4+3r)
                L_use = min(5000, len(full_sig))
                leads_uv[p.lead][:L_use] = full_sig[:L_use]
                confidence[p.lead][:L_use] = full_conf[:L_use]
            else:
                s0 = p.col_idx * len(full_sig)
                s1 = min(5000, s0 + len(full_sig))
                if p.lead == "II" and any(rp.is_rhythm and rp.lead == "II" for rp in det.panels):
                    short_ii_uv = full_sig[:1250].copy()
                elif not np.isfinite(leads_uv[p.lead][s0:s1]).any():
                    leads_uv[p.lead][s0:s1] = full_sig[: s1 - s0]
                    confidence[p.lead][s0:s1] = full_conf[: s1 - s0]

        out = DigitizationOutput(
            leads_uv=leads_uv,
            short_ii_uv=short_ii_uv,
            confidence=confidence,
            orig_xy_by_segment=orig_xy,
            elapsed_seconds=time.monotonic() - t0,
            metadata={
                "decoder": "waveparse_universal_per_lead_coat_vgg19",
                "layout": det.layout_name,
                "isCabrera": det.is_cabrera,
                "panelsDecoded": len(det.panels),
                "rhythmStripLeads": sorted(rhythm_strips.keys()),
                "effectiveSampleRateHz": eff_fs,
                "pxPerMmX": round(det.px_per_mm_x, 4),
                "pxPerMmY": round(det.px_per_mm_y, 4),
            },
        )
        return det, out
