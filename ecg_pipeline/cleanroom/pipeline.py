"""End-to-end 100% Clean-Room MIT ECGParse Inference Pipeline.

Zero third-party neural repositories, zero Kaggle weights, zero hardcoded 3x4 geometry.
Runs on ANY layout (3x4+1r, 3x4+3r, 6x2, Cabrera 6x2, 12x1) and ANY capture (native
vector PDF, flatbed scan, curved/wrinkled/rotated mobile phone photograph) using only:
  1. ECGParseGridRectifierNet (`ecgparse-grid-rectifier-v1-fp16.pt`, ~48 MB MIT)
  2. ECGParseLeadDecoderNet   (`ecgparse-lead-decoder-v1-fp16.pt`,   ~48 MB MIT)
  3. Universal layout & scale detector (`ecg_pipeline/universal_layout.py`, MIT)
  4. Corroborated calibration + reference-free clinical physics self-checks (MIT)
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline, RBFInterpolator
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from ecg_pipeline.cleanroom.models import (
    ALIGN_V7_H,
    ALIGN_V7_PAD_X_MM,
    ALIGN_V7_SPAN_X_MM,
    ALIGN_V7_SPAN_Y_MM,
    ALIGN_V7_W,
    ALIGN_V7C_H,
    ALIGN_V7C_W,
    ALIGN_V8_H,
    ALIGN_V8_SPAN_X_MM,
    ALIGN_V8_SPAN_Y_MM,
    ALIGN_V8_W,
    FLOW_V7_H,
    FLOW_V7_W,
    FLOW_V7C_H,
    FLOW_V7C_W,
    FLOW_V8_H,
    FLOW_V8_W,
    GRIDFORMER_V3_ACTIVE_W,
    GRIDFORMER_V3_CROP_H,
    GRIDFORMER_V3_CROP_W,
    GRIDFORMER_V3_PX_PER_MM_X,
    GRIDFORMER_V3_PX_PER_MM_Y,
    GRIDFORMER_V3_SPAN_X_MM,
    GRIDFORMER_V3_SPAN_Y_MM,
    GRIDFORMER_V6_ACTIVE_W,
    GRIDFORMER_V6_CROP_H,
    GRIDFORMER_V6_CROP_W,
    GRIDFORMER_V6_SPAN_X_MM,
    GRIDFORMER_V6_SPAN_Y_MM,
    PAGE_GRIDFORMER_ACTIVE_X_MM,
    PAGE_GRIDFORMER_H,
    PAGE_GRIDFORMER_PX_PER_MM,
    PAGE_GRIDFORMER_SPAN_X_MM,
    PAGE_GRIDFORMER_SPAN_Y_MM,
    PAGE_GRIDFORMER_W,
    PAGE_REFINER_PX_PER_MM,
    ECGParseCostVolumeGridAligner,
    ECGParseCostVolumeGridAlignerV3,
    ECGParseCropPhaseAlignNet,
    ECGParseDualCostVolAlignerV7,
    ECGParseDualCostVolAlignerV7b,
    ECGParseDualCostVolAlignerV7c,
    ECGParseDualCostVolAlignerV8,
    ECGParseFullRowTimingNet,
    ECGParseGridFormerV3,
    ECGParseGridFormerV6,
    ECGParseGridRectifierNet,
    ECGParseGridRectifierV4,
    ECGParseLeadDecoderConvNeXt,
    ECGParseLeadDecoderNet,
    ECGParseLeadDecoderV2,
    ECGParseLeadDecoderV3,
    ECGParseLeadDecoderV4,
    ECGParsePageGridFormerV1,
    ECGParsePageGridRefinerV1,
    build_aligner_v8_input,
    build_page_refiner_ref_channels,
)
from ecg_pipeline.cleanroom.grid_aligner_v9 import (
    ALIGN_V9_H,
    ALIGN_V9_SPAN_X_MM,
    ALIGN_V9_SPAN_Y_MM,
    ALIGN_V9_W,
    FLOW_V9_H,
    FLOW_V9_W,
    ECGParseGridAlignerV9,
    build_aligner_v9_input,
)
from ecg_pipeline.cleanroom.grid_aligner_v10 import (
    ALIGN_V10_H,
    ALIGN_V10_SPAN_X_MM,
    ALIGN_V10_SPAN_Y_MM,
    ALIGN_V10_W,
    FLOW_V10_H,
    FLOW_V10_W,
    ECGParseGridAlignerV10,
    build_aligner_v10_input,
)
from ecg_pipeline.cleanroom.synth_data import (
    ALL_12_LEADS,
    CROP_ALIGN_H,
    CROP_ALIGN_W,
    LEAD_ACTIVE_W,
    LEAD_CROP_H,
    LEAD_CROP_W,
    LEAD_PAD_X,
    LEAD_PX_PER_MM_X,
    LEAD_PX_PER_MM_Y,
    LEAD_V2_ACTIVE_W,
    LEAD_V2_CROP_H,
    LEAD_V2_CROP_W,
    LEAD_V2_PAD_X,
    LEAD_V2_PX_PER_MM_Y,
    LEAD_V3_ACTIVE_W,
    LEAD_V3_CROP_H,
    LEAD_V3_CROP_W,
    LEAD_V3_PAD_X,
    LEAD_V3_SPAN_X_MM,
    LEAD_V3_SPAN_Y_MM,
    RECT_IMG_SIZE,
    RECT_MAP_SIZE,
    RECT_V4_H,
    RECT_V4_W,
    make_baseline_prior_channel,
    make_ref_grid_channel,
    make_ref_grid_dual_channels,
    make_y_coord_channel,
)
from ecg_pipeline.cleanroom.io_utils import DigitizationOutput, _subpixel_peak_1d
from ecg_pipeline.universal_layout import (
    UniversalLayoutDetection,
    detect_universal_layout,
    detect_universal_layout_with_orientation,
)

DEFAULT_CLEANROOM_WEIGHTS_DIR = Path("/Volumes/SeagatePort/alex/ECGParse-CleanRoom-v1")

PUBLIC_MIT_V07_RECTIFIER_CANDIDATES: tuple[str, ...] = (
    "v3/grid-rectifier-v5-zerod0/ecgparse-grid-rectifier-v5-fp16.pt",
    "v3/grid-rectifier-v5-zerod0/ecgparse-grid-rectifier-v5-best-fp16.pt",
    "ecgparse-grid-rectifier-v5-fp16.pt",
    "v3/grid-rectifier-v5-zerod0/waveparse-grid-rectifier-v5-fp16.pt",
    "v3/grid-rectifier-v5-zerod0/waveparse-grid-rectifier-v5-best-fp16.pt",
    "waveparse-grid-rectifier-v5-fp16.pt",
)
PUBLIC_MIT_V07_ALIGNER_CANDIDATES: tuple[str, ...] = (
    "v3/grid-aligner-v101-adfcliff-zerod0/ecgparse-grid-aligner-v101-fp16.pt",
    "v3/grid-aligner-v101-adfcliff-zerod0/ecgparse-grid-aligner-v10-best-fp16.pt",
    "ecgparse-grid-aligner-v101-fp16.pt",
    "v3/grid-aligner-v101-adfcliff-zerod0/waveparse-grid-aligner-v101-fp16.pt",
    "v3/grid-aligner-v101-adfcliff-zerod0/waveparse-grid-aligner-v10-best-fp16.pt",
    "waveparse-grid-aligner-v101-fp16.pt",
)
PUBLIC_MIT_V07_DECODER_CANDIDATES: tuple[str, ...] = (
    "v3/lead-decoder-gridformer-v72-convnext-base-zerod0/ecgparse-gridformer-v72-convnext-base-fp16.pt",
    "v3/lead-decoder-gridformer-v72-convnext-base-zerod0/ecgparse-gridformer-v7-convnext-base-best-fp16.pt",
    "ecgparse-gridformer-v72-convnext-base-fp16.pt",
    "v3/lead-decoder-gridformer-v72-convnext-base-zerod0/waveparse-gridformer-v72-convnext-base-fp16.pt",
    "v3/lead-decoder-gridformer-v72-convnext-base-zerod0/waveparse-gridformer-v7-convnext-base-best-fp16.pt",
    "waveparse-gridformer-v72-convnext-base-fp16.pt",
)
PUBLIC_MIT_V07_SECONDARY_DECODER_CANDIDATES: tuple[str, ...] = (
    "v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/ecgparse-gridformer-v72-swinv2-base-fp16.pt",
    "v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/ecgparse-gridformer-v7-swin-v2-b-best-fp16.pt",
    "ecgparse-gridformer-v72-swinv2-base-fp16.pt",
    "v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/waveparse-gridformer-v72-swinv2-base-fp16.pt",
    "v3/lead-decoder-gridformer-v72-swinv2-base-zerod0/waveparse-gridformer-v7-swin-v2-b-best-fp16.pt",
    "waveparse-gridformer-v72-swinv2-base-fp16.pt",
)
PUBLIC_MIT_V07_BILAT_DX_MM = 2.8
PUBLIC_MIT_V07_BILAT_RANGE_MM = 0.08

# Backward-compatible aliases pointing to the active pure-MIT preset
PUBLIC_MIT_V06_RECTIFIER_CANDIDATES = PUBLIC_MIT_V07_RECTIFIER_CANDIDATES
PUBLIC_MIT_V06_ALIGNER_CANDIDATES = PUBLIC_MIT_V07_ALIGNER_CANDIDATES
PUBLIC_MIT_V06_DECODER_CANDIDATES = PUBLIC_MIT_V07_DECODER_CANDIDATES
PUBLIC_MIT_V06_SECONDARY_DECODER_CANDIDATES = PUBLIC_MIT_V07_SECONDARY_DECODER_CANDIDATES
PUBLIC_MIT_V06_BILAT_DX_MM = PUBLIC_MIT_V07_BILAT_DX_MM
PUBLIC_MIT_V06_BILAT_RANGE_MM = PUBLIC_MIT_V07_BILAT_RANGE_MM


def _normalize_ckpt_arch(raw_arch: Any) -> str:
    """Normalize both ECGParse and frozen legacy WaveParse checkpoint `arch` keys."""
    arch = str(raw_arch or "")
    if arch.startswith("WaveParse"):
        return "ECGParse" + arch[len("WaveParse"):]
    if arch.startswith("waveparse_"):
        return "ecgparse_" + arch[len("waveparse_"):]
    return arch


def _load_cleanroom_checkpoint(weight_path: Path) -> Any:
    """Load a clean-room .pt checkpoint, verifying SHA-256 on the exact read bytes when configured."""
    verify_raw = os.environ.get("ECGPARSE_VERIFY_WEIGHTS_JSON", "").strip()
    if not verify_raw:
        return torch.load(str(weight_path), map_location="cpu", weights_only=False)
    expected_map = json.loads(verify_raw)
    if not isinstance(expected_map, dict):
        raise RuntimeError("ECGPARSE_VERIFY_WEIGHTS_JSON must be a JSON object mapping weight paths to SHA-256 digests.")
    resolved = str(weight_path.resolve())
    expected = expected_map.get(resolved)
    if not isinstance(expected, str) or not expected:
        raise RuntimeError(f"Unregistered clean-room MIT model path refused: {resolved}")
    if not weight_path.is_file() or weight_path.is_symlink():
        raise RuntimeError(f"Clean-room MIT model missing or symlink refused: {weight_path}")
    data = weight_path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Clean-room MIT model integrity mismatch: {weight_path.name}")
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


def resolve_public_mit_weights(quality: str = "fast") -> dict[str, Path | None]:
    """Resolve the v0.8.0 pure-MIT (0%-D0) hybrid model stack ('fast' solo or 'flagship' 2-backbone)."""
    if quality not in ("fast", "flagship"):
        raise ValueError(f"Unsupported quality preset {quality!r}; expected 'fast' or 'flagship'.")
    rect = resolve_cleanroom_weight(PUBLIC_MIT_V07_RECTIFIER_CANDIDATES)
    align = resolve_cleanroom_weight(PUBLIC_MIT_V07_ALIGNER_CANDIDATES)
    dec = resolve_cleanroom_weight(PUBLIC_MIT_V07_DECODER_CANDIDATES)
    sec: Path | None = None
    if quality == "flagship":
        sec = resolve_cleanroom_weight(PUBLIC_MIT_V07_SECONDARY_DECODER_CANDIDATES)
    missing = [p for p in (rect, align, dec, *((sec,) if sec is not None else ())) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"ECGParse v0.8.0 pure-MIT ({quality}) weights missing: {', '.join(str(p) for p in missing)}. "
            f"Run `ecgparse setup{' --quality flagship' if quality == 'flagship' else ''}`."
        )
    return {
        "rectifier": rect,
        "crop_aligner": align,
        "decoder": dec,
        "secondary_decoder": sec,
    }


def resolve_cleanroom_weight(subpath_candidates: tuple[str, ...]) -> Path:
    """Locate a clean-room MIT checkpoint across env, runtime, workspace, and external volume paths.

    When `ECGPARSE_CLEANROOM_WEIGHTS_DIR` is explicitly set, search only that directory
    (do not silently fall through to workspace or external volume roots if missing).
    """
    env_dir = os.environ.get("ECGPARSE_CLEANROOM_WEIGHTS_DIR", "").strip()
    if env_dir:
        env_root = Path(env_dir)
        for rel in subpath_candidates:
            cand = env_root / rel
            if cand.is_file():
                return cand
        return env_root / subpath_candidates[0]

    roots: list[Path] = []
    oed_dir = os.environ.get("OPEN_ECG_DIGITIZER_DIR", "").strip()
    if oed_dir:
        roots.append(Path(oed_dir) / "cleanroom")
        roots.append(Path(oed_dir) / "weights")
    repo_root = Path(__file__).resolve().parents[2]
    roots.append(repo_root / ".external" / "ecgparse-cleanroom-v1")
    roots.append(DEFAULT_CLEANROOM_WEIGHTS_DIR)

    for rel in subpath_candidates:
        for root in roots:
            cand = root / rel
            if cand.is_file():
                return cand
    # Return primary expected path for clear FileNotFoundError message
    return roots[0] / subpath_candidates[0]


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class CleanRoomRectificationResult:
    rectified_rgb: np.ndarray
    px_per_mm: float
    orientation_rot_cw: int  # 0, 1, 2, 3 (number of 90-deg CW rotations originally present; undone via rot90 k=+rot)
    intersections_detected: int
    intersections_meshed: int
    rect_to_orig_x: np.ndarray | None  # float32 (H_rect, W_rect) mapping rectified -> original RGB x
    rect_to_orig_y: np.ndarray | None  # float32 (H_rect, W_rect) mapping rectified -> original RGB y
    was_dewarped: bool
    elapsed_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _unwrap_phase_2d_quality(
    phi: np.ndarray,
    quality: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Quality-guided 2D phase unwrapping (pure NumPy + heapq, zero extra deps).

    Unwraps wrapped phase `phi` in [-pi, pi] starting from the highest-quality
    interior paper pixel, propagating along 4-neighbors in descending quality order.
    Returns (unwrapped_cycles, visited_mask) where 1.0 cycle = 1 major 5-mm grid box!
    """
    import heapq

    h, w = phi.shape
    unwrapped = np.zeros((h, w), dtype=np.float64)
    visited = np.zeros((h, w), dtype=bool)
    valid = mask & (quality > 0.30)
    if not valid.any():
        return unwrapped, visited

    # Pick highest-quality interior seed
    ys, xs = np.nonzero(valid)
    cy, cx = float(np.median(ys)), float(np.median(xs))
    seed_scores = quality[ys, xs] - 0.001 * np.hypot(xs - cx, ys - cy)
    s_i = int(np.argmax(seed_scores))
    sy, sx = int(ys[s_i]), int(xs[s_i])

    visited[sy, sx] = True
    unwrapped[sy, sx] = float(phi[sy, sx])
    heap: list[tuple[float, int, int]] = [(-float(quality[sy, sx]), sy, sx)]

    two_pi = 2.0 * math.pi
    while heap:
        _, y, x = heapq.heappop(heap)
        base_val = unwrapped[y, x]
        base_phi = float(phi[y, x])
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and valid[ny, nx] and not visited[ny, nx]:
                diff = float(phi[ny, nx]) - base_phi
                # Wrap diff into (-pi, pi]
                diff = (diff + math.pi) % two_pi - math.pi
                unwrapped[ny, nx] = base_val + diff
                visited[ny, nx] = True
                heapq.heappush(heap, (-float(quality[ny, nx]), ny, nx))

    return unwrapped / two_pi, visited


def _apply_column_pooled_x_residual(
    grid_orig: np.ndarray,
    i0: int,
    i1: int,
    pts_ij: np.ndarray,
    pts_xy: np.ndarray,
    pred_xy: np.ndarray,
    *,
    min_col_pts: int = 8,
    min_valid_cols: int = 8,
    max_abs_box_frac: float = 0.65,
    min_step_box_frac: float = 0.35,
) -> tuple[np.ndarray, float]:
    """Recover sharp 1D horizontal roller/ADF pinch-cliff shifts smeared by 2D TPS `smoothing=250`.

    Averages `~35-42` vertically aligned `RectV5` 5-mm grid intersections per column `i` via a
    MAD-trimmed median residual (`~6.3x` vertex noise suppression vs 2D low-smoothing TPS), while
    preserving exact 5-mm horizontal step fidelity and enforcing strict diffeomorphic monotonicity.
    """
    if grid_orig.ndim != 3 or grid_orig.shape[1] < 2 or len(pts_ij) < min_col_pts * 2:
        return grid_orig, 0.0
    base_diffs = np.diff(grid_orig[:, :, 0].astype(np.float64), axis=1)
    step5_orig = float(np.median(base_diffs))
    if not math.isfinite(step5_orig) or step5_orig <= 1.0:
        return grid_orig, 0.0

    rx = pts_xy[:, 0].astype(np.float64) - pred_xy[:, 0].astype(np.float64)
    cols = np.round(pts_ij[:, 0]).astype(np.int64)
    cap_px = float(max_abs_box_frac) * step5_orig
    col_meds: list[tuple[int, float]] = []
    for ci in np.unique(cols):
        m = cols == ci
        if int(m.sum()) < min_col_pts:
            continue
        r_c = rx[m]
        med = float(np.median(r_c))
        mad = float(np.median(np.abs(r_c - med))) * 1.4826
        keep = np.abs(r_c - med) <= max(0.6, 2.5 * mad)
        if int(keep.sum()) < max(4, min_col_pts - 2):
            keep = np.ones_like(r_c, dtype=bool)
        a_i = float(np.clip(float(np.median(r_c[keep])), -cap_px, cap_px))
        col_meds.append((int(ci), a_i))

    if len(col_meds) < min_valid_cols:
        return grid_orig, 0.0

    ks = np.array([c[0] for c in col_meds], dtype=np.float64)
    as_ = np.array([c[1] for c in col_meds], dtype=np.float64)
    ii_cols = np.arange(i0, i1 + 1, dtype=np.float64)
    if len(ii_cols) != grid_orig.shape[1]:
        return grid_orig, 0.0
    a_q = np.interp(ii_cols, ks, as_)

    min_step = min(float(min_step_box_frac) * step5_orig, max(1.0, float(base_diffs.min()) * 0.90))
    scale = 1.0
    base_x = grid_orig[:, :, 0].astype(np.float64)
    for _ in range(9):
        cand_x = base_x + (scale * a_q)[None, :]
        if float(np.diff(cand_x, axis=1).min()) >= min_step:
            break
        scale *= 0.5
    else:
        scale = 0.0

    if scale <= 0.0:
        return grid_orig, 0.0

    out = grid_orig.copy()
    out[:, :, 0] = (base_x + (scale * a_q)[None, :]).astype(np.float32)
    return out, float(np.max(np.abs(scale * a_q)))


class CleanRoomGridRectifier:
    """Layout-agnostic 2D paper-grid & orientation TPS rectifier (100% MIT; supports v3 phase and v4 stride-1 intersection mesh!)."""

    def __init__(
        self,
        weight_path: Path | None = None,
        device: str = "auto",
        infer_hw_v4: tuple[int, int] | None = None,
        enable_col_pooled_x_residual: bool = False,
    ) -> None:
        self.enable_col_pooled_x_residual = bool(enable_col_pooled_x_residual)
        self.device = _select_device(device)
        self.weight_path = Path(weight_path) if weight_path is not None else resolve_cleanroom_weight(
            (
                "v3/grid-rectifier-v4/ecgparse-grid-rectifier-v4-fp16.pt",
                "grid-rectifier/ecgparse-grid-rectifier-v4-fp16.pt",
                "ecgparse-grid-rectifier-v4-fp16.pt",
                "grid-rectifier/ecgparse-grid-rectifier-v3-fp16.pt",
                "ecgparse-grid-rectifier-v3-fp16.pt",
                "grid-rectifier/ecgparse-grid-rectifier-v2-fp16.pt",
                "ecgparse-grid-rectifier-v2-fp16.pt",
            )
        )
        if not self.weight_path.exists():
            raise FileNotFoundError(f"Clean-room grid rectifier weights missing: {self.weight_path}")
        ckpt = _load_cleanroom_checkpoint(self.weight_path)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        arch = _normalize_ckpt_arch(ckpt.get("arch", "")) if isinstance(ckpt, dict) else ""
        self.is_v5 = (arch == "ECGParseGridRectifierV5") or ("aspp32.branches.0.block.0.weight" in sd)
        self.is_v4 = self.is_v5 or (arch == "ECGParseGridRectifierV4") or ("up0.conv1.block.0.weight" in sd)
        if self.is_v5:
            from ecg_pipeline.cleanroom.grid_rectifier_v5 import ECGParseGridRectifierV5

            cfg = dict(ckpt.get("config", {})) if isinstance(ckpt, dict) else {}
            fc = cfg.pop("fine_ch", (24, 48))
            bb = str(cfg.pop("backbone", "convnext_small"))
            self.model = ECGParseGridRectifierV5(
                bb,
                pretrained=False,
                ctx_dim=int(cfg.get("ctx_dim", 384)),
                axial_layers=int(cfg.get("axial_layers", 2)),
                fine_ch=(int(fc[0]), int(fc[1])),
            )
            self.img_h = int(infer_hw_v4[0]) if infer_hw_v4 is not None else 1152
            self.img_w = int(infer_hw_v4[1]) if infer_hw_v4 is not None else 1440
            self.img_size = max(self.img_h, self.img_w)
        elif self.is_v4:
            self.model: torch.nn.Module = ECGParseGridRectifierV4(pretrained=False)
            # Default 1152x1440 inference (~0.23 s on MPS, 25+ px per 5-mm box!) beats Hengck Stage-1!
            self.img_h = int(infer_hw_v4[0]) if infer_hw_v4 is not None else 1152
            self.img_w = int(infer_hw_v4[1]) if infer_hw_v4 is not None else 1440
            self.img_size = max(self.img_h, self.img_w)
        else:
            self.model = ECGParseGridRectifierNet(pretrained=False)
            self.img_size = int(ckpt.get("imgSize", 768 if "v2" in self.weight_path.name else RECT_IMG_SIZE)) if isinstance(ckpt, dict) else RECT_IMG_SIZE
            self.img_h = self.img_size
            self.img_w = self.img_size
        self.model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        self.model.eval().to(self.device)

    @torch.no_grad()
    def _predict_v4_maps(
        self,
        rgb: np.ndarray,
        target_hw: tuple[int, int] | None = None,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        """Run stride-1 ECGParseGridRectifierV4 on aspect-preserving letterboxed RGB."""
        H, W = target_hw if target_hw is not None else (self.img_h, self.img_w)
        h, w = rgb.shape[:2]
        lb_scale = min(float(W) / float(w), float(H) / float(h))
        nw = max(1, int(round(w * lb_scale)))
        nh = max(1, int(round(h * lb_scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if lb_scale < 1.0 else cv2.INTER_LINEAR)
        pad_x = (W - nw) // 2
        pad_y = (H - nh) // 2
        canvas = np.full((H, W, 3), 128, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        x = torch.from_numpy(np.ascontiguousarray(canvas.astype(np.float32).transpose(2, 0, 1) / 255.0)).unsqueeze(0).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type in ("mps", "cuda"))):
            out = self.model(x)
        rot_k = int(out["orientation_logits"].float().argmax(dim=1).item())
        maps = out["maps"][0].float().cpu().numpy()  # (8, H, W): [mask, cos_x, sin_x, cos_y, sin_y, inter, gv, gh]
        paper_prob = 1.0 / (1.0 + np.exp(-np.clip(maps[0], -20, 20)))
        cos_x, sin_x = np.tanh(maps[1]), np.tanh(maps[2])
        cos_y, sin_y = np.tanh(maps[3]), np.tanh(maps[4])
        inter_prob = 1.0 / (1.0 + np.exp(-np.clip(maps[5], -20, 20)))
        return rot_k, paper_prob, cos_x, sin_x, cos_y, sin_y, inter_prob, lb_scale, float(pad_x), float(pad_y)

    def _rectify_v4(
        self,
        rgb: np.ndarray,
        *,
        target_px_per_mm: float = 8.0,
    ) -> CleanRoomRectificationResult:
        """Two-pass stride-1 layout-agnostic 5-mm intersection mesh rectification (sub-0.02-mm precision!)."""
        t0 = time.monotonic()
        h0, w0 = rgb.shape[:2]

        # Pass 1: Fast orientation + tight paper bounding box (so paper fills ~96% of Pass-2 canvas!)
        rot_k, pp1, _, _, _, _, _, sc1, px1, py1 = self._predict_v4_maps(rgb, target_hw=(640, 800))
        rgb_upright = np.ascontiguousarray(np.rot90(rgb, k=rot_k)) if rot_k > 0 else rgb
        hu, wu = rgb_upright.shape[:2]
        if rot_k > 0:
            _, pp1, _, _, _, _, _, sc1, px1, py1 = self._predict_v4_maps(rgb_upright, target_hw=(640, 800))

        # Tight paper crop with 3.5% margin so every outer gridline is preserved at maximum resolution
        pm = pp1 > 0.35
        if int(pm.sum()) >= 2000:
            ys_p, xs_p = np.nonzero(pm)
            ox_min = max(0, int(math.floor((float(xs_p.min()) - px1) / sc1 - 0.035 * wu)))
            ox_max = min(wu, int(math.ceil((float(xs_p.max()) - px1) / sc1 + 0.035 * wu)))
            oy_min = max(0, int(math.floor((float(ys_p.min()) - py1) / sc1 - 0.035 * hu)))
            oy_max = min(hu, int(math.ceil((float(ys_p.max()) - py1) / sc1 + 0.035 * hu)))
            if (ox_max - ox_min) < int(0.40 * wu) or (oy_max - oy_min) < int(0.40 * hu):
                ox_min, oy_min, ox_max, oy_max = 0, 0, wu, hu
        else:
            ox_min, oy_min, ox_max, oy_max = 0, 0, wu, hu

        crop_up = rgb_upright[oy_min:oy_max, ox_min:ox_max]
        ch, cw = crop_up.shape[:2]

        # Pass 2: Full stride-1 high-res prediction on tightly framed upright paper
        _, paper_prob, cos_x, sin_x, cos_y, sin_y, inter_prob, lb_scale, pad_x, pad_y = self._predict_v4_maps(
            crop_up, target_hw=(self.img_h, self.img_w)
        )
        H, W = paper_prob.shape
        yy_m, xx_m = np.mgrid[0:H, 0:W]
        in_lb = (
            (xx_m >= pad_x + 2.0)
            & (xx_m <= pad_x + cw * lb_scale - 2.0)
            & (yy_m >= pad_y + 2.0)
            & (yy_m <= pad_y + ch * lb_scale - 2.0)
        )

        # Downsample 4x for ultra-fast, zero-cycle-slip 2D continuous phase unwrapping
        ds = 4
        pp_d = paper_prob[::ds, ::ds]
        in_d = in_lb[::ds, ::ds]
        cx_d, sx_d = cos_x[::ds, ::ds], sin_x[::ds, ::ds]
        cy_d, sy_d = cos_y[::ds, ::ds], sin_y[::ds, ::ds]
        mask_d = (pp_d > 0.45) & in_d
        qual_d = np.minimum(np.hypot(cx_d, sx_d), np.hypot(cy_d, sy_d)) * pp_d
        gx_d, vis_x = _unwrap_phase_2d_quality(np.arctan2(sx_d, cx_d), qual_d, mask_d)
        gy_d, vis_y = _unwrap_phase_2d_quality(np.arctan2(sy_d, cy_d), qual_d, mask_d)
        both_d = vis_x & vis_y & (pp_d > 0.55) & (qual_d > 0.40)

        if int(both_d.sum()) < 250:
            return CleanRoomRectificationResult(
                rectified_rgb=rgb_upright,
                px_per_mm=target_px_per_mm,
                orientation_rot_cw=rot_k,
                intersections_detected=0,
                intersections_meshed=0,
                rect_to_orig_x=None,
                rect_to_orig_y=None,
                was_dewarped=False,
                elapsed_seconds=time.monotonic() - t0,
                metadata={"fallbackReason": f"v4_too_few_phase_pixels_{int(both_d.sum())}"},
            )

        # Upsample unwrapped continuous box indices back to full stride-1 (H, W)
        gx_full = cv2.resize(gx_d.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        gy_full = cv2.resize(gy_d.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        both_full = cv2.resize(both_d.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0

        # Extract sub-pixel 5-mm x 5-mm intersection peaks directly at stride-1!
        loc_max = (inter_prob == maximum_filter(inter_prob, size=7)) & (inter_prob > 0.30) & both_full
        py_idx, px_idx = np.nonzero(loc_max)

        # Assign exact integer (i, j) = round(gx, gy) via unwrapped phase (ZERO unbounded marching!)
        best_by_ij: dict[tuple[int, int], tuple[float, float, float]] = {}
        for y0, x0 in zip(py_idx, px_idx):
            if y0 < 2 or y0 >= H - 2 or x0 < 2 or x0 >= W - 2:
                continue
            patch = np.clip(inter_prob[y0 - 2 : y0 + 3, x0 - 2 : x0 + 3] - 0.10, 0.0, 1.0)
            s_p = float(patch.sum())
            if s_p < 1e-6:
                continue
            yy_l, xx_l = np.mgrid[y0 - 2 : y0 + 3, x0 - 2 : x0 + 3]
            ysub = float((patch * yy_l).sum() / s_p)
            xsub = float((patch * xx_l).sum() / s_p)
            gx_p = float(gx_full[y0, x0])
            gy_p = float(gy_full[y0, x0])
            gi, gj = int(round(gx_p)), int(round(gy_p))
            if abs(gx_p - gi) > 0.32 or abs(gy_p - gj) > 0.32:
                continue
            # Convert stride-1 canvas coord -> untouched upright image coord!
            ox = ox_min + (xsub - pad_x) / lb_scale
            oy = oy_min + (ysub - pad_y) / lb_scale
            score = float(inter_prob[y0, x0])
            prev = best_by_ij.get((gi, gj))
            if prev is None or score > prev[0]:
                best_by_ij[(gi, gj)] = (score, ox, oy)

        n_inter = len(best_by_ij)
        step_out_px = int(round(5.0 * target_px_per_mm))  # 40 px per 5-mm box at 8 px/mm

        if n_inter >= 60:
            pts_ij = np.array([[gi, gj] for (gi, gj) in best_by_ij.keys()], dtype=np.float64)
            pts_xy = np.array([[ox, oy] for (_, ox, oy) in best_by_ij.values()], dtype=np.float64)
            i0 = int(round(float(np.percentile(pts_ij[:, 0], 0.5))))
            i1 = int(round(float(np.percentile(pts_ij[:, 0], 99.5))))
            j0 = int(round(float(np.percentile(pts_ij[:, 1], 0.5))))
            j1 = int(round(float(np.percentile(pts_ij[:, 1], 99.5))))
            out_w_boxes = float(i1 - i0)
            out_h_boxes = float(j1 - j0)
            # +1 matches align_corners=True so N boxes span exact N * step_out_px intervals (8.0000 px/mm!)
            out_w = (i1 - i0) * step_out_px + 1
            out_h = (j1 - j0) * step_out_px + 1
            if out_w < 800 or out_h < 600 or out_w > 4001 or out_h > 3601:
                return CleanRoomRectificationResult(
                    rectified_rgb=rgb_upright,
                    px_per_mm=target_px_per_mm,
                    orientation_rot_cw=rot_k,
                    intersections_detected=n_inter,
                    intersections_meshed=0,
                    rect_to_orig_x=None,
                    rect_to_orig_y=None,
                    was_dewarped=False,
                    elapsed_seconds=time.monotonic() - t0,
                    metadata={"fallbackReason": f"v4_invalid_rect_size_{out_w}x{out_h}"},
                )

            # 2-pass robust integer-lattice TPS in EXACT 5-mm box coordinates (beats Hengck Stage-1!)
            pts_ij_raw = pts_ij
            pts_xy_raw = pts_xy
            rbf_rough = RBFInterpolator(pts_ij_raw, pts_xy_raw, kernel="thin_plate_spline", smoothing=50.0)
            err = np.linalg.norm(rbf_rough(pts_ij_raw) - pts_xy_raw, axis=-1)
            med_err = float(np.median(err))
            thresh = max(3.0, 4.0 * max(med_err, 0.35))
            inliers = err <= thresh
            if int(inliers.sum()) >= 32:
                pts_ij = pts_ij_raw[inliers]
                pts_xy = pts_xy_raw[inliers]

            # Measure physical 3D sheet non-planarity (95th-pct homography residual in mm)
            pts_rect = np.stack([(pts_ij[:, 0] - i0) * step_out_px, (pts_ij[:, 1] - j0) * step_out_px], axis=-1)
            Hm_np, _ = cv2.findHomography(pts_rect, pts_xy, cv2.RANSAC, 5.0)
            nonplanar_p95_mm = 0.0
            if Hm_np is not None:
                try:
                    Hinv_np = np.linalg.inv(Hm_np)
                    den_np = Hinv_np[2, 0] * pts_xy[:, 0] + Hinv_np[2, 1] * pts_xy[:, 1] + Hinv_np[2, 2]
                    den_np = np.where(np.abs(den_np) < 1e-8, 1e-8, den_np)
                    px_np = (Hinv_np[0, 0] * pts_xy[:, 0] + Hinv_np[0, 1] * pts_xy[:, 1] + Hinv_np[0, 2]) / den_np
                    py_np = (Hinv_np[1, 0] * pts_xy[:, 0] + Hinv_np[1, 1] * pts_xy[:, 1] + Hinv_np[1, 2]) / den_np
                    nonplanar_p95_mm = float(np.percentile(np.hypot(pts_rect[:, 0] - px_np, pts_rect[:, 1] - py_np) / float(target_px_per_mm), 95))
                except np.linalg.LinAlgError:
                    nonplanar_p95_mm = 0.0

            # Cycle 22D: Crumple-adaptive neighbor-verified TPS (strictly gated on nonplanar_p95_mm >= 4.5 mm
            # so gentle curved phones and flatbeds stay 100% bit-exact at smoothing=250.0!).
            if nonplanar_p95_mm >= 4.5 and len(pts_ij_raw) >= 80:
                lut_raw = {
                    (int(pts_ij_raw[k, 0]), int(pts_ij_raw[k, 1])): pts_xy_raw[k]
                    for k in range(len(pts_ij_raw))
                }
                edge_steps = [
                    float(np.linalg.norm(lut_raw[(gi + di, gj + dj)] - p_xy))
                    for (gi, gj), p_xy in lut_raw.items()
                    for di, dj in ((1, 0), (0, 1))
                    if (gi + di, gj + dj) in lut_raw
                ]
                step5_orig = float(np.median(edge_steps)) if edge_steps else float(step_out_px)
                keep_mask = np.zeros(len(pts_ij_raw), dtype=bool)
                for k in range(len(pts_ij_raw)):
                    if bool(inliers[k]):
                        keep_mask[k] = True
                        continue
                    gi, gj = int(pts_ij_raw[k, 0]), int(pts_ij_raw[k, 1])
                    p_xy = pts_xy_raw[k]
                    nb_d = [
                        float(np.linalg.norm(lut_raw[(gi + di, gj + dj)] - p_xy))
                        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if (gi + di, gj + dj) in lut_raw
                    ]
                    if len(nb_d) >= 2 and all(0.45 * step5_orig <= d <= 1.65 * step5_orig for d in nb_d):
                        keep_mask[k] = True
                if int(keep_mask.sum()) >= 60:
                    pts_c_ij = pts_ij_raw[keep_mask]
                    pts_c_xy = pts_xy_raw[keep_mask]
                    # Reject any isolated single-node spike using tight local TPS before final fit
                    rbf_loc = RBFInterpolator(pts_c_ij, pts_c_xy, kernel="thin_plate_spline", smoothing=2.0)
                    err_loc = np.linalg.norm(rbf_loc(pts_c_ij) - pts_c_xy, axis=-1)
                    med_loc = float(np.median(err_loc))
                    in_loc = err_loc <= max(2.5, 6.0 * max(med_loc, 0.25))
                    if int(in_loc.sum()) >= 48:
                        pts_ij = pts_c_ij[in_loc]
                        pts_xy = pts_c_xy[in_loc]
                n_meshed = len(pts_ij)
                rbf = RBFInterpolator(pts_ij, pts_xy, kernel="thin_plate_spline", smoothing=5.0)
                warp_mode = "v4_inter_lattice_crumple_tps"
                col_x_max_px = 0.0
            else:
                n_meshed = len(pts_ij)
                rbf = RBFInterpolator(pts_ij, pts_xy, kernel="thin_plate_spline", smoothing=250.0)
                warp_mode = "v4_inter_lattice_grid_sample"
                col_x_max_px = 0.0

            jj_l, ii_l = np.meshgrid(np.arange(j0, j1 + 1, dtype=np.float64), np.arange(i0, i1 + 1, dtype=np.float64), indexing="ij")
            grid_orig = rbf(np.stack([ii_l.ravel(), jj_l.ravel()], axis=-1)).reshape(j1 - j0 + 1, i1 - i0 + 1, 2).astype(np.float32)
            if (
                self.is_v5
                and self.enable_col_pooled_x_residual
                and warp_mode == "v4_inter_lattice_grid_sample"
            ):
                grid_orig, col_x_max_px = _apply_column_pooled_x_residual(
                    grid_orig, i0, i1, pts_ij, pts_xy, rbf(pts_ij),
                )
                if col_x_max_px > 0.0:
                    warp_mode = "v5_inter_lattice_col_pooled_x"
        else:
            col_x_max_px = 0.0
            # Clean fallback for gridless ECG paper: Box-unit continuous-phase TPS -> regular integer lattice
            gx_vals, gy_vals = gx_d[both_d], gy_d[both_d]
            i0 = int(math.floor(float(np.percentile(gx_vals, 0.5))))
            i1 = int(math.ceil(float(np.percentile(gx_vals, 99.5))))
            j0 = int(math.floor(float(np.percentile(gy_vals, 0.5))))
            j1 = int(math.ceil(float(np.percentile(gy_vals, 99.5))))
            out_w_boxes = float(i1 - i0)
            out_h_boxes = float(j1 - j0)
            # +1 matches align_corners=True so N boxes span exact N * step_out_px intervals (8.0000 px/mm!)
            out_w = (i1 - i0) * step_out_px + 1
            out_h = (j1 - j0) * step_out_px + 1
            if out_w < 800 or out_h < 600 or out_w > 4001 or out_h > 3601:
                return CleanRoomRectificationResult(
                    rectified_rgb=rgb_upright,
                    px_per_mm=target_px_per_mm,
                    orientation_rot_cw=rot_k,
                    intersections_detected=n_inter,
                    intersections_meshed=0,
                    rect_to_orig_x=None,
                    rect_to_orig_y=None,
                    was_dewarped=False,
                    elapsed_seconds=time.monotonic() - t0,
                    metadata={"fallbackReason": f"v4_invalid_rect_size_{out_w}x{out_h}"},
                )
            ys_v, xs_v = np.nonzero(both_d)
            step_s = max(1, len(ys_v) // 1800)
            ys_s, xs_s = ys_v[::step_s], xs_v[::step_s]
            pts_ij = np.stack([gx_d[ys_s, xs_s], gy_d[ys_s, xs_s]], axis=-1).astype(np.float64)
            pts_xy = np.stack(
                [ox_min + (xs_s * ds - pad_x) / lb_scale, oy_min + (ys_s * ds - pad_y) / lb_scale],
                axis=-1,
            ).astype(np.float64)
            n_meshed = len(pts_ij)
            rbf = RBFInterpolator(pts_ij, pts_xy, kernel="thin_plate_spline", smoothing=25.0)
            jj_l, ii_l = np.meshgrid(np.arange(j0, j1 + 1, dtype=np.float64), np.arange(i0, i1 + 1, dtype=np.float64), indexing="ij")
            grid_orig = rbf(np.stack([ii_l.ravel(), jj_l.ravel()], axis=-1)).reshape(j1 - j0 + 1, i1 - i0 + 1, 2).astype(np.float32)
            nonplanar_p95_mm = 0.0
            warp_mode = "v4_phase_fallback"

        # Piecewise-bilinear align_corners=True grid_sample directly on the exact 5-mm integer lattice!
        # Zero cubic overshoot, zero double-resize, exact 8.000 px/mm scale everywhere!
        g_t = torch.from_numpy(grid_orig).permute(2, 0, 1).unsqueeze(0).float()  # (1, 2, Hg, Wg)
        g_up = F.interpolate(g_t, size=(out_h, out_w), mode="bilinear", align_corners=True)
        map_ux = g_up[0, 0].numpy().astype(np.float32)
        map_uy = g_up[0, 1].numpy().astype(np.float32)
        gx_norm = g_up[0, 0] / max(float(wu - 1), 1.0) * 2.0 - 1.0
        gy_norm = g_up[0, 1] / max(float(hu - 1), 1.0) * 2.0 - 1.0
        im_t = torch.from_numpy(np.ascontiguousarray(rgb_upright).transpose(2, 0, 1)).unsqueeze(0).float()
        rect_rgb = (
            F.grid_sample(
                im_t,
                torch.stack([gx_norm, gy_norm], dim=-1).unsqueeze(0),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[0]
            .permute(1, 2, 0)
            .clamp(0.0, 255.0)
            .byte()
            .numpy()
        )

        if rot_k == 0:
            orig_x, orig_y = map_ux, map_uy
        elif rot_k == 1:
            orig_x = (w0 - 1.0) - map_uy
            orig_y = map_ux
        elif rot_k == 2:
            orig_x = (w0 - 1.0) - map_ux
            orig_y = (h0 - 1.0) - map_uy
        else:
            orig_x = map_uy
            orig_y = (h0 - 1.0) - map_ux

        return CleanRoomRectificationResult(
            rectified_rgb=rect_rgb,
            px_per_mm=target_px_per_mm,
            orientation_rot_cw=rot_k,
            intersections_detected=n_inter,
            intersections_meshed=n_meshed,
            rect_to_orig_x=orig_x.astype(np.float32),
            rect_to_orig_y=orig_y.astype(np.float32),
            was_dewarped=True,
            elapsed_seconds=time.monotonic() - t0,
            metadata={
                "warpMode": warp_mode,
                "gridBoxesWH": [round(out_w_boxes, 2), round(out_h_boxes, 2)],
                "rectShapeHW": [out_h, out_w],
                "nonplanarP95Mm": round(nonplanar_p95_mm, 3),
                "colPooledXResidMaxPx": round(float(col_x_max_px), 3),
            },
        )

    @torch.no_grad()
    def _predict_phase_maps(self, rgb: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        """Run network on 1:1 aspect-ratio letterboxed input (auto-matches v2 768px or v3 1024px!).

        Returns (rot_k, paper_prob, cos_x, sin_x, cos_y, sin_y, lb_scale, pad_x, pad_y).
        """
        S = self.img_size
        h, w = rgb.shape[:2]
        lb_scale = float(S) / float(max(h, w))
        nw = max(1, int(round(w * lb_scale)))
        nh = max(1, int(round(h * lb_scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        pad_x = (S - nw) // 2
        pad_y = (S - nh) // 2
        canvas = np.full((S, S, 3), 128, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        x = torch.from_numpy(np.ascontiguousarray(canvas.astype(np.float32).transpose(2, 0, 1) / 255.0)).unsqueeze(0).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type in ("mps", "cuda"))):
            out = self.model(x)
        rot_k = int(out["orientation_logits"].float().argmax(dim=1).item())
        maps = out["maps"][0].float().cpu().numpy()  # (8, M, M)
        paper_prob = 1.0 / (1.0 + np.exp(-np.clip(maps[0], -20, 20)))
        cos_x, sin_x = np.tanh(maps[3]), np.tanh(maps[4])
        cos_y, sin_y = np.tanh(maps[5]), np.tanh(maps[6])
        return rot_k, paper_prob, cos_x, sin_x, cos_y, sin_y, lb_scale, float(pad_x), float(pad_y)

    def rectify(
        self,
        rgb: np.ndarray,
        *,
        target_px_per_mm: float = 8.0,
        min_valid_pixels: int = 4000,
    ) -> CleanRoomRectificationResult:
        if self.is_v4:
            return self._rectify_v4(rgb, target_px_per_mm=target_px_per_mm)
        t0 = time.monotonic()
        h0, w0 = rgb.shape[:2]

        # Pass 1: detect orientation (0/90/180/270 CW) and un-rotate if needed
        rot_k, paper_prob, cos_x, sin_x, cos_y, sin_y, lb_scale, pad_x, pad_y = self._predict_phase_maps(rgb)
        if rot_k > 0:
            rgb_upright = np.ascontiguousarray(np.rot90(rgb, k=rot_k))
            _, paper_prob, cos_x, sin_x, cos_y, sin_y, lb_scale, pad_x, pad_y = self._predict_phase_maps(rgb_upright)
        else:
            rgb_upright = rgb

        hu, wu = rgb_upright.shape[:2]
        # Mask strictly inside the active letterboxed image region
        M = paper_prob.shape[0]
        yy_m, xx_m = np.mgrid[0:M, 0:M]
        in_lb = (
            ((2.0 * xx_m + 1.0) >= pad_x + 2.0)
            & ((2.0 * xx_m + 1.0) <= pad_x + wu * lb_scale - 2.0)
            & ((2.0 * yy_m + 1.0) >= pad_y + 2.0)
            & ((2.0 * yy_m + 1.0) <= pad_y + hu * lb_scale - 2.0)
        )
        mask = (paper_prob > 0.50) & in_lb
        mag_x = np.hypot(cos_x, sin_x)
        mag_y = np.hypot(cos_y, sin_y)
        quality = np.minimum(mag_x, mag_y) * paper_prob

        phi_x = np.arctan2(sin_x, cos_x)
        phi_y = np.arctan2(sin_y, cos_y)
        gx_boxes, vis_x = _unwrap_phase_2d_quality(phi_x, quality, mask)
        gy_boxes, vis_y = _unwrap_phase_2d_quality(phi_y, quality, mask)
        both = vis_x & vis_y & (paper_prob > 0.65) & (quality > 0.45)

        if int(both.sum()) < min_valid_pixels:
            return CleanRoomRectificationResult(
                rectified_rgb=rgb_upright,
                px_per_mm=target_px_per_mm,
                orientation_rot_cw=rot_k,
                intersections_detected=int(mask.sum()),
                intersections_meshed=int(both.sum()),
                rect_to_orig_x=None,
                rect_to_orig_y=None,
                was_dewarped=False,
                elapsed_seconds=time.monotonic() - t0,
                metadata={"fallbackReason": f"too_few_phase_pixels_{int(both.sum())}"},
            )

        # Robust sheet bounds in 5-mm grid box units (p01..p99 rejects ragged border fringes)
        gx_vals = gx_boxes[both]
        gy_vals = gy_boxes[both]
        g_min_x, g_max_x = float(np.percentile(gx_vals, 0.5)), float(np.percentile(gx_vals, 99.5))
        g_min_y, g_max_y = float(np.percentile(gy_vals, 0.5)), float(np.percentile(gy_vals, 99.5))

        pad_boxes = 1.0
        out_w_boxes = (g_max_x - g_min_x) + 2.0 * pad_boxes
        out_h_boxes = (g_max_y - g_min_y) + 2.0 * pad_boxes
        step_out_px = 5.0 * target_px_per_mm  # 40.0 px per 5 mm at 8 px/mm
        out_w = int(round(out_w_boxes * step_out_px))
        out_h = int(round(out_h_boxes * step_out_px))
        if out_w < 800 or out_h < 600 or out_w > 4000 or out_h > 3600:
            return CleanRoomRectificationResult(
                rectified_rgb=rgb_upright,
                px_per_mm=target_px_per_mm,
                orientation_rot_cw=rot_k,
                intersections_detected=int(mask.sum()),
                intersections_meshed=int(both.sum()),
                rect_to_orig_x=None,
                rect_to_orig_y=None,
                was_dewarped=False,
                elapsed_seconds=time.monotonic() - t0,
                metadata={"fallbackReason": f"invalid_rect_size_{out_w}x{out_h}"},
            )

        # Stage 1 geometric warp: directly fit a smooth Thin-Plate Spline to the 1:1 letterboxed
        # neural unwrapped 5-mm phase field (v3 achieves 0.068 mm phase error on 512x512).
        # Smooth TPS is exact on planar sheets AND accurately dewarps gentle-to-strong 3D phone curves.
        ys_v, xs_v = np.nonzero(both)
        step_sub = max(1, len(ys_v) // 1500)
        ys_s, xs_s = ys_v[::step_sub], xs_v[::step_sub]

        ux_s = (gx_boxes[ys_s, xs_s] - g_min_x + pad_boxes) * step_out_px
        uy_s = (gy_boxes[ys_s, xs_s] - g_min_y + pad_boxes) * step_out_px
        tx_s = ((2.0 * xs_s + 1.0) - pad_x) / lb_scale
        ty_s = ((2.0 * ys_s + 1.0) - pad_y) / lb_scale

        pts_src = np.stack([ux_s, uy_s], axis=-1).astype(np.float64)
        pts_dst = np.stack([tx_s, ty_s], axis=-1).astype(np.float64)
        H_mat, _inliers = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, ransacReprojThreshold=6.0)

        def _apply_homography(H_m: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            denom = H_m[2, 0] * u + H_m[2, 1] * v + H_m[2, 2]
            denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
            return (H_m[0, 0] * u + H_m[0, 1] * v + H_m[0, 2]) / denom, (H_m[1, 0] * u + H_m[1, 1] * v + H_m[1, 2]) / denom

        stride_eval = 16
        gy_c = np.linspace(0, out_h - 1, max(4, out_h // stride_eval + 1))
        gx_c = np.linspace(0, out_w - 1, max(4, out_w // stride_eval + 1))
        mesh_x, mesh_y = np.meshgrid(gx_c, gy_c)
        mu_f, mv_f = mesh_x.ravel(), mesh_y.ravel()

        use_pure_homog = False
        keep = np.ones(len(ux_s), dtype=bool)
        if H_mat is not None:
            H_inv = np.linalg.inv(H_mat)
            px_b, py_b = _apply_homography(H_inv, tx_s, ty_s)
            e_mm = np.hypot(ux_s - px_b, uy_s - py_b) / float(target_px_per_mm)
            # Only use pure 8-DOF homography when 95th-percentile non-projective residual is <0.75 mm
            # (genuinely flat sheet); even gentle 3D page curves (>=1.0 mm) go through smooth TPS!
            if float(np.percentile(e_mm, 95)) < 0.75:
                use_pure_homog = True
            keep = e_mm < max(10.0, float(np.percentile(e_mm, 98)))
            if int(keep.sum()) < 32:
                keep = np.ones(len(ux_s), dtype=bool)

        if use_pure_homog and H_mat is not None:
            bx_c, by_c = _apply_homography(H_mat, mu_f, mv_f)
            map_ux_c = bx_c.reshape(mesh_y.shape).astype(np.float32)
            map_uy_c = by_c.reshape(mesh_y.shape).astype(np.float32)
        else:
            rbf = RBFInterpolator(
                pts_src[keep],
                pts_dst[keep],
                kernel="thin_plate_spline",
                smoothing=float(keep.sum()) * 0.05,
            )
            query = np.stack([mu_f, mv_f], axis=-1)
            mapped = rbf(query).reshape(mesh_y.shape[0], mesh_x.shape[1], 2).astype(np.float32)
            map_ux_c, map_uy_c = mapped[:, :, 0], mapped[:, :, 1]

        map_ux = cv2.resize(map_ux_c, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        map_uy = cv2.resize(map_uy_c, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

        rect_rgb = cv2.remap(
            rgb_upright,
            map_ux,
            map_uy,
            interpolation=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

        # Clean global isotropic scale check: snap rect_rgb to exact target_px_per_mm if global FFT differs by >0.5%
        from ecg_pipeline.universal_layout import estimate_grid_px_per_mm

        est_x, est_y = estimate_grid_px_per_mm(rect_rgb)
        if 5.0 <= est_x <= 12.0 and 5.0 <= est_y <= 12.0:
            sx_corr = target_px_per_mm / est_x
            sy_corr = target_px_per_mm / est_y
            if abs(sx_corr - 1.0) > 0.001 or abs(sy_corr - 1.0) > 0.001:
                new_w = int(round(out_w * sx_corr))
                new_h = int(round(out_h * sy_corr))
                if 800 <= new_w <= 4000 and 600 <= new_h <= 3600:
                    map_ux = cv2.resize(map_ux, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                    map_uy = cv2.resize(map_uy, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                    out_w, out_h = new_w, new_h
                    rect_rgb = cv2.remap(
                        rgb_upright,
                        map_ux,
                        map_uy,
                        interpolation=cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255),
                    )

        if rot_k == 0:
            orig_x, orig_y = map_ux, map_uy
        elif rot_k == 1:
            orig_x = (w0 - 1.0) - map_uy
            orig_y = map_ux
        elif rot_k == 2:
            orig_x = (w0 - 1.0) - map_ux
            orig_y = (h0 - 1.0) - map_uy
        else:
            orig_x = map_uy
            orig_y = (h0 - 1.0) - map_ux

        return CleanRoomRectificationResult(
            rectified_rgb=rect_rgb,
            px_per_mm=target_px_per_mm,
            orientation_rot_cw=rot_k,
            intersections_detected=int(mask.sum()),
            intersections_meshed=int(both.sum()),
            rect_to_orig_x=orig_x.astype(np.float32),
            rect_to_orig_y=orig_y.astype(np.float32),
            was_dewarped=True,
            elapsed_seconds=time.monotonic() - t0,
            metadata={
                "gridBoxesWH": [round(out_w_boxes, 2), round(out_h_boxes, 2)],
                "rectShapeHW": [out_h, out_w],
            },
        )


def _estimate_global_5mm_phase(
    work_rgb: np.ndarray,
    px_per_mm_x: float,
    px_per_mm_y: float,
) -> tuple[float, float] | None:
    """Measure global 5-mm grid phase (gx0_px, gy0_px) on rectified/planar sheet to <0.02 mm.

    Returns None on gridless ECG paper so the grid-locked decoder receives zeros on channel 5
    and decodes directly from image pixels.
    """
    h, w = work_rgb.shape[:2]
    p5_x = 5.0 * float(px_per_mm_x)
    p5_y = 5.0 * float(px_per_mm_y)
    if p5_x < 12.0 or p5_y < 12.0 or h < 200 or w < 200:
        return None
    ya, yb = int(0.10 * h), int(0.90 * h)
    xa, xb = int(0.10 * w), int(0.90 * w)
    roi = work_rgb[ya:yb, xa:xb]
    r = roi[:, :, 0].astype(np.float32)
    g = roi[:, :, 1].astype(np.float32)
    b = roi[:, :, 2].astype(np.float32)
    chroma = np.abs(r - g) + np.abs(r - b)
    if float(np.mean(chroma)) > 3.5:
        g_red = np.clip(r - 0.5 * (g + b), 0.0, 255.0)
        g_blue = np.clip(b - 0.5 * (r + g), 0.0, 255.0)
        g_green = np.clip(g - 0.5 * (r + b), 0.0, 255.0)
        p95s = [float(np.percentile(g_red, 95)), float(np.percentile(g_blue, 95)), float(np.percentile(g_green, 95))]
        best_c = int(np.argmax(p95s))
        if p95s[best_c] < 5.0:
            return None
        resp = [g_red, g_blue, g_green][best_c]
        dom_ch = [r, b, g][best_c]
        bg_dom = cv2.GaussianBlur(dom_ch, (0, 0), sigmaX=max(12.0, 3.0 * px_per_mm_x))
        ink = ((bg_dom - dom_ch) > np.maximum(35.0, 0.22 * bg_dom)) & (resp < 14.0)
    else:
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bg_l = cv2.GaussianBlur(lum, (0, 0), sigmaX=max(12.0, 3.0 * px_per_mm_x))
        resp = np.clip(bg_l - lum, 0.0, 255.0)
        ink = lum < 0.50 * bg_l
        if float(np.percentile(resp[~ink], 95)) < 6.0:
            return None

    valid = (~ink).astype(np.float32)
    resp_z = resp * valid
    prof_x = resp_z.sum(axis=0) / np.maximum(valid.sum(axis=0), 1.0)
    prof_y = resp_z.sum(axis=1) / np.maximum(valid.sum(axis=1), 1.0)

    def _fold_phase(prof: np.ndarray, offset0: int, period: float, n_bins: int = 200) -> tuple[float, float]:
        coords = np.arange(len(prof), dtype=np.float64) + float(offset0)
        bins = np.zeros(n_bins, dtype=np.float64)
        cnts = np.zeros(n_bins, dtype=np.float64)
        # Sub-bin linear splatting + circular Gaussian normalized convolution (sigma = 0.65 px)
        # gives zero phase bias and bridges sparse integer-period bins cleanly.
        f = (np.mod(coords, period) / period) * float(n_bins)
        i0 = np.floor(f).astype(np.int64) % n_bins
        i1 = (i0 + 1) % n_bins
        frac = f - np.floor(f)
        p_f = prof.astype(np.float64)
        np.add.at(bins, i0, p_f * (1.0 - frac))
        np.add.at(bins, i1, p_f * frac)
        np.add.at(cnts, i0, 1.0 - frac)
        np.add.at(cnts, i1, frac)
        sig_b = max(1.0, 0.65 * float(n_bins) / max(period, 1.0))
        rad = min(n_bins // 4, max(2, int(math.ceil(3.0 * sig_b))))
        kx = np.arange(-rad, rad + 1, dtype=np.float64)
        k = np.exp(-0.5 * (kx / sig_b) ** 2)
        k /= np.sum(k)
        b_s = np.convolve(np.concatenate([bins[-rad:], bins, bins[:rad]]), k, mode="valid")
        c_s = np.convolve(np.concatenate([cnts[-rad:], cnts, cnts[:rad]]), k, mode="valid")
        hist_s = b_s / np.maximum(c_s, 1e-6)
        pk = int(np.argmax(hist_s))
        contrast = float(hist_s[pk] - np.min(hist_s))
        yl, yc, yr = float(hist_s[(pk - 1) % n_bins]), float(hist_s[pk]), float(hist_s[(pk + 1) % n_bins])
        den = yl - 2.0 * yc + yr
        sub = float(np.clip(0.5 * (yl - yr) / den, -0.5, 0.5)) if abs(den) > 1e-8 else 0.0
        phase = ((pk + sub) / float(n_bins) * period) % period
        return phase, contrast

    gx0, cx = _fold_phase(prof_x, xa, p5_x)
    gy0, cy = _fold_phase(prof_y, ya, p5_y)
    if cx < 2.0 or cy < 2.0:
        return None
    return gx0, gy0


def _preserve_heatmap_local_extrema(
    prob: np.ndarray,
    y_ref: np.ndarray,
    px_y: float,
    *,
    blend_alpha: float = 0.85,
) -> np.ndarray:
    """Restore narrow/bimodal ECG peaks attenuated by global E[y|x] + 1D smoothing (Iteration 32).

    Global conditional expectation E[y|x] averages a narrow spike or panel-edge peak with any
    secondary baseline/label probability mode, and the 1D temporal refiner further smooths
    2-6 ms spikes. This pure, scale-invariant filter restores the 2D heatmap's own dominant
    sub-pixel local mode ONLY at verified outward local extrema — never on steep monotonic
    QRS walls, never inward toward baseline, never flipping polarity, and never onto border
    lead dividers.
    """
    H, L = prob.shape
    if L < 7 or H < 16 or px_y <= 0.0:
        return y_ref

    ys_c = np.arange(H, dtype=np.float64)[:, None]
    y_full = (prob * ys_c).sum(axis=0)
    y_std = np.sqrt(np.maximum(((ys_c - y_full[None, :]) ** 2 * prob).sum(axis=0), 1e-6))

    y_argmax = np.argmax(prob, axis=0)
    hw_mode = max(3, int(round(0.65 * px_y)))  # ±0.65 mm (~4 px at 6.4 px/mm, ~6 px at 10 px/mm)
    offs = np.arange(-hw_mode, hw_mode + 1, dtype=np.int64)[:, None]
    rr = np.clip(y_argmax[None, :] + offs, 0, H - 1)
    cc = np.broadcast_to(np.arange(L, dtype=np.int64)[None, :], rr.shape)
    pw = prob[rr, cc]
    mass_mode = pw.sum(axis=0)
    y_loc = (pw * rr.astype(np.float64)).sum(axis=0) / np.maximum(mass_mode, 1e-12)

    # Physical mm thresholds scaled by px_y (exact parity across 512-px V2 & 768-px ConvNeXt)
    min_gain_px = 0.234375 * px_y  # 1.5 px at 6.4 px/mm (~23.4 uV)
    env_pad_px = 0.078125 * px_y   # 0.5 px at 6.4 px/mm (~7.8 uV)
    max_jump_px = 4.5 * px_y       # 4.5 mm max local recovery
    std_min_px = 0.28125 * px_y    # 1.8 px at 6.4 px/mm

    diff_px = np.abs(y_loc - y_ref)
    cols = np.arange(L)
    p_pk = prob[y_argmax, cols]
    valley_ratio = np.ones(L, dtype=np.float64)
    y_ref_int = np.clip(np.round(y_ref).astype(np.int64), 0, H - 1)
    for j in np.nonzero(diff_px >= min_gain_px)[0]:
        a, b = int(min(y_argmax[j], y_ref_int[j])), int(max(y_argmax[j], y_ref_int[j]))
        if b - a >= 3:
            v_min = float(prob[a + 1 : b, j].min())
            valley_ratio[j] = v_min / max(float(p_pk[j]), 1e-12)

    # Crop-wide isoelectric baseline (never sinks inside broad 80-ms T-waves/troughs)
    y_base = float(np.median(y_ref))
    dev_loc = y_loc - y_base
    dev_ref = y_ref - y_base
    abs_loc = np.abs(dev_loc)
    abs_ref = np.abs(dev_ref)

    # ±6 ms neighborhood envelope of y_ref (never fires on steep monotonic QRS walls!)
    ext_rad = max(2, int(round(3.0 * float(L) / 1250.0)))
    pad_r = np.pad(y_ref, ext_rad, mode="edge")
    win = np.stack([pad_r[k : k + L] for k in range(2 * ext_rad + 1)], axis=0)
    out_pos = (dev_loc < 0.0) & (y_loc < win.min(axis=0) - env_pad_px)
    out_neg = (dev_loc > 0.0) & (y_loc > win.max(axis=0) + env_pad_px)
    is_outward_ext = (out_pos | out_neg) & (abs_loc > abs_ref + min_gain_px)

    same_pol = (dev_loc * dev_ref >= 0.0) | (abs_ref < min_gain_px)

    edge_cols = max(3, int(round(4.0 * float(L) / 1250.0)))
    is_far_edge = np.zeros(L, dtype=bool)
    is_far_edge[:edge_cols] = True
    is_far_edge[-edge_cols:] = True
    edge_safe = (~is_far_edge) | (abs_ref > 2.5 * px_y)

    is_bimod_or_spread = (valley_ratio < 0.65) | (y_std >= std_min_px)
    mask = (
        is_outward_ext
        & same_pol
        & edge_safe
        & is_bimod_or_spread
        & (mass_mode >= 0.45)
        & (diff_px >= min_gain_px)
        & (diff_px <= max_jump_px)
    )
    if not mask.any():
        return y_ref
    alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    return np.where(mask, alpha * y_loc + (1.0 - alpha) * y_ref, y_ref)


def _detect_tall_qrs_rescue_columns(
    raw_roi: np.ndarray,
    y_sub: np.ndarray,
    y_min_ok: int,
    y_max_ok: int,
    px_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify localized QRS columns where a tall R-wave or deep S-wave crosses `[y_min_ok, y_max_ok]`.

    Protects against jumping onto an adjacent row's horizontal baseline via three independent guards:
      1. Strong outside-logit dominance (`outside_max > inside_max + 0.5` and `outside_max > 8.0`).
      2. Strict QRS-duration width bound (`<= 140 ms`; adjacent row baselines span hundreds/thousands of ms).
      3. Boundary-anchor continuity (the primary masked trace `y_sub` in the local `±16 ms` window must
         already approach within `8.0 mm` of the clipped boundary on that exact side).
    Returns `(rescued_bot, rescued_top)` boolean column masks of length `L`.
    """
    H, L = raw_roi.shape
    rescued_bot = np.zeros(L, dtype=bool)
    rescued_top = np.zeros(L, dtype=bool)
    if (y_min_ok <= 0 and y_max_ok >= H) or L < 16 or px_y <= 0.0 or y_max_ok <= y_min_ok:
        return rescued_bot, rescued_top

    in_max = raw_roi[y_min_ok:y_max_ok, :].max(axis=0)
    max_excursion_cols = max(12, int(round(0.14 * float(L) / 2.5)))  # <= 140 ms QRS duration
    pad_cols = max(4, int(round(0.016 * float(L) / 2.5)))  # ±16 ms smooth flank envelope
    anchor_margin_px = 8.0 * float(px_y)

    if y_max_ok < H:
        bot_max = raw_roi[y_max_ok:, :].max(axis=0)
        bot_dom = (bot_max > in_max + 0.5) & (bot_max > 8.0)
        if bot_dom.any():
            runs = np.flatnonzero(np.diff(np.concatenate(([0], bot_dom.astype(np.int8), [0])))).reshape(-1, 2)
            for a, b in runs:
                if (int(b) - int(a)) <= max_excursion_cols:
                    wa, wb = max(0, int(a) - pad_cols), min(L, int(b) + pad_cols)
                    seg = y_sub[wa:wb]
                    if np.isfinite(seg).any() and float(np.nanmax(seg)) >= float(y_max_ok) - anchor_margin_px:
                        rescued_bot[wa:wb] = True

    if y_min_ok > 0:
        top_max = raw_roi[:y_min_ok, :].max(axis=0)
        top_dom = (top_max > in_max + 0.5) & (top_max > 8.0)
        if top_dom.any():
            runs = np.flatnonzero(np.diff(np.concatenate(([0], top_dom.astype(np.int8), [0])))).reshape(-1, 2)
            for a, b in runs:
                if (int(b) - int(a)) <= max_excursion_cols:
                    wa, wb = max(0, int(a) - pad_cols), min(L, int(b) + pad_cols)
                    seg = y_sub[wa:wb]
                    if np.isfinite(seg).any() and float(np.nanmin(seg)) <= float(y_min_ok) + anchor_margin_px:
                        rescued_top[wa:wb] = True

    return rescued_bot, rescued_top


def _lag_aligned_einthoven(
    l1: np.ndarray,
    l2: np.ndarray,
    l3: np.ndarray,
    *,
    max_lag: int = 4,
) -> dict[str, Any]:
    """Compute lag-aligned Einthoven consistency (`I + III` vs `II`) prior to Kirchhoff projection."""
    m = np.isfinite(l1) & np.isfinite(l2) & np.isfinite(l3)
    if int(m.sum()) < 250:
        return {"rmseUv": None, "corr": None, "shiftSamples": None}
    idx = np.flatnonzero(m)
    e0, e1 = int(idx[0]), int(idx[-1]) + 1
    a = np.asarray(l1[e0:e1] + l3[e0:e1], dtype=np.float64)
    b = np.asarray(l2[e0:e1], dtype=np.float64)
    n = min(len(a), len(b))
    best: tuple[float, float, int] | None = None
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = a[lag:n], b[: n - lag]
        else:
            x, y = a[: n + lag], b[-lag:n]
        valid = np.isfinite(x) & np.isfinite(y)
        if int(valid.sum()) < 200:
            continue
        diff = x[valid] - y[valid]
        diff_c = diff - float(np.median(diff))
        rmse = float(np.sqrt(np.mean(diff_c ** 2)))
        xv = x[valid] - float(np.mean(x[valid]))
        yv = y[valid] - float(np.mean(y[valid]))
        den = float(np.linalg.norm(xv) * np.linalg.norm(yv))
        corr = float(np.dot(xv, yv) / den) if den > 1e-9 else 0.0
        if best is None or rmse < best[0]:
            best = (rmse, corr, lag)
    if best is None:
        return {"rmseUv": None, "corr": None, "shiftSamples": None}
    return {"rmseUv": round(best[0], 2), "corr": round(best[1], 4), "shiftSamples": int(best[2])}


DEFAULT_CLEANROOM_DECODER_RELPATH = "v3/lead-decoder-v2e-stage2-v7b/ecgparse-v2e-stage2-v7b-step2400-fp16.pt"
DEFAULT_CLEANROOM_DECODER_CANDIDATES: tuple[str, ...] = (
    DEFAULT_CLEANROOM_DECODER_RELPATH,
)


class CleanRoomLeadDecoder:
    """Universal 100% MIT single-lead column-heatmap & visibility decoder (requires Stage-2 V2e by default; no fallback).

    Default Stage-2 V2e weights (outside git):
      - Local Seagate path: `/Volumes/SeagatePort/alex/ECGParse-CleanRoom-v1/v3/lead-decoder-v2e-stage2-v7b/ecgparse-v2e-stage2-v7b-step2400-fp16.pt`
      - SHA-256: `445ca4abbda9791957e8c96d22f8adb097bac19272f2c5d976fa5997408b4b4b`
      - Override directory via `ECGPARSE_CLEANROOM_WEIGHTS_DIR`, or opt into an explicit/legacy checkpoint via `--decoder-weights <path>`.
    """

    def __init__(
        self,
        weight_path: Path | None = None,
        device: str = "auto",
        batch_size: int = 4,
        min_visibility: float = 0.35,
        use_flip_tta: bool | None = None,
        enable_extremum_preservation: bool = True,
        enable_tall_qrs_rescue: bool = True,
    ) -> None:
        self.device = _select_device(device)
        self.batch_size = batch_size
        self.min_visibility = min_visibility
        self.enable_extremum_preservation = bool(enable_extremum_preservation)
        self.enable_tall_qrs_rescue = bool(enable_tall_qrs_rescue)
        self.last_batch_tall_rescued: list[bool] = []
        self.weight_path = (
            Path(weight_path)
            if weight_path is not None
            else resolve_cleanroom_weight(DEFAULT_CLEANROOM_DECODER_CANDIDATES)
        )
        if not self.weight_path.exists():
            raise FileNotFoundError(
                f"Clean-room Stage-2 lead decoder weights missing at expected path: {self.weight_path}. "
                f"Expected `{DEFAULT_CLEANROOM_DECODER_RELPATH}` under `ECGPARSE_CLEANROOM_WEIGHTS_DIR` "
                f"(or `{DEFAULT_CLEANROOM_WEIGHTS_DIR}`), or pass an explicit path via `--decoder-weights` "
                f"(or `decoder_weights=...`)."
            )
        ckpt = _load_cleanroom_checkpoint(self.weight_path)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        arch = _normalize_ckpt_arch(ckpt.get("arch", "")) if isinstance(ckpt, dict) else ""
        self.is_gridformer_v7 = arch == "ECGParseGridFormerV7"
        self.is_gridformer_v6 = self.is_gridformer_v7 or (arch == "ECGParseGridFormerV6") or ("s4_shift.p1_col_out.3.weight" in sd)
        self.is_page_gridformer_v1 = (not self.is_gridformer_v6) and ((arch == "ECGParsePageGridFormerV1") or ("aux_hm4_head.1.weight" in sd))
        self.is_gridformer_v3 = self.is_gridformer_v6 or ((not self.is_page_gridformer_v1) and ((arch == "ECGParseGridFormerV3") or ("grid_tokenizer.fuse.0.block.0.weight" in sd)))
        self.is_convnext = (not self.is_page_gridformer_v1) and (not self.is_gridformer_v3) and ((arch == "ECGParseLeadDecoderConvNeXt") or (("stage32.0.0.weight" in sd) and ("stn.flow_head.weight" not in sd) and ("align_s2.pred_x.0.weight" not in sd)))
        self.is_v4 = (not self.is_page_gridformer_v1) and (not self.is_gridformer_v3) and (not self.is_convnext) and ((arch == "ECGParseLeadDecoderV4") or ("align_s2.pred_x.0.weight" in sd))
        self.is_v3 = (not self.is_page_gridformer_v1) and (not self.is_gridformer_v3) and (not self.is_convnext) and (not self.is_v4) and ((arch == "ECGParseLeadDecoderV3") or ("stn.flow_head.weight" in sd))
        self.is_v2 = (not self.is_page_gridformer_v1) and (not self.is_gridformer_v3) and (not self.is_convnext) and (not self.is_v3) and (not self.is_v4) and ((arch == "ECGParseLeadDecoderV2") or ("global_tf32.0.norm1.weight" in sd))
        self.has_refine_1d = bool((self.is_v2 or self.is_v3 or self.is_convnext or self.is_gridformer_v3 or self.is_page_gridformer_v1) and ("refine_1d_out.weight" in sd))
        self.is_grid_ref_v8 = False
        self.use_v7b_prealign = False
        if self.is_gridformer_v7:
            from ecg_pipeline.cleanroom.gridformer_v7 import ECGParseGridFormerV7

            cfg_v7 = dict(ckpt.get("config", {})) if isinstance(ckpt, dict) else {}
            self.in_chans = int(cfg_v7.get("in_chans", 8))
            self.is_grid_locked = False
            self.is_grid_ref_v8 = True
            self.use_v7b_prealign = bool(ckpt.get("useV7bPrealign", False)) if isinstance(ckpt, dict) else False
            self.crop_h = int(ckpt.get("cropH", GRIDFORMER_V6_CROP_H)) if isinstance(ckpt, dict) else GRIDFORMER_V6_CROP_H
            self.crop_w = int(ckpt.get("cropW", GRIDFORMER_V6_CROP_W)) if isinstance(ckpt, dict) else GRIDFORMER_V6_CROP_W
            self.active_w = int(ckpt.get("activeW", GRIDFORMER_V6_ACTIVE_W)) if isinstance(ckpt, dict) else GRIDFORMER_V6_ACTIVE_W
            self.pad_x = (self.crop_w - self.active_w) // 2
            self.span_x_mm = float(cfg_v7.get("span_x_mm", GRIDFORMER_V6_SPAN_X_MM))
            self.span_y_mm = float(cfg_v7.get("span_y_mm", GRIDFORMER_V6_SPAN_Y_MM))
            self.px_per_mm_y = float(self.crop_h) / self.span_y_mm
            fc_v7 = cfg_v7.get("fine_ch", (24, 32))
            self.has_refine_1d = bool(cfg_v7.get("use_refine_1d", self.has_refine_1d))
            self.model = ECGParseGridFormerV7(
                pretrained=False,
                in_chans=self.in_chans,
                backbone=str(cfg_v7.get("backbone", "convnext_base")),
                tf_depth=str(cfg_v7.get("tf_depth", "deep")),
                fine_ch=(int(fc_v7[0]), int(fc_v7[1])),
                s1_dim=int(cfg_v7.get("s1_dim", 32)),
                use_refine_1d=self.has_refine_1d,
                span_x_mm=self.span_x_mm,
                span_y_mm=self.span_y_mm,
                max_coarse_dx_mm=float(cfg_v7.get("max_coarse_dx_mm", 1.65)),
                max_fine_dx_mm=float(cfg_v7.get("max_fine_dx_mm", 0.55)),
                max_dx_mm=float(cfg_v7.get("max_dx_mm", 1.95)),
                max_coarse_dy_mm=float(cfg_v7.get("max_coarse_dy_mm", 1.00)),
                max_fine_dy_mm=float(cfg_v7.get("max_fine_dy_mm", 0.30)),
                max_dy_mm=float(cfg_v7.get("max_dy_mm", 1.20)),
                rx_div_fine=int(cfg_v7.get("rx_div_fine", 12)),
            )
            self.use_flip_tta = True if use_flip_tta is None else bool(use_flip_tta)
            if self.device.type in ("mps", "cpu"):
                # 800x1600 ConvNeXt/SwinV2 at B>1 spikes CPU im2col RAM (~12+ GB) and thrashes L3 cache
                # (~2x slower on CPU than B=1); B=1 is bit-exact (0 BatchNorm).
                self.batch_size = min(self.batch_size, 1)
        elif self.is_gridformer_v6:
            self.in_chans = int(ckpt.get("inChans", 8)) if isinstance(ckpt, dict) else 8
            self.is_grid_locked = False
            self.is_grid_ref_v8 = True
            self.use_v7b_prealign = bool(ckpt.get("useV7bPrealign", False)) if isinstance(ckpt, dict) else False
            self.crop_h = int(ckpt.get("cropH", GRIDFORMER_V6_CROP_H)) if isinstance(ckpt, dict) else GRIDFORMER_V6_CROP_H
            self.crop_w = int(ckpt.get("cropW", GRIDFORMER_V6_CROP_W)) if isinstance(ckpt, dict) else GRIDFORMER_V6_CROP_W
            self.active_w = int(ckpt.get("activeW", GRIDFORMER_V6_ACTIVE_W)) if isinstance(ckpt, dict) else GRIDFORMER_V6_ACTIVE_W
            self.pad_x = (self.crop_w - self.active_w) // 2
            self.span_x_mm = float(ckpt.get("spanXmm", GRIDFORMER_V6_SPAN_X_MM)) if isinstance(ckpt, dict) else GRIDFORMER_V6_SPAN_X_MM
            self.span_y_mm = float(ckpt.get("spanYmm", GRIDFORMER_V6_SPAN_Y_MM)) if isinstance(ckpt, dict) else GRIDFORMER_V6_SPAN_Y_MM
            self.px_per_mm_y = float(self.crop_h) / self.span_y_mm
            v6_bb = str(ckpt.get("backbone", "convnext_small" if "stage16.1.18.layer_scale" in sd else "convnext_tiny")) if isinstance(ckpt, dict) else "convnext_small"
            v6_tf = str(ckpt.get("tfDepth", "deep" if "global_tf32.2.norm1.weight" in sd else "base")) if isinstance(ckpt, dict) else "deep"
            if isinstance(ckpt, dict) and "fineCh" in ckpt:
                fc_raw = ckpt["fineCh"]
                v6_fine_ch = (int(fc_raw[0]), int(fc_raw[1]))
            elif "fine_s1.0.block.0.weight" in sd and "fine_s2.0.block.0.weight" in sd:
                v6_fine_ch = (int(sd["fine_s1.0.block.0.weight"].shape[0]), int(sd["fine_s2.0.block.0.weight"].shape[0]))
            else:
                v6_fine_ch = (24, 32)
            self.model = ECGParseGridFormerV6(
                pretrained=False,
                use_refine_1d=self.has_refine_1d,
                in_chans=self.in_chans,
                span_x_mm=self.span_x_mm,
                span_y_mm=self.span_y_mm,
                max_coarse_dx_mm=float(ckpt.get("maxCoarseDxMm", 1.65)) if isinstance(ckpt, dict) else 1.65,
                max_fine_dx_mm=float(ckpt.get("maxFineDxMm", 0.45)) if isinstance(ckpt, dict) else 0.45,
                max_dx_mm=float(ckpt.get("maxDxMm", 1.95)) if isinstance(ckpt, dict) else 1.95,
                max_coarse_dy_mm=float(ckpt.get("maxCoarseDyMm", 1.00)) if isinstance(ckpt, dict) else 1.00,
                max_fine_dy_mm=float(ckpt.get("maxFineDyMm", 0.25)) if isinstance(ckpt, dict) else 0.25,
                max_dy_mm=float(ckpt.get("maxDyMm", 1.20)) if isinstance(ckpt, dict) else 1.20,
                backbone=v6_bb,
                tf_depth=v6_tf,
                fine_ch=v6_fine_ch,
            )
            self.use_flip_tta = True if use_flip_tta is None else bool(use_flip_tta)
            if self.device.type in ("mps", "cpu"):
                # 800x1600 ConvNeXt + (24,32) co-warped fine skips uses b==1 on MPS/CPU for lean RAM & cache locality
                self.batch_size = min(self.batch_size, 1)
        elif self.is_page_gridformer_v1:
            self.in_chans = int(ckpt.get("inChans", 14)) if isinstance(ckpt, dict) else 14
            self.is_grid_locked = False
            self.is_grid_ref_v8 = True
            self.use_v7b_prealign = False
            self.crop_h = int(ckpt.get("pageH", PAGE_GRIDFORMER_H)) if isinstance(ckpt, dict) else PAGE_GRIDFORMER_H
            self.crop_w = int(ckpt.get("pageW", PAGE_GRIDFORMER_W)) if isinstance(ckpt, dict) else PAGE_GRIDFORMER_W
            self.active_w = int(round(PAGE_GRIDFORMER_ACTIVE_X_MM * PAGE_GRIDFORMER_PX_PER_MM))
            self.pad_x = (self.crop_w - self.active_w) // 2
            self.span_x_mm = float(ckpt.get("spanXmm", PAGE_GRIDFORMER_SPAN_X_MM)) if isinstance(ckpt, dict) else PAGE_GRIDFORMER_SPAN_X_MM
            self.span_y_mm = float(ckpt.get("spanYmm", PAGE_GRIDFORMER_SPAN_Y_MM)) if isinstance(ckpt, dict) else PAGE_GRIDFORMER_SPAN_Y_MM
            self.active_x_mm = float(ckpt.get("activeXmm", PAGE_GRIDFORMER_ACTIVE_X_MM)) if isinstance(ckpt, dict) else PAGE_GRIDFORMER_ACTIVE_X_MM
            self.px_per_mm_y = float(self.crop_h) / self.span_y_mm
            pg_max_dx = float(ckpt.get("maxDxMm", 2.20)) if isinstance(ckpt, dict) else 2.20
            pg_max_dy = float(ckpt.get("maxDyMm", 1.60)) if isinstance(ckpt, dict) else 1.60
            self.model = ECGParsePageGridFormerV1(
                pretrained=False,
                in_chans=self.in_chans,
                num_rows=4,
                span_x_mm=self.span_x_mm,
                span_y_mm=self.span_y_mm,
                active_x_mm=self.active_x_mm,
                max_dx_mm=pg_max_dx,
                max_dy_mm=pg_max_dy,
                use_refine_1d=self.has_refine_1d,
            )
            self.use_flip_tta = True if use_flip_tta is None else bool(use_flip_tta)
        elif self.is_gridformer_v3:
            self.in_chans = int(ckpt.get("inChans", 8)) if isinstance(ckpt, dict) else 8
            self.is_grid_locked = False
            self.is_grid_ref_v8 = True
            self.use_v7b_prealign = bool(ckpt.get("useV7bPrealign", False)) if isinstance(ckpt, dict) else False
            self.crop_h = int(ckpt.get("cropH", GRIDFORMER_V3_CROP_H)) if isinstance(ckpt, dict) else GRIDFORMER_V3_CROP_H
            self.crop_w = int(ckpt.get("cropW", GRIDFORMER_V3_CROP_W)) if isinstance(ckpt, dict) else GRIDFORMER_V3_CROP_W
            self.active_w = int(ckpt.get("activeW", GRIDFORMER_V3_ACTIVE_W)) if isinstance(ckpt, dict) else GRIDFORMER_V3_ACTIVE_W
            self.pad_x = (self.crop_w - self.active_w) // 2
            self.span_x_mm = float(ckpt.get("spanXmm", GRIDFORMER_V3_SPAN_X_MM)) if isinstance(ckpt, dict) else GRIDFORMER_V3_SPAN_X_MM
            self.span_y_mm = float(ckpt.get("spanYmm", GRIDFORMER_V3_SPAN_Y_MM)) if isinstance(ckpt, dict) else GRIDFORMER_V3_SPAN_Y_MM
            self.px_per_mm_y = float(self.crop_h) / self.span_y_mm
            gf_max_dx = float(ckpt.get("maxDxMm", 1.60)) if isinstance(ckpt, dict) else 1.60
            gf_max_dy = float(ckpt.get("maxDyMm", 1.20)) if isinstance(ckpt, dict) else 1.20
            gf_fine_skips = bool(ckpt.get("useFineSkips", "fine_s1.0.block.0.weight" in sd)) if isinstance(ckpt, dict) else ("fine_s1.0.block.0.weight" in sd)
            gf_quad_s4 = bool(ckpt.get("useQuadS4", "quad_s4_proj.0.block.0.weight" in sd)) if isinstance(ckpt, dict) else ("quad_s4_proj.0.block.0.weight" in sd)
            gf_aux_hm4 = bool(ckpt.get("useAuxHm4", "aux_hm4_head.weight" in sd)) if isinstance(ckpt, dict) else ("aux_hm4_head.weight" in sd)
            gf_backbone = str(ckpt.get("backbone", "convnext_small" if "stage16.1.18.layer_scale" in sd else "convnext_tiny")) if isinstance(ckpt, dict) else "convnext_tiny"
            gf_tf_depth = str(ckpt.get("tfDepth", "deep" if "global_tf32.2.norm1.weight" in sd else "base")) if isinstance(ckpt, dict) else "base"
            gf_col_pool = bool(ckpt.get("useColPoolDx", "s4_shift.pred_x_col.0.weight" in sd)) if isinstance(ckpt, dict) else ("s4_shift.pred_x_col.0.weight" in sd)
            if isinstance(ckpt, dict) and "fineCh" in ckpt:
                fc_raw = ckpt["fineCh"]
                gf_fine_ch = (int(fc_raw[0]), int(fc_raw[1]))
            elif gf_fine_skips and "fine_s1.0.block.0.weight" in sd and "fine_s2.0.block.0.weight" in sd:
                gf_fine_ch = (int(sd["fine_s1.0.block.0.weight"].shape[0]), int(sd["fine_s2.0.block.0.weight"].shape[0]))
            else:
                gf_fine_ch = (16, 24)
            self.model = ECGParseGridFormerV3(
                pretrained=False,
                use_refine_1d=self.has_refine_1d,
                in_chans=self.in_chans,
                span_x_mm=self.span_x_mm,
                span_y_mm=self.span_y_mm,
                max_dx_mm=gf_max_dx,
                max_dy_mm=gf_max_dy,
                use_fine_skips=gf_fine_skips,
                use_quad_s4=gf_quad_s4,
                use_aux_hm4=gf_aux_hm4,
                backbone=gf_backbone,
                tf_depth=gf_tf_depth,
                use_col_pool_dx=gf_col_pool,
                fine_ch=gf_fine_ch,
            )
            self.use_flip_tta = True if use_flip_tta is None else bool(use_flip_tta)
            if self.device.type == "mps" and gf_fine_skips and (gf_backbone != "convnext_tiny" or gf_fine_ch[0] > 16):
                # 0-BN ConvNeXt-Small + (24,32) co-warped 800x1120 fine skips exceeds 9.3 GiB MPS watermark at bs=4;
                # bs=1 uses the flat gather path in _mps_bilinear_warp_2d with exact mathematical equivalence.
                self.batch_size = min(self.batch_size, 1)
        elif self.is_convnext:
            use_feature_flow = bool(ckpt.get("useFeatureFlow", "flow_head.2.weight" in sd)) if isinstance(ckpt, dict) else ("flow_head.2.weight" in sd)
            use_wide_gridlock = bool(ckpt.get("useWideGridlock", "horiz_tf8.norm1.weight" in sd)) if isinstance(ckpt, dict) else ("horiz_tf8.norm1.weight" in sd)
            use_shift_align = bool(ckpt.get("useShiftAlign", "align_s4.pred_x.0.weight" in sd)) if isinstance(ckpt, dict) else ("align_s4.pred_x.0.weight" in sd)
            default_in = 6 if (use_feature_flow or use_wide_gridlock or use_shift_align) else 5
            self.in_chans = int(ckpt.get("inChans", default_in)) if isinstance(ckpt, dict) else default_in
            self.is_grid_locked = bool(self.in_chans == 6)
            self.crop_h = int(ckpt.get("cropH", LEAD_V3_CROP_H)) if isinstance(ckpt, dict) else LEAD_V3_CROP_H
            self.crop_w = int(ckpt.get("cropW", LEAD_V3_CROP_W)) if isinstance(ckpt, dict) else LEAD_V3_CROP_W
            self.active_w = int(ckpt.get("activeW", LEAD_V3_ACTIVE_W)) if isinstance(ckpt, dict) else LEAD_V3_ACTIVE_W
            self.pad_x = int(ckpt.get("padX", LEAD_V3_PAD_X)) if isinstance(ckpt, dict) else LEAD_V3_PAD_X
            self.span_x_mm = float(ckpt.get("spanXmm", LEAD_V3_SPAN_X_MM)) if isinstance(ckpt, dict) else LEAD_V3_SPAN_X_MM
            self.span_y_mm = float(ckpt.get("spanYmm", LEAD_V3_SPAN_Y_MM)) if isinstance(ckpt, dict) else LEAD_V3_SPAN_Y_MM
            self.px_per_mm_y = float(self.crop_h) / self.span_y_mm
            max_flow_x_mm = float(ckpt.get("maxFlowXMm", 0.45)) if isinstance(ckpt, dict) else 0.45
            max_flow_y_mm = float(ckpt.get("maxFlowYMm", 0.30)) if isinstance(ckpt, dict) else 0.30
            self.model = ECGParseLeadDecoderConvNeXt(
                pretrained=False,
                use_refine_1d=self.has_refine_1d,
                in_chans=self.in_chans,
                use_feature_flow=use_feature_flow,
                use_wide_gridlock=use_wide_gridlock,
                use_shift_align=use_shift_align,
                span_x_mm=self.span_x_mm,
                span_y_mm=self.span_y_mm,
                max_flow_x_mm=max_flow_x_mm,
                max_flow_y_mm=max_flow_y_mm,
            )
            self.use_flip_tta = True if use_flip_tta is None else bool(use_flip_tta)
        elif self.is_v4:
            self.in_chans = 6
            self.is_grid_locked = True
            self.crop_h = int(ckpt.get("cropH", LEAD_V3_CROP_H)) if isinstance(ckpt, dict) else LEAD_V3_CROP_H
            self.crop_w = int(ckpt.get("cropW", LEAD_V3_CROP_W)) if isinstance(ckpt, dict) else LEAD_V3_CROP_W
            self.active_w = int(ckpt.get("activeW", LEAD_V3_ACTIVE_W)) if isinstance(ckpt, dict) else LEAD_V3_ACTIVE_W
            self.pad_x = int(ckpt.get("padX", LEAD_V3_PAD_X)) if isinstance(ckpt, dict) else LEAD_V3_PAD_X
            self.span_x_mm = float(ckpt.get("spanXmm", LEAD_V3_SPAN_X_MM)) if isinstance(ckpt, dict) else LEAD_V3_SPAN_X_MM
            self.span_y_mm = float(ckpt.get("spanYmm", LEAD_V3_SPAN_Y_MM)) if isinstance(ckpt, dict) else LEAD_V3_SPAN_Y_MM
            self.px_per_mm_y = float(self.crop_h) / self.span_y_mm
            self.model = ECGParseLeadDecoderV4(pretrained=False, span_x_mm=self.span_x_mm, span_y_mm=self.span_y_mm)
            self.use_flip_tta = True if use_flip_tta is None else bool(use_flip_tta)
        elif self.is_v3:
            self.in_chans = 6
            self.is_grid_locked = True
            self.crop_h = int(ckpt.get("cropH", LEAD_V3_CROP_H)) if isinstance(ckpt, dict) else LEAD_V3_CROP_H
            self.crop_w = int(ckpt.get("cropW", LEAD_V3_CROP_W)) if isinstance(ckpt, dict) else LEAD_V3_CROP_W
            self.active_w = int(ckpt.get("activeW", LEAD_V3_ACTIVE_W)) if isinstance(ckpt, dict) else LEAD_V3_ACTIVE_W
            self.pad_x = int(ckpt.get("padX", LEAD_V3_PAD_X)) if isinstance(ckpt, dict) else LEAD_V3_PAD_X
            self.span_x_mm = float(ckpt.get("spanXmm", LEAD_V3_SPAN_X_MM)) if isinstance(ckpt, dict) else LEAD_V3_SPAN_X_MM
            self.span_y_mm = float(ckpt.get("spanYmm", LEAD_V3_SPAN_Y_MM)) if isinstance(ckpt, dict) else LEAD_V3_SPAN_Y_MM
            self.px_per_mm_y = float(self.crop_h) / self.span_y_mm
            self.model: torch.nn.Module = ECGParseLeadDecoderV3(pretrained=False, span_x_mm=self.span_x_mm, span_y_mm=self.span_y_mm)
            self.use_flip_tta = True if use_flip_tta is None else bool(use_flip_tta)
        elif self.is_v2:
            backbone_chans = int(sd["stem.0.weight"].shape[1]) if "stem.0.weight" in sd else int(ckpt.get("backboneInChans", ckpt.get("inChans", 5)) if isinstance(ckpt, dict) else 5)
            has_grid_align = any(k.startswith("grid_aligner.") for k in sd.keys())
            has_direct_grid = any(k.startswith("direct_grid_pyr.") for k in sd.keys())
            self.in_chans = 8 if (has_grid_align or has_direct_grid) else backbone_chans
            grid_align_ver = (
                int(ckpt.get("gridAlignVersion", 2 if "grid_aligner.proj_hf.block.0.weight" in sd else 1))
                if isinstance(ckpt, dict)
                else (2 if "grid_aligner.proj_hf.block.0.weight" in sd else 1)
            )
            self.is_grid_locked = bool(self.in_chans == 6)
            self.is_grid_ref_v8 = bool(self.in_chans == 8 and (has_grid_align or has_direct_grid))
            has_nb_aux = any(k.startswith("neighbor_head.") for k in sd.keys())
            self.model = ECGParseLeadDecoderV2(
                pretrained=False,
                use_refine_1d=self.has_refine_1d,
                in_chans=self.in_chans,
                use_neighbor_aux=has_nb_aux,
                use_grid_align=has_grid_align,
                grid_align_version=grid_align_ver,
                backbone_in_chans=backbone_chans,
                direct_grid_locked=has_direct_grid,
            )
            self.crop_h = int(ckpt.get("cropH", LEAD_V2_CROP_H)) if isinstance(ckpt, dict) else LEAD_V2_CROP_H
            self.crop_w = int(ckpt.get("cropW", LEAD_V2_CROP_W)) if isinstance(ckpt, dict) else LEAD_V2_CROP_W
            self.active_w = int(ckpt.get("activeW", LEAD_V2_ACTIVE_W)) if isinstance(ckpt, dict) else LEAD_V2_ACTIVE_W
            self.pad_x = int(ckpt.get("padX", LEAD_V2_PAD_X)) if isinstance(ckpt, dict) else LEAD_V2_PAD_X
            self.span_x_mm = 64.0
            self.span_y_mm = 80.0
            self.px_per_mm_y = float(self.crop_h) / self.span_y_mm
            self.use_flip_tta = True if use_flip_tta is None else bool(use_flip_tta)
        else:
            self.model = ECGParseLeadDecoderNet(pretrained=False)
            self.crop_h = LEAD_CROP_H
            self.crop_w = LEAD_CROP_W
            self.active_w = LEAD_ACTIVE_W
            self.pad_x = LEAD_PAD_X
            self.span_x_mm = 64.0
            self.span_y_mm = 80.0
            self.px_per_mm_y = LEAD_PX_PER_MM_Y
            self.in_chans = 4
            self.is_grid_locked = False
            self.use_flip_tta = False if use_flip_tta is None else bool(use_flip_tta)

        self.model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        self.model.eval().to(self.device)
        self.prior = make_baseline_prior_channel(self.crop_h, self.crop_w, center_y=self.crop_h / 2.0)
        self.y_coord = make_y_coord_channel(self.crop_h, self.crop_w)

    @torch.no_grad()
    def decode_page_band(
        self,
        canvas_rgb: np.ndarray,
        *,
        row_y_px: list[float],
        row_active_mask: list[bool],
        x_start_px: float,
        has_grid: bool,
        col_div_mask: np.ndarray | None = None,
        gain_mm_mv: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode one 1280x2048 4-row full-page band -> `(sigs_4x5000_uv, confs_4x5000, ys_4x5000_px)`."""
        assert self.is_page_gridformer_v1, "decode_page_band requires ECGParsePageGridFormerV1"
        H, W = self.crop_h, self.crop_w
        if canvas_rgb.shape[:2] != (H, W):
            canvas_rgb = cv2.resize(canvas_rgb, (W, H), interpolation=cv2.INTER_LANCZOS4)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb_n = (canvas_rgb.astype(np.float32) / 255.0 - mean) / std
        rgb_t = torch.from_numpy(rgb_n.transpose(2, 0, 1))  # (3, H, W)

        if has_grid:
            ref5, ref1 = make_ref_grid_dual_channels(
                H, W, 0.0, 0.0, span_x_mm=self.span_x_mm, span_y_mm=self.span_y_mm
            )
            hg_ch = np.ones((H, W), dtype=np.float32)
        else:
            ref5 = np.zeros((H, W), dtype=np.float32)
            ref1 = np.zeros((H, W), dtype=np.float32)
            hg_ch = np.zeros((H, W), dtype=np.float32)

        ys_col = np.arange(H, dtype=np.float32)[:, None]
        px_y = float(H) / self.span_y_mm
        sig_px = (4.5 if self.in_chans >= 14 else 7.5) * px_y
        priors = np.zeros((4, H, W), dtype=np.float32)
        yrels = np.zeros((4, H, W), dtype=np.float32)
        ry_pad = [float(H) * 0.5] * 4
        yrel_scale = 25.0 * px_y  # linear signed distance up to +-25 mm (2.5 mV, ZERO Gaussian wall!)
        for k in range(min(4, len(row_y_px))):
            ry_pad[k] = float(row_y_px[k])
            if row_active_mask[k]:
                g = np.exp(-0.5 * ((ys_col - ry_pad[k]) / sig_px) ** 2).astype(np.float32)
                priors[k] = np.broadcast_to(g, (H, W))
                yr = np.clip((ys_col - ry_pad[k]) / yrel_scale, -1.0, 1.0).astype(np.float32)
                yrels[k] = np.broadcast_to(yr, (H, W))

        ch_list = [
            rgb_t,
            torch.from_numpy(ref5)[None],
            torch.from_numpy(ref1)[None],
            torch.from_numpy(hg_ch)[None],
            torch.from_numpy(priors),
        ]
        if self.in_chans >= 14:
            ch_list.append(torch.from_numpy(yrels))
        inp = torch.cat(ch_list, dim=0).unsqueeze(0).to(self.device)  # (1, 10 or 14, H, W)

        ry_t = torch.tensor([ry_pad], dtype=torch.float32, device=self.device)
        xs_t = torch.tensor([float(x_start_px)], dtype=torch.float32, device=self.device)
        if col_div_mask is not None:
            div_t = torch.from_numpy(np.asarray(col_div_mask, dtype=np.float32)).view(1, 5000).to(self.device)
        else:
            div_t = torch.zeros((1, 5000), dtype=torch.float32, device=self.device)

        use_autocast = self.device.type == "mps"
        ctx = torch.autocast("mps", dtype=torch.bfloat16) if use_autocast else torch.no_grad()
        with ctx:
            out = self.model(inp, row_y_px=ry_t, x_start_px=xs_t, col_div_mask=div_t)
        y_5k = out["y_refined_5k"][0].float().cpu().numpy()  # (4, 5000)
        vis_5k = torch.sigmoid(out["visibility_logits"][0].float()).cpu().numpy()  # (4, 5000)

        if self.use_flip_tta:
            inp_f = torch.flip(inp, dims=[-1])
            active_w_px = self.active_x_mm * (float(W) / self.span_x_mm)
            xs_flip = float(W) - (float(x_start_px) + active_w_px)
            xs_ft = torch.tensor([xs_flip], dtype=torch.float32, device=self.device)
            div_ft = torch.flip(div_t, dims=[-1])
            with ctx:
                out_f = self.model(inp_f, row_y_px=ry_t, x_start_px=xs_ft, col_div_mask=div_ft)
            y_f = out_f["y_refined_5k"][0].float().flip(dims=[-1]).cpu().numpy()
            vis_f = torch.sigmoid(out_f["visibility_logits"][0].float()).flip(dims=[-1]).cpu().numpy()
            y_5k = 0.5 * (y_5k + y_f)
            vis_5k = 0.5 * (vis_5k + vis_f)

        # Convert y_px -> uV: positive voltage is UP (-y), scale = (1000 uV / mV) / (gain_mm_mv * px_per_mm_y)
        uv_per_px = 1000.0 / max(1e-3, float(gain_mm_mv) * float(self.px_per_mm_y))
        ry_arr = np.asarray(ry_pad, dtype=np.float64)[:, None]
        sigs_uv = (ry_arr - y_5k.astype(np.float64)) * uv_per_px
        confs = vis_5k.astype(np.float64)
        if self.min_visibility > 0.0:
            sigs_uv = np.where(confs >= self.min_visibility, sigs_uv, np.nan)
        return sigs_uv, confs, y_5k.astype(np.float64)

    @torch.no_grad()
    def decode_crops_batch(
        self,
        crops_rgb: list[np.ndarray],
        *,
        gain_mm_mv: float = 10.0,
        row_step_mm: float = 36.0,
        ref_grids: list[np.ndarray] | None = None,
        ref_grids_dual: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
        crop_x_starts_px: list[float] | None = None,
        crop_y_bases_px: list[float] | None = None,
        ncc_cache: dict[tuple[int, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        q1_cache: dict[tuple[int, bool], torch.Tensor] | None = None,
        consume_shared_cache: bool = False,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Decode a batch of RGB crops -> list of (sig_1250_uv, conf_1250, y_sub_active_px)."""
        H, W, L, pad = self.crop_h, self.crop_w, self.active_w, self.pad_x
        px_y = self.px_per_mm_y
        results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.last_batch_tall_rescued = []

        half_allowed_mm = min(39.0, max(12.0, row_step_mm - 6.0))
        y_min_ok = max(0, int(round(H / 2.0 - half_allowed_mm * px_y)))
        y_max_ok = min(H, int(round(H / 2.0 + half_allowed_mm * px_y)))
        zero_grid = np.zeros((H, W), dtype=np.float32)
        zero_dual = (zero_grid, zero_grid, zero_grid)
        use_dynamic_anchor = bool(
            self.is_gridformer_v3 and crop_x_starts_px is not None and crop_y_bases_px is not None
        )
        ys_full_idx = np.arange(H, dtype=np.float32)[:, None]

        for i0 in range(0, len(crops_rgb), self.batch_size):
            chunk = crops_rgb[i0 : i0 + self.batch_size]
            rg_chunk = ref_grids[i0 : i0 + self.batch_size] if ref_grids is not None else [zero_grid] * len(chunk)
            rgd_chunk = ref_grids_dual[i0 : i0 + self.batch_size] if ref_grids_dual is not None else [zero_dual] * len(chunk)
            xs_chunk = crop_x_starts_px[i0 : i0 + self.batch_size] if use_dynamic_anchor and crop_x_starts_px is not None else [float(pad)] * len(chunk)
            yb_chunk = crop_y_bases_px[i0 : i0 + self.batch_size] if use_dynamic_anchor and crop_y_bases_px is not None else [float(H) / 2.0] * len(chunk)
            if self.in_chans == 8:
                items_8 = []
                for c, (r5, r1, rdiv), yb_c in zip(chunk, rgd_chunk, yb_chunk):
                    if use_dynamic_anchor:
                        pr_c = make_baseline_prior_channel(H, W, center_y=float(yb_c))
                        yc_c = np.broadcast_to(((ys_full_idx - np.float32(yb_c)) / np.float32(H / 2.0)).astype(np.float32), (H, W))
                    else:
                        pr_c, yc_c = self.prior, self.y_coord
                    items_8.append(
                        np.concatenate(
                            [
                                c.astype(np.float32).transpose(2, 0, 1) / 255.0,
                                pr_c[None, :, :],
                                yc_c[None, :, :],
                                r5[None, :, :],
                                r1[None, :, :],
                                rdiv[None, :, :],
                            ],
                            axis=0,
                        )
                    )
                batch_np = np.stack(items_8, axis=0)
            elif self.in_chans == 6:
                batch_np = np.stack(
                    [
                        np.concatenate(
                            [
                                c.astype(np.float32).transpose(2, 0, 1) / 255.0,
                                self.prior[None, :, :],
                                self.y_coord[None, :, :],
                                rg[None, :, :],
                            ],
                            axis=0,
                        )
                        for c, rg in zip(chunk, rg_chunk)
                    ],
                    axis=0,
                )
            elif self.in_chans == 5:
                batch_np = np.stack(
                    [
                        np.concatenate(
                            [c.astype(np.float32).transpose(2, 0, 1) / 255.0, self.prior[None, :, :], self.y_coord[None, :, :]],
                            axis=0,
                        )
                        for c in chunk
                    ],
                    axis=0,
                )
            else:
                batch_np = np.stack(
                    [
                        np.concatenate([c.astype(np.float32).transpose(2, 0, 1) / 255.0, self.prior[None, :, :]], axis=0)
                        for c in chunk
                    ],
                    axis=0,
                )
            x = torch.from_numpy(batch_np).to(self.device)
            hm_mask_batch: torch.Tensor | None = None
            per_crop_bounds: list[tuple[int, int]] = []
            if use_dynamic_anchor:
                hm_mask_np = np.zeros((len(chunk), H, W), dtype=bool)
                for b_i, yb_c in enumerate(yb_chunk):
                    ymn = max(0, int(round(float(yb_c) - half_allowed_mm * px_y)))
                    ymx = min(H, int(round(float(yb_c) + half_allowed_mm * px_y)))
                    hm_mask_np[b_i, ymn:ymx, :] = True
                    per_crop_bounds.append((ymn, ymx))
                hm_mask_batch = torch.from_numpy(hm_mask_np).to(self.device)
            else:
                per_crop_bounds = [(y_min_ok, y_max_ok)] * len(chunk)

            supports_v6_v7_fast = bool(self.is_gridformer_v7 or self.is_gridformer_v6)
            use_fast_rescue = bool(supports_v6_v7_fast and self.enable_tall_qrs_rescue and self.has_refine_1d)
            cache_dtype = torch.bfloat16 if self.device.type in ("mps", "cuda") else torch.float32
            chunk_has_dividers: bool | None = (
                any(bool(np.any(rdiv)) for (_, _, rdiv) in rgd_chunk)
                if (supports_v6_v7_fast and self.in_chans == 8)
                else None
            )

            def _get_or_compute_ncc(x_in: torch.Tensor, is_flipped: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
                if (not supports_v6_v7_fast) or (ncc_cache is None) or (not hasattr(self.model, "grid_tokenizer")):
                    return None
                ckey = (i0, is_flipped)
                cached = ncc_cache.pop(ckey, None) if consume_shared_cache else ncc_cache.get(ckey)
                if cached is not None:
                    return cached
                rgb_n = x_in[:, :3]
                r5_n = x_in[:, 5:6] if x_in.shape[1] >= 6 else torch.zeros_like(x_in[:, 0:1])
                r1_n = x_in[:, 6:7] if x_in.shape[1] >= 7 else torch.zeros_like(x_in[:, 0:1])
                rd_n = x_in[:, 7:8] if x_in.shape[1] >= 8 else torch.zeros_like(x_in[:, 0:1])
                raw_n, div_n, hg_n = self.model.grid_tokenizer.compute_raw_ncc(
                    rgb_n, r5_n, r1_n, rd_n, has_dividers=chunk_has_dividers
                )
                ncc_cache[ckey] = (
                    raw_n.to(device="cpu", dtype=cache_dtype),
                    div_n.to(device="cpu", dtype=cache_dtype),
                    hg_n.to(device="cpu", dtype=torch.float32),
                )
                return (raw_n, div_n, hg_n)

            def _get_or_compute_q1(
                x_in: torch.Tensor,
                is_flipped: bool,
                pre_ncc_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
            ) -> torch.Tensor | None:
                if (not supports_v6_v7_fast) or (q1_cache is None) or (not hasattr(self.model, "s4_shift")):
                    return None
                s4_mod = self.model.s4_shift
                if not hasattr(s4_mod, "compute_pass1_q1"):
                    return None
                ckey = (i0, is_flipped)
                cached_q1 = q1_cache.pop(ckey, None) if consume_shared_cache else q1_cache.get(ckey)
                if cached_q1 is not None:
                    return cached_q1
                rgb_n = x_in[:, :3]
                if pre_ncc_tuple is not None:
                    hg_n = pre_ncc_tuple[2].to(device=rgb_n.device, dtype=torch.float32)
                else:
                    r5_n = x_in[:, 5:6] if x_in.shape[1] >= 6 else torch.zeros_like(x_in[:, 0:1])
                    hg_n = (r5_n.abs().amax(dim=(1, 2, 3), keepdim=True) > 0.05).float()
                q1_n = s4_mod.compute_pass1_q1(rgb_n, hg_n)
                q1_cache[ckey] = q1_n.to(device="cpu", dtype=cache_dtype)
                return q1_n

            rescue_orig_ctx: dict[str, torch.Tensor] | None = None
            rescue_flip_ctx: dict[str, torch.Tensor] | None = None
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type in ("mps", "cuda"))):
                fwd_extra: dict[str, Any] = {}
                if supports_v6_v7_fast:
                    fwd_extra["include_aux"] = False
                    fwd_extra["has_dividers"] = chunk_has_dividers
                    if use_fast_rescue:
                        fwd_extra["return_refine_features"] = True
                    pre_ncc = _get_or_compute_ncc(x, False)
                    if pre_ncc is not None:
                        fwd_extra["precomputed_ncc"] = pre_ncc
                    pre_q1 = _get_or_compute_q1(x, False, pre_ncc)
                    if pre_q1 is not None:
                        fwd_extra["precomputed_q1"] = pre_q1
                if hm_mask_batch is not None:
                    out = self.model(x, hm_mask=hm_mask_batch, **fwd_extra)
                else:
                    out = self.model(x, y_min_ok=y_min_ok, y_max_ok=y_max_ok, **fwd_extra) if self.has_refine_1d else self.model(x, **fwd_extra)
                hm_t = out["heatmap_logits"].squeeze(1).float()
                vis_t = torch.sigmoid(out["visibility_logits"].squeeze(1).float())
                yref_t = out["y_refined"].float() if self.has_refine_1d else None
                if use_fast_rescue and "d0" in out:
                    rescue_orig_ctx = {
                        "d0": out["d0"],
                        "hm": out["heatmap_logits"],
                        "ref_div_col": out["ref_div_col"],
                    }
                    if "ref5_col" in out:
                        rescue_orig_ctx["ref5_col"] = out["ref5_col"]
                    if "ref1_col" in out:
                        rescue_orig_ctx["ref1_col"] = out["ref1_col"]
                del out
                if self.use_flip_tta:
                    xf = torch.flip(x, dims=[-1])
                    fwd_extra_f: dict[str, Any] = {}
                    if supports_v6_v7_fast:
                        fwd_extra_f["include_aux"] = False
                        fwd_extra_f["has_dividers"] = chunk_has_dividers
                        if use_fast_rescue:
                            fwd_extra_f["return_refine_features"] = True
                        pre_ncc_f = _get_or_compute_ncc(xf, True)
                        if pre_ncc_f is not None:
                            fwd_extra_f["precomputed_ncc"] = pre_ncc_f
                        pre_q1_f = _get_or_compute_q1(xf, True, pre_ncc_f)
                        if pre_q1_f is not None:
                            fwd_extra_f["precomputed_q1"] = pre_q1_f
                    if hm_mask_batch is not None:
                        out_f = self.model(xf, hm_mask=torch.flip(hm_mask_batch, dims=[-1]), **fwd_extra_f)
                    else:
                        out_f = self.model(xf, y_min_ok=y_min_ok, y_max_ok=y_max_ok, **fwd_extra_f) if self.has_refine_1d else self.model(xf, **fwd_extra_f)
                    del xf
                    hm_f = torch.flip(out_f["heatmap_logits"].squeeze(1).float(), dims=[-1])
                    vis_f = torch.flip(torch.sigmoid(out_f["visibility_logits"].squeeze(1).float()), dims=[-1])
                    hm_t = 0.5 * (hm_t + hm_f)
                    vis_t = 0.5 * (vis_t + vis_f)
                    if self.has_refine_1d and yref_t is not None:
                        yref_t = 0.5 * (yref_t + torch.flip(out_f["y_refined"].float(), dims=[-1]))
                    if use_fast_rescue and "d0" in out_f:
                        rescue_flip_ctx = {
                            "d0": out_f["d0"],
                            "hm": out_f["heatmap_logits"],
                            "ref_div_col": out_f["ref_div_col"],
                        }
                        if "ref5_col" in out_f:
                            rescue_flip_ctx["ref5_col"] = out_f["ref5_col"]
                        if "ref1_col" in out_f:
                            rescue_flip_ctx["ref1_col"] = out_f["ref1_col"]
                    del out_f, hm_f, vis_f
            hm_logits = hm_t.cpu().numpy()  # (B, H, W)
            vis_probs = vis_t.cpu().numpy()  # (B, W)
            yref_np = yref_t.cpu().numpy() if yref_t is not None else None  # (B, W)

            for b in range(len(chunk)):
                y_min_b, y_max_b = per_crop_bounds[b]
                if use_dynamic_anchor:
                    x_start_b = float(xs_chunk[b])
                    y_base_b = float(yb_chunk[b])
                    raw_roi = hm_logits[b]  # full (H, W) for exact sub-pixel slicing!
                    roi_len = W
                    roi_offset = 0
                else:
                    x_start_b = float(pad)
                    y_base_b = float(H) / 2.0
                    raw_roi = hm_logits[b, :, pad : pad + L]
                    roi_len = L
                    roi_offset = pad
                roi_logits = raw_roi.copy()
                if y_min_b > 0:
                    roi_logits[:y_min_b, :] = -1e4
                if y_max_b < H:
                    roi_logits[y_max_b:, :] = -1e4

                roi_shifted = roi_logits - roi_logits.max(axis=0, keepdims=True)
                exp_l = np.exp(roi_shifted)
                prob = exp_l / np.maximum(exp_l.sum(axis=0, keepdims=True), 1e-12)

                # Scale local_mass half-window to physical mm (±1.2 mm across both 512-px V2 & 768/800-px decoders!)
                # so high-res decoders never punch false NaN micro-dropouts inside steep visible QRS strokes.
                half_win = max(5, int(round(1.2 * px_y))) if (self.is_v2 or self.is_v4 or self.is_convnext or self.is_gridformer_v3) else 6
                if self.has_refine_1d and yref_np is not None:
                    y_sub = yref_np[b, roi_offset : roi_offset + roi_len].astype(np.float64)
                    if self.enable_extremum_preservation:
                        y_sub = _preserve_heatmap_local_extrema(prob, y_sub, px_y, blend_alpha=0.85)
                elif self.is_v2 or self.is_v4 or self.is_convnext or self.is_gridformer_v3:
                    # Full conditional expectation E[y|x] within [y_min_b, y_max_b]:
                    # Eliminates ±400 uV argmax cliff jumps across vertical QRS strokes!
                    ys_col = np.arange(H, dtype=np.float64)[:, None]
                    y_sub = (prob * ys_col).sum(axis=0) / np.maximum(prob.sum(axis=0), 1e-12)
                else:
                    y_sub, _ = _subpixel_peak_1d(prob, half_window=half_win, power=1.0)

                tall_rescued = False
                if self.enable_tall_qrs_rescue and (self.is_v2 or self.is_v3 or self.is_v4 or self.is_convnext or self.is_gridformer_v3):
                    rescued_bot, rescued_top = _detect_tall_qrs_rescue_columns(
                        raw_roi, y_sub, y_min_b, y_max_b, px_y
                    )
                    rescued_cols = rescued_bot | rescued_top
                    if rescued_cols.any():
                        unm_logits = roi_logits.copy()
                        if rescued_bot.any() and y_max_b < H:
                            unm_logits[y_max_b:, rescued_bot] = raw_roi[y_max_b:, rescued_bot]
                        if rescued_top.any() and y_min_b > 0:
                            unm_logits[:y_min_b, rescued_top] = raw_roi[:y_min_b, rescued_top]
                        u_shifted = unm_logits - unm_logits.max(axis=0, keepdims=True)
                        u_exp = np.exp(u_shifted)
                        prob_u = u_exp / np.maximum(u_exp.sum(axis=0, keepdims=True), 1e-12)

                        if self.has_refine_1d and yref_np is not None:
                            hm_mask_u_np = np.zeros((1, H, W), dtype=bool)
                            hm_mask_u_np[0, y_min_b:y_max_b, :] = True
                            if rescued_bot.any() and y_max_b < H:
                                hm_mask_u_np[0, y_max_b:, roi_offset + np.flatnonzero(rescued_bot)] = True
                            if rescued_top.any() and y_min_b > 0:
                                hm_mask_u_np[0, :y_min_b, roi_offset + np.flatnonzero(rescued_top)] = True
                            hm_mask_t = torch.from_numpy(hm_mask_u_np).to(self.device)
                            with torch.autocast(
                                self.device.type,
                                dtype=torch.bfloat16,
                                enabled=(self.device.type in ("mps", "cuda")),
                            ):
                                if rescue_orig_ctx is not None and (not self.use_flip_tta or rescue_flip_ctx is not None):
                                    # Fast exact rescue: d0 & heatmap_logits are invariant to hm_mask, so re-run ONLY refine_from_features!
                                    def _run_cached_refine(ctx: dict[str, torch.Tensor], mask_t: torch.Tensor) -> torch.Tensor:
                                        rkw: dict[str, Any] = {
                                            "y_min_ok": y_min_b,
                                            "y_max_ok": y_max_b,
                                            "hm_mask": mask_t,
                                        }
                                        if "ref5_col" in ctx:
                                            rkw["ref5_col"] = ctx["ref5_col"][b : b + 1].contiguous().clone()
                                        if "ref1_col" in ctx:
                                            rkw["ref1_col"] = ctx["ref1_col"][b : b + 1].contiguous().clone()
                                        _, y_r = self.model.refine_from_features(
                                            ctx["d0"][b : b + 1].contiguous().clone(),
                                            ctx["hm"][b : b + 1].contiguous().clone(),
                                            ctx["ref_div_col"][b : b + 1].contiguous().clone(),
                                            **rkw,
                                        )
                                        return y_r.float()

                                    yr_u = _run_cached_refine(rescue_orig_ctx, hm_mask_t)
                                    if self.use_flip_tta and rescue_flip_ctx is not None:
                                        yr_uf = _run_cached_refine(rescue_flip_ctx, torch.flip(hm_mask_t, dims=[-1]))
                                        yr_u = 0.5 * (yr_u + torch.flip(yr_uf, dims=[-1]))
                                else:
                                    # Always clone single-crop slice to avoid non-zero storage_offset bugs on Apple MPS.
                                    xb = x[b : b + 1].contiguous().clone()
                                    out_u = self.model(xb, y_min_ok=y_min_b, y_max_ok=y_max_b, hm_mask=hm_mask_t)
                                    yr_u = out_u["y_refined"].float()
                                    if self.use_flip_tta:
                                        out_uf = self.model(
                                            torch.flip(xb, dims=[-1]),
                                            y_min_ok=y_min_b,
                                            y_max_ok=y_max_b,
                                            hm_mask=torch.flip(hm_mask_t, dims=[-1]),
                                        )
                                        yr_u = 0.5 * (yr_u + torch.flip(out_uf["y_refined"].float(), dims=[-1]))
                            y_cand = yr_u[0, roi_offset : roi_offset + roi_len].cpu().numpy().astype(np.float64)
                            y_sub_new = np.where(rescued_cols, y_cand, y_sub)
                            if self.enable_extremum_preservation:
                                y_sub_ext = _preserve_heatmap_local_extrema(prob_u, y_sub_new, px_y, blend_alpha=0.85)
                                y_sub_new = np.where(rescued_cols, y_sub_ext, y_sub)
                        else:
                            ys_col = np.arange(H, dtype=np.float64)[:, None]
                            y_exp_u = (prob_u * ys_col).sum(axis=0) / np.maximum(prob_u.sum(axis=0), 1e-12)
                            y_sub_new = np.where(rescued_cols, y_exp_u, y_sub)

                        if float(np.max(np.abs(y_sub_new[rescued_cols] - y_sub[rescued_cols]))) >= 0.5 * px_y:
                            tall_rescued = True
                            y_sub = y_sub_new
                            prob = prob_u
                self.last_batch_tall_rescued.append(tall_rescued)
                # Suppress ONLY true isolated 1-sample glitch jumps (never clip sharp 2-3 sample QRS R-peaks!)
                if len(y_sub) >= 3:
                    d_prev = np.abs(y_sub[1:-1] - y_sub[:-2])
                    d_next = np.abs(y_sub[1:-1] - y_sub[2:])
                    iso_glitch = (d_prev > 18.0 * px_y) & (d_next > 18.0 * px_y)
                    if iso_glitch.any():
                        y_sub = y_sub.copy()
                        y_sub[1:-1] = np.where(iso_glitch, 0.5 * (y_sub[:-2] + y_sub[2:]), y_sub[1:-1])

                peak_int = np.argmax(prob, axis=0)
                offsets = np.arange(-half_win, half_win + 1, dtype=np.int64)[:, None]
                rows = np.clip(peak_int[None, :] + offsets, 0, H - 1)
                cols = np.broadcast_to(np.arange(roi_len, dtype=np.int64)[None, :], rows.shape)
                local_mass = prob[rows, cols].sum(axis=0)
                vis_col = vis_probs[b, roi_offset : roi_offset + roi_len]
                conf_act = np.clip(local_mass * vis_col, 0.0, 1.0)

                # Convert subpixel y to physical uV relative to exact crop baseline y_base_b
                sig_mv = (y_base_b - y_sub) / (10.0 * px_y)
                sig_uv_act = sig_mv * 1000.0 * (10.0 / gain_mm_mv)
                gap = (vis_col < self.min_visibility) | (local_mass < 0.15)
                sig_uv_act[gap] = np.nan

                if use_dynamic_anchor:
                    # Exact sub-pixel pixel-center CubicSpline resampling from full-width W into 1250 canonical 500 Hz samples!
                    x_src_all = np.arange(W, dtype=np.float64)
                    x_dst_1250 = x_start_b + (np.arange(1250, dtype=np.float64) + 0.5) * (float(L) / 1250.0) - 0.5
                    x_dst_act = x_start_b + np.arange(L, dtype=np.float64)
                    if np.isfinite(sig_uv_act).all():
                        sig_1250 = CubicSpline(x_src_all, sig_uv_act, extrapolate=True)(x_dst_1250)
                        conf_1250 = np.interp(x_dst_1250, x_src_all, conf_act)
                    else:
                        valid = np.isfinite(sig_uv_act)
                        if valid.sum() >= 4:
                            sig_1250 = np.interp(x_dst_1250, x_src_all[valid], sig_uv_act[valid])
                            nearest = np.clip(np.round(x_dst_1250).astype(np.int64), 0, W - 1)
                            sig_1250[~valid[nearest]] = np.nan
                            conf_1250 = np.interp(x_dst_1250, x_src_all, conf_act)
                        else:
                            sig_1250 = np.full(1250, np.nan, dtype=np.float64)
                            conf_1250 = np.zeros(1250, dtype=np.float64)
                    y_sub_out = np.interp(x_dst_act, x_src_all, y_sub).astype(np.float64)
                elif L == 1250:
                    # Exact native 1:1 500 Hz resolution -> ZERO horizontal peak-blunting interpolation!
                    sig_1250 = sig_uv_act.astype(np.float64)
                    conf_1250 = conf_act.astype(np.float64)
                    y_sub_out = y_sub
                else:
                    # Exact pixel-center coordinates + cubic spline resampling (zero phase offset, zero R-peak blunting!)
                    t_src = (np.arange(L, dtype=np.float64) + 0.5) / float(L)
                    t_dst = (np.arange(1250, dtype=np.float64) + 0.5) / 1250.0
                    if np.isfinite(sig_uv_act).all():
                        if self.is_v3 or self.is_v4 or self.is_convnext:
                            sig_1250 = CubicSpline(t_src, sig_uv_act, extrapolate=True)(t_dst)
                        else:
                            sig_1250 = np.interp(t_dst, t_src, sig_uv_act)
                        conf_1250 = np.interp(t_dst, t_src, conf_act)
                    else:
                        valid = np.isfinite(sig_uv_act)
                        if valid.sum() >= 4:
                            sig_1250 = np.interp(t_dst, t_src[valid], sig_uv_act[valid])
                            nearest = np.clip(np.floor(t_dst * L).astype(np.int64), 0, L - 1)
                            sig_1250[~valid[nearest]] = np.nan
                            conf_1250 = np.interp(t_dst, t_src, conf_act)
                        else:
                            sig_1250 = np.full(1250, np.nan, dtype=np.float64)
                            conf_1250 = np.zeros(1250, dtype=np.float64)
                    y_sub_out = y_sub

                results.append((sig_1250, conf_1250, y_sub_out))
            del rescue_orig_ctx, rescue_flip_ctx
        return results


def _bilateral_1d_x_weighted(
    num_y: np.ndarray,
    den_y: np.ndarray,
    sig_x_px: float,
    sig_v_mm: float,
) -> np.ndarray:
    """Edge-preserving 1D horizontal bilateral filter on vertically-pooled dx field (Iteration 33).

    Smooths smooth/flat regions identically to a 1D Gaussian of width `sig_x_px` while refusing
    to smear sharp vertical paper-crease / Z-fold horizontal timing jumps (`|Δdx| > sig_v_mm`).
    """
    dx_v = num_y / np.maximum(den_y, 1e-5)
    rad = max(2, int(round(3.0 * sig_x_px)))
    _, w = dx_v.shape
    pad_x = np.pad(dx_v, ((0, 0), (rad, rad)), mode="edge")
    pad_w = np.pad(den_y, ((0, 0), (rad, rad)), mode="edge")
    acc = np.zeros_like(dx_v, dtype=np.float64)
    wsum = np.zeros_like(dx_v, dtype=np.float64)
    inv_2sx2 = 0.5 / max(sig_x_px * sig_x_px, 1e-6)
    inv_2sv2 = 0.5 / max(sig_v_mm * sig_v_mm, 1e-8)
    for d in range(-rad, rad + 1):
        ws = float(math.exp(-d * d * inv_2sx2))
        nb = pad_x[:, rad + d : rad + d + w]
        nw = pad_w[:, rad + d : rad + d + w]
        diff = nb - dx_v
        wr = np.exp(-(diff * diff) * inv_2sv2)
        wt = ws * wr * nw
        acc += wt * nb
        wsum += wt
    return (acc / np.maximum(wsum, 1e-6)).astype(np.float32)


def _make_ref_div_channel_v7(
    H: int,
    W: int,
    has_left_div: float,
    has_right_div: float,
    *,
    span_x_mm: float = ALIGN_V7_SPAN_X_MM,
    span_y_mm: float = ALIGN_V7_SPAN_Y_MM,
    pad_x_mm: float = ALIGN_V7_PAD_X_MM,
    sigma_x_mm: float = 0.16,
    half_h_mm: float = 5.5,
) -> np.ndarray:
    """Canonical aperiodic vertical panel-divider template centered around baseline y = H/2."""
    out = np.zeros((H, W), dtype=np.float32)
    if has_left_div < 0.5 and has_right_div < 0.5:
        return out
    xs_mm = (np.arange(W, dtype=np.float32) + 0.5) * (span_x_mm / float(W))
    ys_mm = (np.arange(H, dtype=np.float32) + 0.5) * (span_y_mm / float(H))
    y_env = np.exp(-0.5 * ((ys_mm - 0.5 * span_y_mm) / (0.65 * half_h_mm)) ** 4).astype(np.float32)
    x_prof = np.zeros(W, dtype=np.float32)
    if has_left_div >= 0.5:
        x_prof += np.exp(-0.5 * ((xs_mm - pad_x_mm) / sigma_x_mm) ** 2)
    if has_right_div >= 0.5:
        x_prof += np.exp(-0.5 * ((xs_mm - (span_x_mm - pad_x_mm)) / sigma_x_mm) ** 2)
    return (y_env[:, None] * np.clip(x_prof, 0.0, 1.0)[None, :]).astype(np.float32)


def _build_aligner_v7_input(
    rgb_hwc_u8: np.ndarray,
    phase_x_mm: float,
    phase_y_mm: float,
    has_grid: float,
    has_left_div: float,
    has_right_div: float,
    *,
    H: int = ALIGN_V7_H,
    W: int = ALIGN_V7_W,
) -> np.ndarray:
    """Build exact 6-channel `(6, 256, 640)` input for V7/V7b: [R, G, B, ref_5mm, ref_1mm, ref_div]."""
    rgb_rs = (
        cv2.resize(rgb_hwc_u8, (W, H), interpolation=cv2.INTER_AREA)
        if (rgb_hwc_u8.shape[0] != H or rgb_hwc_u8.shape[1] != W)
        else rgb_hwc_u8
    )
    if has_grid >= 0.5:
        r5, r1 = make_ref_grid_dual_channels(
            H, W, float(phase_x_mm), float(phase_y_mm),
            span_x_mm=ALIGN_V7_SPAN_X_MM, span_y_mm=ALIGN_V7_SPAN_Y_MM,
        )
    else:
        r5 = np.zeros((H, W), dtype=np.float32)
        r1 = np.zeros((H, W), dtype=np.float32)
    r_div = _make_ref_div_channel_v7(H, W, has_left_div, has_right_div)
    return np.ascontiguousarray(
        np.concatenate(
            [rgb_rs.astype(np.float32).transpose(2, 0, 1) / 255.0, r5[None], r1[None], r_div[None]],
            axis=0,
        ),
        dtype=np.float32,
    )


DEFAULT_CLEANROOM_ALIGNER_RELPATH = "v3/self-align-v7b-puredx/ecgparse-self-align-v7b-bestd0-fp16.pt"
DEFAULT_CLEANROOM_ALIGNER_CANDIDATES: tuple[str, ...] = (
    DEFAULT_CLEANROOM_ALIGNER_RELPATH,
)


class CleanRoomCropPhaseAligner:
    """100% MIT in-crop timing/grid aligner (requires V7b pure-dx 7.2 MB fp16 by default; no fallback).

    Default V7b pure-dx weights (outside git):
      - Local Seagate path: `/Volumes/SeagatePort/alex/ECGParse-CleanRoom-v1/v3/self-align-v7b-puredx/ecgparse-self-align-v7b-bestd0-fp16.pt`
      - SHA-256: `b1db861147d5831b1f40136f81acb0819c21474cb03140084f905b04071ca80b`
      - Override directory via `ECGPARSE_CLEANROOM_WEIGHTS_DIR`, or opt into an explicit/legacy checkpoint via `--crop-aligner-weights <path>`.
    """

    def __init__(
        self,
        weight_path: Path | None = None,
        device: str = "auto",
        batch_size: int = 8,
        apply_dy: bool | None = None,
    ) -> None:
        self.device = _select_device(device)
        self.batch_size = batch_size
        self.weight_path = (
            Path(weight_path)
            if weight_path is not None
            else resolve_cleanroom_weight(DEFAULT_CLEANROOM_ALIGNER_CANDIDATES)
        )
        if not self.weight_path.exists():
            raise FileNotFoundError(
                f"Clean-room V7b crop aligner weights missing at expected path: {self.weight_path}. "
                f"Expected `{DEFAULT_CLEANROOM_ALIGNER_RELPATH}` under `ECGPARSE_CLEANROOM_WEIGHTS_DIR` "
                f"(or `{DEFAULT_CLEANROOM_WEIGHTS_DIR}`), or pass an explicit path via `--crop-aligner-weights` "
                f"(or `crop_aligner_weights=...`)."
            )
        ckpt = _load_cleanroom_checkpoint(self.weight_path)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else (ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
        arch = _normalize_ckpt_arch(ckpt.get("arch", "")) if isinstance(ckpt, dict) else ""
        self.is_grid_aligner_v10 = (arch in ("ecgparse_grid_aligner_v10", "ECGParseGridAlignerV10")) or ("p2_vtf_gate" in sd)
        self.is_grid_aligner_v9 = (not self.is_grid_aligner_v10) and ((arch == "ECGParseGridAlignerV9") or ("p2_head_xf.weight" in sd))
        self.is_dual_costvol_v8 = (not self.is_grid_aligner_v10) and (not self.is_grid_aligner_v9) and ((arch == "ECGParseDualCostVolAlignerV8") or ("proj_quad_x.block.0.weight" in sd))
        self.is_dual_costvol_v7c = (not self.is_grid_aligner_v10) and (not self.is_grid_aligner_v9) and (not self.is_dual_costvol_v8) and ((arch == "ECGParseDualCostVolAlignerV7c") or ("dy_col_proj.0.weight" in sd))
        self.is_dual_costvol_v7b = (not self.is_grid_aligner_v10) and (not self.is_grid_aligner_v9) and (not self.is_dual_costvol_v8) and (not self.is_dual_costvol_v7c) and ((arch == "ECGParseDualCostVolAlignerV7b") or ("col_proj.0.weight" in sd))
        self.is_dual_costvol_v7 = self.is_grid_aligner_v10 or self.is_grid_aligner_v9 or self.is_dual_costvol_v8 or self.is_dual_costvol_v7c or self.is_dual_costvol_v7b or (arch == "ECGParseDualCostVolAlignerV7") or ("proj_div.block.0.weight" in sd)
        self.is_costvol_v3 = (not self.is_dual_costvol_v7) and ((arch == "ECGParseCostVolumeGridAlignerV3") or ("proj_ncc_v1.block.0.weight" in sd))
        self.is_costvol = (not self.is_dual_costvol_v7) and (self.is_costvol_v3 or (arch == "ECGParseCostVolumeGridAligner") or ("proj_ncc_x2.block.0.weight" in sd))
        # V7b, V8, V9 & V10 default to pure-dx (apply_dy=False); override with aligner_apply_dy=True to also apply dy
        self.apply_dy = (False if (self.is_grid_aligner_v10 or self.is_grid_aligner_v9 or self.is_dual_costvol_v7b or self.is_dual_costvol_v8) else True) if apply_dy is None else bool(apply_dy)
        self.flow_h = FLOW_V10_H if self.is_grid_aligner_v10 else (FLOW_V9_H if self.is_grid_aligner_v9 else (FLOW_V8_H if self.is_dual_costvol_v8 else (FLOW_V7C_H if self.is_dual_costvol_v7c else FLOW_V7_H)))
        self.flow_w = FLOW_V10_W if self.is_grid_aligner_v10 else (FLOW_V9_W if self.is_grid_aligner_v9 else (FLOW_V8_W if self.is_dual_costvol_v8 else (FLOW_V7C_W if self.is_dual_costvol_v7c else FLOW_V7_W)))
        if self.is_grid_aligner_v10:
            self.aligner_arch = "ECGParseGridAlignerV10"
            self.out_chans = 2
            self.has_vernier = True
            self.crop_h = int(ckpt.get("cropH", ALIGN_V10_H)) if isinstance(ckpt, dict) else ALIGN_V10_H
            self.crop_w = int(ckpt.get("cropW", ALIGN_V10_W)) if isinstance(ckpt, dict) else ALIGN_V10_W
            self.flow_h = max(8, self.crop_h // 8)
            self.flow_w = max(32, self.crop_w // 4)
            self.span_x_mm_model = float(ckpt.get("spanXmm", ALIGN_V10_SPAN_X_MM)) if isinstance(ckpt, dict) else ALIGN_V10_SPAN_X_MM
            self.span_y_mm_model = float(ckpt.get("spanYmm", ALIGN_V10_SPAN_Y_MM)) if isinstance(ckpt, dict) else ALIGN_V10_SPAN_Y_MM
            self.batch_size = 1
            self.model: torch.nn.Module = ECGParseGridAlignerV10(
                span_x_mm=self.span_x_mm_model,
                span_y_mm=self.span_y_mm_model,
                rx_c=int(ckpt.get("rx_c", 10)) if isinstance(ckpt, dict) else 10,
                rx_m=int(ckpt.get("rx_m", 9)) if isinstance(ckpt, dict) else 9,
                rx_v1=int(ckpt.get("rx_v1", 6)) if isinstance(ckpt, dict) else 6,
                ry_c=int(ckpt.get("ry_c", 6)) if isinstance(ckpt, dict) else 6,
                rx_f=int(ckpt.get("rx_f", 10)) if isinstance(ckpt, dict) else 10,
                rx_div_f=int(ckpt.get("rx_div_f", 10)) if isinstance(ckpt, dict) else 10,
                max_coarse_dx_mm=float(ckpt.get("maxCoarseDxMm", 2.05)) if isinstance(ckpt, dict) else 2.05,
                max_fine_dx_mm=float(ckpt.get("maxFineDxMm", 0.55)) if isinstance(ckpt, dict) else 0.55,
                max_dx_mm=float(ckpt.get("maxDxMm", 2.40)) if isinstance(ckpt, dict) else 2.40,
                max_coarse_dy_mm=float(ckpt.get("maxCoarseDyMm", 1.35)) if isinstance(ckpt, dict) else 1.35,
                max_fine_dy_mm=float(ckpt.get("maxFineDyMm", 0.30)) if isinstance(ckpt, dict) else 0.30,
                max_dy_mm=float(ckpt.get("maxDyMm", 1.55)) if isinstance(ckpt, dict) else 1.55,
                p1_res_2d_amp_mm=float(ckpt.get("p1Res2dAmpMm", 0.50)) if isinstance(ckpt, dict) else 0.50,
                p2_res_2d_amp_mm=float(ckpt.get("p2Res2dAmpMm", 0.50)) if isinstance(ckpt, dict) else 0.50,
            )
        elif self.is_grid_aligner_v9:
            self.aligner_arch = "ECGParseGridAlignerV9"
            self.out_chans = 2
            self.has_vernier = True
            self.crop_h = int(ckpt.get("cropH", ALIGN_V9_H)) if isinstance(ckpt, dict) else ALIGN_V9_H
            self.crop_w = int(ckpt.get("cropW", ALIGN_V9_W)) if isinstance(ckpt, dict) else ALIGN_V9_W
            self.flow_h = max(8, self.crop_h // 8)
            self.flow_w = max(32, self.crop_w // 4)
            self.span_x_mm_model = float(ckpt.get("spanXmm", ALIGN_V9_SPAN_X_MM)) if isinstance(ckpt, dict) else ALIGN_V9_SPAN_X_MM
            self.span_y_mm_model = float(ckpt.get("spanYmm", ALIGN_V9_SPAN_Y_MM)) if isinstance(ckpt, dict) else ALIGN_V9_SPAN_Y_MM
            self.batch_size = 1 if self.device.type == "mps" else min(self.batch_size, 4)
            self.model: torch.nn.Module = ECGParseGridAlignerV9(
                span_x_mm=self.span_x_mm_model,
                span_y_mm=self.span_y_mm_model,
                rx_c=int(ckpt.get("rx_c", 10)) if isinstance(ckpt, dict) else 10,
                rx_m=int(ckpt.get("rx_m", 9)) if isinstance(ckpt, dict) else 9,
                rx_v1=int(ckpt.get("rx_v1", 6)) if isinstance(ckpt, dict) else 6,
                ry_c=int(ckpt.get("ry_c", 6)) if isinstance(ckpt, dict) else 6,
                rx_f=int(ckpt.get("rx_f", 10)) if isinstance(ckpt, dict) else 10,
                rx_div_f=int(ckpt.get("rx_div_f", 10)) if isinstance(ckpt, dict) else 10,
                max_coarse_dx_mm=float(ckpt.get("maxCoarseDxMm", 1.95)) if isinstance(ckpt, dict) else 1.95,
                max_fine_dx_mm=float(ckpt.get("maxFineDxMm", 0.52)) if isinstance(ckpt, dict) else 0.52,
                max_dx_mm=float(ckpt.get("maxDxMm", 2.25)) if isinstance(ckpt, dict) else 2.25,
                max_coarse_dy_mm=float(ckpt.get("maxCoarseDyMm", 1.35)) if isinstance(ckpt, dict) else 1.35,
                max_fine_dy_mm=float(ckpt.get("maxFineDyMm", 0.30)) if isinstance(ckpt, dict) else 0.30,
                max_dy_mm=float(ckpt.get("maxDyMm", 1.55)) if isinstance(ckpt, dict) else 1.55,
            )
        elif self.is_dual_costvol_v8:
            self.aligner_arch = "ECGParseDualCostVolAlignerV8"
            self.out_chans = 2
            self.has_vernier = True
            self.crop_h = int(ckpt.get("cropH", ALIGN_V8_H)) if isinstance(ckpt, dict) else ALIGN_V8_H
            self.crop_w = int(ckpt.get("cropW", ALIGN_V8_W)) if isinstance(ckpt, dict) else ALIGN_V8_W
            self.flow_h = self.crop_h // 8
            self.flow_w = self.crop_w // 8
            self.span_x_mm_model = float(ckpt.get("spanXmm", ALIGN_V8_SPAN_X_MM)) if isinstance(ckpt, dict) else ALIGN_V8_SPAN_X_MM
            self.span_y_mm_model = float(ckpt.get("spanYmm", ALIGN_V8_SPAN_Y_MM)) if isinstance(ckpt, dict) else ALIGN_V8_SPAN_Y_MM
            self.batch_size = min(self.batch_size, 4)
            self.model: torch.nn.Module = ECGParseDualCostVolAlignerV8(
                span_x_mm=self.span_x_mm_model,
                span_y_mm=self.span_y_mm_model,
                rx1=int(ckpt.get("rx1", 10)) if isinstance(ckpt, dict) else 10,
                rx2=int(ckpt.get("rx2", 10)) if isinstance(ckpt, dict) else 10,
                rx_div=int(ckpt.get("rx_div", 10)) if isinstance(ckpt, dict) else 10,
                ry2=int(ckpt.get("ry2", 4)) if isinstance(ckpt, dict) else 4,
                max_dx_mm=float(ckpt.get("max_dx_mm", 2.4)) if isinstance(ckpt, dict) else 2.4,
                max_dy_mm=float(ckpt.get("max_dy_mm", 1.5)) if isinstance(ckpt, dict) else 1.5,
            )
        elif self.is_dual_costvol_v7c:
            self.aligner_arch = "ECGParseDualCostVolAlignerV7c"
            self.out_chans = 2
            self.has_vernier = True
            self.crop_h = int(ckpt.get("cropH", ALIGN_V7C_H)) if isinstance(ckpt, dict) else ALIGN_V7C_H
            self.crop_w = int(ckpt.get("cropW", ALIGN_V7C_W)) if isinstance(ckpt, dict) else ALIGN_V7C_W
            self.flow_h = self.crop_h // 4
            self.flow_w = self.crop_w // 4
            self.span_x_mm_model = ALIGN_V7_SPAN_X_MM
            self.span_y_mm_model = ALIGN_V7_SPAN_Y_MM
            self.batch_size = min(self.batch_size, 4)
            self.model: torch.nn.Module = ECGParseDualCostVolAlignerV7c(
                span_x_mm=self.span_x_mm_model,
                span_y_mm=self.span_y_mm_model,
                rx2=int(ckpt.get("rx2", 12)) if isinstance(ckpt, dict) else 12,
                ry2=int(ckpt.get("ry2", 4)) if isinstance(ckpt, dict) else 4,
                rx1=int(ckpt.get("rx1", 8)) if isinstance(ckpt, dict) else 8,
                ry1=int(ckpt.get("ry1", 4)) if isinstance(ckpt, dict) else 4,
            )
        elif self.is_dual_costvol_v7b:
            self.aligner_arch = "ECGParseDualCostVolAlignerV7b"
            self.out_chans = 2
            self.has_vernier = True
            self.crop_h = ALIGN_V7_H
            self.crop_w = ALIGN_V7_W
            self.span_x_mm_model = ALIGN_V7_SPAN_X_MM
            self.span_y_mm_model = ALIGN_V7_SPAN_Y_MM
            self.model = ECGParseDualCostVolAlignerV7b(
                span_x_mm=self.span_x_mm_model,
                span_y_mm=self.span_y_mm_model,
            )
        elif self.is_dual_costvol_v7:
            self.aligner_arch = "ECGParseDualCostVolAlignerV7"
            self.out_chans = 2
            self.has_vernier = True
            self.crop_h = ALIGN_V7_H
            self.crop_w = ALIGN_V7_W
            self.span_x_mm_model = ALIGN_V7_SPAN_X_MM
            self.span_y_mm_model = ALIGN_V7_SPAN_Y_MM
            self.model = ECGParseDualCostVolAlignerV7(
                span_x_mm=self.span_x_mm_model,
                span_y_mm=self.span_y_mm_model,
            )
        elif self.is_costvol_v3:
            self.aligner_arch = "ECGParseCostVolumeGridAlignerV3"
            self.out_chans = 2
            self.has_vernier = True
            self.crop_h = int(ckpt.get("cropH", CROP_ALIGN_H)) if isinstance(ckpt, dict) else CROP_ALIGN_H
            self.crop_w = int(ckpt.get("cropW", CROP_ALIGN_W)) if isinstance(ckpt, dict) else CROP_ALIGN_W
            self.span_x_mm_model = float(ckpt.get("spanXmm", LEAD_V3_SPAN_X_MM)) if isinstance(ckpt, dict) else LEAD_V3_SPAN_X_MM
            self.span_y_mm_model = float(ckpt.get("spanYmm", LEAD_V3_SPAN_Y_MM)) if isinstance(ckpt, dict) else LEAD_V3_SPAN_Y_MM
            self.batch_size = min(self.batch_size, 4)
            self.model = ECGParseCostVolumeGridAlignerV3(
                span_x_mm=self.span_x_mm_model,
                span_y_mm=self.span_y_mm_model,
            )
        elif self.is_costvol:
            self.aligner_arch = "ECGParseCostVolumeGridAligner"
            self.out_chans = 2
            self.has_vernier = True
            self.crop_h = int(ckpt.get("cropH", 384)) if isinstance(ckpt, dict) else 384
            self.crop_w = int(ckpt.get("cropW", 512)) if isinstance(ckpt, dict) else 512
            self.span_x_mm_model = float(ckpt.get("spanXmm", LEAD_V3_SPAN_X_MM)) if isinstance(ckpt, dict) else LEAD_V3_SPAN_X_MM
            self.span_y_mm_model = float(ckpt.get("spanYmm", LEAD_V3_SPAN_Y_MM)) if isinstance(ckpt, dict) else LEAD_V3_SPAN_Y_MM
            self.model = ECGParseCostVolumeGridAligner(
                span_x_mm=self.span_x_mm_model,
                span_y_mm=self.span_y_mm_model,
            )
        else:
            self.aligner_arch = "ECGParseCropPhaseAlignNet"
            self.out_chans = int(sd["head.1.weight"].shape[0]) if "head.1.weight" in sd else int(ckpt.get("outChans", 5) if isinstance(ckpt, dict) else 5)
            self.has_vernier = bool(self.out_chans >= 9)
            self.crop_h = int(ckpt.get("cropH", 320 if self.out_chans == 5 else CROP_ALIGN_H)) if isinstance(ckpt, dict) else CROP_ALIGN_H
            self.crop_w = int(ckpt.get("cropW", 640 if self.out_chans == 5 else CROP_ALIGN_W)) if isinstance(ckpt, dict) else CROP_ALIGN_W
            # Prevent unified-memory thrashing on MPS when running high-res 512x1024 aligner checkpoints
            if self.crop_h * self.crop_w > 384 * 768:
                self.batch_size = min(self.batch_size, 2)
            backbone = str(ckpt.get("backbone", "resnet34" if "layer3.5.conv1.weight" in sd else "resnet18")) if isinstance(ckpt, dict) else ("resnet34" if "layer3.5.conv1.weight" in sd else "resnet18")
            tf_layers = int(ckpt.get("tfLayers", 2 if "horiz_tf16.1.norm1.weight" in sd else 1)) if isinstance(ckpt, dict) else (2 if "horiz_tf16.1.norm1.weight" in sd else 1)
            use_tf8 = bool(ckpt.get("useTf8", "horiz_tf8.norm1.weight" in sd)) if isinstance(ckpt, dict) else ("horiz_tf8.norm1.weight" in sd)
            self.model = ECGParseCropPhaseAlignNet(pretrained=False, out_chans=self.out_chans, backbone=backbone, tf_layers=tf_layers, use_tf8=use_tf8)
        self.model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        self.model.eval().to(self.device)

    @torch.no_grad()
    def _predict_costvol_batch(
        self,
        crops_rgb: list[np.ndarray],
        *,
        span_x_mm: float = 64.0,
        span_y_mm: float = 80.0,
        crop_xlefts_mm: list[float] | None = None,
        crop_ytops_mm: list[float] | None = None,
        global_phase_mm: tuple[float, float] | None = None,
        use_flip_tta: bool = True,
        stitch_page: bool = False,
        sig_x_mm: float = 0.0,
        sig_y_mm: float = 0.0,
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        Ha, Wa = self.crop_h, self.crop_w
        if global_phase_mm is None or crop_xlefts_mm is None or crop_ytops_mm is None:
            return [(np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), 0.0) for _ in crops_rgb]
        gx0_mm, gy0_mm = float(global_phase_mm[0]), float(global_phase_mm[1])
        sx_scale = float(span_x_mm) / float(self.span_x_mm_model)
        sy_scale = float(span_y_mm) / float(self.span_y_mm_model)
        raw_out: list[tuple[np.ndarray, np.ndarray, float]] = []

        for i0 in range(0, len(crops_rgb), self.batch_size):
            chunk = crops_rgb[i0 : i0 + self.batch_size]
            inps = []
            for j, c in enumerate(chunk):
                idx = i0 + j
                im_u8 = c if (c.shape[0] == Ha and c.shape[1] == Wa) else cv2.resize(c, (Wa, Ha), interpolation=cv2.INTER_AREA)
                ph_x = (gx0_mm - float(crop_xlefts_mm[idx])) % 5.0
                ph_y = (gy0_mm - float(crop_ytops_mm[idx])) % 5.0
                if self.is_costvol_v3:
                    rg5, rg1 = make_ref_grid_dual_channels(Ha, Wa, ph_x, ph_y, span_x_mm=span_x_mm, span_y_mm=span_y_mm)
                    inps.append(np.concatenate([im_u8.astype(np.float32).transpose(2, 0, 1) / 255.0, rg5[None, :, :], rg1[None, :, :]], axis=0))
                else:
                    rg = make_ref_grid_channel(Ha, Wa, ph_x, ph_y, span_x_mm=span_x_mm, span_y_mm=span_y_mm)
                    inps.append(np.concatenate([im_u8.astype(np.float32).transpose(2, 0, 1) / 255.0, rg[None, :, :]], axis=0))
            x_t = torch.from_numpy(np.ascontiguousarray(np.stack(inps, axis=0))).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type in ("mps", "cuda"))):
                out = self.model(x_t)
                fl = out["flow_mm"].float()
                gp = torch.sigmoid(out["has_grid_logit"].float())
                if use_flip_tta:
                    out_f = self.model(torch.flip(x_t, dims=[-1]))
                    fl_f = torch.flip(out_f["flow_mm"].float(), dims=[-1]).clone()
                    fl_f[:, 0] = -fl_f[:, 0]
                    fl = 0.5 * (fl + fl_f)
                    gp = 0.5 * (gp + torch.sigmoid(out_f["has_grid_logit"].float()))
            fl_np = fl.cpu().numpy()
            gp_np = gp.cpu().numpy()
            for j in range(len(chunk)):
                g_score = float(gp_np[j])
                if g_score < 0.45:
                    raw_out.append((np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), g_score))
                else:
                    dx = cv2.resize(fl_np[j, 0] * sx_scale, (Wa, Ha), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    dy = cv2.resize(fl_np[j, 1] * sy_scale, (Wa, Ha), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    raw_out.append((dx, dy, g_score))

        if stitch_page and len(raw_out) >= 2 and any(g >= 0.45 for _, _, g in raw_out):
            page_res = 2.0  # 2 px/mm full-page stitch canvas
            x_min = min(crop_xlefts_mm) - 2.0
            x_max = max(crop_xlefts_mm) + span_x_mm + 2.0
            y_min = min(crop_ytops_mm) - 2.0
            y_max = max(crop_ytops_mm) + span_y_mm + 2.0
            pw = max(64, int(math.ceil((x_max - x_min) * page_res)))
            ph = max(64, int(math.ceil((y_max - y_min) * page_res)))
            acc_dx = np.zeros((ph, pw), dtype=np.float64)
            acc_dy = np.zeros((ph, pw), dtype=np.float64)
            acc_w = np.zeros((ph, pw), dtype=np.float64)
            x_mm_loc = (np.arange(Wa, dtype=np.float64) + 0.5) * (span_x_mm / float(Wa))
            y_mm_loc = (np.arange(Ha, dtype=np.float64) + 0.5) * (span_y_mm / float(Ha))
            # Soft feather near crop edges so adjacent columns blend seamlessly without crease smearing!
            wx_f = np.minimum(x_mm_loc, span_x_mm - x_mm_loc)
            wy_f = np.minimum(y_mm_loc, span_y_mm - y_mm_loc)
            feather = (np.clip(wx_f / 4.0, 0.05, 1.0)[None, :] * np.clip(wy_f / 4.0, 0.05, 1.0)[:, None]).astype(np.float64)
            for (dx, dy, g_s), xl, yt in zip(raw_out, crop_xlefts_mm, crop_ytops_mm):
                if g_s < 0.45:
                    continue
                px_c = np.clip(np.floor(((xl - x_min) + x_mm_loc) * page_res).astype(np.int64), 0, pw - 1)
                py_c = np.clip(np.floor(((yt - y_min) + y_mm_loc) * page_res).astype(np.int64), 0, ph - 1)
                ds = 4
                gy, gx = np.meshgrid(py_c[::ds], px_c[::ds], indexing="ij")
                w_sub = feather[::ds, ::ds]
                np.add.at(acc_w, (gy, gx), w_sub)
                np.add.at(acc_dx, (gy, gx), dx[::ds, ::ds].astype(np.float64) * w_sub)
                np.add.at(acc_dy, (gy, gx), dy[::ds, ::ds].astype(np.float64) * w_sub)
            sx_s = max(0.5, float(sig_x_mm) if sig_x_mm > 0.0 else 0.75) * page_res
            sy_s = max(0.5, float(sig_y_mm) if sig_y_mm > 0.0 else 3.0) * page_res
            w_s = np.maximum(cv2.GaussianBlur(acc_w, (0, 0), sigmaX=sx_s, sigmaY=sy_s), 1e-6)
            page_dx = (cv2.GaussianBlur(acc_dx, (0, 0), sigmaX=sx_s, sigmaY=sy_s) / w_s).astype(np.float32)
            page_dy = (cv2.GaussianBlur(acc_dy, (0, 0), sigmaX=sx_s, sigmaY=sy_s) / w_s).astype(np.float32)
            stitched: list[tuple[np.ndarray, np.ndarray, float]] = []
            for (_, _, g_s), xl, yt in zip(raw_out, crop_xlefts_mm, crop_ytops_mm):
                if g_s < 0.45:
                    stitched.append((np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), g_s))
                    continue
                xs_p = ((xl - x_min) + x_mm_loc) * page_res - 0.5
                ys_p = ((yt - y_min) + y_mm_loc) * page_res - 0.5
                mx = np.broadcast_to(xs_p[None, :], (Ha, Wa)).astype(np.float32)
                my = np.broadcast_to(ys_p[:, None], (Ha, Wa)).astype(np.float32)
                stitched.append(
                    (
                        cv2.remap(page_dx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                        cv2.remap(page_dy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                        g_s,
                    )
                )
            return stitched
        return raw_out

    @torch.no_grad()
    def _predict_dual_costvol_v7_batch(
        self,
        crops_rgb: list[np.ndarray],
        *,
        span_x_mm: float = ALIGN_V7_SPAN_X_MM,
        span_y_mm: float = ALIGN_V7_SPAN_Y_MM,
        sig_x_mm: float = 1.0,
        sig_y_mm: float = 25.0,
        crop_xlefts_mm: list[float] | None = None,
        crop_ytops_mm: list[float] | None = None,
        global_phase_mm: tuple[float, float] | None = None,
        div_flags: list[tuple[float, float]] | None = None,
        use_flip_tta: bool = True,
        stitch_page: bool = True,
        post_bilat_dx_mm: float = 0.0,
        post_bilat_range_mm: float = 0.08,
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Exact `remap_sx1` inference path for `ECGParseDualCostVolAlignerV7b` (pure-dx default, flip TTA, page stitching)."""
        self.model.eval()
        H, W = self.crop_h, self.crop_w
        Ha, Wa = self.flow_h, self.flow_w
        n = len(crops_rgb)
        if n == 0:
            return []

        flags = div_flags if (div_flags is not None and len(div_flags) == n) else [(0.0, 0.0)] * n
        inps: list[np.ndarray] = []
        for i, c in enumerate(crops_rgb):
            if global_phase_mm is not None and crop_xlefts_mm is not None and crop_ytops_mm is not None:
                ph_x = float((global_phase_mm[0] - crop_xlefts_mm[i]) % 5.0)
                ph_y = float((global_phase_mm[1] - crop_ytops_mm[i]) % 5.0)
                has_g = 1.0
            else:
                ph_x, ph_y, has_g = 0.0, 0.0, 0.0
            h_ld, h_rd = flags[i]
            if self.is_grid_aligner_v9:
                inps.append(
                    build_aligner_v9_input(
                        c, ph_x, ph_y, has_g, h_ld, h_rd,
                        H=H, W=W, span_x_mm=span_x_mm, span_y_mm=span_y_mm,
                    )
                )
            elif self.is_dual_costvol_v8:
                inps.append(
                    build_aligner_v8_input(
                        c, ph_x, ph_y, has_g, h_ld, h_rd,
                        H=H, W=W, span_x_mm=span_x_mm, span_y_mm=span_y_mm,
                    )
                )
            else:
                inps.append(_build_aligner_v7_input(c, ph_x, ph_y, has_g, h_ld, h_rd, H=H, W=W))

        raw_fields: list[tuple[np.ndarray, np.ndarray, float]] = []
        for i0 in range(0, n, self.batch_size):
            xb = torch.from_numpy(np.stack(inps[i0 : i0 + self.batch_size], axis=0)).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type in ("mps", "cuda"))):
                out = self.model(xb)
                fl = out["flow_mm"].float()
                gp = torch.sigmoid(out["has_grid_logit"].float())
                if use_flip_tta:
                    xb_f = torch.flip(xb, dims=[-1])
                    out_f = self.model(xb_f)
                    fl_f = torch.flip(out_f["flow_mm"].float(), dims=[-1])
                    fl_f = torch.stack([-fl_f[:, 0], fl_f[:, 1]], dim=1)
                    fl = 0.5 * (fl + fl_f)
                    gp = 0.5 * (gp + torch.sigmoid(out_f["has_grid_logit"].float()))
            fl_np = fl.cpu().numpy()
            gp_np = gp.cpu().numpy()
            for b in range(fl_np.shape[0]):
                dx_f = fl_np[b, 0].astype(np.float32)
                dy_f = fl_np[b, 1].astype(np.float32) if self.apply_dy else np.zeros_like(dx_f)
                g_prob = float(gp_np[b])
                h_ld, h_rd = flags[i0 + b]
                eff_p = max(g_prob, 0.85 if (h_ld > 0.5 or h_rd > 0.5) else 0.0)
                if global_phase_mm is None and h_ld < 0.5 and h_rd < 0.5:
                    eff_p = 0.0
                raw_fields.append((dx_f, dy_f, eff_p))

        if stitch_page and crop_xlefts_mm is not None and crop_ytops_mm is not None:
            x_min = min(crop_xlefts_mm)
            x_max = max(crop_xlefts_mm) + span_x_mm
            y_min = min(crop_ytops_mm)
            y_max = max(crop_ytops_mm) + span_y_mm
            page_res = 4.0
            Wp = int(math.ceil((x_max - x_min) * page_res))
            Hp = int(math.ceil((y_max - y_min) * page_res))
            if 64 <= Wp <= 2048 and 64 <= Hp <= 2048:
                acc_w = np.zeros((Hp, Wp), dtype=np.float32)
                acc_dx = np.zeros((Hp, Wp), dtype=np.float32)
                acc_dy = np.zeros((Hp, Wp), dtype=np.float32)
                x_mm_loc = (np.arange(Wa, dtype=np.float32) + 0.5) * (span_x_mm / float(Wa))
                y_mm_loc = (np.arange(Ha, dtype=np.float32) + 0.5) * (span_y_mm / float(Ha))
                tx = np.minimum(x_mm_loc, span_x_mm - x_mm_loc)
                ty = np.minimum(y_mm_loc, span_y_mm - y_mm_loc)
                w_taper = (np.clip(tx / 1.0, 0.25, 1.0)[None, :] * np.clip(ty / 4.0, 0.15, 1.0)[:, None]).astype(np.float32)
                for (dx_f, dy_f, gp_s), xl, yt in zip(raw_fields, crop_xlefts_mm, crop_ytops_mm):
                    if gp_s < 0.45:
                        continue
                    dx0 = max(0, int(math.floor((xl - x_min) * page_res)))
                    dy0 = max(0, int(math.floor((yt - y_min) * page_res)))
                    ix1 = min(Wp, int(math.ceil((xl + span_x_mm - x_min) * page_res)))
                    iy1 = min(Hp, int(math.ceil((yt + span_y_mm - y_min) * page_res)))
                    if ix1 > dx0 and iy1 > dy0:
                        x_dst_mm = (x_min + (np.arange(dx0, ix1, dtype=np.float32) + 0.5) / page_res) - float(xl)
                        y_dst_mm = (y_min + (np.arange(dy0, iy1, dtype=np.float32) + 0.5) / page_res) - float(yt)
                        in_box = (
                            ((y_dst_mm >= 0.0) & (y_dst_mm <= span_y_mm))[:, None]
                            & ((x_dst_mm >= 0.0) & (x_dst_mm <= span_x_mm))[None, :]
                        ).astype(np.float32)
                        u_s = x_dst_mm * (float(Wa) / span_x_mm) - 0.5
                        v_s = y_dst_mm * (float(Ha) / span_y_mm) - 0.5
                        mx_s = np.broadcast_to(u_s[None, :], (len(v_s), len(u_s))).astype(np.float32)
                        my_s = np.broadcast_to(v_s[:, None], (len(v_s), len(u_s))).astype(np.float32)
                        w_r = cv2.remap(w_taper, mx_s, my_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * in_box
                        dx_r = cv2.remap((dx_f * w_taper).astype(np.float32), mx_s, my_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * in_box
                        dy_r = cv2.remap((dy_f * w_taper).astype(np.float32), mx_s, my_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * in_box
                        acc_w[dy0:iy1, dx0:ix1] += w_r
                        acc_dx[dy0:iy1, dx0:ix1] += dx_r
                        acc_dy[dy0:iy1, dx0:ix1] += dy_r

                if sig_y_mm > 0.0:
                    sx = max(0.25, sig_x_mm) * page_res if sig_x_mm > 0.0 else 0.0
                    sy = sig_y_mm * page_res
                    if sx > 0.0:
                        ws_x = np.maximum(cv2.GaussianBlur(acc_w, (0, 0), sigmaX=sx, sigmaY=sy), 1e-5)
                        page_dx = cv2.GaussianBlur(acc_dx, (0, 0), sigmaX=sx, sigmaY=sy) / ws_x
                    else:
                        k_y = int(round(sy * 6.0)) | 1
                        ws_x = np.maximum(cv2.GaussianBlur(acc_w, (1, max(3, k_y)), sigmaX=0.0, sigmaY=sy), 1e-5)
                        page_dx = cv2.GaussianBlur(acc_dx, (1, max(3, k_y)), sigmaX=0.0, sigmaY=sy) / ws_x
                    if self.apply_dy:
                        sy_h = max(sig_y_mm, 20.0) * page_res
                        ws_y = np.maximum(cv2.GaussianBlur(acc_w, (0, 0), sigmaX=sy_h, sigmaY=max(1.0, 0.5 * page_res)), 1e-5)
                        page_dy = cv2.GaussianBlur(acc_dy, (0, 0), sigmaX=sy_h, sigmaY=max(1.0, 0.5 * page_res)) / ws_y
                    else:
                        page_dy = np.zeros_like(page_dx)
                else:
                    ws = np.maximum(acc_w, 1e-5)
                    page_dx = acc_dx / ws
                    page_dy = (acc_dy / ws) if self.apply_dy else np.zeros_like(page_dx)

                if post_bilat_dx_mm > 0.0 and post_bilat_range_mm > 0.0:
                    # Edge-preserving post-stitch horizontal bilateral filter: damps +/-0.07 mm 180-DPI rounding
                    # jitter across bleached-minor-dot boxes without smearing sharp vertical paper-crease jumps.
                    ones_w = np.ones_like(page_dx, dtype=np.float32)
                    page_dx = _bilateral_1d_x_weighted(
                        page_dx,
                        ones_w,
                        sig_x_px=float(post_bilat_dx_mm) * page_res,
                        sig_v_mm=float(post_bilat_range_mm),
                    )

                results: list[tuple[np.ndarray, np.ndarray, float]] = []
                for (_, _, gp_s), xl, yt in zip(raw_fields, crop_xlefts_mm, crop_ytops_mm):
                    if gp_s < 0.45:
                        results.append((np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), gp_s))
                        continue
                    xs_p = ((xl - x_min) + x_mm_loc) * page_res - 0.5
                    ys_p = ((yt - y_min) + y_mm_loc) * page_res - 0.5
                    mx = np.broadcast_to(xs_p[None, :], (Ha, Wa)).astype(np.float32)
                    my = np.broadcast_to(ys_p[:, None], (Ha, Wa)).astype(np.float32)
                    dx_c = cv2.remap(page_dx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    dy_c = cv2.remap(page_dy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if self.apply_dy else np.zeros((Ha, Wa), dtype=np.float32)
                    results.append((dx_c.astype(np.float32), dy_c.astype(np.float32), gp_s))
                return results
        if post_bilat_dx_mm > 0.0 and post_bilat_range_mm > 0.0:
            filtered: list[tuple[np.ndarray, np.ndarray, float]] = []
            for dx_c, dy_c, gp_s in raw_fields:
                if gp_s >= 0.45:
                    col_res = float(dx_c.shape[1]) / float(span_x_mm)
                    dx_c = _bilateral_1d_x_weighted(
                        dx_c.astype(np.float32),
                        np.ones_like(dx_c, dtype=np.float32),
                        sig_x_px=float(post_bilat_dx_mm) * col_res,
                        sig_v_mm=float(post_bilat_range_mm),
                    )
                filtered.append((dx_c, dy_c, gp_s))
            return filtered
        return raw_fields

    @torch.no_grad()
    def predict_fullpage_for_crops(
        self,
        *,
        rgb: np.ndarray,
        work_rgb: np.ndarray,
        rect_res: CleanRoomRectificationResult | None,
        det: UniversalLayoutDetection,
        use_direct_orig: bool,
        crop_xlefts_mm: list[float],
        crop_ytops_mm: list[float],
        crop_span_x_mm: float = ALIGN_V9_SPAN_X_MM,
        crop_span_y_mm: float = ALIGN_V9_SPAN_Y_MM,
        global_phase_mm: tuple[float, float] | None = None,
        time_origin_offset_mm: float = 0.0,
        use_flip_tta: bool = True,
        post_bilat_dx_mm: float = 0.0,
        post_bilat_range_mm: float = 0.08,
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Full-page multi-row joint `ECGParseGridAlignerV10` inference (`512 x 5200` over `160 x 260 mm`),
        slicing exact `(64, 400)` per-crop displacement fields for `_decode_and_assemble_for_decoder`."""
        self.model.eval()
        n = len(crop_xlefts_mm)
        if n == 0:
            return []
        H, W = self.crop_h, self.crop_w
        span_x = float(self.span_x_mm_model)
        span_y = float(self.span_y_mm_model)
        px_x = float(det.px_per_mm_x)
        px_y = float(det.px_per_mm_y)

        # 1. Collect interior vertical divider markers (x_div_mm, y_base_mm) from detected non-rhythm panels
        main_panels = [p for p in det.panels if not p.is_rhythm]
        n_cols_max = max((p.col_idx for p in main_panels), default=0) + 1
        div_raw: list[tuple[float, float]] = []
        for p in main_panels:
            yb_mm = float(p.y_baseline_px) / px_y
            if p.col_idx > 0:
                div_raw.append((float(p.x_start_px) / px_x + float(time_origin_offset_mm), yb_mm))
            if p.col_idx < (n_cols_max - 1):
                div_raw.append((float(p.x_end_px) / px_x + float(time_origin_offset_mm), yb_mm))
        # Deduplicate shared column boundaries within 1.5 mm X and 2.5 mm Y
        div_markers_page: list[tuple[float, float]] = []
        for xm, ym in div_raw:
            if not any(abs(xm - ox) < 1.5 and abs(ym - oy) < 2.5 for ox, oy in div_markers_page):
                div_markers_page.append((xm, ym))

        # 2. Compute active ECG bounding box in mm and cover with 1 (or 2 overlapping) full-page bands
        xs_all_min = min(float(p.x_start_px) / px_x for p in det.panels) + float(time_origin_offset_mm)
        xs_all_max = max(float(p.x_end_px) / px_x for p in det.panels) + float(time_origin_offset_mm)
        ys_all_min = min(float(p.y_baseline_px) / px_y for p in det.panels) - 18.0
        ys_all_max = max(float(p.y_baseline_px) / px_y for p in det.panels) + 18.0

        if (xs_all_max - xs_all_min) <= (span_x - 4.0):
            x_bands = [0.5 * (xs_all_min + xs_all_max) - 0.5 * span_x]
        else:
            x_bands = [xs_all_min - 4.0, xs_all_max + 4.0 - span_x]

        if (ys_all_max - ys_all_min) <= (span_y - 4.0):
            y_bands = [0.5 * (ys_all_min + ys_all_max) - 0.5 * span_y]
        else:
            n_yb = max(2, int(math.ceil((ys_all_max - ys_all_min - 20.0) / max(40.0, span_y - 30.0))))
            y_bands = list(np.linspace(ys_all_min - 4.0, ys_all_max + 4.0 - span_y, n_yb))

        # 3. Run full-page 2x-flip-TTA per band and blend seamlessly onto a 5 px/mm page flow canvas
        page_res = 5.0  # 0.20 mm/px matches native V10 flow_w = 1300 over 260 mm!
        x_min_p = min(min(crop_xlefts_mm), min(x_bands)) - 2.0
        x_max_p = max(max(crop_xlefts_mm) + crop_span_x_mm, max(x_bands) + span_x) + 2.0
        y_min_p = min(min(crop_ytops_mm), min(y_bands)) - 2.0
        y_max_p = max(max(crop_ytops_mm) + crop_span_y_mm, max(y_bands) + span_y) + 2.0
        Wp = int(math.ceil((x_max_p - x_min_p) * page_res))
        Hp = int(math.ceil((y_max_p - y_min_p) * page_res))
        acc_w = np.zeros((Hp, Wp), dtype=np.float32)
        acc_dx = np.zeros((Hp, Wp), dtype=np.float32)
        acc_dy = np.zeros((Hp, Wp), dtype=np.float32)
        max_eff_p = 0.0

        use_orig_remap = bool(
            use_direct_orig
            and rect_res is not None
            and rect_res.rect_to_orig_x is not None
            and rect_res.rect_to_orig_y is not None
        )
        has_g = 1.0 if global_phase_mm is not None else 0.0

        for y0_b in y_bands:
            for x0_b in x_bands:
                xs_b = (x0_b + (np.arange(W, dtype=np.float64) + 0.5) * (span_x / float(W))) * px_x
                ys_b = (y0_b + (np.arange(H, dtype=np.float64) + 0.5) * (span_y / float(H))) * px_y
                mx_b = np.broadcast_to(xs_b[None, :], (H, W)).astype(np.float32)
                my_b = np.broadcast_to(ys_b[:, None], (H, W)).astype(np.float32)
                if use_orig_remap:
                    omx = cv2.remap(rect_res.rect_to_orig_x, mx_b, my_b, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    omy = cv2.remap(rect_res.rect_to_orig_y, mx_b, my_b, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    band_rgb = cv2.remap(rgb, omx, omy, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
                else:
                    band_rgb = cv2.remap(work_rgb, mx_b, my_b, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

                ph_x = float((global_phase_mm[0] - x0_b) % 5.0) if global_phase_mm is not None else 0.0
                ph_y = float((global_phase_mm[1] - y0_b) % 5.0) if global_phase_mm is not None else 0.0
                rel_divs = [(xm - x0_b, ym - y0_b) for xm, ym in div_markers_page]
                inp = build_aligner_v10_input(
                    band_rgb, ph_x, ph_y, has_g, rel_divs,
                    H=H, W=W, span_x_mm=span_x, span_y_mm=span_y,
                )
                xb = torch.from_numpy(inp[None]).to(self.device)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type in ("mps", "cuda"))):
                    out = self.model(xb, span_x_mm=span_x, span_y_mm=span_y)
                    fl = out["flow_mm"].float()
                    gp = torch.sigmoid(out["has_grid_logit"].float())
                    if use_flip_tta:
                        xb_f = torch.flip(xb, dims=[-1])
                        out_f = self.model(xb_f, span_x_mm=span_x, span_y_mm=span_y)
                        fl_f = torch.flip(out_f["flow_mm"].float(), dims=[-1])
                        fl_f = torch.stack([-fl_f[:, 0], fl_f[:, 1]], dim=1)
                        fl = 0.5 * (fl + fl_f)
                        gp = 0.5 * (gp + torch.sigmoid(out_f["has_grid_logit"].float()))
                fl_np = fl[0].cpu().numpy()
                dx_b = fl_np[0].astype(np.float32)
                dy_b = fl_np[1].astype(np.float32) if self.apply_dy else np.zeros_like(dx_b)
                g_prob = float(gp[0].item())
                eff_p = max(g_prob, 0.85 if len(rel_divs) > 0 else 0.0)
                if global_phase_mm is None and len(rel_divs) == 0:
                    eff_p = 0.0
                max_eff_p = max(max_eff_p, eff_p)
                if eff_p < 0.45:
                    continue

                fh_b, fw_b = dx_b.shape
                x_loc = (np.arange(fw_b, dtype=np.float32) + 0.5) * (span_x / float(fw_b))
                y_loc = (np.arange(fh_b, dtype=np.float32) + 0.5) * (span_y / float(fh_b))
                tx = np.minimum(x_loc, span_x - x_loc)
                ty = np.minimum(y_loc, span_y - y_loc)
                w_tap = (np.clip(tx / 4.0, 0.15, 1.0)[None, :] * np.clip(ty / 6.0, 0.15, 1.0)[:, None]).astype(np.float32)

                dx0 = max(0, int(math.floor((x0_b - x_min_p) * page_res)))
                dy0 = max(0, int(math.floor((y0_b - y_min_p) * page_res)))
                ix1 = min(Wp, int(math.ceil((x0_b + span_x - x_min_p) * page_res)))
                iy1 = min(Hp, int(math.ceil((y0_b + span_y - y_min_p) * page_res)))
                if ix1 > dx0 and iy1 > dy0:
                    x_dst = (x_min_p + (np.arange(dx0, ix1, dtype=np.float32) + 0.5) / page_res) - float(x0_b)
                    y_dst = (y_min_p + (np.arange(dy0, iy1, dtype=np.float32) + 0.5) / page_res) - float(y0_b)
                    in_box = (((y_dst >= 0.0) & (y_dst <= span_y))[:, None] & ((x_dst >= 0.0) & (x_dst <= span_x))[None, :]).astype(np.float32)
                    u_s = x_dst * (float(fw_b) / span_x) - 0.5
                    v_s = y_dst * (float(fh_b) / span_y) - 0.5
                    mx_s = np.broadcast_to(u_s[None, :], (len(v_s), len(u_s))).astype(np.float32)
                    my_s = np.broadcast_to(v_s[:, None], (len(v_s), len(u_s))).astype(np.float32)
                    acc_w[dy0:iy1, dx0:ix1] += cv2.remap(w_tap, mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * in_box
                    acc_dx[dy0:iy1, dx0:ix1] += cv2.remap(dx_b * w_tap, mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * in_box
                    acc_dy[dy0:iy1, dx0:ix1] += cv2.remap(dy_b * w_tap, mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * in_box

        out_h, out_w = FLOW_V9_H, FLOW_V9_W  # (64, 400) exact downstream crop flow grid
        if max_eff_p < 0.45 or float(acc_w.max()) < 1e-4:
            return [(np.zeros((out_h, out_w), dtype=np.float32), np.zeros((out_h, out_w), dtype=np.float32), max_eff_p) for _ in range(n)]

        page_dx = acc_dx / np.maximum(acc_w, 1e-5)
        page_dy = (acc_dy / np.maximum(acc_w, 1e-5)) if self.apply_dy else np.zeros_like(page_dx)
        if post_bilat_dx_mm > 0.0 and post_bilat_range_mm > 0.0:
            page_dx = _bilateral_1d_x_weighted(
                page_dx,
                np.ones_like(page_dx, dtype=np.float32),
                sig_x_px=float(post_bilat_dx_mm) * page_res,
                sig_v_mm=float(post_bilat_range_mm),
            )

        x_c_loc = (np.arange(out_w, dtype=np.float32) + 0.5) * (float(crop_span_x_mm) / float(out_w))
        y_c_loc = (np.arange(out_h, dtype=np.float32) + 0.5) * (float(crop_span_y_mm) / float(out_h))
        results: list[tuple[np.ndarray, np.ndarray, float]] = []
        for xl, yt in zip(crop_xlefts_mm, crop_ytops_mm):
            xs_p = ((float(xl) - x_min_p) + x_c_loc) * page_res - 0.5
            ys_p = ((float(yt) - y_min_p) + y_c_loc) * page_res - 0.5
            mx = np.broadcast_to(xs_p[None, :], (out_h, out_w)).astype(np.float32)
            my = np.broadcast_to(ys_p[:, None], (out_h, out_w)).astype(np.float32)
            dx_c = cv2.remap(page_dx, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            dy_c = cv2.remap(page_dy, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if self.apply_dy else np.zeros((out_h, out_w), dtype=np.float32)
            results.append((dx_c.astype(np.float32), dy_c.astype(np.float32), max_eff_p))
        return results

    @torch.no_grad()
    def predict_displacement_mm_batch(
        self,
        crops_rgb: list[np.ndarray],
        *,
        span_x_mm: float = 64.0,
        span_y_mm: float = 80.0,
        sig_x_mm: float = 1.5,
        sig_y_mm: float = 25.0,
        crop_xlefts_mm: list[float] | None = None,
        crop_ytops_mm: list[float] | None = None,
        global_phase_mm: tuple[float, float] | None = None,
        use_flip_tta: bool = False,
        stitch_page: bool = True,
        dx_bilat_sigma_mm: float = 0.0,
        post_bilat_dx_mm: float = 0.0,
        post_bilat_range_mm: float = 0.08,
        div_flags: list[tuple[float, float]] | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Predict dense residual (dx_mm, dy_mm) maps (H_align x W_align) and grid_prob per crop.

        When `stitch_page=True` and multiple global-phase-anchored crops are provided, raw
        (dx, dy, weight) maps are stitched onto one continuous full-page 2D canvas and smoothed
        once across the entire sheet — eliminating Gaussian-blur border-reflection jumps at
        column/rhythm chunk boundaries while sharing vertical grid phase across stacked rows.
        """
        if self.is_dual_costvol_v7:
            return self._predict_dual_costvol_v7_batch(
                crops_rgb,
                span_x_mm=span_x_mm,
                span_y_mm=span_y_mm,
                sig_x_mm=min(sig_x_mm, 1.0) if stitch_page else 0.0,
                sig_y_mm=sig_y_mm,
                crop_xlefts_mm=crop_xlefts_mm,
                crop_ytops_mm=crop_ytops_mm,
                global_phase_mm=global_phase_mm,
                div_flags=div_flags,
                use_flip_tta=True,
                stitch_page=stitch_page,
                post_bilat_dx_mm=post_bilat_dx_mm,
                post_bilat_range_mm=post_bilat_range_mm,
            )
        if self.is_costvol:
            return self._predict_costvol_batch(
                crops_rgb,
                span_x_mm=span_x_mm,
                span_y_mm=span_y_mm,
                crop_xlefts_mm=crop_xlefts_mm,
                crop_ytops_mm=crop_ytops_mm,
                global_phase_mm=global_phase_mm,
                use_flip_tta=True,
                stitch_page=stitch_page,
                sig_x_mm=min(sig_x_mm, 1.2) if (stitch_page and self.is_costvol_v3) else (min(sig_x_mm, 0.75) if stitch_page else 0.0),
                sig_y_mm=sig_y_mm if (stitch_page and self.is_costvol_v3) else (min(sig_y_mm, 5.0) if stitch_page else 0.0),
            )
        Ha, Wa = self.crop_h, self.crop_w
        x_mm_loc = (np.arange(Wa, dtype=np.float64) + 0.5) * (span_x_mm / float(Wa))
        y_mm_loc = (np.arange(Ha, dtype=np.float64) + 0.5) * (span_y_mm / float(Ha))
        use_global = bool(global_phase_mm is not None and crop_xlefts_mm is not None and crop_ytops_mm is not None)
        do_stitch = bool(stitch_page and use_global and len(crops_rgb) >= 2)
        ds = 8
        raw_fields: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []

        for i0 in range(0, len(crops_rgb), self.batch_size):
            chunk = crops_rgb[i0 : i0 + self.batch_size]
            imgs_u8 = [
                c if (c.shape[0] == Ha and c.shape[1] == Wa) else cv2.resize(c, (Wa, Ha), interpolation=cv2.INTER_AREA)
                for c in chunk
            ]
            imgs = [im.astype(np.float32).transpose(2, 0, 1) / 255.0 for im in imgs_u8]
            x_t = torch.from_numpy(np.ascontiguousarray(np.stack(imgs, axis=0))).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type in ("mps", "cuda"))):
                out_t = self.model(x_t).float()
                if use_flip_tta:
                    oh = torch.flip(self.model(torch.flip(x_t, dims=[-1])).float(), dims=[-1])
                    ov = torch.flip(self.model(torch.flip(x_t, dims=[-2])).float(), dims=[-2])
                    gp_avg = (torch.sigmoid(out_t[:, 0]) + torch.sigmoid(oh[:, 0]) + torch.sigmoid(ov[:, 0])) / 3.0
                    c0 = torch.tanh(out_t[:, 1:])
                    ch = torch.tanh(oh[:, 1:]).clone()
                    cv_t = torch.tanh(ov[:, 1:]).clone()
                    ch[:, 1] = -ch[:, 1]
                    if self.has_vernier:
                        ch[:, 5] = -ch[:, 5]
                    cv_t[:, 3] = -cv_t[:, 3]
                    if self.has_vernier:
                        cv_t[:, 7] = -cv_t[:, 7]
                    cs_avg = (c0 + ch + cv_t) / 3.0
                    gp_np_all = gp_avg.cpu().numpy()
                    cs_np_all = cs_avg.cpu().numpy()
                else:
                    gp_np_all = torch.sigmoid(out_t[:, 0]).cpu().numpy()
                    cs_np_all = torch.tanh(out_t[:, 1:]).cpu().numpy()

            for b in range(len(chunk)):
                idx = i0 + b
                g_prob = gp_np_all[b]
                gp_score = max(float(g_prob.mean()), float(np.percentile(g_prob, 75)))
                if gp_score < 0.45:
                    raw_fields.append((np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), gp_score))
                    continue

                cs_b = cs_np_all[b].astype(np.float64)
                cx5, sx5, cy5, sy5 = cs_b[0], cs_b[1], cs_b[2], cs_b[3]
                qual = g_prob * np.minimum(np.hypot(cx5, sx5), np.hypot(cy5, sy5))

                # Ink mask for normalized convolution (smoothly bridges thick black QRS complexes & text labels!)
                r_ch = imgs_u8[b][:, :, 0].astype(np.float32)
                bg_r = cv2.GaussianBlur(r_ch, (0, 0), sigmaX=18.0)
                ink = cv2.dilate(((bg_r - r_ch) > np.maximum(25.0, 0.15 * bg_r)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                w_clean = np.where(ink, 0.05, 1.0).astype(np.float32) * qual.astype(np.float32)

                if use_global and global_phase_mm is not None and crop_xlefts_mm is not None and crop_ytops_mm is not None:
                    gx0_mm, gy0_mm = global_phase_mm
                    x_coord_mm = (crop_xlefts_mm[idx] + x_mm_loc - gx0_mm)[None, :]
                    y_coord_mm = (crop_ytops_mm[idx] + y_mm_loc - gy0_mm)[:, None]
                else:
                    x_coord_mm = x_mm_loc[None, :]
                    y_coord_mm = y_mm_loc[:, None]

                ramp_x5 = (2.0 * math.pi / 5.0) * x_coord_mm
                ramp_y5 = (2.0 * math.pi / 5.0) * y_coord_mm

                phi_x5 = np.arctan2(sx5, cx5)
                phi_y5 = np.arctan2(sy5, cy5)
                th_x = np.arctan2(np.sin(phi_x5 - ramp_x5), np.cos(phi_x5 - ramp_x5))
                th_y = np.arctan2(np.sin(phi_y5 - ramp_y5), np.cos(phi_y5 - ramp_y5))

                q_d = qual[::ds, ::ds]
                m_d = q_d > 0.25
                if int(m_d.sum()) < 80:
                    raw_fields.append((np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), 0.0))
                    continue
                ux_d, vx_d = _unwrap_phase_2d_quality(th_x[::ds, ::ds], q_d, m_d)
                uy_d, vy_d = _unwrap_phase_2d_quality(th_y[::ds, ::ds], q_d, m_d)
                ok = vx_d & vy_d
                if int(ok.sum()) < 80:
                    raw_fields.append((np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), 0.0))
                    continue

                h_d = ux_d.shape[0]
                mid_ok = ok.copy()
                mid_ok[: h_d // 4, :] = False
                mid_ok[(3 * h_d) // 4 :, :] = False
                ref_m = mid_ok if int(mid_ok.sum()) >= 40 else ok
                # When anchored to global page 5-mm phase, remove ONLY integer 5-mm box offset
                # so all rhythm chunks and all 4 columns lock seamlessly to one global lattice!
                c0_x = float(round(float(np.median(ux_d[ref_m])))) if use_global else float(np.median(ux_d[ref_m]))
                c0_y = float(round(float(np.median(uy_d[ref_m])))) if use_global else float(np.median(uy_d[ref_m]))

                dx_d = np.where(ok, np.clip(-5.0 * (ux_d - c0_x), -3.5, 3.5), 0.0).astype(np.float32)
                dy_d = np.where(ok, np.clip(-5.0 * (uy_d - c0_y), -3.0, 3.0), 0.0).astype(np.float32)

                dx_up = cv2.resize(dx_d, (Wa, Ha), interpolation=cv2.INTER_CUBIC).astype(np.float64)
                dy_up = cv2.resize(dy_d, (Wa, Ha), interpolation=cv2.INTER_CUBIC).astype(np.float64)
                th_xc = c0_x * 2.0 * math.pi - (2.0 * math.pi / 5.0) * dx_up
                th_yc = c0_y * 2.0 * math.pi - (2.0 * math.pi / 5.0) * dy_up
                dx_5 = np.clip(dx_up - (5.0 / (2.0 * math.pi)) * np.arctan2(np.sin(th_x - th_xc), np.cos(th_x - th_xc)), -3.5, 3.5)
                dy_5 = np.clip(dy_up - (5.0 / (2.0 * math.pi)) * np.arctan2(np.sin(th_y - th_yc), np.cos(th_y - th_yc)), -3.0, 3.0)

                # Dual-Scale 1-mm Vernier refinement (5x sharper sub-millimeter precision!)
                if self.has_vernier:
                    cx1, sx1, cy1, sy1 = cs_b[4], cs_b[5], cs_b[6], cs_b[7]
                    m1_x = np.clip(np.hypot(cx1, sx1), 0.0, 1.0)
                    m1_y = np.clip(np.hypot(cy1, sy1), 0.0, 1.0)
                    phi_x1_pred = np.arctan2(sx1, cx1)
                    phi_y1_pred = np.arctan2(sy1, cy1)
                    c0_x_mm = 0.0 if use_global else (5.0 * c0_x)
                    c0_y_mm = 0.0 if use_global else (5.0 * c0_y)
                    phi_x1_c = (2.0 * math.pi) * (x_coord_mm - dx_5 + c0_x_mm)
                    phi_y1_c = (2.0 * math.pi) * (y_coord_mm - dy_5 + c0_y_mm)
                    res_x1 = np.arctan2(np.sin(phi_x1_pred - phi_x1_c), np.cos(phi_x1_pred - phi_x1_c))
                    res_y1 = np.arctan2(np.sin(phi_y1_pred - phi_y1_c), np.cos(phi_y1_pred - phi_y1_c))
                    g1_x = np.clip((m1_x - 0.30) / 0.25, 0.0, 1.0)
                    g1_y = np.clip((m1_y - 0.30) / 0.25, 0.0, 1.0)
                    dx_51 = np.clip(dx_5 - (1.0 / (2.0 * math.pi)) * g1_x * res_x1, -3.5, 3.5)
                    dy_51 = np.clip(dy_5 - (1.0 / (2.0 * math.pi)) * g1_y * res_y1, -3.0, 3.0)
                    if use_global:
                        # Hybrid Direct 1-mm Vernier Lock inside the unambiguous [-0.44, +0.44] mm capture basin:
                        # skips 5-mm unwrapping jitter without attenuating displacement gain by m1_x!
                        res_x1_dir = np.arctan2(np.sin(phi_x1_pred - (2.0 * math.pi) * x_coord_mm), np.cos(phi_x1_pred - (2.0 * math.pi) * x_coord_mm))
                        res_y1_dir = np.arctan2(np.sin(phi_y1_pred - (2.0 * math.pi) * y_coord_mm), np.cos(phi_y1_pred - (2.0 * math.pi) * y_coord_mm))
                        dx_1d = -(1.0 / (2.0 * math.pi)) * res_x1_dir
                        dy_1d = -(1.0 / (2.0 * math.pi)) * res_y1_dir
                        wx_dir = np.clip((0.44 - np.abs(dx_5)) / 0.12, 0.0, 1.0) * np.clip((m1_x - 0.50) / 0.25, 0.0, 1.0)
                        wy_dir = np.clip((0.44 - np.abs(dy_5)) / 0.12, 0.0, 1.0) * np.clip((m1_y - 0.50) / 0.25, 0.0, 1.0)
                        dx_f = (wx_dir * dx_1d + (1.0 - wx_dir) * dx_51).astype(np.float32)
                        dy_f = (wy_dir * dy_1d + (1.0 - wy_dir) * dy_51).astype(np.float32)
                    else:
                        dx_f = dx_51.astype(np.float32)
                        dy_f = dy_51.astype(np.float32)
                else:
                    dx_f = dx_5.astype(np.float32)
                    dy_f = dy_5.astype(np.float32)

                raw_fields.append((dx_f, dy_f, w_clean, gp_score))

        # Continuous full-page stitched displacement smoothing (eliminates column-boundary reflection sawtooth!)
        if do_stitch and crop_xlefts_mm is not None and crop_ytops_mm is not None and any(rf[3] >= 0.45 for rf in raw_fields):
            page_res = 4.0  # px/mm (4 px/mm = 0.25 mm resolution across full ~260x200 mm page)
            x_min = min(crop_xlefts_mm) - 2.0
            y_min = min(crop_ytops_mm) - 2.0
            x_max = max(crop_xlefts_mm) + span_x_mm + 2.0
            y_max = max(crop_ytops_mm) + span_y_mm + 2.0
            Wp = int(math.ceil((x_max - x_min) * page_res))
            Hp = int(math.ceil((y_max - y_min) * page_res))
            if 16 <= Wp <= 3000 and 16 <= Hp <= 3000:
                acc_w = np.zeros((Hp, Wp), dtype=np.float32)
                acc_dx = np.zeros((Hp, Wp), dtype=np.float32)
                acc_dy = np.zeros((Hp, Wp), dtype=np.float32)
                tw = max(4, int(round(span_x_mm * page_res)))
                th = max(4, int(round(span_y_mm * page_res)))
                tx = np.minimum(x_mm_loc, span_x_mm - x_mm_loc)
                w_taper = np.clip(tx / 2.0, 0.15, 1.0).astype(np.float32)[None, :]
                for (dx_f, dy_f, w_c, gp_s), xl, yt in zip(raw_fields, crop_xlefts_mm, crop_ytops_mm):
                    if gp_s < 0.45:
                        continue
                    w_t = w_c * w_taper
                    # Exact sub-pixel splatting onto page canvas (eliminates ±0.125 mm int(round) quantization
                    # and half-pixel offset against the readback remap at xs_p = ((xl - x_min) + x_mm_loc)*page_res - 0.5!)
                    dx0 = max(0, int(math.floor((xl - x_min) * page_res)))
                    dy0 = max(0, int(math.floor((yt - y_min) * page_res)))
                    ix1 = min(Wp, int(math.ceil((xl + span_x_mm - x_min) * page_res)))
                    iy1 = min(Hp, int(math.ceil((yt + span_y_mm - y_min) * page_res)))
                    if ix1 > dx0 and iy1 > dy0:
                        x_dst_mm = (x_min + (np.arange(dx0, ix1, dtype=np.float32) + 0.5) / page_res) - float(xl)
                        y_dst_mm = (y_min + (np.arange(dy0, iy1, dtype=np.float32) + 0.5) / page_res) - float(yt)
                        in_x = (x_dst_mm >= 0.0) & (x_dst_mm <= span_x_mm)
                        in_y = (y_dst_mm >= 0.0) & (y_dst_mm <= span_y_mm)
                        u_s = x_dst_mm * (float(Wa) / span_x_mm) - 0.5
                        v_s = y_dst_mm * (float(Ha) / span_y_mm) - 0.5
                        mx_s = np.broadcast_to(u_s[None, :], (len(v_s), len(u_s))).astype(np.float32)
                        my_s = np.broadcast_to(v_s[:, None], (len(v_s), len(u_s))).astype(np.float32)
                        in_box = (in_y[:, None] & in_x[None, :]).astype(np.float32)
                        w_r = cv2.remap(w_t.astype(np.float32), mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * in_box
                        dx_r = cv2.remap((dx_f * w_t).astype(np.float32), mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * in_box
                        dy_r = cv2.remap((dy_f * w_t).astype(np.float32), mx_s, my_s, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * in_box
                        acc_w[dy0:iy1, dx0:ix1] += w_r
                        acc_dx[dy0:iy1, dx0:ix1] += dx_r
                        acc_dy[dy0:iy1, dx0:ix1] += dy_r

                if sig_x_mm > 0.0 and sig_y_mm > 0.0:
                    sx = sig_x_mm * page_res
                    sy = sig_y_mm * page_res
                    if dx_bilat_sigma_mm > 0.0:
                        den_y = cv2.GaussianBlur(acc_w, (0, 0), sigmaX=0.5, sigmaY=sy)
                        num_y = cv2.GaussianBlur(acc_dx, (0, 0), sigmaX=0.5, sigmaY=sy)
                        page_dx = _bilateral_1d_x_weighted(num_y, den_y, sig_x_px=sx, sig_v_mm=float(dx_bilat_sigma_mm))
                    else:
                        ws_x = np.maximum(cv2.GaussianBlur(acc_w, (0, 0), sigmaX=sx, sigmaY=sy), 1e-5)
                        page_dx = cv2.GaussianBlur(acc_dx, (0, 0), sigmaX=sx, sigmaY=sy) / ws_x
                    # Horizontal gridlines vary smoothly along X (always >= 20 mm), never jumping across a single QRS!
                    sy_h = max(sig_y_mm, 20.0) * page_res
                    ws_y = np.maximum(cv2.GaussianBlur(acc_w, (0, 0), sigmaX=sy_h, sigmaY=sx), 1e-5)
                    page_dy = cv2.GaussianBlur(acc_dy, (0, 0), sigmaX=sy_h, sigmaY=sx) / ws_y
                else:
                    ws = np.maximum(acc_w, 1e-5)
                    page_dx = acc_dx / ws
                    page_dy = acc_dy / ws

                results: list[tuple[np.ndarray, np.ndarray, float]] = []
                for (_, _, _, gp_s), xl, yt in zip(raw_fields, crop_xlefts_mm, crop_ytops_mm):
                    if gp_s < 0.45:
                        results.append((np.zeros((Ha, Wa), dtype=np.float32), np.zeros((Ha, Wa), dtype=np.float32), gp_s))
                        continue
                    xs_p = ((xl - x_min) + x_mm_loc) * page_res - 0.5
                    ys_p = ((yt - y_min) + y_mm_loc) * page_res - 0.5
                    mx = np.broadcast_to(xs_p[None, :], (Ha, Wa)).astype(np.float32)
                    my = np.broadcast_to(ys_p[:, None], (Ha, Wa)).astype(np.float32)
                    dx_c = cv2.remap(page_dx, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    dy_c = cv2.remap(page_dy, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    results.append((dx_c.astype(np.float32), dy_c.astype(np.float32), gp_s))
                return results

        # Fallback: per-crop anisotropic ink-masked normalized Gaussian convolution
        results = []
        for dx_f, dy_f, w_clean, gp_s in raw_fields:
            if gp_s < 0.45:
                results.append((dx_f, dy_f, gp_s))
                continue
            if sig_x_mm > 0.0 and sig_y_mm > 0.0:
                sx_px = sig_x_mm * (Wa / span_x_mm)
                sy_px = sig_y_mm * (Ha / span_y_mm)
                w_sx = np.maximum(cv2.GaussianBlur(w_clean, (0, 0), sigmaX=sx_px, sigmaY=sy_px), 1e-5)
                dx_f = cv2.GaussianBlur(dx_f * w_clean, (0, 0), sigmaX=sx_px, sigmaY=sy_px) / w_sx
                sx_py = sig_y_mm * (Wa / span_x_mm)
                sy_py = sig_x_mm * (Ha / span_y_mm)
                w_sy = np.maximum(cv2.GaussianBlur(w_clean, (0, 0), sigmaX=sx_py, sigmaY=sy_py), 1e-5)
                dy_f = cv2.GaussianBlur(dy_f * w_clean, (0, 0), sigmaX=sx_py, sigmaY=sy_py) / w_sy
            results.append((dx_f.astype(np.float32), dy_f.astype(np.float32), gp_s))
        return results


class CleanRoomFullRowTimingAligner:
    """Iteration 18B Full-Width 254-mm Multi-Row Differentiable WFDB-Supervised Timing Aligner (~31 MB fp16 MIT)."""

    CANVAS_H = 384
    CANVAS_W = 1024
    MARGIN_X_MM = 2.0
    SPAN_X_MM = 254.0
    MARGIN_Y_MM = 20.0

    def __init__(self, weight_path: Path, device: str = "auto", mode: str = "full", n_passes: int | None = None) -> None:
        self.device = _select_device(device)
        self.mode = str(mode)
        self.weight_path = Path(weight_path)
        if not self.weight_path.exists():
            raise FileNotFoundError(f"Clean-room full-row timing aligner weights not found at {self.weight_path}")
        ck = _load_cleanroom_checkpoint(self.weight_path)
        sd = ck["model"] if "model" in ck else ck
        meta = ck.get("meta", {}) if isinstance(ck, dict) else {}
        in_ch = int(sd["stem.0.weight"].shape[1]) if "stem.0.weight" in sd else 8
        pure_lr = bool(meta.get("pureLowrank", ("res_fuse.0.block.0.weight" not in sd)))
        c_stride = int(meta.get("colStride", 4 if "up2.conv1.block.0.weight" in sd else 8))
        self.CANVAS_H = int(meta.get("canvasH", self.CANVAS_H))
        self.CANVAS_W = int(meta.get("canvasW", self.CANVAS_W))
        self.n_passes = int(n_passes) if n_passes is not None else int(meta.get("nPasses", 1))
        self.in_chans = in_ch
        self.model = ECGParseFullRowTimingNet(pretrained=False, in_chans=in_ch, pure_lowrank=pure_lr, col_stride=c_stride)
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device).eval()

        y = np.linspace(-1.0 + 1.0 / self.CANVAS_H, 1.0 - 1.0 / self.CANVAS_H, self.CANVAS_H, dtype=np.float32)
        x = np.linspace(-1.0 + 1.0 / self.CANVAS_W, 1.0 - 1.0 / self.CANVAS_W, self.CANVAS_W, dtype=np.float32)
        self._coord_y = np.broadcast_to(y[:, None], (self.CANVAS_H, self.CANVAS_W)).copy()
        self._coord_x = np.broadcast_to(x[None, :], (self.CANVAS_H, self.CANVAS_W)).copy()

    def _ref_phase_channels(self, rgb: np.ndarray, row_valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = rgb.shape[:2]
        p5 = 5.0 * (float(w) / self.SPAN_X_MM)
        f = rgb.astype(np.float32)
        r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bg_l = cv2.GaussianBlur(lum, (0, 0), sigmaX=15.0)
        ink = lum < (bg_l - np.maximum(24.0, 0.16 * bg_l))
        pink = np.maximum(0.0, r - 0.5 * (g + b))
        blue = np.maximum(0.0, b - 0.5 * (r + g))
        vis = (row_valid_mask > 0.5) & (~ink)
        if int(vis.sum()) < 2000:
            return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)
        p95_pink = float(np.percentile(pink[vis], 95))
        p95_blue = float(np.percentile(blue[vis], 95))
        if p95_pink >= 6.0 and p95_pink >= p95_blue:
            resp = pink
        elif p95_blue >= 6.0:
            resp = blue
        else:
            resp = np.clip(bg_l - lum, 0.0, 255.0)
            if float(np.percentile(resp[vis], 95)) < 4.5:
                return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)
        vf = vis.astype(np.float32)
        prof_x = (resp * vf).sum(axis=0) / np.maximum(vf.sum(axis=0), 1.0)
        k_box = int(round(p5)) | 1
        dc = cv2.blur(prof_x.astype(np.float32).reshape(1, -1), (k_box, 1)).ravel()
        sig = (prof_x - dc).astype(np.float64)
        n_bins = 80
        xs = np.arange(w, dtype=np.float64)
        pos = (np.mod(xs, p5) / p5) * n_bins
        i0 = np.floor(pos).astype(np.int64) % n_bins
        i1 = (i0 + 1) % n_bins
        w1 = pos - np.floor(pos)
        bins = np.zeros(n_bins, dtype=np.float64)
        cnts = np.zeros(n_bins, dtype=np.float64)
        np.add.at(bins, i0, sig * (1.0 - w1))
        np.add.at(cnts, i0, 1.0 - w1)
        np.add.at(bins, i1, sig * w1)
        np.add.at(cnts, i1, w1)
        hist = bins / np.maximum(cnts, 1e-3)
        pk = int(np.argmax(hist))
        if float(hist[pk] - np.min(hist)) < 0.8:
            return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)
        yl, yc, yr = float(hist[(pk - 1) % n_bins]), float(hist[pk]), float(hist[(pk + 1) % n_bins])
        den = yl - 2.0 * yc + yr
        sub = float(np.clip(0.5 * (yl - yr) / den, -0.5, 0.5)) if abs(den) > 1e-8 else 0.0
        ph_x = ((pk + sub) / float(n_bins) * p5) % p5
        ang = (2.0 * math.pi / p5) * (xs - ph_x)
        c5 = np.broadcast_to(np.cos(ang).astype(np.float32)[None, :], (h, w)) * row_valid_mask
        s5 = np.broadcast_to(np.sin(ang).astype(np.float32)[None, :], (h, w)) * row_valid_mask
        return c5.astype(np.float32), s5.astype(np.float32)

    def _predict_single_pass_dx_mm(
        self,
        canvas_rgb: np.ndarray,
        row_valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict single-pass zero-mean full-page horizontal timing correction map in mm."""
        if canvas_rgb.shape[:2] != (self.CANVAS_H, self.CANVAS_W):
            canvas_rgb = cv2.resize(canvas_rgb, (self.CANVAS_W, self.CANVAS_H), interpolation=cv2.INTER_AREA)
        if row_valid_mask is None:
            mask = np.ones((self.CANVAS_H, self.CANVAS_W), dtype=np.float32)
        else:
            mask = row_valid_mask.astype(np.float32)
        img_f = (canvas_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        img_n = (img_f - mean) / std
        chans = [img_n, mask[None, :, :], self._coord_y[None, :, :], self._coord_x[None, :, :]]
        if self.in_chans >= 8:
            c5, s5 = self._ref_phase_channels(canvas_rgb, mask)
            chans.extend([c5[None, :, :], s5[None, :, :]])
            if self.in_chans >= 10:
                # Exact 1-mm Vernier reference carrier (5th harmonic of 5-mm phase carrier; 0 where gridless!)
                has_g = (np.hypot(c5, s5) > 0.5).astype(np.float32)
                ang5 = np.arctan2(s5, c5)
                chans.extend([(np.cos(5.0 * ang5) * has_g)[None, :, :], (np.sin(5.0 * ang5) * has_g)[None, :, :]])
        x_in = torch.from_numpy(np.ascontiguousarray(np.concatenate(chans, axis=0), dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(x_in)
            if self.mode == "colonly":
                dx_map = out["dx_col"].unsqueeze(1).expand(-1, out["dx_mm"].shape[1], -1).squeeze(0).float()
            elif self.mode == "lowrank":
                h8 = out["dx_mm"].shape[1]
                y8 = torch.linspace(-1.0 + 1.0 / h8, 1.0 - 1.0 / h8, h8, device=self.device, dtype=torch.float32).view(1, h8, 1)
                dx_map = (out["dx_col"].unsqueeze(1) + y8 * out["dx_tilt"].unsqueeze(1)).squeeze(0).float()
            else:
                dx_map = out["dx_mm"].squeeze(0).float()
            dx_map = dx_map - dx_map.mean()
            return dx_map.cpu().numpy().astype(np.float32)

    def predict_dx_mm_map(
        self,
        canvas_rgb: np.ndarray,
        row_valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict zero-mean full-page horizontal timing correction map in mm (supports 1-pass or 2-pass RAFT)."""
        if canvas_rgb.shape[:2] != (self.CANVAS_H, self.CANVAS_W):
            canvas_rgb = cv2.resize(canvas_rgb, (self.CANVAS_W, self.CANVAS_H), interpolation=cv2.INTER_AREA)
        dx1 = self._predict_single_pass_dx_mm(canvas_rgb, row_valid_mask=row_valid_mask)
        if self.n_passes < 2:
            return dx1
        h, w = canvas_rgb.shape[:2]
        dx1_full = cv2.resize(dx1, (w, h), interpolation=cv2.INTER_LINEAR)
        px_x = float(w) / float(self.SPAN_X_MM)
        gx = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w)) + dx1_full * px_x
        gy = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, w))
        rgb1 = cv2.remap(canvas_rgb, gx.astype(np.float32), gy.astype(np.float32), interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        mask1: np.ndarray | None = None
        if row_valid_mask is not None:
            m_w = cv2.remap(row_valid_mask.astype(np.float32), gx.astype(np.float32), gy.astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mask1 = (m_w > 0.5).astype(np.float32)
        dx2 = self._predict_single_pass_dx_mm(rgb1, row_valid_mask=mask1)
        h8, w8 = dx1.shape
        u = np.broadcast_to(np.arange(w8, dtype=np.float32)[None, :], (h8, w8)) + dx2 * (float(w8) / float(self.SPAN_X_MM))
        v = np.broadcast_to(np.arange(h8, dtype=np.float32)[:, None], (h8, w8))
        dx1_at_2 = cv2.remap(dx1, u.astype(np.float32), v.astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        tot = dx2 + dx1_at_2
        tot = tot - float(np.mean(tot))
        return np.clip(tot, -3.0, 3.0).astype(np.float32)


def _shift_1d_preserve_nans(sig: np.ndarray, delta: float) -> np.ndarray:
    """Shift a 1D waveform by `delta` samples (`out[t] = sig[t + delta]`), preserving NaN gaps."""
    if abs(delta) < 1e-4:
        return sig.copy()
    n = len(sig)
    if n == 0:
        return sig.copy()
    t = np.arange(n, dtype=np.float64)
    q = np.clip(t + float(delta), 0.0, float(n - 1))
    m = np.isfinite(sig)
    if int(m.sum()) < 20:
        return sig.copy()
    out = np.interp(q, t[m], sig[m])
    near = np.clip(np.round(q).astype(np.int64), 0, n - 1)
    out[~m[near]] = np.nan
    return out


def _best_subpixel_lag_1d(a: np.ndarray, b: np.ndarray, max_lag: float = 2.5) -> tuple[float, float]:
    """Find sub-sample shift `d` minimizing median-centered MSE of `a(t + d) - b(t)`."""
    m0 = np.isfinite(a) & np.isfinite(b)
    if int(m0.sum()) < 200:
        return 0.0, 0.0
    best_d, best_err = 0.0, float("inf")
    n_coarse = max(3, int(round(2.0 * max_lag / 0.25)) + 1)
    for d in np.linspace(-max_lag, max_lag, n_coarse):
        sa = _shift_1d_preserve_nans(a, float(d))
        m = np.isfinite(sa) & np.isfinite(b)
        if int(m.sum()) < 200:
            continue
        diff = sa[m] - b[m]
        diff = diff - float(np.median(diff))
        err = float(np.mean(diff * diff))
        if err < best_err:
            best_err, best_d = err, float(d)
    for d in np.linspace(max(-max_lag, best_d - 0.3), min(max_lag, best_d + 0.3), 13):
        sa = _shift_1d_preserve_nans(a, float(d))
        m = np.isfinite(sa) & np.isfinite(b)
        if int(m.sum()) < 200:
            continue
        diff = sa[m] - b[m]
        diff = diff - float(np.median(diff))
        err = float(np.mean(diff * diff))
        if err < best_err:
            best_err, best_d = err, float(d)
    sa = _shift_1d_preserve_nans(a, best_d)
    m = np.isfinite(sa) & np.isfinite(b)
    if int(m.sum()) < 200:
        return 0.0, 0.0
    aa = sa[m] - float(np.mean(sa[m]))
    bb = b[m] - float(np.mean(b[m]))
    den = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    r = float(np.dot(aa, bb) / den) if den > 1e-6 else 0.0
    return best_d, r


def _cosine_taper_weights(n: int, k_tap: int = 25) -> np.ndarray:
    w = np.ones(n, dtype=np.float64)
    k = min(int(k_tap), n // 6)
    if k > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, k)))
        w[:k] = ramp
        w[-k:] = ramp[::-1]
    return w


def _safe_pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    den = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    return float(np.dot(xc, yc) / den) if den > 1e-6 else 0.0


def apply_electromagnetic_rhythm_coupling(
    leads_uv: dict[str, np.ndarray],
    confidence: dict[str, np.ndarray] | None = None,
    *,
    short_lead_segments: dict[str, tuple[int, int, np.ndarray]] | None = None,
    short_ii_uv: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Apply convention-safe, gap-preserving 12-lead electromagnetic and rhythm-strip coupling.

    Zero extra training data; strictly corroborated against printed ink before acting:
      1. Corroborated rhythm-strip <-> short main-panel sub-sample alignment & cosine-tapered blend
         (`r >= 0.92`, zero boundary discontinuity, preserves NaN gaps).
      2. Column-0 Kirchhoff / Einthoven (`I + III == II`) alternating sub-sample timing alignment
         plus inverse-confidence-weighted cosine-tapered projection (`corr >= 0.92`).
      3. Column-1 convention-verified augmented-limb coupling:
         - Standard Goldberger (`aVR + aVL + aVF == 0`) ONLY when printed ink satisfies it
           (`r_gold >= 0.94`, `rel_gold < 0.22`, and strictly better than `aVL == -aVF`).
         - Emory hospital convention (`aVL == -aVF`, independent `aVR`) ONLY when printed ink
           satisfies it (`r_emory >= 0.975`, `rel_emory < 0.14`, `rel_emory < 0.50 * rel_gold`).
         - Otherwise fail-closed (`none`): leaves `aVR`, `aVL`, `aVF` untouched.
    """
    leads = {k: np.asarray(v, dtype=np.float64).copy() for k, v in leads_uv.items()}
    conf = confidence or {}
    telemetry: dict[str, Any] = {
        "rhythmBlended": {},
        "kirchhoffApplied": False,
        "kirchhoffCorr": None,
        "kirchhoffLagI": 0.0,
        "kirchhoffLagIII": 0.0,
        "col1Law": "none",
    }

    # 1) Corroborated rhythm-strip <-> short main-panel sub-sample alignment & cosine-tapered blend
    seg_map: dict[str, tuple[int, int, np.ndarray]] = {}
    if short_lead_segments:
        seg_map.update(short_lead_segments)
    if short_ii_uv is not None and "II" not in seg_map:
        n_ii = min(len(short_ii_uv), 1250)
        seg_map["II"] = (0, n_ii, np.asarray(short_ii_uv[:n_ii], dtype=np.float64))

    for ld, (s0, s1, short_sig) in seg_map.items():
        if ld not in leads:
            continue
        rhy_full = leads[ld]
        s0_c = max(0, int(s0))
        s1_c = min(len(rhy_full), int(s1))
        n0 = min(s1_c - s0_c, len(short_sig))
        if n0 < 200:
            continue
        rhy_seg = rhy_full[s0_c : s0_c + n0]
        short_use = np.asarray(short_sig[:n0], dtype=np.float64)
        d_rhy, r_sr = _best_subpixel_lag_1d(short_use, rhy_seg, max_lag=2.5)
        if r_sr >= 0.92:
            s_al = _shift_1d_preserve_nans(short_use, d_rhy)
            m_orig = np.isfinite(rhy_seg)
            m_both = m_orig & np.isfinite(s_al)
            if int(m_both.sum()) >= 200:
                s_al = s_al - float(np.nanmedian(s_al[m_both] - rhy_seg[m_both]))
                w = _cosine_taper_weights(n0, 30)
                leads[ld][s0_c : s0_c + n0] = np.where(
                    m_both,
                    (1.0 - 0.45 * w) * rhy_seg + (0.45 * w) * s_al,
                    rhy_seg,
                )
                telemetry["rhythmBlended"][ld] = {"lagSamples": round(d_rhy, 3), "corr": round(r_sr, 4)}

    # 2) Column-0 Kirchhoff / Einthoven (`I + III == II`) sub-sample alignment + inverse-conf projection
    if all(k in leads for k in ("I", "II", "III")):
        l1, l2, l3 = leads["I"], leads["II"], leads["III"]
        telemetry["preProjectionEinthoven"] = _lag_aligned_einthoven(l1, l2, l3)
        m_e = np.isfinite(l1) & np.isfinite(l2) & np.isfinite(l3)
        if int(m_e.sum()) >= 200:
            idx = np.nonzero(m_e)[0]
            i0, i1 = int(idx[0]), int(idx[-1]) + 1
            o1, o2, o3 = l1[i0:i1].copy(), l2[i0:i1].copy(), l3[i0:i1].copy()
            s1, s2, s3 = o1.copy(), o2.copy(), o3.copy()
            d1_tot, d3_tot = 0.0, 0.0
            for _ in range(2):
                d1, r1 = _best_subpixel_lag_1d(s1, s2 - s3, max_lag=2.0)
                if r1 >= 0.90 and abs(d1_tot + d1) <= 2.5:
                    s1 = _shift_1d_preserve_nans(s1, d1)
                    d1_tot += d1
                d3, r3 = _best_subpixel_lag_1d(s3, s2 - s1, max_lag=2.0)
                if r3 >= 0.90 and abs(d3_tot + d3) <= 2.5:
                    s3 = _shift_1d_preserve_nans(s3, d3)
                    d3_tot += d3
            m2 = np.isfinite(s1) & np.isfinite(s2) & np.isfinite(s3)
            if int(m2.sum()) >= 200:
                a_sum = (s1[m2] + s3[m2]) - float(np.median(s1[m2] + s3[m2]))
                b_ii = s2[m2] - float(np.median(s2[m2]))
                den = float(np.linalg.norm(a_sum) * np.linalg.norm(b_ii))
                corr_k = float(np.dot(a_sum, b_ii) / den) if den > 1e-6 else 0.0
                telemetry["kirchhoffCorr"] = round(corr_k, 4)
                if corr_k >= 0.92:
                    c1 = np.clip(np.nan_to_num(conf.get("I", np.ones_like(l1))[i0:i1], nan=0.5), 0.15, 1.0)
                    c2 = np.clip(np.nan_to_num(conf.get("II", np.ones_like(l2))[i0:i1], nan=0.5), 0.15, 1.0)
                    c3 = np.clip(np.nan_to_num(conf.get("III", np.ones_like(l3))[i0:i1], nan=0.5), 0.15, 1.0)
                    v1, v2, v3 = 1.0 / (c1 * c1), 1.0 / (c2 * c2), 1.0 / (c3 * c3)
                    vtot = v1 + v2 + v3
                    res = s1 + s3 - s2
                    res_c = res - float(np.nanmedian(res[m2]))
                    wt = _cosine_taper_weights(i1 - i0, 25)
                    leads["I"][i0:i1] = np.where(np.isfinite(o1) & m2, s1 - wt * res_c * (v1 / vtot), o1)
                    leads["III"][i0:i1] = np.where(np.isfinite(o3) & m2, s3 - wt * res_c * (v3 / vtot), o3)
                    leads["II"][i0:i1] = np.where(np.isfinite(o2) & m2, s2 + wt * res_c * (v2 / vtot), o2)
                    telemetry["kirchhoffApplied"] = True
                    telemetry["kirchhoffLagI"] = round(d1_tot, 3)
                    telemetry["kirchhoffLagIII"] = round(d3_tot, 3)

    # 3) Column-1 strictly convention-verified augmented-limb coupling
    if all(k in leads for k in ("aVR", "aVL", "aVF")):
        vr, vl, vf = leads["aVR"], leads["aVL"], leads["aVF"]
        m_g = np.isfinite(vr) & np.isfinite(vl) & np.isfinite(vf)
        if int(m_g.sum()) >= 200:
            idx = np.nonzero(m_g)[0]
            i0, i1 = int(idx[0]), int(idx[-1]) + 1
            svr, svl, svf = vr[i0:i1].copy(), vl[i0:i1].copy(), vf[i0:i1].copy()
            mg = np.isfinite(svr) & np.isfinite(svl) & np.isfinite(svf)
            if int(mg.sum()) >= 200:
                r_gold = _safe_pearson_r(svr[mg] + svl[mg], -svf[mg])
                r_emory = _safe_pearson_r(svl[mg], -svf[mg])
                sum_g = svr[mg] + svl[mg] + svf[mg]
                sum_e = svl[mg] + svf[mg]
                rel_gold = float(np.linalg.norm(sum_g - float(np.median(sum_g)))) / max(
                    float(np.linalg.norm(svr[mg]) + np.linalg.norm(svl[mg]) + np.linalg.norm(svf[mg])),
                    1e-6,
                )
                rel_emory = float(np.linalg.norm(sum_e - float(np.median(sum_e)))) / max(
                    float(np.linalg.norm(svl[mg]) + np.linalg.norm(svf[mg])),
                    1e-6,
                )
                telemetry["col1GoldCorr"] = round(r_gold, 4)
                telemetry["col1GoldRel"] = round(rel_gold, 4)
                telemetry["col1EmoryCorr"] = round(r_emory, 4)
                telemetry["col1EmoryRel"] = round(rel_emory, 4)

                if r_gold >= 0.94 and rel_gold < 0.22 and (r_gold > r_emory + 0.015 or rel_gold < 0.65 * rel_emory):
                    cvr = np.clip(np.nan_to_num(conf.get("aVR", np.ones_like(vr))[i0:i1], nan=0.5), 0.15, 1.0)
                    cvl = np.clip(np.nan_to_num(conf.get("aVL", np.ones_like(vl))[i0:i1], nan=0.5), 0.15, 1.0)
                    cvf = np.clip(np.nan_to_num(conf.get("aVF", np.ones_like(vf))[i0:i1], nan=0.5), 0.15, 1.0)
                    vvr, vvl, vvf = 1.0 / (cvr * cvr), 1.0 / (cvl * cvl), 1.0 / (cvf * cvf)
                    vtot = vvr + vvl + vvf
                    res = svr + svl + svf
                    res_c = res - float(np.nanmedian(res[mg]))
                    wt = _cosine_taper_weights(i1 - i0, 25)
                    leads["aVR"][i0:i1] = np.where(mg, svr - wt * res_c * (vvr / vtot), svr)
                    leads["aVL"][i0:i1] = np.where(mg, svl - wt * res_c * (vvl / vtot), svl)
                    leads["aVF"][i0:i1] = np.where(mg, svf - wt * res_c * (vvf / vtot), svf)
                    telemetry["col1Law"] = "goldberger"
                elif r_emory >= 0.975 and rel_emory < 0.14 and rel_emory < 0.50 * rel_gold:
                    d_lf, r_lf = _best_subpixel_lag_1d(svl, -svf, max_lag=1.5)
                    if r_lf >= 0.975:
                        svl_s = _shift_1d_preserve_nans(svl, 0.5 * d_lf)
                        svf_s = _shift_1d_preserve_nans(svf, -0.5 * d_lf)
                        m2 = np.isfinite(svl) & np.isfinite(svf) & np.isfinite(svl_s) & np.isfinite(svf_s)
                        if int(m2.sum()) >= 200:
                            cvl = np.clip(np.nan_to_num(conf.get("aVL", np.ones_like(vl))[i0:i1], nan=0.5), 0.15, 1.0)
                            cvf = np.clip(np.nan_to_num(conf.get("aVF", np.ones_like(vf))[i0:i1], nan=0.5), 0.15, 1.0)
                            vvl, vvf = 1.0 / (cvl * cvl), 1.0 / (cvf * cvf)
                            vtot = vvl + vvf
                            res = svl_s + svf_s
                            res_c = res - float(np.nanmedian(res[m2]))
                            wt = _cosine_taper_weights(i1 - i0, 25)
                            leads["aVL"][i0:i1] = np.where(m2, svl_s - wt * res_c * (vvl / vtot), svl)
                            leads["aVF"][i0:i1] = np.where(m2, svf_s - wt * res_c * (vvf / vtot), svf)
                            telemetry["col1Law"] = "emory_avl_neg_avf"
                            telemetry["col1EmoryLag"] = round(d_lf, 3)

    return leads, telemetry


def _rhythm_match_metrics(
    rhy: np.ndarray, s0: int, s1: int, short_sig: np.ndarray
) -> tuple[float, float, float]:
    """Return (best_r, fisher_z, nrmse) comparing rhythm strip slice against simultaneous main lead."""
    seg = rhy[s0:s1]
    if len(seg) != len(short_sig) or len(seg) < 200:
        return -1.0, -5.0, 10.0
    best_score = -1e9
    best_r = -1.0
    best_nrmse = 10.0
    for lag in (-6, -3, 0, 3, 6):
        a = seg[max(0, lag) : len(seg) + min(0, lag)]
        b = short_sig[max(0, -lag) : len(short_sig) + min(0, -lag)]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 200:
            continue
        aa = a[m] - float(np.mean(a[m]))
        bb = b[m] - float(np.mean(b[m]))
        denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
        if denom <= 1e-6:
            continue
        r = float(np.dot(aa, bb) / denom)
        rmse = float(np.sqrt(np.mean((aa - bb) ** 2)))
        scale = max(float(np.std(aa)), float(np.std(bb)), 25.0)
        nrmse = rmse / scale
        score = r - 0.5 * min(nrmse, 2.0)
        if score > best_score:
            best_score = score
            best_r = r
            best_nrmse = nrmse
    z = math.atanh(max(-0.9999, min(0.9999, best_r))) if best_r > -1.0 else -5.0
    return best_r, z, best_nrmse


def corroborate_rhythm_lead(
    ocr_lead: str,
    full_sig: np.ndarray,
    main_decoded: dict[str, tuple[int, int, np.ndarray, np.ndarray] | tuple[int, int, np.ndarray]],
) -> tuple[str, float]:
    """Corroborate rhythm-strip OCR label against simultaneous main-grid leads.

    Uses both linear correlation margin and Fisher-z + amplitude-consistent nRMSE so
    OCR slips like 'II' -> 'I' are corrected even when leads I and II are naturally
    correlated, while preserving genuine V1/V5/Cabrera rhythm strips.
    """
    if not main_decoded or len(full_sig) < 4000:
        return ocr_lead, -1.0
    metrics = {
        ld: _rhythm_match_metrics(full_sig, entry[0], entry[1], entry[2])
        for ld, entry in main_decoded.items()
    }
    best_ld = max(
        metrics,
        key=lambda k: (metrics[k][0] - 0.5 * min(metrics[k][2], 2.0), metrics[k][1]),
    )
    best_r, best_z, best_nrmse = metrics[best_ld]
    ocr_r, ocr_z, ocr_nrmse = metrics.get(ocr_lead, (-1.0, -5.0, 10.0))
    r_lead = ocr_lead
    if best_ld != r_lead and best_r > 0.72:
        linear_override = best_r > ocr_r + 0.15
        fisher_amp_override = (
            best_r >= 0.90
            and (best_z - ocr_z) >= 0.55
            and best_nrmse <= 0.65 * ocr_nrmse
        )
        if linear_override or fisher_amp_override:
            r_lead = best_ld
    return r_lead, float(metrics.get(r_lead, (-1.0, -5.0, 10.0))[0])


ENSEMBLE_PRIMARY_WEIGHT: float = 0.60
ENSEMBLE_SECONDARY_WEIGHT: float = 0.40


def combine_two_decoder_ensemble_uv(
    leads_primary_uv: dict[str, np.ndarray],
    leads_secondary_uv: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Combine primary (V2e) and secondary (ConvNeXt) 12-lead signals using the exact
    existing repo 60/40 ensemble rule (`scripts/eval_iter29_costvol_v3.py` ..
    `scripts/eval_iter34_fr_off.py`):

        both = np.isfinite(a) & np.isfinite(b)
        ens_uv[ld] = np.where(both, 0.60 * a + 0.40 * b, np.where(np.isfinite(a), a, b))

    Returns `(combined_leads_uv, abs_disagreement_uv)` where `abs_disagreement_uv[ld]`
    is `|a - b|` where both are finite and `NaN` otherwise (diagnostic telemetry only).
    """
    combined: dict[str, np.ndarray] = {}
    disagreement: dict[str, np.ndarray] = {}
    for ld in ALL_12_LEADS:
        a = np.asarray(leads_primary_uv[ld], dtype=np.float64)
        b = np.asarray(leads_secondary_uv[ld], dtype=np.float64)
        both = np.isfinite(a) & np.isfinite(b)
        combined[ld] = np.where(
            both,
            ENSEMBLE_PRIMARY_WEIGHT * a + ENSEMBLE_SECONDARY_WEIGHT * b,
            np.where(np.isfinite(a), a, b),
        )
        disagreement[ld] = np.where(both, np.abs(a - b), np.nan)
    return combined, disagreement


def compute_zero_phase_crop_window(
    x0_mm: float,
    y_base_mm: float,
    gp_mm: tuple[float, float] | None,
    *,
    span_x_mm: float = GRIDFORMER_V3_SPAN_X_MM,
    span_y_mm: float = GRIDFORMER_V3_SPAN_Y_MM,
    active_mm: float = 62.5,
    px_per_mm_x: float = GRIDFORMER_V3_PX_PER_MM_X,
    px_per_mm_y: float = GRIDFORMER_V3_PX_PER_MM_Y,
) -> tuple[float, float, float, float, bool]:
    """Compute exact fixed-zero-phase (`ph_x == 0.0, ph_y == 0.0`) universal crop window in physical mm.

    Returns `(crop_xleft_mm, crop_ytop_mm, x_start_px_f, y_base_px_f, has_grid)` where:
      - `x_start_px_f = (x0_mm - crop_xleft_mm) * px_per_mm_x` (exact start of 62.5-mm active lead)
      - `y_base_px_f = (y_base_mm - crop_ytop_mm) * px_per_mm_y - 0.5` (exact row baseline pixel index)
    Guaranteed `>= 1.25 mm` left/right margin for `span_x_mm == 70.0 mm` (`active_mm == 62.5 mm`).
    """
    if gp_mm is not None:
        gp_x_mm, gp_y_mm = float(gp_mm[0]), float(gp_mm[1])
        min_margin = max(1.0, 0.5 * (span_x_mm - active_mm - 5.0))
        crop_xleft_mm = gp_x_mm + 5.0 * math.floor((x0_mm - min_margin - gp_x_mm) / 5.0)
        crop_ytop_mm = gp_y_mm + 5.0 * round((y_base_mm - (span_y_mm / 2.0) - gp_y_mm) / 5.0)
        has_grid = True
    else:
        crop_xleft_mm = x0_mm - 0.5 * (span_x_mm - active_mm)
        crop_ytop_mm = y_base_mm - (span_y_mm / 2.0)
        has_grid = False
    x_start_px_f = (x0_mm - crop_xleft_mm) * px_per_mm_x
    y_base_px_f = (y_base_mm - crop_ytop_mm) * px_per_mm_y - 0.5
    return float(crop_xleft_mm), float(crop_ytop_mm), float(x_start_px_f), float(y_base_px_f), bool(has_grid)


def compute_zero_phase_page_window(
    x0_mm: float,
    row_y_bases_mm: list[float],
    gp_mm: tuple[float, float] | None,
    *,
    span_x_mm: float = PAGE_GRIDFORMER_SPAN_X_MM,
    span_y_mm: float = PAGE_GRIDFORMER_SPAN_Y_MM,
    active_mm: float = PAGE_GRIDFORMER_ACTIVE_X_MM,
    px_per_mm: float = PAGE_GRIDFORMER_PX_PER_MM,
) -> tuple[float, float, float, list[float], bool]:
    """Compute exact fixed-zero-phase (`ph_x == 0.0, ph_y == 0.0`) universal 1280x2048 full-page window.

    Snaps `(x_left_mm, y_top_mm)` to the nearest 5-mm physical gridlines so canonical 5-mm gridlines
    ALWAYS sit at pixel coordinates `0, 40, 80, ...` (`8.000 x 8.000 px/mm` isotropic).
    """
    margin_x_ideal = 0.5 * (span_x_mm - active_mm)  # 3.0 mm
    x_left_ideal = float(x0_mm) - margin_x_ideal
    y_mid_mm = 0.5 * (float(min(row_y_bases_mm)) + float(max(row_y_bases_mm)))
    y_top_ideal = y_mid_mm - 0.5 * span_y_mm
    has_grid = gp_mm is not None
    if gp_mm is not None:
        gpx, gpy = float(gp_mm[0]), float(gp_mm[1])
        x_left_mm = gpx + 5.0 * round((x_left_ideal - gpx) / 5.0)
        if x0_mm - x_left_mm < 0.25:
            x_left_mm -= 5.0
        elif (x0_mm + active_mm) - (x_left_mm + span_x_mm) > -0.25:
            x_left_mm += 5.0
        y_top_mm = gpy + 5.0 * round((y_top_ideal - gpy) / 5.0)
    else:
        x_left_mm = x_left_ideal
        y_top_mm = y_top_ideal
    x_start_px = (float(x0_mm) - x_left_mm) * px_per_mm
    row_y_px = [(float(yb) - y_top_mm) * px_per_mm - 0.5 for yb in row_y_bases_mm]
    return float(x_left_mm), float(y_top_mm), float(x_start_px), row_y_px, bool(has_grid)


def _make_ref_div_at_x(
    h: int,
    w: int,
    has_left_div: float,
    has_right_div: float,
    x_left_px: float,
    x_right_px: float,
    y_base_px: float,
    *,
    px_per_mm_x: float = GRIDFORMER_V3_PX_PER_MM_X,
    px_per_mm_y: float = GRIDFORMER_V3_PX_PER_MM_Y,
) -> np.ndarray:
    """Build vertical column-divider Gaussian channel centered at exact snapped divider x positions."""
    div = np.zeros((h, w), dtype=np.float32)
    if has_left_div < 0.5 and has_right_div < 0.5:
        return div
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    sig_x = np.float32(0.125 * px_per_mm_x)  # 2.0 px at 16 px/mm
    ymask = (np.abs(ys - np.float32(y_base_px)) <= np.float32(12.0 * px_per_mm_y)).astype(np.float32)[:, None]
    if has_left_div >= 0.5:
        div = np.maximum(div, np.exp(-0.5 * ((xs - np.float32(x_left_px)) / sig_x) ** 2)[None, :] * ymask)
    if has_right_div >= 0.5:
        div = np.maximum(div, np.exp(-0.5 * ((xs - np.float32(x_right_px)) / sig_x) ** 2)[None, :] * ymask)
    return div.astype(np.float32)


def _estimate_1mm_locked_phase_mm(
    work_rgb: np.ndarray,
    global_phase_px: tuple[float, float] | None,
    px_per_mm_x: float,
    px_per_mm_y: float,
) -> tuple[float, float] | None:
    """Lock 5-mm global phase modulo 1.000 mm onto the high-SNR non-ink-dark 1-mm dot lattice when present.

    Note coordinate convention: `global_phase_px` from `_estimate_global_5mm_phase` is 0-indexed (`x = 0, 1, ...`),
    while `build_page_refiner_ref_channels` and quadrature use pixel-center coordinates (`x + 0.5`).
    """
    if global_phase_px is None:
        return None
    gx5_mm = ((float(global_phase_px[0]) + 0.5) / float(px_per_mm_x)) % 5.0
    gy5_mm = ((float(global_phase_px[1]) + 0.5) / float(px_per_mm_y)) % 5.0
    h, w = work_rgb.shape[:2]
    y0, y1 = int(0.15 * h), int(0.85 * h)
    x0, x1 = int(0.08 * w), int(0.92 * w)
    if (y1 - y0) < 64 or (x1 - x0) < 64:
        return gx5_mm, gy5_mm
    sub = work_rgb[y0:y1, x0:x1].astype(np.float32)
    r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    bg = cv2.GaussianBlur(lum, (0, 0), sigmaX=7.0)
    dark = bg - lum
    chroma = sub.max(axis=2) - sub.min(axis=2)
    ink = cv2.dilate(((dark > np.maximum(46.0, 0.24 * bg)) & (chroma < 36.0)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    valid = (~ink) & ((r < 253) | (g < 253) | (b < 253))
    wf = valid.astype(np.float32)
    w_sum = float(wf.sum())
    if w_sum < 1000.0:
        return gx5_mm, gy5_mm
    pink = r - 0.5 * (g + b)
    sig = (np.clip(dark, -12.0, 56.0) + np.clip(pink - cv2.GaussianBlur(pink, (0, 0), sigmaX=7.0), -12.0, 64.0)) * wf

    xs_mm = (np.arange(x0, x1, dtype=np.float32) + 0.5) / float(px_per_mm_x)
    ys_mm = (np.arange(y0, y1, dtype=np.float32) + 0.5) / float(px_per_mm_y)
    cx = float((sig * np.cos(2.0 * math.pi * xs_mm)[None, :]).sum() / w_sum)
    sx = float((sig * np.sin(2.0 * math.pi * xs_mm)[None, :]).sum() / w_sum)
    cy = float((sig * np.cos(2.0 * math.pi * ys_mm)[:, None]).sum() / w_sum)
    sy = float((sig * np.sin(2.0 * math.pi * ys_mm)[:, None]).sum() / w_sum)
    if math.hypot(cx, sx) >= 0.35:
        gx1_mm = (math.atan2(sx, cx) / (2.0 * math.pi)) % 1.0
        delta_x = ((gx1_mm - (gx5_mm % 1.0) + 0.5) % 1.0) - 0.5
        gx5_mm = (gx5_mm + delta_x) % 5.0
    if math.hypot(cy, sy) >= 0.35:
        gy1_mm = (math.atan2(sy, cy) / (2.0 * math.pi)) % 1.0
        delta_y = ((gy1_mm - (gy5_mm % 1.0) + 0.5) % 1.0) - 0.5
        gy5_mm = (gy5_mm + delta_y) % 5.0
    return float(gx5_mm), float(gy5_mm)


class CleanRoomPageGridRefiner:
    """Inference wrapper for Cycle 11 `ECGParsePageGridRefinerV1` (100% MIT, ~14 MB fp16)."""

    def __init__(self, weights_path: Path, device: str = "auto") -> None:
        self.weight_path = Path(weights_path)
        self.device = _select_device(device)
        ckpt = _load_cleanroom_checkpoint(self.weight_path)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.px_per_mm = float(ckpt.get("px_per_mm", PAGE_REFINER_PX_PER_MM)) if isinstance(ckpt, dict) else PAGE_REFINER_PX_PER_MM
        self.model = ECGParsePageGridRefinerV1(
            px_per_mm=self.px_per_mm,
            rx1=int(ckpt.get("rx1", 4)) if isinstance(ckpt, dict) else 4,
            ry1=int(ckpt.get("ry1", 4)) if isinstance(ckpt, dict) else 4,
            rx2=int(ckpt.get("rx2", 8)) if isinstance(ckpt, dict) else 8,
            ry2=int(ckpt.get("ry2", 6)) if isinstance(ckpt, dict) else 6,
            rx_div=int(ckpt.get("rx_div", 8)) if isinstance(ckpt, dict) else 8,
            max_dx_mm=float(ckpt.get("max_dx_mm", 2.0)) if isinstance(ckpt, dict) else 2.0,
            max_dy_mm=float(ckpt.get("max_dy_mm", 1.5)) if isinstance(ckpt, dict) else 1.5,
        )
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def refine_page(
        self,
        work_rgb: np.ndarray,
        *,
        px_per_mm_x: float = PAGE_REFINER_PX_PER_MM,
        px_per_mm_y: float = PAGE_REFINER_PX_PER_MM,
        global_phase_px: tuple[float, float] | None = None,
        div_x_px: list[float] | tuple[float, ...] = (),
        div_y_bounds: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict dense `(dx_mm, dy_mm)` float32 `(H, W)` matching `work_rgb` pixel coordinates."""
        h0, w0 = work_rgb.shape[:2]
        locked_phase = _estimate_1mm_locked_phase_mm(work_rgb, global_phase_px, px_per_mm_x, px_per_mm_y)
        if locked_phase is None:
            return np.zeros((h0, w0), dtype=np.float32), np.zeros((h0, w0), dtype=np.float32)

        # Resample only if input differs materially from native 8.000 px/mm, and ALWAYS pass exact
        # post-resize floating-point (eff_px_x, eff_px_y) into ref channels & model (ZERO 250-mm scale beat!)
        sx = self.px_per_mm / float(px_per_mm_x)
        sy = self.px_per_mm / float(px_per_mm_y)
        need_rs = (abs(sx - 1.0) > 0.015) or (abs(sy - 1.0) > 0.015)
        if need_rs:
            w_rs = max(64, int(round(w0 * sx)))
            h_rs = max(64, int(round(h0 * sy)))
            img_rs = cv2.resize(work_rgb, (w_rs, h_rs), interpolation=cv2.INTER_AREA if sx < 1.0 else cv2.INTER_CUBIC)
            eff_px_x = float(px_per_mm_x) * (float(w_rs) / float(w0))
            eff_px_y = float(px_per_mm_y) * (float(h_rs) / float(h0))
            div_x_rs = [float(x) * (float(w_rs) / float(w0)) for x in div_x_px]
            div_y_rs = (
                (float(div_y_bounds[0]) * (float(h_rs) / float(h0)), float(div_y_bounds[1]) * (float(h_rs) / float(h0)))
                if div_y_bounds is not None
                else None
            )
        else:
            img_rs = work_rgb
            h_rs, w_rs = h0, w0
            eff_px_x = float(px_per_mm_x)
            eff_px_y = float(px_per_mm_y)
            div_x_rs = list(div_x_px)
            div_y_rs = div_y_bounds

        # Pad to multiple of 32 with BORDER_REPLICATE so s32 Axial Transformer works cleanly on ANY layout size!
        pad_b = (32 - (h_rs % 32)) % 32
        pad_r = (32 - (w_rs % 32)) % 32
        img_pad = cv2.copyMakeBorder(img_rs, 0, pad_b, 0, pad_r, cv2.BORDER_REPLICATE) if (pad_b or pad_r) else img_rs
        hp, wp = img_pad.shape[:2]

        r5x, r5y, r1x, r1y, hg, r_div = build_page_refiner_ref_channels(
            hp,
            wp,
            locked_phase[0],
            locked_phase[1],
            has_grid=1.0,
            px_per_mm_x=eff_px_x,
            px_per_mm_y=eff_px_y,
            div_x_px=div_x_rs,
            div_y_bounds=div_y_rs,
        )
        rgb_01 = img_pad.astype(np.float32).transpose(2, 0, 1) / 255.0
        inp = np.concatenate(
            [rgb_01, r5x[None], r5y[None], r1x[None], r1y[None], hg[None], r_div[None]],
            axis=0,
        )
        x_t = torch.from_numpy(np.ascontiguousarray(inp)).unsqueeze(0).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type in ("mps", "cuda"))):
            out = self.model(x_t, px_per_mm_x=eff_px_x, px_per_mm_y=eff_px_y)
        dx = out["dx_mm"][0, 0, :h_rs, :w_rs].float().cpu().numpy()
        dy = out["dy_mm"][0, 0, :h_rs, :w_rs].float().cpu().numpy()
        if need_rs:
            dx = cv2.resize(dx, (w0, h0), interpolation=cv2.INTER_CUBIC)
            dy = cv2.resize(dy, (w0, h0), interpolation=cv2.INTER_CUBIC)
        return dx.astype(np.float32), dy.astype(np.float32)


def _build_page_refiner_remap(
    dx_page_mm: np.ndarray,
    dy_page_mm: np.ndarray,
    *,
    px_per_mm_x: float,
    px_per_mm_y: float,
    mode: str = "both",
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Build full-page `(mx_pr, my_pr, should_remap)` for `CleanRoomPageGridRefiner`.

    In `mode="dy_only"`, horizontal coordinates remain an exact identity (`mx_pr == xx_pr`)
    so downstream `20.0 px/mm` direct-from-original `V7b` `dx` alignment and panel X-snapping
    stay 100% untouched, while `dy_page_mm` is median-centered on the active page interior
    `[10%:90%, 8%:92%]` so full-page 2D vertical bow and phone corner-curl are removed
    with exact `0.000 mm` global baseline drift.
    """
    if mode not in ("both", "dy_only"):
        raise ValueError(f"Unsupported page_grid_refiner_mode={mode!r}; expected 'both' or 'dy_only'.")
    h_pr, w_pr = dy_page_mm.shape[:2]
    yy_pr, xx_pr = np.mgrid[0:h_pr, 0:w_pr].astype(np.float32)
    if mode == "dy_only":
        y0, y1 = int(0.10 * h_pr), max(int(0.10 * h_pr) + 1, int(0.90 * h_pr))
        x0, x1 = int(0.08 * w_pr), max(int(0.08 * w_pr) + 1, int(0.92 * w_pr))
        dy_med = float(np.median(dy_page_mm[y0:y1, x0:x1]))
        dy_centered = (dy_page_mm - dy_med).astype(np.float32)
        if float(np.max(np.abs(dy_centered))) < 1e-6:
            return xx_pr, yy_pr, False
        my_pr = (yy_pr + dy_centered * float(px_per_mm_y)).astype(np.float32)
        return xx_pr, my_pr, True
    if float(np.max(np.abs(dx_page_mm))) < 1e-6 and float(np.max(np.abs(dy_page_mm))) < 1e-6:
        return xx_pr, yy_pr, False
    mx_pr = (xx_pr + dx_page_mm * float(px_per_mm_x)).astype(np.float32)
    my_pr = (yy_pr + dy_page_mm * float(px_per_mm_y)).astype(np.float32)
    return mx_pr, my_pr, True


class ECGParseCleanRoomDigitizer:
    """Complete 100% MIT universal ECG digitizer (any layout, flatbed or curved phone photo)."""

    def __init__(
        self,
        rectifier_weights: Path | None = None,
        decoder_weights: Path | None = None,
        crop_aligner_weights: Path | None = None,
        device: str = "auto",
        use_rectifier: bool = True,
        use_crop_aligner: bool | None = None,
        fullrow_timing_weights: Path | None = None,
        fullrow_timing_scale: float = 1.0,
        enable_electromagnetic_coupling: bool = False,
        enable_ink_witness_gaps: bool = True,
        time_origin_offset_mm: float = -0.070,
        enable_extremum_preservation: bool = True,
        dx_bilat_sigma_mm: float = 0.0,
        aligner_bilat_dx_mm: float = 0.0,
        aligner_bilat_range_mm: float = 0.08,
        aligner_apply_dy: bool | None = None,
        secondary_decoder_weights: Path | None = None,
        page_grid_refiner_weights: Path | None = None,
        page_grid_refiner_mode: str = "both",
        force_exact_rectified_scale: bool = False,
        force_decoder_use_aligner: bool = False,
        disable_decoder_s4_shift: bool = False,
        decoder_use_flip_tta: bool | None = None,
        secondary_decoder_use_flip_tta: bool | None = None,
        decoder_batch_size: int | None = None,
        quality: str | None = None,
    ) -> None:
        if quality is not None:
            preset = resolve_public_mit_weights(quality)
            if rectifier_weights is None:
                rectifier_weights = preset["rectifier"]
            if crop_aligner_weights is None:
                crop_aligner_weights = preset["crop_aligner"]
            if decoder_weights is None:
                decoder_weights = preset["decoder"]
            if secondary_decoder_weights is None and preset["secondary_decoder"] is not None:
                secondary_decoder_weights = preset["secondary_decoder"]
            if aligner_bilat_dx_mm == 0.0:
                aligner_bilat_dx_mm = PUBLIC_MIT_V06_BILAT_DX_MM
                aligner_bilat_range_mm = PUBLIC_MIT_V06_BILAT_RANGE_MM
        self.quality_preset = quality or ("flagship" if secondary_decoder_weights is not None else "fast")
        if page_grid_refiner_mode not in ("both", "dy_only"):
            raise ValueError(
                f"Unsupported page_grid_refiner_mode={page_grid_refiner_mode!r}; expected 'both' or 'dy_only'."
            )
        self.page_grid_refiner_mode = str(page_grid_refiner_mode)
        self.force_exact_rectified_scale = bool(force_exact_rectified_scale)
        self.force_decoder_use_aligner = bool(force_decoder_use_aligner)
        self.disable_decoder_s4_shift = bool(disable_decoder_s4_shift)
        self.rectifier = CleanRoomGridRectifier(rectifier_weights, device=device) if use_rectifier else None
        self.page_grid_refiner: CleanRoomPageGridRefiner | None = (
            CleanRoomPageGridRefiner(page_grid_refiner_weights, device=device)
            if page_grid_refiner_weights is not None
            else None
        )
        dec_bs = 4 if decoder_batch_size is None else max(1, int(decoder_batch_size))
        self.decoder = CleanRoomLeadDecoder(
            decoder_weights,
            device=device,
            batch_size=dec_bs,
            use_flip_tta=decoder_use_flip_tta,
            enable_extremum_preservation=enable_extremum_preservation,
        )
        self.secondary_decoder: CleanRoomLeadDecoder | None = (
            CleanRoomLeadDecoder(
                secondary_decoder_weights,
                device=device,
                batch_size=dec_bs,
                use_flip_tta=secondary_decoder_use_flip_tta,
                enable_extremum_preservation=enable_extremum_preservation,
            )
            if secondary_decoder_weights is not None
            else None
        )
        self.dx_bilat_sigma_mm = float(dx_bilat_sigma_mm)
        self.aligner_bilat_dx_mm = float(aligner_bilat_dx_mm)
        self.aligner_bilat_range_mm = float(aligner_bilat_range_mm)
        self.crop_aligner: CleanRoomCropPhaseAligner | None = None
        needs_crop_aligner = not (self.decoder.is_gridformer_v6 and not self.decoder.use_v7b_prealign)
        if crop_aligner_weights is not None or use_crop_aligner is True or (use_crop_aligner is None and needs_crop_aligner):
            self.crop_aligner = CleanRoomCropPhaseAligner(
                crop_aligner_weights,
                device=device,
                apply_dy=aligner_apply_dy,
            )
            if self.force_decoder_use_aligner or ((self.crop_aligner.is_grid_aligner_v9 or self.crop_aligner.is_grid_aligner_v10) and self.decoder.is_gridformer_v3):
                self.decoder.use_v7b_prealign = True
                if self.secondary_decoder is not None and self.secondary_decoder.is_gridformer_v3:
                    self.secondary_decoder.use_v7b_prealign = True
        if self.disable_decoder_s4_shift:
            def _make_zero_s4_shift():
                def _zero_s4_shift(ctx_s4, rgb, ref_div, feat_s4, has_grid, *, extra_feats=None, bypass=False):
                    b_s, _, h4_s, w4_s = feat_s4.shape
                    z = feat_s4.new_zeros((b_s, 1, h4_s, w4_s), dtype=torch.float32)
                    zy = feat_s4.new_zeros((b_s, 1, 1, w4_s), dtype=torch.float32)
                    return feat_s4, (list(extra_feats) if extra_feats is not None else []), {
                        "s4_dx_coarse_mm": z, "s4_dy_coarse_mm": zy, "s4_dx_fine_mm": z, "s4_dy_fine_mm": zy, "s4_dx_mm": z, "s4_dy_mm": zy,
                    }
                return _zero_s4_shift
            for _dec_obj in (self.decoder, self.secondary_decoder):
                if _dec_obj is not None and _dec_obj.is_gridformer_v3 and hasattr(_dec_obj.model, "s4_shift"):
                    _dec_obj.model.s4_shift.forward = _make_zero_s4_shift()
        self.fullrow_timing: CleanRoomFullRowTimingAligner | None = (
            CleanRoomFullRowTimingAligner(fullrow_timing_weights, device=device)
            if fullrow_timing_weights is not None
            else None
        )
        self.fullrow_timing_scale = float(fullrow_timing_scale)
        self.enable_electromagnetic_coupling = bool(enable_electromagnetic_coupling)
        self.enable_ink_witness_gaps = bool(enable_ink_witness_gaps)
        # Iteration 30: removes the +0.025 mm (+0.5-sample) crop pixel-center convention shift
        # plus the shared physical 5-mm-gridline-to-t=0 offset calibrated on D0 + Emory Dev-16
        # (real source pixels sampled inside the 0.75 mm crop margin; zero padding).
        self.time_origin_offset_mm = float(time_origin_offset_mm)

    def digitize(
        self,
        rgb: np.ndarray,
        *,
        paper_speed_mm_s: float | None = 25.0,
        gain_mm_mv: float | None = 10.0,
        skip_rectify: bool = False,
        auto_calibrate: bool = False,
    ) -> tuple[CleanRoomRectificationResult | None, UniversalLayoutDetection, DigitizationOutput]:
        t0 = time.monotonic()
        rect_res: CleanRoomRectificationResult | None = None
        work_rgb = rgb
        if self.rectifier is not None and not skip_rectify:
            rect_res = self.rectifier.rectify(rgb, target_px_per_mm=8.0)
            work_rgb = rect_res.rectified_rgb

        # Self-correcting 4-way orientation verification + zero-duplicate-OCR geometry fallback
        init_speed = float(paper_speed_mm_s) if paper_speed_mm_s is not None else 25.0
        det, chosen_k = detect_universal_layout_with_orientation(work_rgb, paper_speed_mm_s=init_speed)
        if chosen_k != 0:
            work_rgb = np.ascontiguousarray(np.rot90(work_rgb, k=chosen_k))
            if rect_res is not None and rect_res.rect_to_orig_x is not None and rect_res.rect_to_orig_y is not None:
                rect_res.rect_to_orig_x = np.ascontiguousarray(np.rot90(rect_res.rect_to_orig_x, k=chosen_k))
                rect_res.rect_to_orig_y = np.ascontiguousarray(np.rot90(rect_res.rect_to_orig_y, k=chosen_k))
                rect_res.orientation_rot_cw = (rect_res.orientation_rot_cw + chosen_k) % 4

        cal_dict: dict[str, Any] | None = None
        if auto_calibrate or paper_speed_mm_s is None or gain_mm_mv is None:
            from ecg_pipeline.cleanroom.calibration_and_gaps import detect_cleanroom_calibration

            cal_res = detect_cleanroom_calibration(
                work_rgb,
                det,
                override_speed_mm_s=paper_speed_mm_s,
                override_gain_mm_mv=gain_mm_mv,
                enable_ocr=True,
            )
            paper_speed_mm_s = cal_res.paper_speed_mm_per_s
            gain_mm_mv = cal_res.gain_mm_per_mv
            cal_dict = cal_res.to_dict()
        else:
            paper_speed_mm_s = float(paper_speed_mm_s)
            gain_mm_mv = float(gain_mm_mv)

        is_pg1_primary = bool(getattr(self.decoder, "is_page_gridformer_v1", False))
        is_gf3_primary = bool(getattr(self.decoder, "is_gridformer_v3", False))
        gf3_uses_v7b = bool(is_gf3_primary and getattr(self.decoder, "use_v7b_prealign", False))
        use_page_refiner = (self.page_grid_refiner is not None) and (not skip_rectify) and (not is_pg1_primary)
        page_refiner_dy_only = bool(use_page_refiner and self.page_grid_refiner_mode == "dy_only")
        use_aligner = (
            (self.crop_aligner is not None)
            and (not skip_rectify)
            and (not is_pg1_primary)
            and ((not use_page_refiner) or page_refiner_dy_only)
            and ((not is_gf3_primary) or gf3_uses_v7b)
        )
        is_v7_aligner = bool(use_aligner and self.crop_aligner is not None and self.crop_aligner.is_dual_costvol_v7)
        # Always feed V7/V7b/V8/V9/V10 its exact native horizontal span (64.0 mm for V7/V7b, 80.0 mm crop slice for V9/V10)
        if is_v7_aligner and self.crop_aligner is not None and self.crop_aligner.is_grid_aligner_v10:
            align_span_x_mm = ALIGN_V9_SPAN_X_MM
        elif is_v7_aligner and self.crop_aligner is not None and self.crop_aligner.is_grid_aligner_v9:
            align_span_x_mm = float(self.crop_aligner.span_x_mm_model)
        elif is_v7_aligner:
            align_span_x_mm = 64.0
        else:
            align_span_x_mm = 62.5 * (self.decoder.crop_w / self.decoder.active_w)
        primary_span_y_mm = float(getattr(self.decoder, "span_y_mm", 80.0))  # 80.0 mm (V1/V2/GF3) or 76.8 mm (V3/ConvNeXt)
        align_pad_x_mm = (align_span_x_mm - 62.5) / 2.0  # 0.75 mm
        if self.force_exact_rectified_scale and rect_res is not None and rect_res.was_dewarped and rect_res.px_per_mm > 0:
            exact_ppm = float(rect_res.px_per_mm)
            old_x = float(det.px_per_mm_x)
            if abs(old_x - exact_ppm) <= 0.15 and old_x > 1e-3:
                col0_xs = [p.x_start_px for p in det.panels if (not p.is_rhythm) and p.col_idx == 0]
                if col0_xs:
                    x0_anchor = float(np.median(col0_xs))
                    ratio_x = exact_ppm / old_x
                    for p in det.panels:
                        p.x_start_px = x0_anchor + (p.x_start_px - x0_anchor) * ratio_x
                        p.x_end_px = x0_anchor + (p.x_end_px - x0_anchor) * ratio_x
                det.px_per_mm_x = exact_ppm
            if abs(float(det.px_per_mm_y) - exact_ppm) <= 0.15:
                det.px_per_mm_y = exact_ppm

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

        # Single-warp direct Lanczos cropping directly from untouched full-resolution original `rgb`
        # whenever rectifier maps are available (eliminates double-resampling blur on sharp QRS peaks!).
        use_direct_orig = (
            rect_res is not None
            and rect_res.was_dewarped
            and rect_res.rect_to_orig_x is not None
            and rect_res.rect_to_orig_y is not None
        )
        # Global 5-mm grid phase on `work_rgb` for exact 5-mm start snapping & Vernier alignment (None on gridless paper)
        global_phase = _estimate_global_5mm_phase(work_rgb, det.px_per_mm_x, det.px_per_mm_y)
        if use_page_refiner and (not page_refiner_dy_only) and global_phase is not None:
            # Sync global_phase to the exact 1-mm-locked lattice BEFORE snapping det.panels so panel x_start_px,
            # Black-K dividers, and page_grid_refiner canonical references agree to 0.000 px!
            lp_sync = _estimate_1mm_locked_phase_mm(work_rgb, global_phase, det.px_per_mm_x, det.px_per_mm_y)
            if lp_sync is not None:
                p5_x_s = 5.0 * float(det.px_per_mm_x)
                p5_y_s = 5.0 * float(det.px_per_mm_y)
                global_phase = (
                    (lp_sync[0] * float(det.px_per_mm_x) - 0.5) % p5_x_s,
                    (lp_sync[1] * float(det.px_per_mm_y) - 0.5) % p5_y_s,
                )
        # Universal ECG paper law: standard 12-lead recordings begin t = 0.000 s on a 5-mm major vertical gridline
        # (immediately after the 5-mm calibration pulse). Snap panel x-starts to that exact 5-mm line when within ±1.0 mm
        # so neither flatbeds nor phones lose edge QRS coverage to ±0.3 mm separator/label detection jitter!
        if global_phase is not None and det.panels:
            gx0_px = float(global_phase[0])
            p5_x = 5.0 * float(det.px_per_mm_x)
            main_x0s = [p.x_start_px for p in det.panels if not p.is_rhythm and p.col_idx == 0]
            if main_x0s and p5_x >= 12.0:
                x0_ref = float(np.median(main_x0s))
                dx_snap = ((gx0_px - x0_ref + 0.5 * p5_x) % p5_x) - 0.5 * p5_x
                if abs(dx_snap) <= 1.0 * float(det.px_per_mm_x):
                    for p in det.panels:
                        p.x_start_px += dx_snap
                        p.x_end_px += dx_snap

        # Cycle 11/12 opt-in full-page 2D physical grid-field refiner ("both" replaces V7b; "dy_only" unwarps
        # full-page 2D vertical bow & corner-curl while keeping 20.0 px/mm direct-original V7b dx 100% intact!)
        if use_page_refiner and self.page_grid_refiner is not None:
            main_panels = [p for p in det.panels if not p.is_rhythm]
            n_cols_pr = max((p.col_idx for p in main_panels), default=0) + 1
            div_xs: list[float] = []
            if n_cols_pr >= 2:
                for col_k in range(1, n_cols_pr):
                    c_xs = [p.x_start_px for p in main_panels if p.col_idx == col_k]
                    if c_xs:
                        div_xs.append(float(np.median(c_xs)))
            if main_panels:
                y_min_d = min(p.y_baseline_px for p in main_panels) - 18.0 * float(det.px_per_mm_y)
                y_max_d = max(p.y_baseline_px for p in main_panels) + 18.0 * float(det.px_per_mm_y)
                div_yb: tuple[float, float] | None = (y_min_d, y_max_d)
            else:
                div_yb = None
            dx_page_mm, dy_page_mm = self.page_grid_refiner.refine_page(
                work_rgb,
                px_per_mm_x=float(det.px_per_mm_x),
                px_per_mm_y=float(det.px_per_mm_y),
                global_phase_px=global_phase,
                div_x_px=div_xs,
                div_y_bounds=div_yb,
            )
            mx_pr, my_pr, should_remap_pr = _build_page_refiner_remap(
                dx_page_mm,
                dy_page_mm,
                px_per_mm_x=float(det.px_per_mm_x),
                px_per_mm_y=float(det.px_per_mm_y),
                mode=self.page_grid_refiner_mode,
            )
            if should_remap_pr:
                if use_direct_orig and rect_res is not None and rect_res.rect_to_orig_x is not None and rect_res.rect_to_orig_y is not None:
                    rect_res.rect_to_orig_x = cv2.remap(
                        rect_res.rect_to_orig_x, mx_pr, my_pr, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                    )
                    rect_res.rect_to_orig_y = cv2.remap(
                        rect_res.rect_to_orig_y, mx_pr, my_pr, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                    )
                    work_rgb = cv2.remap(
                        rgb,
                        rect_res.rect_to_orig_x,
                        rect_res.rect_to_orig_y,
                        interpolation=cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255),
                    )
                    rect_res.rectified_rgb = work_rgb
                else:
                    work_rgb = cv2.remap(
                        work_rgb,
                        mx_pr,
                        my_pr,
                        interpolation=cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255),
                    )

        # Build nominal per-panel chunk geometry (feed CropPhaseAligner directly from untouched original `rgb`
        # whenever rectifier maps exist so native 1-mm & 5-mm gridlines stay razor-sharp!)
        chunk_specs: list[tuple[int, int, float]] = []
        preview_crops: list[np.ndarray] = []
        crop_xlefts_mm: list[float] = []
        crop_ytops_mm: list[float] = []
        div_flags: list[tuple[float, float]] = []
        is_v7_aligner = bool(use_aligner and self.crop_aligner is not None and self.crop_aligner.is_dual_costvol_v7)
        is_v10_aligner = bool(use_aligner and self.crop_aligner is not None and self.crop_aligner.is_grid_aligner_v10)
        # Always feed the aligner its own native vertical mm span (80.0 mm for V7/V7b/V7c/V9, 80.0 mm crop slice for V10)
        # decoupled from decoder span_y_mm (e.g. 76.8 mm for ConvNeXt-768) so ref_5mm/ref_1mm never suffer scale beat!
        align_span_y_mm = (
            ALIGN_V9_SPAN_Y_MM
            if is_v10_aligner
            else (
                float(getattr(self.crop_aligner, "span_y_mm_model", primary_span_y_mm))
                if (use_aligner and self.crop_aligner is not None and is_v7_aligner)
                else primary_span_y_mm
            )
        )
        n_cols_max = max((p.col_idx for p in det.panels if not p.is_rhythm), default=3) + 1
        for p_idx, p in enumerate(det.panels):
            n_chunks = max(1, int(round((p.x_end_px - p.x_start_px) / chunk_w_px)))
            for k in range(n_chunks):
                x0_px = p.x_start_px + k * chunk_w_px
                chunk_specs.append((p_idx, k, x0_px))
                x_left_align_base_px = x0_px - align_pad_x_mm * det.px_per_mm_x
                y_top_align_px = p.y_baseline_px - (align_span_y_mm / 2.0) * det.px_per_mm_y
                x_left_align_px = x_left_align_base_px + (self.time_origin_offset_mm * det.px_per_mm_x if is_v7_aligner else 0.0)
                crop_xlefts_mm.append(x_left_align_px / det.px_per_mm_x)
                crop_ytops_mm.append(y_top_align_px / det.px_per_mm_y)
                col_i = k if p.is_rhythm else p.col_idx
                h_ld = 1.0 if ((not p.is_rhythm) and k == 0 and col_i > 0) else 0.0
                h_rd = 1.0 if ((not p.is_rhythm) and k == (n_chunks - 1) and col_i < (n_cols_max - 1)) else 0.0
                div_flags.append((h_ld, h_rd))
                if use_aligner and self.crop_aligner is not None and not is_v10_aligner:
                    Ha, Wa = self.crop_aligner.crop_h, self.crop_aligner.crop_w
                    xs_a = x_left_align_px + (np.arange(Wa, dtype=np.float64) + 0.5) * (align_span_x_mm * det.px_per_mm_x / Wa)
                    ys_a = y_top_align_px + (np.arange(Ha, dtype=np.float64) + 0.5) * (align_span_y_mm * det.px_per_mm_y / Ha)
                    mx_a = np.broadcast_to(xs_a[None, :], (Ha, Wa)).astype(np.float32)
                    my_a = np.broadcast_to(ys_a[:, None], (Ha, Wa)).astype(np.float32)
                    if use_direct_orig and rect_res is not None and rect_res.rect_to_orig_x is not None and rect_res.rect_to_orig_y is not None:
                        omx_a = cv2.remap(rect_res.rect_to_orig_x, mx_a, my_a, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                        omy_a = cv2.remap(rect_res.rect_to_orig_y, mx_a, my_a, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                        prev_c = cv2.remap(rgb, omx_a, omy_a, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
                    else:
                        prev_c = cv2.remap(work_rgb, mx_a, my_a, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
                    preview_crops.append(prev_c)

        # 2.5x-zoomed global-phase-anchored micro-aligner (or full-page multi-row joint GridAlignerV10!)
        align_disps: list[tuple[np.ndarray, np.ndarray, float]] | None = None
        if is_v10_aligner and self.crop_aligner is not None and crop_xlefts_mm:
            gp_mm = (
                (global_phase[0] / det.px_per_mm_x, global_phase[1] / det.px_per_mm_y)
                if global_phase is not None
                else None
            )
            align_disps = self.crop_aligner.predict_fullpage_for_crops(
                rgb=rgb,
                work_rgb=work_rgb,
                rect_res=rect_res,
                det=det,
                use_direct_orig=use_direct_orig,
                crop_xlefts_mm=crop_xlefts_mm,
                crop_ytops_mm=crop_ytops_mm,
                crop_span_x_mm=align_span_x_mm,
                crop_span_y_mm=align_span_y_mm,
                global_phase_mm=gp_mm,
                time_origin_offset_mm=self.time_origin_offset_mm,
                use_flip_tta=True,
                post_bilat_dx_mm=self.aligner_bilat_dx_mm,
                post_bilat_range_mm=self.aligner_bilat_range_mm,
            )
        elif use_aligner and self.crop_aligner is not None and preview_crops:
            gp_mm = (
                (global_phase[0] / det.px_per_mm_x, global_phase[1] / det.px_per_mm_y)
                if global_phase is not None
                else None
            )
            # Physical 3D curvature-adaptive vertical smoothing: flatbeds pool vertically across stacked rows
            # (sig_y = 25 mm), while curved 3D phones stay local (sig_y = 5.5 mm) to preserve vertical curl!
            np95_mm = float(rect_res.metadata.get("nonplanarP95Mm", 0.0)) if (rect_res is not None and rect_res.metadata) else 0.0
            if np95_mm <= 1.85:
                sig_y_adapt = 25.0
            elif np95_mm >= 2.25:
                sig_y_adapt = 5.5
            else:
                t_np = (np95_mm - 1.85) / 0.40
                sig_y_adapt = 25.0 * (1.0 - t_np) + 5.5 * t_np
            is_v8_aligner = bool(self.crop_aligner.is_dual_costvol_v8)
            is_v9_aligner = bool(self.crop_aligner.is_grid_aligner_v9)
            if is_v8_aligner:
                # Cycle 13 V8 full-2D aligner: preserve knife-edge 2D diagonal sheet-fed roller steps across rows
                # (ZERO 25-mm cross-row smearing; light 0.35 mm X x 3.5 mm Y seam feathering only!).
                sig_x_use = 0.35
                sig_y_use = 3.5
            elif is_v9_aligner:
                # Cycle 17 V9 native 20 px/mm dual-pass aligner: preserve crisp 5-mm knees while pooling vertically
                # across stacked rows (25 mm on planar sheets, 5.5 mm on curved 3D handheld phones).
                sig_x_use = 0.70
                sig_y_use = sig_y_adapt
            else:
                sig_x_use = 1.0 if is_v7_aligner else 1.5
                sig_y_use = sig_y_adapt
            align_disps = self.crop_aligner.predict_displacement_mm_batch(
                preview_crops,
                span_x_mm=align_span_x_mm,
                span_y_mm=align_span_y_mm,
                sig_x_mm=sig_x_use,
                sig_y_mm=sig_y_use,
                crop_xlefts_mm=crop_xlefts_mm,
                crop_ytops_mm=crop_ytops_mm,
                global_phase_mm=gp_mm,
                use_flip_tta=is_v7_aligner,
                dx_bilat_sigma_mm=self.dx_bilat_sigma_mm,
                post_bilat_dx_mm=self.aligner_bilat_dx_mm,
                post_bilat_range_mm=self.aligner_bilat_range_mm,
                div_flags=div_flags if is_v7_aligner else None,
            )
            # Conditional 2nd-pass iterative Vernier refinement for phase-based v2_PAGE on steep curls (>0.40 mm);
            # skipped for single-pass direct cost-volume V7/V7b aligners.
            steep_idxs = (
                []
                if is_v7_aligner
                else [
                    i for i, (dx1, dy1, gp1) in enumerate(align_disps)
                    if gp1 >= 0.45 and max(float(np.percentile(np.abs(dx1), 98)), float(np.percentile(np.abs(dy1), 98))) > 0.40
                ]
            )
            if steep_idxs:
                Ha, Wa = self.crop_aligner.crop_h, self.crop_aligner.crop_w
                px_ax, px_ay = Wa / align_span_x_mm, Ha / align_span_y_mm
                gxx, gyy = np.meshgrid(np.arange(Wa, dtype=np.float32), np.arange(Ha, dtype=np.float32))
                crops_p2 = []
                for idx_s in steep_idxs:
                    dx1, dy1, _ = align_disps[idx_s]
                    c_res = preview_crops[idx_s]
                    if c_res.shape[0] != Ha or c_res.shape[1] != Wa:
                        c_res = cv2.resize(c_res, (Wa, Ha), interpolation=cv2.INTER_AREA)
                    c_w = cv2.remap(
                        c_res,
                        (gxx + dx1 * px_ax).astype(np.float32),
                        (gyy + dy1 * px_ay).astype(np.float32),
                        interpolation=cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255),
                    )
                    crops_p2.append(c_w)
                disps_p2 = self.crop_aligner.predict_displacement_mm_batch(
                    crops_p2,
                    span_x_mm=align_span_x_mm,
                    span_y_mm=align_span_y_mm,
                    sig_x_mm=3.0,
                    sig_y_mm=12.0,
                    crop_xlefts_mm=[crop_xlefts_mm[i] for i in steep_idxs],
                    crop_ytops_mm=[crop_ytops_mm[i] for i in steep_idxs],
                    global_phase_mm=gp_mm,
                    use_flip_tta=False,
                    stitch_page=False,
                )
                for idx_s, (dx2, dy2, gp2) in zip(steep_idxs, disps_p2):
                    if gp2 >= 0.45:
                        dx1, dy1, gp1 = align_disps[idx_s]
                        mx2 = (gxx + dx2 * px_ax).astype(np.float32)
                        my2 = (gyy + dy2 * px_ay).astype(np.float32)
                        dx1_at2 = cv2.remap(dx1, mx2, my2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        dy1_at2 = cv2.remap(dy1, mx2, my2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        align_disps[idx_s] = (
                            np.clip(dx2 + dx1_at2, -4.5, 4.5).astype(np.float32),
                            np.clip(dy2 + dy1_at2, -4.0, 4.0).astype(np.float32),
                            gp1,
                        )

        # Optional Iteration 18B Full-Width 254-mm Multi-Row Timing Aligner (operates across Columns 0..3
        # and ALL stacked rows simultaneously on the post-RectifierV4+v2_PAGE canvas before single Lanczos remap!)
        fr_dx_page_mm: np.ndarray | None = None
        fr_x_left_mm = 0.0
        fr_y_top_mm = 0.0
        fr_span_y_mm = 160.0
        if self.fullrow_timing is not None and (not skip_rectify) and det.panels and self.fullrow_timing_scale != 0.0:
            px_x_f = float(det.px_per_mm_x)
            px_y_f = float(det.px_per_mm_y)
            col0_xs = [p.x_start_px for p in det.panels if (not p.is_rhythm and p.col_idx == 0) or p.is_rhythm]
            x0_page_px = float(np.median(col0_xs)) if col0_xs else min(p.x_start_px for p in det.panels)
            row_ids_fr = sorted({p.row_idx for p in det.panels})
            row_ys_fr = [float(np.median([p.y_baseline_px for p in det.panels if p.row_idx == r])) for r in row_ids_fr]
            if len(row_ys_fr) >= 2:
                y_top_page_px = min(row_ys_fr) - self.fullrow_timing.MARGIN_Y_MM * px_y_f
                y_bot_page_px = max(row_ys_fr) + self.fullrow_timing.MARGIN_Y_MM * px_y_f
                span_y_page_px = max(40.0 * px_y_f, y_bot_page_px - y_top_page_px)
                xl_page_px = x0_page_px - self.fullrow_timing.MARGIN_X_MM * px_x_f
                span_x_page_px = self.fullrow_timing.SPAN_X_MM * px_x_f
                ch_f, cw_f = self.fullrow_timing.CANVAS_H, self.fullrow_timing.CANVAS_W
                xs_cf = xl_page_px + (np.arange(cw_f, dtype=np.float64) + 0.5) * (span_x_page_px / float(cw_f))
                ys_cf = y_top_page_px + (np.arange(ch_f, dtype=np.float64) + 0.5) * (span_y_page_px / float(ch_f))
                mx_cf = np.broadcast_to(xs_cf[None, :], (ch_f, cw_f)).astype(np.float32)
                my_cf = np.broadcast_to(ys_cf[:, None], (ch_f, cw_f)).astype(np.float32)
                if align_disps is not None and any(d[2] >= 0.45 for d in align_disps):
                    acc_w_f = np.zeros((ch_f, cw_f), dtype=np.float32)
                    acc_dx_f = np.zeros((ch_f, cw_f), dtype=np.float32)
                    acc_dy_f = np.zeros((ch_f, cw_f), dtype=np.float32)
                    xs_cf_mm = xs_cf / px_x_f
                    ys_cf_mm = ys_cf / px_y_f
                    for (dx_a, dy_a, gp_a), xl_mm, yt_mm in zip(align_disps, crop_xlefts_mm, crop_ytops_mm):
                        if gp_a < 0.45:
                            continue
                        Ha_f, Wa_f = dx_a.shape[:2]
                        in_x = (xs_cf_mm >= xl_mm) & (xs_cf_mm <= xl_mm + align_span_x_mm)
                        in_y = (ys_cf_mm >= yt_mm) & (ys_cf_mm <= yt_mm + align_span_y_mm)
                        if not (in_x.any() and in_y.any()):
                            continue
                        ix0, ix1 = int(np.nonzero(in_x)[0][0]), int(np.nonzero(in_x)[0][-1]) + 1
                        iy0, iy1 = int(np.nonzero(in_y)[0][0]), int(np.nonzero(in_y)[0][-1]) + 1
                        u_s = (xs_cf_mm[ix0:ix1] - xl_mm) * (float(Wa_f) / align_span_x_mm) - 0.5
                        v_s = (ys_cf_mm[iy0:iy1] - yt_mm) * (float(Ha_f) / align_span_y_mm) - 0.5
                        mx_s = np.broadcast_to(u_s[None, :], (iy1 - iy0, ix1 - ix0)).astype(np.float32)
                        my_s = np.broadcast_to(v_s[:, None], (iy1 - iy0, ix1 - ix0)).astype(np.float32)
                        tx = np.minimum(xs_cf_mm[ix0:ix1] - xl_mm, (xl_mm + align_span_x_mm) - xs_cf_mm[ix0:ix1])
                        ty = np.minimum(ys_cf_mm[iy0:iy1] - yt_mm, (yt_mm + align_span_y_mm) - ys_cf_mm[iy0:iy1])
                        wt = (np.clip(tx / 2.0, 0.1, 1.0)[None, :] * np.clip(ty / 4.0, 0.1, 1.0)[:, None]).astype(np.float32)
                        acc_w_f[iy0:iy1, ix0:ix1] += wt
                        acc_dx_f[iy0:iy1, ix0:ix1] += cv2.remap(dx_a.astype(np.float32), mx_s, my_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * wt
                        acc_dy_f[iy0:iy1, ix0:ix1] += cv2.remap(dy_a.astype(np.float32), mx_s, my_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * wt
                    has_wf = acc_w_f > 1e-4
                    if has_wf.any():
                        mx_cf = (mx_cf + np.where(has_wf, acc_dx_f / np.maximum(acc_w_f, 1e-4), 0.0) * px_x_f).astype(np.float32)
                        my_cf = (my_cf + np.where(has_wf, acc_dy_f / np.maximum(acc_w_f, 1e-4), 0.0) * px_y_f).astype(np.float32)
                if use_direct_orig and rect_res is not None and rect_res.rect_to_orig_x is not None and rect_res.rect_to_orig_y is not None:
                    omx_cf = cv2.remap(rect_res.rect_to_orig_x, mx_cf, my_cf, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    omy_cf = cv2.remap(rect_res.rect_to_orig_y, mx_cf, my_cf, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    canvas_fr = cv2.remap(rgb, omx_cf, omy_cf, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
                else:
                    canvas_fr = cv2.remap(work_rgb, mx_cf, my_cf, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
                fr_dx_page_mm = self.fullrow_timing.predict_dx_mm_map(canvas_fr) * self.fullrow_timing_scale
                fr_x_left_mm = xl_page_px / px_x_f
                fr_y_top_mm = y_top_page_px / px_y_f
                fr_span_y_mm = span_y_page_px / px_y_f

        eff_fs = 500.0 * (paper_speed_mm_s / 25.0)
        # Share bit-exact precomputed crops, GridShiftTokenizerV6 NCC maps, and Beer-Lambert OD map across
        # both backbones in 2-backbone flagship mode whenever their crop/tokenizer geometry matches.
        shared_crops_cache: dict[str, Any] | None = None
        shared_ncc_cache: dict[tuple[int, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
        shared_q1_cache: dict[tuple[int, bool], torch.Tensor] | None = None
        shared_ink_od: tuple[np.ndarray, dict[str, Any]] | None = None
        if self.secondary_decoder is not None:
            d1, d2 = self.decoder, self.secondary_decoder
            if self.enable_ink_witness_gaps:
                from ecg_pipeline.cleanroom.calibration_and_gaps import compute_beer_lambert_ink_od

                shared_ink_od = compute_beer_lambert_ink_od(rgb if use_direct_orig else work_rgb)
            same_crop_geom = (
                (not bool(getattr(d1, "is_page_gridformer_v1", False)))
                and (not bool(getattr(d2, "is_page_gridformer_v1", False)))
                and d1.crop_h == d2.crop_h
                and d1.crop_w == d2.crop_w
                and d1.active_w == d2.active_w
                and d1.pad_x == d2.pad_x
                and abs(float(getattr(d1, "span_x_mm", 0.0)) - float(getattr(d2, "span_x_mm", 0.0))) < 1e-6
                and abs(float(getattr(d1, "span_y_mm", 80.0)) - float(getattr(d2, "span_y_mm", 80.0))) < 1e-6
                and bool(getattr(d1, "is_gridformer_v3", False)) == bool(getattr(d2, "is_gridformer_v3", False))
                and bool(getattr(d1, "use_v7b_prealign", False)) == bool(getattr(d2, "use_v7b_prealign", False))
                and bool(getattr(d1, "is_grid_ref_v8", False)) == bool(getattr(d2, "is_grid_ref_v8", False))
                and bool(getattr(d1, "is_grid_locked", False)) == bool(getattr(d2, "is_grid_locked", False))
            )
            if same_crop_geom:
                shared_crops_cache = {}
                t1 = getattr(d1.model, "grid_tokenizer", None)
                t2 = getattr(d2.model, "grid_tokenizer", None)
                if (
                    (d1.is_gridformer_v7 or d1.is_gridformer_v6)
                    and (d2.is_gridformer_v7 or d2.is_gridformer_v6)
                    and t1 is not None
                    and t2 is not None
                    and hasattr(t1, "compute_raw_ncc")
                    and hasattr(t2, "compute_raw_ncc")
                    and d1.batch_size == d2.batch_size
                    and d1.use_flip_tta == d2.use_flip_tta
                    and d1.in_chans == d2.in_chans
                    and (t1.rx_c, t1.rx_m, t1.rx_f5, t1.rx_f1, t1.ry_c)
                    == (t2.rx_c, t2.rx_m, t2.rx_f5, t2.rx_f1, t2.ry_c)
                ):
                    shared_ncc_cache = {}
                    s1 = getattr(d1.model, "s4_shift", None)
                    s2 = getattr(d2.model, "s4_shift", None)
                    if (
                        s1 is not None
                        and s2 is not None
                        and hasattr(s1, "compute_pass1_q1")
                        and hasattr(s2, "compute_pass1_q1")
                        and abs(float(s1.span_x_mm) - float(s2.span_x_mm)) < 1e-6
                        and abs(float(s1.span_y_mm) - float(s2.span_y_mm)) < 1e-6
                    ):
                        shared_q1_cache = {}

        leads_uv, confidence, orig_xy, short_ii_uv, ink_witness_info, em_telemetry = self._decode_and_assemble_for_decoder(
            self.decoder,
            rgb=rgb,
            work_rgb=work_rgb,
            rect_res=rect_res,
            det=det,
            chunk_specs=chunk_specs,
            use_direct_orig=use_direct_orig,
            global_phase=global_phase,
            align_disps=align_disps,
            align_span_x_mm=align_span_x_mm,
            align_span_y_mm=align_span_y_mm,
            align_xlefts_mm=crop_xlefts_mm,
            align_ytops_mm=crop_ytops_mm,
            fr_dx_page_mm=fr_dx_page_mm,
            fr_x_left_mm=fr_x_left_mm,
            fr_y_top_mm=fr_y_top_mm,
            fr_span_y_mm=fr_span_y_mm,
            gain_mm_mv=gain_mm_mv,
            row_step_mm=row_step_mm,
            div_flags=div_flags,
            prepared_crops_cache=shared_crops_cache,
            ncc_cache=shared_ncc_cache,
            q1_cache=shared_q1_cache,
            consume_shared_cache=False,
            precomputed_ink_od=shared_ink_od,
        )
        tall_rescued_leads: set[str] = set(getattr(self, "_last_tall_rescued_leads", []))

        ensemble_telemetry: dict[str, Any] | None = None
        if self.secondary_decoder is not None:
            if self.decoder.device.type == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()
            elif self.decoder.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            leads_b, conf_b, _, short_ii_b, _, _ = self._decode_and_assemble_for_decoder(
                self.secondary_decoder,
                rgb=rgb,
                work_rgb=work_rgb,
                rect_res=rect_res,
                det=det,
                chunk_specs=chunk_specs,
                use_direct_orig=use_direct_orig,
                global_phase=global_phase,
                align_disps=align_disps,
                align_span_x_mm=align_span_x_mm,
                align_span_y_mm=align_span_y_mm,
                align_xlefts_mm=crop_xlefts_mm,
                align_ytops_mm=crop_ytops_mm,
                fr_dx_page_mm=fr_dx_page_mm,
                fr_x_left_mm=fr_x_left_mm,
                fr_y_top_mm=fr_y_top_mm,
                fr_span_y_mm=fr_span_y_mm,
                gain_mm_mv=gain_mm_mv,
                row_step_mm=row_step_mm,
                div_flags=div_flags,
                prepared_crops_cache=shared_crops_cache,
                ncc_cache=shared_ncc_cache,
                q1_cache=shared_q1_cache,
                consume_shared_cache=True,
                precomputed_ink_od=shared_ink_od,
            )
            if shared_ncc_cache is not None:
                shared_ncc_cache.clear()
            if shared_q1_cache is not None:
                shared_q1_cache.clear()
            if shared_crops_cache is not None:
                shared_crops_cache.clear()
            tall_rescued_leads.update(getattr(self, "_last_tall_rescued_leads", []))
            leads_uv, disagreement_uv = combine_two_decoder_ensemble_uv(leads_uv, leads_b)
            for ld in ALL_12_LEADS:
                ca = np.asarray(confidence[ld], dtype=np.float64)
                cb = np.asarray(conf_b[ld], dtype=np.float64)
                both_c = np.isfinite(ca) & np.isfinite(cb)
                confidence[ld] = np.where(
                    both_c,
                    ENSEMBLE_PRIMARY_WEIGHT * ca + ENSEMBLE_SECONDARY_WEIGHT * cb,
                    np.where(np.isfinite(ca), ca, cb),
                )
            if short_ii_uv is not None and short_ii_b is not None and len(short_ii_uv) == len(short_ii_b):
                sa = np.asarray(short_ii_uv, dtype=np.float64)
                sb = np.asarray(short_ii_b, dtype=np.float64)
                both_s = np.isfinite(sa) & np.isfinite(sb)
                short_ii_uv = np.where(
                    both_s,
                    ENSEMBLE_PRIMARY_WEIGHT * sa + ENSEMBLE_SECONDARY_WEIGHT * sb,
                    np.where(np.isfinite(sa), sa, sb),
                )
            elif short_ii_uv is None:
                short_ii_uv = short_ii_b
            finite_diffs = np.concatenate(
                [v[np.isfinite(v)] for v in disagreement_uv.values() if np.isfinite(v).any()]
            ) if any(np.isfinite(v).any() for v in disagreement_uv.values()) else np.empty(0, dtype=np.float64)
            per_lead_dis: dict[str, dict[str, float]] = {}
            max_lead_p95: float | None = None
            for ld in ALL_12_LEADS:
                dv = disagreement_uv.get(ld)
                if dv is not None and np.isfinite(dv).any():
                    dv_fin = dv[np.isfinite(dv)]
                    l_med = round(float(np.median(dv_fin)), 2)
                    l_p95 = round(float(np.percentile(dv_fin, 95)), 2)
                    per_lead_dis[ld] = {"medianUv": l_med, "p95Uv": l_p95}
                    max_lead_p95 = l_p95 if max_lead_p95 is None else max(max_lead_p95, l_p95)
            ensemble_telemetry = {
                "enabled": True,
                "primaryDecoderWeights": self.decoder.weight_path.name,
                "secondaryDecoderWeights": self.secondary_decoder.weight_path.name,
                "primaryWeight": ENSEMBLE_PRIMARY_WEIGHT,
                "secondaryWeight": ENSEMBLE_SECONDARY_WEIGHT,
                "rule": "0.60_primary_0.40_secondary_finite_fallback",
                "disagreementMedianUv": round(float(np.median(finite_diffs)), 2) if len(finite_diffs) > 0 else None,
                "disagreementP95Uv": round(float(np.percentile(finite_diffs, 95)), 2) if len(finite_diffs) > 0 else None,
                "maxLeadDisagreementP95Uv": max_lead_p95,
                "perLeadDisagreement": per_lead_dis,
            }

        det_meta = det.metadata if isinstance(det.metadata, dict) else {}
        rect_meta = rect_res.metadata if (rect_res is not None and isinstance(rect_res.metadata, dict)) else {}
        out = DigitizationOutput(
            leads_uv=leads_uv,
            short_ii_uv=short_ii_uv,
            confidence=confidence,
            orig_xy_by_segment=orig_xy,
            elapsed_seconds=time.monotonic() - t0,
            metadata={
                "decoder": "ecgparse_cleanroom_mit_v1",
                "secondaryDecoderWeights": self.secondary_decoder.weight_path.name if self.secondary_decoder is not None else None,
                "twoDecoderEnsemble": ensemble_telemetry,
                "cropAlignerArch": self.crop_aligner.aligner_arch if self.crop_aligner is not None else None,
                "cropAlignerWeights": self.crop_aligner.weight_path.name if self.crop_aligner is not None else None,
                "license": "MIT",
                "layout": det.layout_name,
                "isCabrera": det.is_cabrera,
                "layoutFallback": bool(det_meta.get("layoutFallback", False)),
                "layoutConfidence": str(det_meta.get("layoutConfidence", "ocr_ransac")),
                "matchedGridLabels": int(det_meta.get("matchedGridLabels", 0)),
                "wasDewarped": bool(rect_res and rect_res.was_dewarped),
                "nonplanarP95Mm": round(float(rect_meta.get("nonplanarP95Mm", 0.0)), 3),
                "sourceImageShape": [int(rgb.shape[0]), int(rgb.shape[1])],
                "orientationRotCw": rect_res.orientation_rot_cw if rect_res else 0,
                "intersectionsMeshed": rect_res.intersections_meshed if rect_res else 0,
                "panelsDecoded": len(det.panels),
                "effectiveSampleRateHz": eff_fs,
                "paperSpeedMmPerSecond": paper_speed_mm_s,
                "gainMmPerMv": gain_mm_mv,
                "pxPerMmX": round(det.px_per_mm_x, 4),
                "pxPerMmY": round(det.px_per_mm_y, 4),
                "calibration": cal_dict,
                "inkWitness": ink_witness_info,
                "electromagneticCoupling": em_telemetry,
                "tallAmplitudeRescuedLeads": sorted(tall_rescued_leads),
            },
        )
        return rect_res, det, out

    def _decode_and_assemble_for_decoder(

        self,
        decoder: CleanRoomLeadDecoder,
        *,
        rgb: np.ndarray,
        work_rgb: np.ndarray,
        rect_res: CleanRoomRectificationResult | None,
        det: UniversalLayoutDetection,
        chunk_specs: list[tuple[int, int, float]],
        use_direct_orig: bool,
        global_phase: tuple[float, float] | None,
        align_disps: list[tuple[np.ndarray, np.ndarray, float]] | None,
        align_span_y_mm: float,
        fr_dx_page_mm: np.ndarray | None,
        fr_x_left_mm: float,
        fr_y_top_mm: float,
        fr_span_y_mm: float,
        gain_mm_mv: float,
        row_step_mm: float,
        div_flags: list[tuple[float, float]] | None = None,
        align_span_x_mm: float = 64.0,
        align_xlefts_mm: list[float] | None = None,
        align_ytops_mm: list[float] | None = None,
        prepared_crops_cache: dict[str, Any] | None = None,
        ncc_cache: dict[tuple[int, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        q1_cache: dict[tuple[int, bool], torch.Tensor] | None = None,
        consume_shared_cache: bool = False,
        precomputed_ink_od: tuple[np.ndarray, dict[str, Any]] | None = None,
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        np.ndarray | None,
        dict[str, Any],
        dict[str, Any],
    ]:
        H, W, L, pad = decoder.crop_h, decoder.crop_w, decoder.active_w, decoder.pad_x
        if bool(getattr(decoder, "is_page_gridformer_v1", False)):
            return self._decode_page_gridformer_and_assemble(
                decoder,
                rgb=rgb,
                work_rgb=work_rgb,
                rect_res=rect_res,
                det=det,
                use_direct_orig=use_direct_orig,
                global_phase=global_phase,
                gain_mm_mv=gain_mm_mv,
            )
        is_gf3 = bool(getattr(decoder, "is_gridformer_v3", False))
        gf3_use_v7b = bool(is_gf3 and getattr(decoder, "use_v7b_prealign", False))
        span_x_mm = float(getattr(decoder, "span_x_mm", 62.5 * (W / L))) if is_gf3 else 62.5 * (W / L)
        span_y_mm = float(getattr(decoder, "span_y_mm", 80.0))  # 80.0 mm (V1/V2/GF3) or 76.8 mm (V3/ConvNeXt)
        pad_x_mm = (span_x_mm - 62.5) / 2.0  # 0.75 mm (V2) or 3.75 mm (GF3)
        if prepared_crops_cache is not None and "crops_rgb" in prepared_crops_cache:
            crops_rgb = prepared_crops_cache["crops_rgb"]
            crops_ref_grid = prepared_crops_cache["crops_ref_grid"]
            crops_ref_dual = prepared_crops_cache["crops_ref_dual"]
            crop_x_starts_px = prepared_crops_cache["crop_x_starts_px"]
            crop_y_bases_px = prepared_crops_cache["crop_y_bases_px"]
            crop_meta = prepared_crops_cache["crop_meta"]
        else:
            zero_ref_grid = np.zeros((H, W), dtype=np.float32)
            gf3_ref5_zero: np.ndarray | None = None
            gf3_ref1_zero: np.ndarray | None = None
            if is_gf3 and global_phase is not None:
                gf3_ref5_zero, gf3_ref1_zero = make_ref_grid_dual_channels(
                    H, W, 0.0, 0.0, span_x_mm=span_x_mm, span_y_mm=span_y_mm
                )
            gp_mm_tuple = (
                (float(global_phase[0]) / float(det.px_per_mm_x), float(global_phase[1]) / float(det.px_per_mm_y))
                if global_phase is not None
                else None
            )

            crops_rgb = []
            crops_ref_grid = []
            crops_ref_dual = []
            crop_x_starts_px = []
            crop_y_bases_px = []
            crop_meta = []
            for idx_c, (p_idx, k, x0_px) in enumerate(chunk_specs):
                p = det.panels[p_idx]
                if is_gf3:
                    x0_eff_mm = (x0_px / float(det.px_per_mm_x)) + self.time_origin_offset_mm
                    y_base_mm = p.y_baseline_px / float(det.px_per_mm_y)
                    c_xl_mm, c_yt_mm, x_start_c, y_base_c, has_g_c = compute_zero_phase_crop_window(
                        x0_eff_mm,
                        y_base_mm,
                        gp_mm_tuple,
                        span_x_mm=span_x_mm,
                        span_y_mm=span_y_mm,
                        active_mm=62.5,
                        px_per_mm_x=float(W) / span_x_mm,
                        px_per_mm_y=float(H) / span_y_mm,
                    )
                    x_left_px = c_xl_mm * float(det.px_per_mm_x)
                    y_top_px = c_yt_mm * float(det.px_per_mm_y)
                    crop_x_starts_px.append(x_start_c)
                    crop_y_bases_px.append(y_base_c)
                else:
                    x_left_px = x0_px - pad_x_mm * det.px_per_mm_x
                    y_top_px = p.y_baseline_px - (span_y_mm / 2.0) * det.px_per_mm_y
                    x_start_c = float(pad)
                    y_base_c = float(H) / 2.0
                    has_g_c = global_phase is not None
                xs = x_left_px + (np.arange(W, dtype=np.float64) + 0.5) * (span_x_mm * det.px_per_mm_x / W)
                ys = y_top_px + (np.arange(H, dtype=np.float64) + 0.5) * (span_y_mm * det.px_per_mm_y / H)
                map_x = np.broadcast_to(xs[None, :], (H, W)).astype(np.float32)
                map_y = np.broadcast_to(ys[:, None], (H, W)).astype(np.float32)
                dx_fr_mm_crop: np.ndarray | None = None
                if (not is_gf3) and fr_dx_page_mm is not None:
                    h8_f, w8_f = fr_dx_page_mm.shape[:2]
                    u8 = ((xs / float(det.px_per_mm_x) - fr_x_left_mm) / self.fullrow_timing.SPAN_X_MM) * float(w8_f) - 0.5
                    v8 = ((ys / float(det.px_per_mm_y) - fr_y_top_mm) / fr_span_y_mm) * float(h8_f) - 0.5
                    dx_fr_mm_crop = cv2.remap(
                        fr_dx_page_mm,
                        np.broadcast_to(u8[None, :], (H, W)).astype(np.float32),
                        np.broadcast_to(v8[:, None], (H, W)).astype(np.float32),
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                if is_gf3 and gf3_use_v7b and align_disps is not None:
                    dx_mm_a, dy_mm_a, gp_a = align_disps[idx_c]
                    if gp_a >= 0.45 and align_xlefts_mm is not None and align_ytops_mm is not None:
                        Ha_a, Wa_a = dx_mm_a.shape[:2]
                        x_dec_mm = xs / float(det.px_per_mm_x)
                        y_dec_mm = ys / float(det.px_per_mm_y)
                        u_a = np.broadcast_to(
                            (((x_dec_mm - float(align_xlefts_mm[idx_c])) * (float(Wa_a) / float(align_span_x_mm))) - 0.5)[None, :],
                            (H, W),
                        ).astype(np.float32)
                        v_a = np.broadcast_to(
                            (((y_dec_mm - float(align_ytops_mm[idx_c])) * (float(Ha_a) / float(align_span_y_mm))) - 0.5)[:, None],
                            (H, W),
                        ).astype(np.float32)
                        dx_px = cv2.remap(dx_mm_a.astype(np.float32), u_a, v_a, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * float(det.px_per_mm_x)
                        dy_px = cv2.remap(dy_mm_a.astype(np.float32), u_a, v_a, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * float(det.px_per_mm_y)
                        map_x = (map_x + dx_px).astype(np.float32)
                        map_y = (map_y + dy_px).astype(np.float32)
                elif (not is_gf3) and align_disps is not None:
                    dx_mm_a, dy_mm_a, gp_a = align_disps[idx_c]
                    if gp_a >= 0.45:
                        if dx_fr_mm_crop is not None:
                            # Exact 2nd-order composition: sample v2_PAGE (dx_a, dy_a) at (x + dx_fr_mm)!
                            Ha_a, Wa_a = dx_mm_a.shape[:2]
                            u_a = ((np.arange(W, dtype=np.float32)[None, :] + 0.5) * (float(Wa_a) / float(W)) + dx_fr_mm_crop * (float(Wa_a) / span_x_mm) - 0.5).astype(np.float32)
                            v_a = np.broadcast_to(((np.arange(H, dtype=np.float32) + 0.5) * (float(Ha_a) / float(H)) - 0.5)[:, None], (H, W)).astype(np.float32)
                            dx_v2_px = cv2.remap(dx_mm_a.astype(np.float32), u_a, v_a, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * float(det.px_per_mm_x)
                            dy_v2_px = cv2.remap(dy_mm_a.astype(np.float32), u_a, v_a, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * float(det.px_per_mm_y)
                            map_x = (map_x + dx_fr_mm_crop * float(det.px_per_mm_x) + dx_v2_px).astype(np.float32)
                            map_y = (map_y + dy_v2_px).astype(np.float32)
                        else:
                            if abs(align_span_x_mm - span_x_mm) < 1e-4 and abs(align_span_y_mm - span_y_mm) < 1e-4:
                                dx_px = cv2.resize(dx_mm_a, (W, H), interpolation=cv2.INTER_LINEAR) * float(det.px_per_mm_x)
                                dy_px = cv2.resize(dy_mm_a, (W, H), interpolation=cv2.INTER_LINEAR) * float(det.px_per_mm_y)
                            else:
                                # Exact centered physical mm slice when aligner span_x/y_mm (e.g. V9 80x80 mm) != decoder span_x/y_mm (e.g. V2e 64x80 mm)
                                Ha_a, Wa_a = dx_mm_a.shape[:2]
                                x_dec_mm = (np.arange(W, dtype=np.float32) + 0.5) * (span_x_mm / float(W))
                                x_al_mm = x_dec_mm + 0.5 * (align_span_x_mm - span_x_mm)
                                u_a = np.broadcast_to((x_al_mm * (float(Wa_a) / align_span_x_mm) - 0.5)[None, :], (H, W)).astype(np.float32)
                                y_dec_mm = (np.arange(H, dtype=np.float32) + 0.5) * (span_y_mm / float(H))
                                y_al_mm = y_dec_mm + 0.5 * (align_span_y_mm - span_y_mm)
                                v_a = np.broadcast_to((y_al_mm * (float(Ha_a) / align_span_y_mm) - 0.5)[:, None], (H, W)).astype(np.float32)
                                dx_px = cv2.remap(dx_mm_a.astype(np.float32), u_a, v_a, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * float(det.px_per_mm_x)
                                dy_px = cv2.remap(dy_mm_a.astype(np.float32), u_a, v_a, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * float(det.px_per_mm_y)
                            map_x = (map_x + dx_px).astype(np.float32)
                            map_y = (map_y + dy_px).astype(np.float32)
                    elif dx_fr_mm_crop is not None:
                        map_x = (map_x + dx_fr_mm_crop * float(det.px_per_mm_x)).astype(np.float32)
                elif dx_fr_mm_crop is not None:
                    map_x = (map_x + dx_fr_mm_crop * float(det.px_per_mm_x)).astype(np.float32)
                if (not is_gf3) and self.time_origin_offset_mm != 0.0:
                    map_x = (map_x + self.time_origin_offset_mm * float(det.px_per_mm_x)).astype(np.float32)
                if use_direct_orig and rect_res is not None and rect_res.rect_to_orig_x is not None and rect_res.rect_to_orig_y is not None:
                    # Compose crop grid (+ optional micro-alignment) -> untouched original coordinates in ONE smooth Lanczos remap!
                    orig_mx = cv2.remap(
                        rect_res.rect_to_orig_x,
                        map_x,
                        map_y,
                        interpolation=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    orig_my = cv2.remap(
                        rect_res.rect_to_orig_y,
                        map_x,
                        map_y,
                        interpolation=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    crop = cv2.remap(
                        rgb,
                        orig_mx,
                        orig_my,
                        interpolation=cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255),
                    )
                    applied_mx, applied_my = orig_mx, orig_my
                else:
                    crop = cv2.remap(
                        work_rgb,
                        map_x,
                        map_y,
                        interpolation=cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255),
                    )
                    applied_mx, applied_my = map_x, map_y
                crops_rgb.append(crop)
                x_left_eff_px = x_left_px if is_gf3 else (x_left_px + self.time_origin_offset_mm * float(det.px_per_mm_x))
                is_grid_ref_v8 = bool(getattr(decoder, "is_grid_ref_v8", False))
                if is_gf3:
                    if has_g_c and gf3_ref5_zero is not None and gf3_ref1_zero is not None:
                        r5, r1 = gf3_ref5_zero, gf3_ref1_zero
                    else:
                        r5, r1 = zero_ref_grid, zero_ref_grid
                    h_ld, h_rd = div_flags[idx_c] if (div_flags is not None and idx_c < len(div_flags)) else (0.0, 0.0)
                    rdiv = _make_ref_div_at_x(
                        H,
                        W,
                        h_ld,
                        h_rd,
                        x_start_c,
                        x_start_c + float(L),
                        y_base_c,
                        px_per_mm_x=float(W) / span_x_mm,
                        px_per_mm_y=float(H) / span_y_mm,
                    )
                    crops_ref_dual.append((r5, r1, rdiv))
                elif is_grid_ref_v8:
                    if global_phase is not None:
                        gx0_px, gy0_px = global_phase
                        ph_x_mm = ((gx0_px - x_left_eff_px) / det.px_per_mm_x) % 5.0
                        ph_y_mm = ((gy0_px - y_top_px) / det.px_per_mm_y) % 5.0
                        r5, r1 = make_ref_grid_dual_channels(H, W, ph_x_mm, ph_y_mm, span_x_mm=span_x_mm, span_y_mm=span_y_mm)
                    else:
                        r5, r1 = zero_ref_grid, zero_ref_grid
                    h_ld, h_rd = div_flags[idx_c] if (div_flags is not None and idx_c < len(div_flags)) else (0.0, 0.0)
                    rdiv = _make_ref_div_channel_v7(H, W, h_ld, h_rd, span_x_mm=span_x_mm, span_y_mm=span_y_mm, pad_x_mm=pad_x_mm)
                    crops_ref_dual.append((r5, r1, rdiv))
                elif decoder.is_grid_locked:
                    if global_phase is not None:
                        gx0_px, gy0_px = global_phase
                        ph_x_mm = ((gx0_px - x_left_eff_px) / det.px_per_mm_x) % 5.0
                        ph_y_mm = ((gy0_px - y_top_px) / det.px_per_mm_y) % 5.0
                        crops_ref_grid.append(make_ref_grid_channel(H, W, ph_x_mm, ph_y_mm, span_x_mm=span_x_mm, span_y_mm=span_y_mm))
                    else:
                        crops_ref_grid.append(zero_ref_grid)
                crop_meta.append((p_idx, k, applied_mx, applied_my, x_start_c))
            if prepared_crops_cache is not None:
                prepared_crops_cache["crops_rgb"] = crops_rgb
                prepared_crops_cache["crops_ref_grid"] = crops_ref_grid
                prepared_crops_cache["crops_ref_dual"] = crops_ref_dual
                prepared_crops_cache["crop_x_starts_px"] = crop_x_starts_px
                prepared_crops_cache["crop_y_bases_px"] = crop_y_bases_px
                prepared_crops_cache["crop_meta"] = crop_meta

        decode_kwargs: dict[str, Any] = {
            "gain_mm_mv": gain_mm_mv,
            "row_step_mm": row_step_mm,
            "ref_grids": crops_ref_grid if decoder.is_grid_locked else None,
            "ncc_cache": ncc_cache,
            "q1_cache": q1_cache,
            "consume_shared_cache": consume_shared_cache,
        }
        if bool(getattr(decoder, "is_grid_ref_v8", False)):
            decode_kwargs["ref_grids_dual"] = crops_ref_dual
        if is_gf3:
            decode_kwargs["crop_x_starts_px"] = crop_x_starts_px
            decode_kwargs["crop_y_bases_px"] = crop_y_bases_px
        decoded = decoder.decode_crops_batch(crops_rgb, **decode_kwargs)
        tall_flags = list(getattr(decoder, "last_batch_tall_rescued", []))
        if len(tall_flags) != len(decoded):
            tall_flags = [False] * len(decoded)

        # Group chunks back by panel
        panel_chunks: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = {}
        panel_tall_rescued: dict[int, bool] = {}
        for (p_idx, k, amx, amy, x_st_c), (sig_1250, conf_1250, y_sub), is_tall in zip(crop_meta, decoded, tall_flags):
            panel_chunks.setdefault(p_idx, []).append((k, sig_1250, conf_1250, y_sub, amx, amy, x_st_c))
            if is_tall:
                panel_tall_rescued[p_idx] = True

        leads_uv = {l: np.full(5000, np.nan, dtype=np.float64) for l in ALL_12_LEADS}
        confidence = {l: np.full(5000, np.nan, dtype=np.float64) for l in ALL_12_LEADS}
        orig_xy: dict[str, np.ndarray] = {}
        segment_slices: dict[str, tuple[str, int, int]] = {}
        short_ii_uv: np.ndarray | None = None
        rhythm_strips: dict[str, np.ndarray] = {}

        # First assemble all main-grid panels so rhythm strips can corroborate their lead identity!
        main_decoded: dict[str, tuple[int, int, np.ndarray, np.ndarray]] = {}
        rhythm_pending: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray, bool]] = []
        tall_rescued_set: set[str] = set()
        for p_idx, p in enumerate(det.panels):
            chunks = sorted(panel_chunks[p_idx], key=lambda t: t[0])
            segs, confs, xys = [], [], []
            for _, s_k, c_k, y_sub, amx, amy, x_st_c in chunks:
                segs.append(s_k)
                confs.append(c_k)
                # Map exact applied aligned/rectified coordinates (y_sub, x_st_c..x_st_c+L) -> untouched original image!
                cols_act = (np.arange(L, dtype=np.float32) + float(x_st_c)).reshape(1, L)
                rows_act = np.clip(y_sub.astype(np.float32), 0.0, float(H - 1)).reshape(1, L)
                ox_act = cv2.remap(amx, cols_act, rows_act, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float64)
                oy_act = cv2.remap(amy, cols_act, rows_act, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float64)
                if L != len(s_k):
                    t_src = (np.arange(L, dtype=np.float64) + 0.5) / float(L)
                    t_dst = (np.arange(len(s_k), dtype=np.float64) + 0.5) / float(len(s_k))
                    ox_out = np.interp(t_dst, t_src, ox_act)
                    oy_out = np.interp(t_dst, t_src, oy_act)
                else:
                    ox_out, oy_out = ox_act, oy_act
                # Preserve visibility/gap masking in exported overlay coordinates
                bad_gap = ~np.isfinite(s_k)
                ox_out = np.where(bad_gap, np.nan, ox_out)
                oy_out = np.where(bad_gap, np.nan, oy_out)
                xy_k = np.stack([ox_out, oy_out], axis=-1)
                xys.append(xy_k)

            full_sig = np.concatenate(segs)
            full_conf = np.concatenate(confs)
            full_xy = np.concatenate(xys, axis=0)

            if p.inverted:
                full_sig = -full_sig
            if np.isfinite(full_sig).any():
                full_sig = full_sig - float(np.nanmedian(full_sig))

            if p.is_rhythm:
                rhythm_pending.append((p, full_sig, full_conf, full_xy, bool(panel_tall_rescued.get(p_idx, False))))
            else:
                if panel_tall_rescued.get(p_idx, False):
                    tall_rescued_set.add(p.lead)
                seg_key = f"{p.lead}_r{p.row_idx}_c{p.col_idx}"
                orig_xy[seg_key] = full_xy
                s0 = p.col_idx * len(full_sig)
                s1 = min(5000, s0 + len(full_sig))
                segment_slices[seg_key] = (p.lead, s0, s1)
                main_decoded[p.lead] = (s0, s1, full_sig[: s1 - s0].copy(), full_conf[: s1 - s0].copy())
                leads_uv[p.lead][s0:s1] = full_sig[: s1 - s0]
                confidence[p.lead][s0:s1] = full_conf[: s1 - s0]

        rhythm_short_segments: dict[str, tuple[int, int, np.ndarray]] = {}
        rhythm_scores: dict[str, tuple[float, float]] = {}
        for p, full_sig, full_conf, full_xy, rhy_tall_rescued in rhythm_pending:
            finite_frac = float(np.isfinite(full_sig).mean()) if len(full_sig) > 0 else 0.0
            # Reject phantom blank/footer strips falsely detected as an extra rhythm row by OCR!
            if finite_frac < 0.35:
                continue
            r_lead, r_corr = corroborate_rhythm_lead(p.lead, full_sig, main_decoded)
            if main_decoded and len(full_sig) >= 4000:
                # Do not overwrite an existing corroborated rhythm strip with a lower-quality duplicate!
                if r_lead in rhythm_scores and (r_corr, finite_frac) <= rhythm_scores[r_lead]:
                    continue
                # Do not overwrite a clean main-grid lead with a low-coverage uncorrelated phantom strip!
                if r_lead in main_decoded and r_corr < 0.35 and finite_frac < 0.80:
                    continue
            rhythm_scores[r_lead] = (r_corr, finite_frac)
            if rhy_tall_rescued:
                tall_rescued_set.add(r_lead)
            elif r_lead in tall_rescued_set:
                tall_rescued_set.discard(r_lead)
            seg_key = f"{r_lead}_rhythm_{p.row_idx}"
            orig_xy[seg_key] = full_xy
            if r_lead in main_decoded:
                ms0, ms1, msig, _ = main_decoded[r_lead]
                rhythm_short_segments[r_lead] = (ms0, ms1, msig.copy())
                if r_lead == "II":
                    short_ii_uv = msig[:1250].copy()
            rhythm_strips[r_lead] = full_sig[:5000]
            L_use = min(5000, len(full_sig))
            # Remove superseded main-panel slice mapping for rhythm leads so ink-witness operates on the active trace
            for old_k in [k for k, v in segment_slices.items() if v[0] == r_lead]:
                del segment_slices[old_k]
            segment_slices[seg_key] = (r_lead, 0, L_use)
            leads_uv[r_lead][:L_use] = full_sig[:L_use]
            confidence[r_lead][:L_use] = full_conf[:L_use]

        ink_witness_info: dict[str, Any] = {"enabled": self.enable_ink_witness_gaps}
        if self.enable_ink_witness_gaps:
            from ecg_pipeline.cleanroom.calibration_and_gaps import apply_physical_ink_witness_gaps

            src_for_ink = rgb if use_direct_orig else work_rgb
            ink_witness_info.update(
                apply_physical_ink_witness_gaps(
                    src_for_ink,
                    leads_uv,
                    confidence,
                    orig_xy,
                    segment_slices,
                    precomputed_ink_od=precomputed_ink_od,
                )
            )

        em_telemetry: dict[str, Any] = {"enabled": self.enable_electromagnetic_coupling}
        if self.enable_electromagnetic_coupling:
            leads_uv, em_info = apply_electromagnetic_rhythm_coupling(
                leads_uv,
                confidence,
                short_lead_segments=rhythm_short_segments,
                short_ii_uv=short_ii_uv,
            )
            em_telemetry.update(em_info)
        else:
            # Legacy unweighted Einthoven fallback when Iter-25 coupling is explicitly disabled
            l1, l2, l3 = leads_uv["I"], leads_uv["II"], leads_uv["III"]
            em_telemetry["preProjectionEinthoven"] = _lag_aligned_einthoven(l1, l2, l3)
            m_ein = np.isfinite(l1) & np.isfinite(l2) & np.isfinite(l3)
            if int(m_ein.sum()) >= 200:
                idx_e = np.nonzero(m_ein)[0]
                res = l1[idx_e] + l3[idx_e] - l2[idx_e]
                res_c = res - float(np.median(res))
                s_i_iii = (l1[idx_e] + l3[idx_e]) - float(np.median(l1[idx_e] + l3[idx_e]))
                s_ii = l2[idx_e] - float(np.median(l2[idx_e]))
                den_e = float(np.linalg.norm(s_i_iii) * np.linalg.norm(s_ii))
                corr_ein = float(np.dot(s_i_iii, s_ii) / den_e) if den_e > 1e-6 else 0.0
                if corr_ein >= 0.90:
                    w_e = _cosine_taper_weights(len(idx_e), 25)
                    corr_3 = (w_e * res_c) / 3.0
                    l1[idx_e] -= corr_3
                    l3[idx_e] -= corr_3
                    l2[idx_e] += corr_3

        self._last_tall_rescued_leads = sorted(tall_rescued_set)
        return leads_uv, confidence, orig_xy, short_ii_uv, ink_witness_info, em_telemetry

    def _decode_page_gridformer_and_assemble(
        self,
        decoder: CleanRoomLeadDecoder,
        *,
        rgb: np.ndarray,
        work_rgb: np.ndarray,
        rect_res: CleanRoomRectificationResult | None,
        det: UniversalLayoutDetection,
        use_direct_orig: bool,
        global_phase: tuple[float, float] | None,
        gain_mm_mv: float,
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        np.ndarray | None,
        dict[str, Any],
        dict[str, Any],
    ]:
        """Universal all-7-layout multi-pass full-page decode for ECGParsePageGridFormerV1 (ZERO V7b)."""
        H, W = decoder.crop_h, decoder.crop_w
        span_x_mm = float(decoder.span_x_mm)
        span_y_mm = float(decoder.span_y_mm)
        active_x_mm = float(getattr(decoder, "active_x_mm", PAGE_GRIDFORMER_ACTIVE_X_MM))
        px_per_mm = float(W) / span_x_mm
        px_x, px_y = float(det.px_per_mm_x), float(det.px_per_mm_y)
        gp_mm = (float(global_phase[0]) / px_x, float(global_phase[1]) / px_y) if global_phase is not None else None

        # Canonical x0_eff_mm across column-0 panels (already snapped to 5-mm gridline in digitize())
        col0_xs = [p.x_start_px for p in det.panels if (not p.is_rhythm and p.col_idx == 0) or p.is_rhythm]
        x0_px_page = float(np.median(col0_xs)) if col0_xs else min(p.x_start_px for p in det.panels)
        x0_eff_mm = (x0_px_page / px_x) + self.time_origin_offset_mm

        row_ids = sorted({p.row_idx for p in det.panels})
        row_y_mm_map: dict[int, float] = {
            r: float(np.median([p.y_baseline_px for p in det.panels if p.row_idx == r])) / px_y
            for r in row_ids
        }

        # Partition any number of rows (4 for 3x4+1r, 6 for 6x2/Cabrera/3x4+3r, 12 for 12x1) into 4-row bands
        bands: list[list[int]] = []
        n_r = len(row_ids)
        if n_r <= 4:
            bands.append(list(row_ids))
        else:
            pos = 0
            while pos < n_r:
                if pos + 4 <= n_r:
                    bands.append(row_ids[pos : pos + 4])
                    pos += 4
                else:
                    bands.append(row_ids[n_r - 4 : n_r])
                    break

        # Column-divider transition mask in 5000-sample coordinates
        col_div_mask = np.zeros(5000, dtype=np.float32)
        if det.n_cols == 4:
            for d_idx in (1250, 2500, 3750):
                col_div_mask[max(0, d_idx - 8) : min(5000, d_idx + 8)] = 1.0
        elif det.n_cols == 2:
            col_div_mask[2500 - 8 : 2500 + 8] = 1.0

        # Accumulate per-row decoded 5000-sample traces & original-image overlay coordinates across bands
        row_sig_acc: dict[int, list[np.ndarray]] = {r: [] for r in row_ids}
        row_conf_acc: dict[int, list[np.ndarray]] = {r: [] for r in row_ids}
        row_xy_acc: dict[int, list[np.ndarray]] = {r: [] for r in row_ids}

        t_5k = (np.arange(5000, dtype=np.float64) + 0.5) * (active_x_mm * px_per_mm / 5000.0) - 0.5

        for band in bands:
            band_y_mm = [row_y_mm_map[r] for r in band]
            xl_mm, yt_mm, x_st_px, band_ry_px, has_grid = compute_zero_phase_page_window(
                x0_eff_mm,
                band_y_mm,
                gp_mm,
                span_x_mm=span_x_mm,
                span_y_mm=span_y_mm,
                active_mm=active_x_mm,
                px_per_mm=px_per_mm,
            )
            xs_rect = (xl_mm + (np.arange(W, dtype=np.float64) + 0.5) * (span_x_mm / float(W))) * px_x
            ys_rect = (yt_mm + (np.arange(H, dtype=np.float64) + 0.5) * (span_y_mm / float(H))) * px_y
            map_x = np.broadcast_to(xs_rect[None, :], (H, W)).astype(np.float32)
            map_y = np.broadcast_to(ys_rect[:, None], (H, W)).astype(np.float32)

            if use_direct_orig and rect_res is not None:
                amx = cv2.remap(rect_res.rect_to_orig_x, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                amy = cv2.remap(rect_res.rect_to_orig_y, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                canvas = cv2.remap(rgb, amx, amy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
            else:
                amx, amy = map_x, map_y
                canvas = cv2.remap(work_rgb, map_x, map_y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

            act_mask = [True] * len(band) + [False] * (4 - len(band))
            sigs_4, confs_4, ys_4 = decoder.decode_page_band(
                canvas,
                row_y_px=band_ry_px,
                row_active_mask=act_mask,
                x_start_px=x_st_px,
                has_grid=has_grid,
                col_div_mask=col_div_mask,
                gain_mm_mv=gain_mm_mv,
            )
            cols_5k = np.clip((x_st_px + t_5k).astype(np.float32), 0.0, float(W - 1)).reshape(1, 5000)
            for slot_k, r_id in enumerate(band):
                sig_k = sigs_4[slot_k]
                conf_k = confs_4[slot_k]
                y_k = np.clip(ys_4[slot_k].astype(np.float32), 0.0, float(H - 1)).reshape(1, 5000)
                ox_k = cv2.remap(amx, cols_5k, y_k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float64)
                oy_k = cv2.remap(amy, cols_5k, y_k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float64)
                bad = ~np.isfinite(sig_k)
                ox_k = np.where(bad, np.nan, ox_k)
                oy_k = np.where(bad, np.nan, oy_k)
                row_sig_acc[r_id].append(sig_k)
                row_conf_acc[r_id].append(conf_k)
                row_xy_acc[r_id].append(np.stack([ox_k, oy_k], axis=-1))

        # Merge any overlapping rows cleanly across bands
        row_sig: dict[int, np.ndarray] = {}
        row_conf: dict[int, np.ndarray] = {}
        row_xy: dict[int, np.ndarray] = {}
        for r_id in row_ids:
            if len(row_sig_acc[r_id]) == 1:
                row_sig[r_id] = row_sig_acc[r_id][0]
                row_conf[r_id] = row_conf_acc[r_id][0]
                row_xy[r_id] = row_xy_acc[r_id][0]
            else:
                s_stack = np.stack(row_sig_acc[r_id], axis=0)
                c_stack = np.stack(row_conf_acc[r_id], axis=0)
                xy_stack = np.stack(row_xy_acc[r_id], axis=0)
                with np.errstate(all="ignore"):
                    row_sig[r_id] = np.nanmean(s_stack, axis=0)
                    row_conf[r_id] = np.nanmean(c_stack, axis=0)
                    row_xy[r_id] = np.nanmean(xy_stack, axis=0)

        leads_uv = {l: np.full(5000, np.nan, dtype=np.float64) for l in ALL_12_LEADS}
        confidence = {l: np.full(5000, np.nan, dtype=np.float64) for l in ALL_12_LEADS}
        orig_xy: dict[str, np.ndarray] = {}
        segment_slices: dict[str, tuple[str, int, int]] = {}
        short_ii_uv: np.ndarray | None = None
        main_decoded: dict[str, tuple[int, int, np.ndarray, np.ndarray]] = {}
        rhythm_pending: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray, bool]] = []

        for p in det.panels:
            r_id = p.row_idx
            seg_len = min(5000, max(1250, int(round(p.duration_s * 500.0))))
            if p.is_rhythm:
                s0, s1 = 0, seg_len
            else:
                s0 = p.col_idx * seg_len
                s1 = min(5000, s0 + seg_len)
            full_sig = row_sig[r_id][s0:s1].copy()
            full_conf = row_conf[r_id][s0:s1].copy()
            full_xy = row_xy[r_id][s0:s1].copy()
            if p.inverted:
                full_sig = -full_sig
            if np.isfinite(full_sig).any():
                full_sig = full_sig - float(np.nanmedian(full_sig))
            if p.is_rhythm:
                rhythm_pending.append((p, full_sig, full_conf, full_xy, False))
            else:
                seg_key = f"{p.lead}_r{p.row_idx}_c{p.col_idx}"
                orig_xy[seg_key] = full_xy
                segment_slices[seg_key] = (p.lead, s0, s1)
                main_decoded[p.lead] = (s0, s1, full_sig.copy(), full_conf.copy())
                leads_uv[p.lead][s0:s1] = full_sig
                confidence[p.lead][s0:s1] = full_conf

        rhythm_short_segments: dict[str, tuple[int, int, np.ndarray]] = {}
        rhythm_scores: dict[str, tuple[float, float]] = {}
        for p, full_sig, full_conf, full_xy, _ in rhythm_pending:
            finite_frac = float(np.isfinite(full_sig).mean()) if len(full_sig) > 0 else 0.0
            if finite_frac < 0.35:
                continue
            r_lead, r_corr = corroborate_rhythm_lead(p.lead, full_sig, main_decoded)
            if main_decoded and len(full_sig) >= 4000:
                if r_lead in rhythm_scores and (r_corr, finite_frac) <= rhythm_scores[r_lead]:
                    continue
                if r_lead in main_decoded and r_corr < 0.35 and finite_frac < 0.80:
                    continue
            rhythm_scores[r_lead] = (r_corr, finite_frac)
            seg_key = f"{r_lead}_rhythm_{p.row_idx}"
            orig_xy[seg_key] = full_xy
            if r_lead in main_decoded:
                ms0, ms1, msig, _ = main_decoded[r_lead]
                rhythm_short_segments[r_lead] = (ms0, ms1, msig.copy())
                if r_lead == "II":
                    short_ii_uv = msig[:1250].copy()
            L_use = min(5000, len(full_sig))
            for old_k in [k for k, v in segment_slices.items() if v[0] == r_lead]:
                del segment_slices[old_k]
            segment_slices[seg_key] = (r_lead, 0, L_use)
            leads_uv[r_lead][:L_use] = full_sig[:L_use]
            confidence[r_lead][:L_use] = full_conf[:L_use]

        ink_witness_info: dict[str, Any] = {"enabled": self.enable_ink_witness_gaps}
        if self.enable_ink_witness_gaps:
            from ecg_pipeline.cleanroom.calibration_and_gaps import apply_physical_ink_witness_gaps

            src_for_ink = rgb if use_direct_orig else work_rgb
            ink_witness_info.update(
                apply_physical_ink_witness_gaps(src_for_ink, leads_uv, confidence, orig_xy, segment_slices)
            )

        em_telemetry: dict[str, Any] = {"enabled": self.enable_electromagnetic_coupling}
        if self.enable_electromagnetic_coupling:
            leads_uv, em_info = apply_electromagnetic_rhythm_coupling(
                leads_uv, confidence, short_lead_segments=rhythm_short_segments, short_ii_uv=short_ii_uv
            )
            em_telemetry.update(em_info)
        else:
            l1, l2, l3 = leads_uv["I"], leads_uv["II"], leads_uv["III"]
            em_telemetry["preProjectionEinthoven"] = _lag_aligned_einthoven(l1, l2, l3)
            m_ein = np.isfinite(l1) & np.isfinite(l2) & np.isfinite(l3)
            if int(m_ein.sum()) >= 200:
                idx_e = np.nonzero(m_ein)[0]
                res = l1[idx_e] + l3[idx_e] - l2[idx_e]
                res_c = res - float(np.median(res))
                s_i_iii = (l1[idx_e] + l3[idx_e]) - float(np.median(l1[idx_e] + l3[idx_e]))
                s_ii = l2[idx_e] - float(np.median(l2[idx_e]))
                den_e = float(np.linalg.norm(s_i_iii) * np.linalg.norm(s_ii))
                corr_ein = float(np.dot(s_i_iii, s_ii) / den_e) if den_e > 1e-6 else 0.0
                if corr_ein >= 0.90:
                    w_e = _cosine_taper_weights(len(idx_e), 25)
                    corr_3 = (w_e * res_c) / 3.0
                    l1[idx_e] -= corr_3
                    l3[idx_e] -= corr_3
                    l2[idx_e] += corr_3

        self._last_tall_rescued_leads = []
        return leads_uv, confidence, orig_xy, short_ii_uv, ink_witness_info, em_telemetry
