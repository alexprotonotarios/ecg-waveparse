"""WaveParseGridAlignerV9 — 100% 0%-D0 MIT-Safe, Zero-BatchNorm, Native 20 px/mm Dual-Pass Grid Aligner.

Designed directly from Cycle 16D + Phase 0 causal forensics:
  1. Full 80.0 x 80.0 mm horizontal/vertical span (`512 x 1600`, exact `20.0 px/mm = 1.000 samp/px` X,
     `6.4 px/mm` Y, `16` full `5-mm` boxes = exact flip-TTA symmetry, zero border clamping around
     `62.5 mm` active panels and `Col-1/2/3` interior dividers).
  2. Pass 1 (Coarse `±1.85 mm` X, `±1.20 mm` Y at `10 & 5 px/mm`):
     Learnable ink-blind grid CNN + purely image-dependent Black-K divider CNN (no `ref_div` stem
     leak) -> flip-symmetric multi-scale 1D Windowed-NCC -> 2-block 2D Axial Transformer (`32 x 100`)
     -> clean Legendre-3 `[1, y, 0.5*(3y^2-1)]` vertical pooling -> 1D Column Transformer (`200` tok)
     -> coarse soft-argmax expectation (`0.20 mm/bin`, `±2.00 mm` capture) + tilt/bend + Legendre-2 `dy`.
  3. Pass 2 (Unwrapped native `20.0 px/mm = 0.05 mm/bin` residual `±0.50 mm` X, `±0.30 mm` Y):
     Warps raw `512 x 1600` RGB by `(dx_coarse.detach(), dy_coarse.detach())` ONCE and extracts FRESH
     learnable `20 px/mm` grid + Black-K divider NCC (`rx=10 -> ±0.50 mm`, `2.5x` wider than V6's divider
     NCC) + arbitrary-phase non-ink-luminance tall-column quadrature (`1.0 mm`, `1.8 mm`, `26 x 1.4 mm`).
     **ZERO Pass-1 skip connection enters Pass-2**, making it structurally impossible to learn an
     `|dx_coarse| ≈ 0` (`is_flat`) gate shortcut!
     A 2-layer 1D Horizontal Column Transformer (`200` tok, `80 mm` spectral RF) fused with a crisp `k=3`
     (`0.20 mm/col`) branch lets Pass-2 separate periodic `165-225 DPI` raster sawtooth beat from real
     localized `5-mm` roller pinches, diagonal sheet-fed cliffs, and smooth curved 3D phone warps.
  4. Unified pull-back sign convention (exact match to V7b, GridFormerV6, and `pipeline.py`):
       `img_obs(y, x) = img_canon(y - dy_px, x - dx_px)`
       unwarp: `img_canon_hat(y, x) = img_obs(y + dy_px, x + dx_px)`
  5. Outputs strictly `0.000000` flow when `ref_5mm` is absent (gridless ECGs) and satisfies exact
     horizontal flip equivariance for `2x` flip-TTA.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ecg_pipeline.cleanroom.models import (
    GridGuidedShift2D,
    InDecoderGridNCCWarp,
    WaveParseGridFormerV3,
    _ConvGnSiLU,
    _TransformerBlock1D,
    _fixed_black_k_2ch,
    _odd_pool_k,
    _sym_box_ncc_1d_x,
    _sym_box_ncc_1d_y,
    _sym_div_ncc_1d_x,
)
from ecg_pipeline.cleanroom.synth_data import make_ref_grid_dual_channels

ALIGN_V9_H = 512
ALIGN_V9_W = 1600
FLOW_V9_H = 64
FLOW_V9_W = 400
ALIGN_V9_SPAN_X_MM = 80.0
ALIGN_V9_SPAN_Y_MM = 80.0
ALIGN_V9_ACTIVE_MM = 62.5
ALIGN_V9_PAD_X_MM = (ALIGN_V9_SPAN_X_MM - ALIGN_V9_ACTIVE_MM) / 2.0  # 8.75 mm


def make_ref_div_v9(
    h: int,
    w: int,
    has_left_div: float,
    has_right_div: float,
    *,
    span_x_mm: float = ALIGN_V9_SPAN_X_MM,
    span_y_mm: float = ALIGN_V9_SPAN_Y_MM,
    x_left_mm: float | None = None,
    x_right_mm: float | None = None,
    y_center_mm: float | None = None,
    sigma_x_mm: float = 0.16,
    half_h_mm: float = 5.5,
) -> np.ndarray:
    """Canonical aperiodic vertical panel-divider template matching exact panel boundaries (in mm)."""
    out = np.zeros((h, w), dtype=np.float32)
    if has_left_div < 0.5 and has_right_div < 0.5:
        return out
    xl = ALIGN_V9_PAD_X_MM if x_left_mm is None else float(x_left_mm)
    xr = (span_x_mm - ALIGN_V9_PAD_X_MM) if x_right_mm is None else float(x_right_mm)
    yc = (0.5 * span_y_mm) if y_center_mm is None else float(y_center_mm)
    xs_mm = (np.arange(w, dtype=np.float32) + 0.5) * np.float32(span_x_mm / float(w))
    ys_mm = (np.arange(h, dtype=np.float32) + 0.5) * np.float32(span_y_mm / float(h))
    y_env = np.exp(-0.5 * ((ys_mm - np.float32(yc)) / np.float32(0.65 * half_h_mm)) ** 4).astype(np.float32)
    x_prof = np.zeros(w, dtype=np.float32)
    if has_left_div >= 0.5:
        x_prof += np.exp(-0.5 * ((xs_mm - np.float32(xl)) / np.float32(sigma_x_mm)) ** 2)
    if has_right_div >= 0.5:
        x_prof += np.exp(-0.5 * ((xs_mm - np.float32(xr)) / np.float32(sigma_x_mm)) ** 2)
    return (y_env[:, None] * np.clip(x_prof, 0.0, 1.0)[None, :]).astype(np.float32)


def build_aligner_v9_input(
    rgb_hwc_u8: np.ndarray,
    phase_x_mm: float,
    phase_y_mm: float,
    has_grid: float,
    has_left_div: float,
    has_right_div: float,
    *,
    H: int = ALIGN_V9_H,
    W: int = ALIGN_V9_W,
    span_x_mm: float = ALIGN_V9_SPAN_X_MM,
    span_y_mm: float = ALIGN_V9_SPAN_Y_MM,
    x_left_mm: float | None = None,
    x_right_mm: float | None = None,
    y_center_mm: float | None = None,
) -> np.ndarray:
    """Build exact 6-channel `(6, H, W)` input `[R, G, B, ref_5mm, ref_1mm, ref_div]` (zero-bias resize)."""
    ih, iw = rgb_hwc_u8.shape[:2]
    if ih != H or iw != W:
        # Exact center-preserving resize (avoid cv2.INTER_AREA half-pixel parity bias)
        if ih > H * 1.3 or iw > W * 1.3:
            sx = max(0.0, 0.42 * (iw / float(W) - 1.0)) if iw > W else 0.0
            sy = max(0.0, 0.42 * (ih / float(H) - 1.0)) if ih > H else 0.0
            if sx > 0.05 or sy > 0.05:
                kx = max(3, int(2 * round(3.0 * sx) + 1)) if sx > 0.05 else 1
                ky = max(3, int(2 * round(3.0 * sy) + 1)) if sy > 0.05 else 1
                src = cv2.GaussianBlur(rgb_hwc_u8, (kx, ky), sigmaX=sx if sx > 0.05 else 0.0, sigmaY=sy if sy > 0.05 else 0.0)
            else:
                src = rgb_hwc_u8
        else:
            src = rgb_hwc_u8
        rgb_rs = cv2.resize(src, (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        rgb_rs = rgb_hwc_u8
    if has_grid >= 0.5:
        r5, r1 = make_ref_grid_dual_channels(
            H, W, float(phase_x_mm), float(phase_y_mm),
            span_x_mm=float(span_x_mm), span_y_mm=float(span_y_mm),
        )
    else:
        r5 = np.zeros((H, W), dtype=np.float32)
        r1 = np.zeros((H, W), dtype=np.float32)
    r_div = make_ref_div_v9(
        H, W, has_left_div, has_right_div,
        span_x_mm=float(span_x_mm), span_y_mm=float(span_y_mm),
        x_left_mm=x_left_mm, x_right_mm=x_right_mm, y_center_mm=y_center_mm,
    )
    return np.ascontiguousarray(
        np.concatenate(
            [
                rgb_rs.astype(np.float32).transpose(2, 0, 1) / 255.0,
                r5[None],
                r1[None],
                r_div[None],
            ],
            axis=0,
        ),
        dtype=np.float32,
    )


def _extract_phase_from_ref5(
    ref5: torch.Tensor,
    span_x_mm: float,
    span_y_mm: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover exact flip-equivariant `(ph_x_mm, ph_y_mm)` in `[-2.5, 2.5]` from canonical `ref_5mm`."""
    _, _, h, w = ref5.shape
    dev = ref5.device
    rf = ref5.float()
    px_prof = rf.mean(dim=2, keepdim=True)  # (B, 1, 1, W)
    py_prof = rf.mean(dim=3, keepdim=True)  # (B, 1, H, 1)
    x_mm = ((torch.arange(w, device=dev, dtype=torch.float32) + 0.5) * (float(span_x_mm) / float(w))).view(1, 1, 1, w)
    y_mm = ((torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * (float(span_y_mm) / float(h))).view(1, 1, h, 1)
    kx = 2.0 * math.pi / 5.0
    re_x = (px_prof * torch.cos(kx * x_mm)).mean(dim=3, keepdim=True)
    im_x = (px_prof * torch.sin(kx * x_mm)).mean(dim=3, keepdim=True)
    re_y = (py_prof * torch.cos(kx * y_mm)).mean(dim=2, keepdim=True)
    im_y = (py_prof * torch.sin(kx * y_mm)).mean(dim=2, keepdim=True)
    ph_x = torch.atan2(im_x, re_x + 1e-8) / kx
    ph_y = torch.atan2(im_y, re_y + 1e-8) / kx
    return ph_x, ph_y


def _extract_phased_quad_v9(
    rgb: torch.Tensor,
    ref5: torch.Tensor,
    has_grid: torch.Tensor,
    span_x_mm: float,
    span_y_mm: float,
    out_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flip-symmetric, arbitrary-phase non-ink-luminance sharp quadrature at native full RGB resolution.

    Supports pink/red, monochrome/thermal, and teal/blue hospital ECG grids while aggressively masking
    achromatic dark ECG waveform ink. Returns `(quad_15ch, w_clean_1ch)` at `out_hw`.
    """
    _, _, h, w = rgb.shape
    oh, ow = out_hw
    dev = rgb.device
    rf = rgb.float()
    r, g, bl = rf[:, 0:1], rf[:, 1:2], rf[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * bl
    chroma = torch.maximum(torch.maximum(r, g), bl) - torch.minimum(torch.minimum(r, g), bl)
    k_bg_y = _odd_pool_k(23, h)
    k_bg_x = _odd_pool_k(33, w)
    bg = F.avg_pool2d(lum, kernel_size=(k_bg_y, k_bg_x), stride=1, padding=(k_bg_y // 2, k_bg_x // 2))
    dark = (bg - lum).clamp_min(0.0)
    # 0.34 * bg preserves dark-gray monochrome 5-mm grids while cleanly masking black ECG traces
    ink_raw = ((dark > torch.maximum(0.34 * bg, torch.full_like(bg, 46.0 / 255.0))) & (chroma < 0.14)).float()
    ky_d, kx_d = _odd_pool_k(5, h), _odd_pool_k(11, w)
    ink_dil = F.max_pool2d(ink_raw, kernel_size=(ky_d, kx_d), stride=1, padding=(ky_d // 2, kx_d // 2))
    w_clean = (1.0 - ink_dil).clamp(0.0, 1.0)
    # Luminance + color-agnostic chromatic grid contrast (pink/red, teal/blue, orange, green, mono!)
    grid_sig = (dark + 0.75 * chroma) * w_clean

    ph_x, ph_y = _extract_phase_from_ref5(ref5, span_x_mm, span_y_mm)
    x_mm = ((torch.arange(w, device=dev, dtype=torch.float32) + 0.5) * (float(span_x_mm) / float(w))).view(1, 1, 1, w) - ph_x
    y_mm = ((torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * (float(span_y_mm) / float(h))).view(1, 1, h, 1) - ph_y

    py_pool = max(1, h // oh)
    px_pool = max(1, w // ow)

    def _pool(t: torch.Tensor) -> torch.Tensor:
        if t.shape[-2] == oh * py_pool and t.shape[-1] == ow * px_pool:
            return F.avg_pool2d(t, kernel_size=(py_pool, px_pool), stride=(py_pool, px_pool))
        return F.interpolate(t, size=(oh, ow), mode="bilinear", align_corners=False)

    w_o = _pool(w_clean)
    s_o = _pool(grid_sig)
    eps = 1e-4

    def _axis_quad(coord: torch.Tensor, period_mm: float, win_o: tuple[int, int], conf_half: float) -> tuple[torch.Tensor, torch.Tensor]:
        ky = _odd_pool_k(win_o[0], oh)
        kx = _odd_pool_k(win_o[1], ow)
        py, px = ky // 2, kx // 2
        ang = (2.0 * math.pi / float(period_mm)) * coord
        c_ref = torch.cos(ang)
        s_ref = torch.sin(ang)
        sc = _pool(grid_sig * c_ref)
        ss = _pool(grid_sig * s_ref)
        wc = _pool(w_clean * c_ref)
        ws = _pool(w_clean * s_ref)
        w_sum = F.avg_pool2d(w_o, kernel_size=(ky, kx), stride=1, padding=(py, px)).clamp_min(eps)
        s_mean = F.avg_pool2d(s_o, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum
        re = F.avg_pool2d(sc, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum - s_mean * (
            F.avg_pool2d(wc, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum
        )
        im = F.avg_pool2d(ss, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum - s_mean * (
            F.avg_pool2d(ws, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum
        )
        mag = torch.sqrt((re * re + im * im).clamp_min(1e-10))
        conf = (mag / (mag + float(conf_half))).clamp(0.0, 1.0) * (w_sum / (w_sum + 0.08)).clamp(0.0, 1.0)
        phase = (torch.atan2(im, re + 1e-8) / math.pi) * conf
        return phase, conf

    # At out_hw = (64, 400): 1 cell = 1.25 mm Y x 0.20 mm X
    q1x_u, a1x_u = _axis_quad(x_mm, 1.0, (5, 5), conf_half=0.010)    # 6.25 x 1.0 mm ultra-sharp X
    q1x_s, a1x_s = _axis_quad(x_mm, 1.0, (11, 9), conf_half=0.006)   # 13.75 x 1.8 mm sharp X
    q1x_t, a1x_t = _axis_quad(x_mm, 1.0, (25, 7), conf_half=0.0025)  # 31.25 x 1.4 mm tall-QRS-immune X
    q5x_t, a5x_t = _axis_quad(x_mm, 5.0, (25, 13), conf_half=0.0025) # 31.25 x 2.6 mm 5-mm major X
    q1y_s, a1y_s = _axis_quad(y_mm, 1.0, (5, 15), conf_half=0.007)
    q1y_t, a1y_t = _axis_quad(y_mm, 1.0, (7, 31), conf_half=0.003)
    q5y_w, a5y_w = _axis_quad(y_mm, 5.0, (7, 31), conf_half=0.003)
    hg = has_grid.float()
    quad = torch.cat(
        [q1x_u, q1x_s, q1x_t, q5x_t, q1y_s, q1y_t, q5y_w, a1x_u, a1x_s, a1x_t, a5x_t, a1y_s, a1y_t, a5y_w, w_o],
        dim=1,
    ) * hg
    return quad, w_o


def _weighted_legendre3(feat: torch.Tensor, weight: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pixel-center symmetric orthogonal vertical Legendre-3 projection on `[-1, 1]`."""
    _, _, h, _ = feat.shape
    dev = feat.device
    yn = (((torch.arange(h, device=dev, dtype=torch.float32) + 0.5) / float(h)) * 2.0 - 1.0).view(1, 1, h, 1)
    p1 = yn
    p2 = 0.5 * (3.0 * yn * yn - 1.0)
    ff = feat.float()
    if weight is None:
        m0 = ff.mean(dim=2)
        m1 = (ff * p1).mean(dim=2) * 3.0
        m2 = (ff * p2).mean(dim=2) * 5.0
    else:
        w = (weight.float() + 0.08)
        ws = w.mean(dim=2, keepdim=True).clamp_min(1e-4)
        wn = w / ws
        m0 = (ff * wn).mean(dim=2)
        m1 = (ff * wn * p1).mean(dim=2) * 3.0
        m2 = (ff * wn * p2).mean(dim=2) * 5.0
    return torch.cat([m0, m1, m2], dim=1), p1, p2


class _ResGnBlock2D(nn.Module):
    def __init__(self, ch: int, groups: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ConvGnSiLU(ch, ch, k=3, s=1, p=1, groups=groups),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class WaveParseGridAlignerV9(nn.Module):
    """Zero-BatchNorm, zero-leak, native `20.0 px/mm` Dual-Pass Learnable Cost-Volume Grid Aligner (100% MIT)."""

    def __init__(
        self,
        span_x_mm: float = ALIGN_V9_SPAN_X_MM,
        span_y_mm: float = ALIGN_V9_SPAN_Y_MM,
        rx_c: int = 10,
        rx_m: int = 9,
        rx_v1: int = 6,
        ry_c: int = 6,
        rx_f: int = 10,
        rx_div_f: int = 10,
        max_coarse_dx_mm: float = 1.95,
        max_fine_dx_mm: float = 0.52,
        max_dx_mm: float = 2.25,
        max_coarse_dy_mm: float = 1.35,
        max_fine_dy_mm: float = 0.30,
        max_dy_mm: float = 1.55,
    ) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.rx_c = int(rx_c)
        self.rx_m = int(rx_m)
        self.rx_v1 = int(rx_v1)
        self.ry_c = int(ry_c)
        self.rx_f = int(rx_f)
        self.rx_div_f = int(rx_div_f)
        self.max_coarse_dx_mm = float(max_coarse_dx_mm)
        self.max_fine_dx_mm = float(max_fine_dx_mm)
        self.max_dx_mm = float(max_dx_mm)
        self.max_coarse_dy_mm = float(max_coarse_dy_mm)
        self.max_fine_dy_mm = float(max_fine_dy_mm)
        self.max_dy_mm = float(max_dy_mm)

        # ---- Pass 1: Coarse Dual-Modality Learnable NCC (256 x 800 -> 64 x 200) ----
        self.p1_g_stem = nn.Sequential(
            _ConvGnSiLU(7, 24, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(24, 32, k=3, s=1, p=1, groups=8),
        )
        self.p1_gx_head = nn.Conv2d(32, 4, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.p1_gy_head = nn.Conv2d(32, 4, kernel_size=(1, 7), padding=(0, 3), bias=True)
        self.p1_g_s4 = nn.Sequential(
            _ConvGnSiLU(32, 40, k=3, s=2, p=1, groups=8),
            _ConvGnSiLU(40, 40, k=3, s=2, p=1, groups=8),
        )

        # Purely image-dependent Black-K divider stem (zero ref_div contamination!)
        self.p1_k_stem = nn.Sequential(
            _ConvGnSiLU(5, 16, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(16, 24, k=3, s=1, p=1, groups=8),
        )
        self.p1_kx_head = nn.Conv2d(24, 2, kernel_size=(9, 1), padding=(4, 0), bias=True)
        self.p1_k_s4 = nn.Sequential(
            _ConvGnSiLU(24, 32, k=3, s=2, p=1, groups=8),
            _ConvGnSiLU(32, 32, k=3, s=2, p=1, groups=8),
        )

        nc = 2 * self.rx_c + 1
        nm = 2 * self.rx_m + 1
        nv1 = 2 * self.rx_v1 + 1
        nyc = 2 * self.ry_c + 1

        self.p1_proj_c = _ConvGnSiLU(8 * nc, 48, k=1, s=1, p=0, groups=8)
        self.p1_proj_m = _ConvGnSiLU(8 * nm, 48, k=1, s=1, p=0, groups=8)
        self.p1_proj_v1 = _ConvGnSiLU(8 * nv1, 48, k=1, s=1, p=0, groups=8)
        self.p1_proj_y = _ConvGnSiLU(8 * nyc, 40, k=1, s=1, p=0, groups=8)
        self.p1_proj_div = _ConvGnSiLU(4 * nc + 4 * nm, 48, k=1, s=1, p=0, groups=8)

        p1_in = 48 + 48 + 48 + 40 + 48 + 40 + 32
        self.p1_fuse_pre = nn.Sequential(
            _ConvGnSiLU(p1_in, 128, k=3, s=1, p=1, groups=8),
            _ResGnBlock2D(128, groups=8),
        )
        self.p1_down = nn.Sequential(
            _ConvGnSiLU(128, 160, k=3, s=2, p=1, groups=8),
            _ResGnBlock2D(160, groups=8),
        )
        self.p1_pos_x8 = nn.Parameter(torch.zeros(1, 100, 160))
        self.p1_pos_y8 = nn.Parameter(torch.zeros(1, 32, 160))
        nn.init.trunc_normal_(self.p1_pos_x8, std=0.02)
        nn.init.trunc_normal_(self.p1_pos_y8, std=0.02)
        self.p1_htf1 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.p1_vtf1 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.p1_htf2 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.p1_vtf2 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)

        self.p1_fuse_post = nn.Sequential(
            _ConvGnSiLU(160 + 128, 128, k=3, s=1, p=1, groups=8),
            _ResGnBlock2D(128, groups=8),
            _ConvGnSiLU(128, 96, k=3, s=1, p=1, groups=8),
        )
        self.p1_col_proj = nn.Sequential(
            nn.Conv1d(96 * 3, 160, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 160),
            nn.SiLU(inplace=True),
            nn.Conv1d(160, 160, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 160),
            nn.SiLU(inplace=True),
        )
        self.p1_pos_col = nn.Parameter(torch.zeros(1, 200, 160))
        nn.init.trunc_normal_(self.p1_pos_col, std=0.02)
        self.p1_col_tf = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.p1_head_xc = nn.Conv1d(160, nc, kernel_size=1)
        nn.init.normal_(self.p1_head_xc.weight, std=0.01)
        nn.init.zeros_(self.p1_head_xc.bias)
        self.p1_head_xc.bias.data[self.rx_c] = 2.5
        self.p1_head_xmodes = nn.Conv1d(160, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.p1_head_xmodes.weight, std=1e-3)
        nn.init.zeros_(self.p1_head_xmodes.bias)

        self.p1_head_y = nn.Sequential(
            nn.Conv1d(96 * 2, 64, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 2, kernel_size=1),  # [dy0(x), dy1_tilt(x)]
        )
        nn.init.normal_(self.p1_head_y[-1].weight, std=1e-3)
        nn.init.zeros_(self.p1_head_y[-1].bias)

        self.has_grid_head = nn.Sequential(
            nn.Linear(160, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

        # ---- Pass 2: STRICTLY ZERO-LEAK Native 20.0 px/mm Unwrapped Residual (64 x 400) ----
        self.p2_g_stem = nn.Sequential(
            _ConvGnSiLU(7, 24, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(24, 24, k=3, s=1, p=1, groups=8),
        )
        self.p2_gx_head = nn.Conv2d(24, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)

        self.p2_k_stem = nn.Sequential(
            _ConvGnSiLU(5, 16, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(16, 16, k=3, s=1, p=1, groups=8),
        )
        self.p2_kx_head = nn.Conv2d(16, 2, kernel_size=(9, 1), padding=(4, 0), bias=True)

        nf = 2 * self.rx_f + 1
        ndf = 2 * self.rx_div_f + 1
        self.p2_proj_x1 = _ConvGnSiLU(4 * nf, 48, k=1, s=1, p=0, groups=8)
        self.p2_proj_x5 = _ConvGnSiLU(4 * nf, 48, k=1, s=1, p=0, groups=8)
        self.p2_proj_div = _ConvGnSiLU(4 * ndf, 40, k=1, s=1, p=0, groups=8)
        self.p2_proj_quad = _ConvGnSiLU(15, 40, k=1, s=1, p=0, groups=8)

        self.p2_fuse = nn.Sequential(
            _ConvGnSiLU(48 + 48 + 40 + 40, 112, k=3, s=1, p=1, groups=8),
            _ResGnBlock2D(112, groups=8),
            _ConvGnSiLU(112, 96, k=3, s=1, p=1, groups=8),
        )
        # Clean-paper-weighted Legendre-3 vertical pooling + crisp k=3 path + full 80-mm 2-layer 1D Transformer
        self.p2_col_in = nn.Sequential(
            nn.Conv1d(96 * 3, 160, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 160),
            nn.SiLU(inplace=True),
        )
        self.p2_pos_col = nn.Parameter(torch.zeros(1, 200, 160))
        nn.init.trunc_normal_(self.p2_pos_col, std=0.02)
        self.p2_col_tf = nn.Sequential(
            _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0),
            _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0),
        )
        self.p2_col_out = nn.Sequential(
            nn.Conv1d(160, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
        )
        self.p2_head_xf = nn.Conv1d(128, nf, kernel_size=1)
        nn.init.normal_(self.p2_head_xf.weight, std=0.01)
        nn.init.zeros_(self.p2_head_xf.bias)
        self.p2_head_xf.bias.data[self.rx_f] = 2.5
        self.p2_head_xmodes = nn.Conv1d(128, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.p2_head_xmodes.weight, std=1e-3)
        nn.init.zeros_(self.p2_head_xmodes.bias)

        # Zero-mean-in-Y 2D residual strictly for diagonal sheet-fed roller cliffs & oblique creases
        self.p2_res_2d = nn.Sequential(
            _ConvGnSiLU(96 + 64, 64, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(64, 32, k=3, s=1, p=1, groups=8),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.p2_ctx_proj = nn.Conv1d(128, 64, kernel_size=1, bias=False)
        nn.init.normal_(self.p2_res_2d[-1].weight, std=1e-3)
        nn.init.zeros_(self.p2_res_2d[-1].bias)

        self.p2_head_y = nn.Sequential(
            nn.Conv1d(96 * 2, 64, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 2, kernel_size=1),  # [dy0_f(x), dy1_f(x)]
        )
        nn.init.normal_(self.p2_head_y[-1].weight, std=1e-3)
        nn.init.zeros_(self.p2_head_y[-1].bias)

    def _run_pass2(
        self,
        rgb_al: torch.Tensor,
        ref5: torch.Tensor,
        ref1: torch.Tensor,
        ref_div: torch.Tensor,
        has_grid: torch.Tensor,
        out_hw: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """Purely post-coarse-warp Pass-2 estimator (mathematically independent of Pass-1 internals!)."""
        _, _, h_in, w_in = rgb_al.shape
        oh, ow = out_hw
        dev = rgb_al.device
        dtype = rgb_al.dtype
        hg = has_grid.float()
        hg_d = has_grid.to(dtype)
        zsc = InDecoderGridNCCWarp._spatial_zscore

        with torch.no_grad():
            q2, w_clean = _extract_phased_quad_v9(rgb_al, ref5, has_grid, self.span_x_mm, self.span_y_mm, (oh, ow))
            rgb_x1 = F.avg_pool2d(rgb_al.float(), kernel_size=(2, 1), stride=(2, 1)) if h_in >= oh * 4 else rgb_al.float()
            r5_x1 = F.avg_pool2d(ref5.float(), kernel_size=(2, 1), stride=(2, 1)) if h_in >= oh * 4 else ref5.float()
            r1_x1 = F.avg_pool2d(ref1.float(), kernel_size=(2, 1), stride=(2, 1)) if h_in >= oh * 4 else ref1.float()
            rd_x1 = F.avg_pool2d(ref_div.float(), kernel_size=(2, 1), stride=(2, 1)) if h_in >= oh * 4 else ref_div.float()
            det_g = InDecoderGridNCCWarp._fixed_grid_channels(rgb_x1)
            det_k = _fixed_black_k_2ch(rgb_x1)

        g_in = torch.cat([rgb_x1, det_g], dim=1).to(dtype)
        g_feat = self.p2_g_stem(g_in)
        g_learn = self.p2_gx_head(g_feat).float()
        gx1 = zsc(torch.cat([det_g[:, 0:1], det_g[:, 3:4], g_learn], dim=1))

        k_in = torch.cat([rgb_x1, det_k], dim=1).to(dtype)
        k_feat = self.p2_k_stem(k_in)
        k_learn = self.p2_kx_head(k_feat).float()
        kx1 = torch.cat([det_k, k_learn], dim=1)

        ph_p = max(1, rgb_x1.shape[-2] // oh)
        pw_p = max(1, rgb_x1.shape[-1] // ow)
        cx1 = _sym_box_ncc_1d_x(zsc(r1_x1.mean(dim=2, keepdim=True)), gx1, self.rx_f, (ph_p, pw_p), (5, 3))
        cx5 = _sym_box_ncc_1d_x(zsc(r5_x1.mean(dim=2, keepdim=True)), gx1, self.rx_f, (ph_p, pw_p), (5, 5))
        cdiv = _sym_div_ncc_1d_x(rd_x1, kx1, self.rx_div_f, (ph_p, pw_p), (5, 3))

        def _fit(t: torch.Tensor) -> torch.Tensor:
            return t if t.shape[-2:] == (oh, ow) else F.interpolate(t, size=(oh, ow), mode="bilinear", align_corners=False)

        f2 = self.p2_fuse(
            torch.cat(
                [
                    self.p2_proj_x1(_fit(cx1).to(dtype)),
                    self.p2_proj_x5(_fit(cx5).to(dtype)),
                    self.p2_proj_div(_fit(cdiv).to(dtype)),
                    self.p2_proj_quad(_fit(q2).to(dtype)),
                ],
                dim=1,
            )
        ) * hg_d

        leg3, p1_y, p2_y = _weighted_legendre3(f2, w_clean)
        col_hi = self.p2_col_in(leg3.to(dtype))  # (B, 160, ow)
        col_ds = F.avg_pool1d(col_hi, kernel_size=2, stride=2) if (ow >= 4 and ow % 2 == 0) else col_hi
        pos_sym = 0.5 * (self.p2_pos_col + torch.flip(self.p2_pos_col, dims=[1]))
        pos_c = WaveParseGridFormerV3._interp_1d_pos(pos_sym, col_ds.shape[-1]).to(dtype)
        col_tf = self.p2_col_tf(col_ds.transpose(1, 2) + pos_c).transpose(1, 2)
        if col_tf.shape[-1] != ow:
            col_tf = F.interpolate(col_tf, size=ow, mode="linear", align_corners=False)
        col_f = self.p2_col_out(col_hi + col_tf)

        logits_xf = self.p2_head_xf(col_f).float()  # (B, 2*rx_f+1, ow)
        kf = torch.arange(-self.rx_f, self.rx_f + 1, device=dev, dtype=torch.float32).view(1, -1, 1)
        px_per_mm_x = float(w_in) / self.span_x_mm
        dx_f_prob = (F.softmax(logits_xf, dim=1) * kf).sum(dim=1, keepdim=True) / px_per_mm_x
        modes = self.p2_head_xmodes(col_f).float()
        dx_f_col = dx_f_prob + 0.08 * torch.tanh(modes[:, 0:1])
        dx_f_tilt = 0.25 * torch.tanh(modes[:, 1:2])
        dx_f_bend = 0.18 * torch.tanh(modes[:, 2:3])
        dx_f_leg = (
            dx_f_col.unsqueeze(2)
            + dx_f_tilt.unsqueeze(2) * p1_y
            + dx_f_bend.unsqueeze(2) * p2_y
        )
        ctx2d = self.p2_ctx_proj(col_f).unsqueeze(2).expand(-1, -1, oh, ow)
        dx_f_2d = 0.30 * torch.tanh(self.p2_res_2d(torch.cat([f2, ctx2d], dim=1)).float())
        dx_f_2d = dx_f_2d - dx_f_2d.mean(dim=2, keepdim=True)
        dx_fine_mm = (dx_f_leg + dx_f_2d).clamp(-self.max_fine_dx_mm, self.max_fine_dx_mm) * hg

        c_ch = f2.shape[1]
        ym = self.p2_head_y(leg3[:, : 2 * c_ch].to(dtype)).float()
        dy_f0 = 0.25 * torch.tanh(ym[:, 0:1]).unsqueeze(2)
        dy_f1 = 0.12 * torch.tanh(ym[:, 1:2]).unsqueeze(2)
        dy_fine_mm = (dy_f0 + dy_f1 * p1_y).clamp(-self.max_fine_dy_mm, self.max_fine_dy_mm) * hg
        return {
            "dx_fine_mm": dx_fine_mm,
            "dy_fine_mm": dy_fine_mm,
            "logits_x_fine": logits_xf,
            "dx_fine_2d_mm": dx_f_2d * hg,
        }

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h_in, w_in = x.shape
        dev = x.device
        dtype = x.dtype
        rgb = x[:, :3]
        ref5 = x[:, 3:4].float()
        ref1 = x[:, 4:5].float()
        ref_div = x[:, 5:6].float()
        has_grid = (ref5.abs().amax(dim=(1, 2, 3), keepdim=True) > 0.05).float()
        hg = has_grid
        hg_d = has_grid.to(dtype)
        zsc = InDecoderGridNCCWarp._spatial_zscore

        oh_c, ow_c = max(8, h_in // 8), max(16, w_in // 8)   # 64 x 200 for 512 x 1600
        oh_f, ow_f = max(8, h_in // 8), max(32, w_in // 4)   # 64 x 400 for 512 x 1600

        # ---- Pass 1: Coarse 10 & 5 px/mm ----
        rgb2 = F.avg_pool2d(rgb.float(), kernel_size=2, stride=2)
        r5_2 = F.avg_pool2d(ref5, kernel_size=2, stride=2)
        r1_2 = F.avg_pool2d(ref1, kernel_size=2, stride=2)
        rd_2 = F.avg_pool2d(ref_div, kernel_size=2, stride=2)
        with torch.no_grad():
            det_g2 = InDecoderGridNCCWarp._fixed_grid_channels(rgb2)
            det_k2 = _fixed_black_k_2ch(rgb2)
            rgb_y = F.avg_pool2d(rgb2, kernel_size=(1, 2), stride=(1, 2))
            det_gy = InDecoderGridNCCWarp._ink_inpainted_grid_channels(rgb_y)
            r5_y = F.avg_pool2d(r5_2, kernel_size=(1, 2), stride=(1, 2))

        g2 = self.p1_g_stem(torch.cat([rgb2, det_g2], dim=1).to(dtype))
        gx2 = zsc(torch.cat([det_g2, self.p1_gx_head(g2).float()], dim=1))
        gy_l = F.avg_pool2d(self.p1_gy_head(g2).float(), kernel_size=(1, 2), stride=(1, 2))
        gy2 = zsc(torch.cat([det_gy, gy_l], dim=1))
        k2 = self.p1_k_stem(torch.cat([rgb2, det_k2], dim=1).to(dtype))
        kx2 = torch.cat([det_k2, self.p1_kx_head(k2).float()], dim=1)

        gx4 = F.avg_pool2d(gx2, kernel_size=2, stride=2)
        r5_4 = F.avg_pool2d(r5_2, kernel_size=2, stride=2)
        kx4 = F.avg_pool2d(kx2, kernel_size=2, stride=2)
        rd_4 = F.avg_pool2d(rd_2, kernel_size=2, stride=2)

        cx5_c = _sym_box_ncc_1d_x(zsc(r5_4.mean(dim=2, keepdim=True)), zsc(gx4), self.rx_c, (2, 2), (5, 7))
        cx5_m = _sym_box_ncc_1d_x(zsc(r5_2.mean(dim=2, keepdim=True)), gx2, self.rx_m, (4, 4), (5, 5))
        cx1_m = _sym_box_ncc_1d_x(zsc(r1_2.mean(dim=2, keepdim=True)), gx2, self.rx_v1, (4, 4), (5, 3))
        cy5_c = _sym_box_ncc_1d_y(zsc(r5_y.mean(dim=3, keepdim=True)), gy2, self.ry_c, (4, 2), (7, 9))
        cdiv_c = _sym_div_ncc_1d_x(rd_4, kx4, self.rx_c, (2, 2), (5, 3))
        cdiv_m = _sym_div_ncc_1d_x(rd_2, kx2, self.rx_m, (4, 4), (5, 3))

        def _fit_c(t: torch.Tensor) -> torch.Tensor:
            return t if t.shape[-2:] == (oh_c, ow_c) else F.interpolate(t, size=(oh_c, ow_c), mode="bilinear", align_corners=False)

        g4 = _fit_c(self.p1_g_s4(g2))
        k4 = _fit_c(self.p1_k_s4(k2))
        f4 = self.p1_fuse_pre(
            torch.cat(
                [
                    self.p1_proj_c(_fit_c(cx5_c).to(dtype)),
                    self.p1_proj_m(_fit_c(cx5_m).to(dtype)),
                    self.p1_proj_v1(_fit_c(cx1_m).to(dtype)),
                    self.p1_proj_y(_fit_c(cy5_c).to(dtype)),
                    self.p1_proj_div(torch.cat([_fit_c(cdiv_c), _fit_c(cdiv_m)], dim=1).to(dtype)),
                    g4,
                    k4,
                ],
                dim=1,
            )
        )
        f8 = self.p1_down(f4)
        _, c8, h8, w8 = f8.shape
        px8_sym = 0.5 * (self.p1_pos_x8 + torch.flip(self.p1_pos_x8, dims=[1]))
        px8 = WaveParseGridFormerV3._interp_1d_pos(px8_sym, w8).to(dtype)
        py8 = WaveParseGridFormerV3._interp_1d_pos(self.p1_pos_y8, h8).to(dtype)
        for htf, vtf in ((self.p1_htf1, self.p1_vtf1), (self.p1_htf2, self.p1_vtf2)):
            th = htf(f8.permute(0, 2, 3, 1).reshape(b * h8, w8, c8) + px8)
            f8 = th.reshape(b, h8, w8, c8).permute(0, 3, 1, 2).contiguous()
            tv = vtf(f8.permute(0, 3, 2, 1).reshape(b * w8, h8, c8) + py8)
            f8 = tv.reshape(b, w8, h8, c8).permute(0, 3, 2, 1).contiguous()

        has_grid_logit = self.has_grid_head(f8.float().mean(dim=(2, 3))).squeeze(-1)
        d4 = self.p1_fuse_post(
            torch.cat([F.interpolate(f8, size=(oh_c, ow_c), mode="bilinear", align_corners=False), f4], dim=1)
        ) * hg_d

        leg3_c, p1_yc, p2_yc = _weighted_legendre3(d4, None)
        c1d = self.p1_col_proj(leg3_c.to(dtype))
        pos_c_sym = 0.5 * (self.p1_pos_col + torch.flip(self.p1_pos_col, dims=[1]))
        pos_c = WaveParseGridFormerV3._interp_1d_pos(pos_c_sym, ow_c).to(dtype)
        c1d = self.p1_col_tf(c1d.transpose(1, 2) + pos_c).transpose(1, 2).contiguous()

        logits_xc = self.p1_head_xc(c1d).float()  # (B, 2*rx_c+1, ow_c)
        kc = torch.arange(-self.rx_c, self.rx_c + 1, device=dev, dtype=torch.float32).view(1, -1, 1)
        px_c_mm = float(w_in) / (4.0 * self.span_x_mm)  # 5.0 px/mm for W=1600
        dx_c_prob = (F.softmax(logits_xc, dim=1) * kc).sum(dim=1, keepdim=True) / px_c_mm
        mc = self.p1_head_xmodes(c1d).float()
        dx_c0 = dx_c_prob + 0.15 * torch.tanh(mc[:, 0:1])
        dx_c1 = 0.65 * torch.tanh(mc[:, 1:2])
        dx_c2 = 0.40 * torch.tanh(mc[:, 2:3])
        dx_coarse_mm = (
            dx_c0.unsqueeze(2)
            + dx_c1.unsqueeze(2) * p1_yc
            + dx_c2.unsqueeze(2) * p2_yc
        ).clamp(-self.max_coarse_dx_mm, self.max_coarse_dx_mm) * hg

        ym_c = self.p1_head_y(leg3_c[:, : 96 * 2].to(dtype)).float()
        dy_c0 = 1.25 * torch.tanh(ym_c[:, 0:1]).unsqueeze(2)
        dy_c1 = 0.45 * torch.tanh(ym_c[:, 1:2]).unsqueeze(2)
        dy_coarse_mm = (dy_c0 + dy_c1 * p1_yc).clamp(-self.max_coarse_dy_mm, self.max_coarse_dy_mm) * hg

        # ---- Single detached warp of raw full-res RGB into Pass-2 unwrapped linear basin ----
        with torch.no_grad():
            if float(hg.max()) > 0.5:
                dx_c_rgb = F.interpolate(dx_coarse_mm.detach(), size=(h_in, w_in), mode="bilinear", align_corners=False) * (
                    float(w_in) / self.span_x_mm
                )
                dy_c_rgb = F.interpolate(dy_coarse_mm.detach(), size=(h_in, w_in), mode="bilinear", align_corners=False) * (
                    float(h_in) / self.span_y_mm
                )
                rgb_al = GridGuidedShift2D._mps_bilinear_warp_2d(rgb.float(), dx_c_rgb, dy_c_rgb)
                rgb_al = (hg * rgb_al + (1.0 - hg) * rgb.float()).to(dtype)
            else:
                rgb_al = rgb

        # ---- Pass 2 (ZERO Pass-1 features passed in!) ----
        p2 = self._run_pass2(rgb_al, ref5, ref1, ref_div, hg, (oh_f, ow_f))
        dx_fine_mm = p2["dx_fine_mm"]
        dy_fine_mm = p2["dy_fine_mm"]

        # ---- Exact single-remap pull-back composition: f_tot(x) = f_fine(x) + f_coarse(x + f_fine(x)) ----
        dx_c_up = F.interpolate(dx_coarse_mm, size=(oh_f, ow_f), mode="bilinear", align_corners=False)
        dy_c_up = F.interpolate(dy_coarse_mm, size=(oh_f, ow_f), mode="bilinear", align_corners=False)
        dx_f_px = dx_fine_mm * (float(ow_f) / self.span_x_mm)
        dy_f_px = dy_fine_mm * (float(oh_f) / self.span_y_mm)
        dx_c_at_f = GridGuidedShift2D._mps_bilinear_warp_2d(dx_c_up, dx_f_px, dy_f_px)
        dy_c_at_f = GridGuidedShift2D._mps_bilinear_warp_2d(dy_c_up, dx_f_px, dy_f_px)
        dx_total_mm = (dx_fine_mm + dx_c_at_f).clamp(-self.max_dx_mm, self.max_dx_mm) * hg
        dy_total_mm = (dy_fine_mm + dy_c_at_f).clamp(-self.max_dy_mm, self.max_dy_mm) * hg

        flow_mm = torch.cat([dx_total_mm, dy_total_mm], dim=1)
        return {
            "flow_mm": flow_mm,
            "dx_coarse_mm": dx_coarse_mm,
            "dy_coarse_mm": dy_coarse_mm,
            "dx_fine_mm": dx_fine_mm,
            "dy_fine_mm": dy_fine_mm,
            "dx_fine_2d_mm": p2["dx_fine_2d_mm"],
            "logits_x_coarse": logits_xc,
            "logits_x_fine": p2["logits_x_fine"],
            "has_grid_logit": has_grid_logit,
        }
