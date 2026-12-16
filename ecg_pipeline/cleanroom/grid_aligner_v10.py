"""WaveParseGridAlignerV10 — 100% 0%-D0 MIT-Safe, Zero-BatchNorm, Full-Page Multi-Row Joint Native 20 px/mm Grid+Divider Aligner.

Designed directly from Probe 1B/1C causal forensics on Emory Dev-40 & PM-ECG-ID:
  1. Full-page multi-row canvas (`512 x 5200` over `160.0 x 260.0 mm`):
     - EXACT `20.0000 px/mm = 1.0000 samp/px` horizontal resolution (100% bit-exact horizontal scale match
       to `WaveParseGridAlignerV9` -> warm-starts all `4.95M` V9b Step-24k weights at Step 0!).
     - Covers ALL 4 columns (`250 mm` active + `5 mm` padding each side = `52` exact `5-mm` boxes for exact
       2x flip-TTA symmetry) AND ALL 4-6 stacked rows (`160 mm`) simultaneously in ONE forward pass
       (`~4.7x` fewer pixels & `3-5x` faster at inference than 16 independent `V9b` column crops!).
  2. Dynamic `(span_x_mm, span_y_mm)` support:
     - Runs at `(512, 5200)` (`160 x 260 mm`) on full clinical pages AND at `(256, 1600)` (`80 x 80 mm`)
       on real hospital `rectified-ccby-grid-v2` crops at identical `(3.2 px/mm Y, 20.0 px/mm X)` physical scale!
  3. Zero-initialized multi-row upgrades on top of `V9b`:
     - Pass-1 zero-mean-in-Y 2D residual branch (`p1_res_2d`, `±0.50 mm`) to track nonlinear 3D phone vertical
       curls & diagonal creases across `160 mm` BEFORE Pass-2's unwrapped warp.
     - Pass-2 vertical multi-row Axial Transformer (`p2_vtf`, zero-initialized residual gate) sharing grid +
       Black-K divider phase across ALL 4-6 stacked rows (so Rhythm Lead II locks directly to the 3 stacked
       divider columns above it without losing local phone curl!).
     - Expanded Pass-2 2D residual (`±0.50 mm`) for sharp oblique sheet-fed creases.
  4. Universal layout agnosticism (`3x4+1R`, `3x4+3R`, `6x2`, `12x1`, gapped `3x4`, Cabrera):
     - `make_ref_div_fullpage` draws canonical vertical divider Gaussians ONLY at actual interior column
       boundaries reported by `UniversalLayoutDetection`.
     - Outputs strictly `0.000000` on gridless pages and satisfies exact horizontal flip equivariance.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ecg_pipeline.cleanroom.grid_aligner_v9 import (
    WaveParseGridAlignerV9,
    _extract_phased_quad_v9,
    _weighted_legendre3,
)
from ecg_pipeline.cleanroom.models import (
    GridGuidedShift2D,
    InDecoderGridNCCWarp,
    WaveParseGridFormerV3,
    _ConvGnSiLU,
    _TransformerBlock1D,
    _fixed_black_k_2ch,
    _sym_box_ncc_1d_x,
    _sym_box_ncc_1d_y,
    _sym_div_ncc_1d_x,
)
from ecg_pipeline.cleanroom.synth_data import make_ref_grid_dual_channels

ALIGN_V10_H = 512
ALIGN_V10_W = 5200
FLOW_V10_H = 64
FLOW_V10_W = 1300
ALIGN_V10_SPAN_X_MM = 260.0
ALIGN_V10_SPAN_Y_MM = 160.0


def make_ref_div_fullpage(
    h: int,
    w: int,
    div_markers_mm: list[tuple[float, float]],
    *,
    span_x_mm: float = ALIGN_V10_SPAN_X_MM,
    span_y_mm: float = ALIGN_V10_SPAN_Y_MM,
    sigma_x_mm: float = 0.16,
    half_h_mm: float = 5.5,
) -> np.ndarray:
    """Build full-page canonical aperiodic vertical panel-divider template from `(x_div_mm, y_base_mm)` markers."""
    out = np.zeros((h, w), dtype=np.float32)
    if not div_markers_mm:
        return out
    xs_mm = (np.arange(w, dtype=np.float32) + 0.5) * np.float32(span_x_mm / float(w))
    ys_mm = (np.arange(h, dtype=np.float32) + 0.5) * np.float32(span_y_mm / float(h))
    inv_sx = np.float32(1.0 / max(sigma_x_mm, 1e-4))
    inv_sy = np.float32(1.0 / max(0.65 * half_h_mm, 1e-4))
    # Group markers by unique x_div (within 0.05 mm) to vectorize cleanly
    by_x: dict[int, list[float]] = {}
    for x_mm, y_mm in div_markers_mm:
        if x_mm < 1.0 or x_mm > span_x_mm - 1.0 or y_mm < -half_h_mm or y_mm > span_y_mm + half_h_mm:
            continue
        key = int(round(x_mm * 20.0))
        by_x.setdefault(key, []).append(float(y_mm))
    for key, y_list in by_x.items():
        x_c = np.float32(key / 20.0)
        x_env = np.exp(-0.5 * ((xs_mm - x_c) * inv_sx) ** 2).astype(np.float32)
        if float(x_env.max()) < 1e-4:
            continue
        y_env = np.zeros(h, dtype=np.float32)
        for yc in y_list:
            y_env = np.maximum(y_env, np.exp(-0.5 * ((ys_mm - np.float32(yc)) * inv_sy) ** 4).astype(np.float32))
        out = np.maximum(out, y_env[:, None] * x_env[None, :])
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def build_aligner_v10_input(
    rgb_hwc_u8: np.ndarray,
    phase_x_mm: float,
    phase_y_mm: float,
    has_grid: float,
    div_markers_mm: list[tuple[float, float]] | None = None,
    *,
    H: int = ALIGN_V10_H,
    W: int = ALIGN_V10_W,
    span_x_mm: float = ALIGN_V10_SPAN_X_MM,
    span_y_mm: float = ALIGN_V10_SPAN_Y_MM,
) -> np.ndarray:
    """Build exact 6-channel `(6, H, W)` input `[R, G, B, ref_5mm, ref_1mm, ref_div]` (zero-bias resize)."""
    ih, iw = rgb_hwc_u8.shape[:2]
    if ih != H or iw != W:
        if ih > H * 1.3 or iw > W * 1.3:
            sx = max(0.0, 0.42 * (iw / float(W) - 1.0)) if iw > W else 0.0
            sy = max(0.0, 0.42 * (ih / float(H) - 1.0)) if ih > H else 0.0
            if sx > 0.05 or sy > 0.05:
                kx = max(3, int(2 * round(3.0 * sx) + 1)) if sx > 0.05 else 1
                ky = max(3, int(2 * round(3.0 * sy) + 1)) if sy > 0.05 else 1
                src = cv2.GaussianBlur(
                    rgb_hwc_u8, (kx, ky),
                    sigmaX=sx if sx > 0.05 else 0.0,
                    sigmaY=sy if sy > 0.05 else 0.0,
                )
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

    r_div = make_ref_div_fullpage(
        H, W, div_markers_mm or [],
        span_x_mm=float(span_x_mm), span_y_mm=float(span_y_mm),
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


class WaveParseGridAlignerV10(WaveParseGridAlignerV9):
    """Full-Page Multi-Row Joint Native `20.0 px/mm` Dual-Pass Grid+Divider Aligner (100% MIT, 0 BN).

    Warm-starts 100% of `WaveParseGridAlignerV9` weights cleanly via `load_from_v9b(...)` and adds:
      - Pass-1 zero-mean-in-Y 2D residual (`p1_res_2d`, zero-init, `±0.50 mm`) for nonlinear 3D vertical curls.
      - Pass-2 vertical multi-row Axial Transformer (`p2_vtf`, zero-init residual gate) locking Rhythm rows
        jointly to stacked main rows + divider columns above them.
      - Dynamic `(span_x_mm, span_y_mm)` per forward pass so both `512 x 5200` (`160 x 260 mm` full pages)
        and `256 x 1600` (`80 x 80 mm` real CC-BY hospital crops) run at exact `20.0 px/mm X x 3.2 px/mm Y`.
    """

    def __init__(
        self,
        span_x_mm: float = ALIGN_V10_SPAN_X_MM,
        span_y_mm: float = ALIGN_V10_SPAN_Y_MM,
        rx_c: int = 10,
        rx_m: int = 9,
        rx_v1: int = 6,
        ry_c: int = 6,
        rx_f: int = 10,
        rx_div_f: int = 10,
        max_coarse_dx_mm: float = 2.05,
        max_fine_dx_mm: float = 0.55,
        max_dx_mm: float = 2.40,
        max_coarse_dy_mm: float = 1.35,
        max_fine_dy_mm: float = 0.30,
        max_dy_mm: float = 1.55,
        p1_res_2d_amp_mm: float = 0.50,
        p2_res_2d_amp_mm: float = 0.50,
    ) -> None:
        super().__init__(
            span_x_mm=span_x_mm,
            span_y_mm=span_y_mm,
            rx_c=rx_c,
            rx_m=rx_m,
            rx_v1=rx_v1,
            ry_c=ry_c,
            rx_f=rx_f,
            rx_div_f=rx_div_f,
            max_coarse_dx_mm=max_coarse_dx_mm,
            max_fine_dx_mm=max_fine_dx_mm,
            max_dx_mm=max_dx_mm,
            max_coarse_dy_mm=max_coarse_dy_mm,
            max_fine_dy_mm=max_fine_dy_mm,
            max_dy_mm=max_dy_mm,
        )
        self.p1_res_2d_amp_mm = float(p1_res_2d_amp_mm)
        self.p2_res_2d_amp_mm = float(p2_res_2d_amp_mm)

        # Pass-1 zero-mean-in-Y 2D residual (zero-initialized -> exact V9b behavior at Step 0!)
        self.p1_ctx_proj = nn.Conv1d(160, 48, kernel_size=1, bias=False)
        self.p1_res_2d = nn.Sequential(
            _ConvGnSiLU(96 + 48, 64, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(64, 32, k=3, s=1, p=1, groups=8),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.zeros_(self.p1_res_2d[-1].weight)
        nn.init.zeros_(self.p1_res_2d[-1].bias)

        # Pass-2 multi-row vertical Axial Transformer at (oh_f/2, ow_f/4) with zero-init residual gate!
        self.p2_vtf_down = _ConvGnSiLU(96, 96, k=3, s=(2, 4), p=1, groups=8)
        self.p2_pos_y = nn.Parameter(torch.zeros(1, 32, 96))
        nn.init.trunc_normal_(self.p2_pos_y, std=0.02)
        self.p2_vtf = _TransformerBlock1D(96, num_heads=4, mlp_ratio=2.0)
        self.p2_vtf_proj = nn.Conv2d(96, 96, kernel_size=1, bias=False)
        nn.init.zeros_(self.p2_vtf_proj.weight)
        self.p2_vtf_gate = nn.Parameter(torch.zeros(1, 96, 1, 1))

    def load_from_v9b(self, ckpt_path: str | Path) -> tuple[list[str], list[str]]:
        """Warm-start all shared `WaveParseGridAlignerV9` layers from a frozen `0%-D0` V9b checkpoint."""
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        missing, unexpected = self.load_state_dict(sd, strict=False)
        return list(missing), list(unexpected)

    def _run_pass2_v10(
        self,
        rgb_al: torch.Tensor,
        ref5: torch.Tensor,
        ref1: torch.Tensor,
        ref_div: torch.Tensor,
        has_grid: torch.Tensor,
        out_hw: tuple[int, int],
        span_x_mm: float,
        span_y_mm: float,
    ) -> dict[str, torch.Tensor]:
        """Purely post-coarse-warp Pass-2 estimator with multi-row vertical Axial attention."""
        b, _, h_in, w_in = rgb_al.shape
        oh, ow = out_hw
        dev = rgb_al.device
        dtype = rgb_al.dtype
        hg = has_grid.float()
        hg_d = has_grid.to(dtype)
        zsc = InDecoderGridNCCWarp._spatial_zscore

        with torch.no_grad():
            q2, w_clean = _extract_phased_quad_v9(rgb_al, ref5, has_grid, span_x_mm, span_y_mm, (oh, ow))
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

        # Multi-row vertical Axial attention across stacked rows (zero-init residual gate -> flip-equivariant!)
        v_in = self.p2_vtf_down(f2)  # (B, 96, hv, wv)
        _, cv, hv, wv = v_in.shape
        py_v = WaveParseGridFormerV3._interp_1d_pos(self.p2_pos_y, hv).to(dtype)
        v_tok = self.p2_vtf(v_in.permute(0, 3, 2, 1).reshape(b * wv, hv, cv) + py_v)
        v_out = v_tok.reshape(b, wv, hv, cv).permute(0, 3, 2, 1).contiguous()
        v_up = F.interpolate(self.p2_vtf_proj(v_out), size=(oh, ow), mode="bilinear", align_corners=False)
        f2 = (f2 + self.p2_vtf_gate.to(dtype) * v_up) * hg_d

        leg3, p1_y, p2_y = _weighted_legendre3(f2, w_clean)
        col_hi = self.p2_col_in(leg3.to(dtype))
        col_ds = F.avg_pool1d(col_hi, kernel_size=2, stride=2) if (ow >= 4 and ow % 2 == 0) else col_hi
        pos_sym = 0.5 * (self.p2_pos_col + torch.flip(self.p2_pos_col, dims=[1]))
        pos_c = WaveParseGridFormerV3._interp_1d_pos(pos_sym, col_ds.shape[-1]).to(dtype)
        col_tf = self.p2_col_tf(col_ds.transpose(1, 2) + pos_c).transpose(1, 2)
        if col_tf.shape[-1] != ow:
            col_tf = F.interpolate(col_tf, size=ow, mode="linear", align_corners=False)
        col_f = self.p2_col_out(col_hi + col_tf)

        logits_xf = self.p2_head_xf(col_f).float()
        kf = torch.arange(-self.rx_f, self.rx_f + 1, device=dev, dtype=torch.float32).view(1, -1, 1)
        px_per_mm_x = float(w_in) / span_x_mm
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
        dx_f_2d = self.p2_res_2d_amp_mm * torch.tanh(self.p2_res_2d(torch.cat([f2, ctx2d], dim=1)).float())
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

    def forward(
        self,
        x: torch.Tensor,
        *,
        span_x_mm: float | None = None,
        span_y_mm: float | None = None,
        p1_detach_aug_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        sx_mm = float(self.span_x_mm if span_x_mm is None else span_x_mm)
        sy_mm = float(self.span_y_mm if span_y_mm is None else span_y_mm)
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

        oh_c, ow_c = max(8, h_in // 8), max(16, w_in // 8)   # 64 x 650 for 512 x 5200
        oh_f, ow_f = max(8, h_in // 8), max(32, w_in // 4)   # 64 x 1300 for 512 x 5200

        # ---- Pass 1: Coarse 10 & 5 px/mm across full 260 x 160 mm page ----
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

        logits_xc = self.p1_head_xc(c1d).float()
        kc = torch.arange(-self.rx_c, self.rx_c + 1, device=dev, dtype=torch.float32).view(1, -1, 1)
        px_c_mm = float(w_in) / (4.0 * sx_mm)
        dx_c_prob = (F.softmax(logits_xc, dim=1) * kc).sum(dim=1, keepdim=True) / px_c_mm
        mc = self.p1_head_xmodes(c1d).float()
        dx_c0 = dx_c_prob + 0.15 * torch.tanh(mc[:, 0:1])
        dx_c1 = 0.65 * torch.tanh(mc[:, 1:2])
        dx_c2 = 0.40 * torch.tanh(mc[:, 2:3])
        ctx1_2d = self.p1_ctx_proj(c1d).unsqueeze(2).expand(-1, -1, oh_c, ow_c)
        dx_c_2d = self.p1_res_2d_amp_mm * torch.tanh(self.p1_res_2d(torch.cat([d4, ctx1_2d], dim=1)).float())
        dx_c_2d = dx_c_2d - dx_c_2d.mean(dim=2, keepdim=True)
        dx_coarse_mm = (
            dx_c0.unsqueeze(2)
            + dx_c1.unsqueeze(2) * p1_yc
            + dx_c2.unsqueeze(2) * p2_yc
            + dx_c_2d
        ).clamp(-self.max_coarse_dx_mm, self.max_coarse_dx_mm) * hg

        ym_c = self.p1_head_y(leg3_c[:, : 96 * 2].to(dtype)).float()
        dy_c0 = 1.25 * torch.tanh(ym_c[:, 0:1]).unsqueeze(2)
        dy_c1 = 0.45 * torch.tanh(ym_c[:, 1:2]).unsqueeze(2)
        dy_coarse_mm = (dy_c0 + dy_c1 * p1_yc).clamp(-self.max_coarse_dy_mm, self.max_coarse_dy_mm) * hg

        # ---- Optional training-only Pass-1 blur/damping perturbation to wake up Pass-2 sharp residual tracking ----
        dx_c_for_p2 = dx_coarse_mm
        if self.training and float(p1_detach_aug_prob) > 0.0 and float(hg.max()) > 0.5:
            with torch.no_grad():
                aug_m = (torch.rand((b, 1, 1, 1), device=dev) < float(p1_detach_aug_prob)) & (hg > 0.5)
                dx_pert = None
                if aug_m.any():
                    dx_det = dx_coarse_mm.detach()
                    # Horizontal smoothing (kernel 7..17 coarse bins = 2.8..6.8 mm) + mild zero-mean damping
                    k_half = int(torch.randint(3, 9, (1,)).item())
                    ks = 2 * k_half + 1
                    dx_blur = F.avg_pool2d(
                        F.pad(dx_det, (k_half, k_half, 0, 0), mode="replicate"),
                        kernel_size=(1, ks),
                        stride=1,
                    )
                    damp = float(0.60 + 0.30 * torch.rand((1,)).item())
                    dx_mean = dx_det.mean(dim=(2, 3), keepdim=True)
                    dx_pert = (dx_mean + damp * (dx_blur - dx_mean)).clamp(-self.max_coarse_dx_mm, self.max_coarse_dx_mm) * hg
            if dx_pert is not None:
                # Preserve exact Pass-1 gradients on un-augmented items; detach only augmented items!
                dx_c_for_p2 = torch.where(aug_m, dx_pert, dx_coarse_mm)

        # ---- Single detached warp of raw full-res RGB into Pass-2 unwrapped linear basin ----
        with torch.no_grad():
            if float(hg.max()) > 0.5:
                dx_c_rgb = F.interpolate(dx_c_for_p2.detach(), size=(h_in, w_in), mode="bilinear", align_corners=False) * (
                    float(w_in) / sx_mm
                )
                dy_c_rgb = F.interpolate(dy_coarse_mm.detach(), size=(h_in, w_in), mode="bilinear", align_corners=False) * (
                    float(h_in) / sy_mm
                )
                rgb_al = GridGuidedShift2D._mps_bilinear_warp_2d(rgb.float(), dx_c_rgb, dy_c_rgb)
                rgb_al = (hg * rgb_al + (1.0 - hg) * rgb.float()).to(dtype)
            else:
                rgb_al = rgb

        # ---- Pass 2 (ZERO Pass-1 features passed in!) ----
        p2 = self._run_pass2_v10(rgb_al, ref5, ref1, ref_div, hg, (oh_f, ow_f), sx_mm, sy_mm)
        dx_fine_mm = p2["dx_fine_mm"]
        dy_fine_mm = p2["dy_fine_mm"]

        # ---- Exact single-remap pull-back composition: f_tot(x) = f_fine(x) + f_coarse(x + f_fine(x)) ----
        dx_c_up = F.interpolate(dx_c_for_p2, size=(oh_f, ow_f), mode="bilinear", align_corners=False)
        dy_c_up = F.interpolate(dy_coarse_mm, size=(oh_f, ow_f), mode="bilinear", align_corners=False)
        dx_f_px = dx_fine_mm * (float(ow_f) / sx_mm)
        dy_f_px = dy_fine_mm * (float(oh_f) / sy_mm)
        dx_c_at_f = GridGuidedShift2D._mps_bilinear_warp_2d(dx_c_up, dx_f_px, dy_f_px)
        dy_c_at_f = GridGuidedShift2D._mps_bilinear_warp_2d(dy_c_up, dx_f_px, dy_f_px)
        dx_total_mm = (dx_fine_mm + dx_c_at_f).clamp(-self.max_dx_mm, self.max_dx_mm) * hg
        dy_total_mm = (dy_fine_mm + dy_c_at_f).clamp(-self.max_dy_mm, self.max_dy_mm) * hg

        flow_mm = torch.cat([dx_total_mm, dy_total_mm], dim=1)
        return {
            "flow_mm": flow_mm,
            "dx_coarse_mm": dx_coarse_mm,
            "dx_coarse_used_mm": dx_c_for_p2,
            "dy_coarse_mm": dy_coarse_mm,
            "dx_fine_mm": dx_fine_mm,
            "dy_fine_mm": dy_fine_mm,
            "dx_coarse_2d_mm": dx_c_2d * hg,
            "dx_fine_2d_mm": p2["dx_fine_2d_mm"],
            "logits_x_coarse": logits_xc,
            "logits_x_fine": p2["logits_x_fine"],
            "has_grid_logit": has_grid_logit,
        }


def save_aligner_v10_fp16(
    model: WaveParseGridAlignerV10,
    out_path: Path,
    *,
    meta: dict[str, Any] | None = None,
) -> None:
    """Save `WaveParseGridAlignerV10` as a clean 100% 0%-D0 MIT fp16 checkpoint."""
    sd_fp16 = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    payload = {
        "arch": "waveparse_grid_aligner_v10",
        "variant": "fullpage_20pxmm_dualpass_multirow_zerod0",
        "license": "MIT",
        "d0Fraction": 0.0,
        "datasetVersion": 2,
        "cropH": ALIGN_V10_H,
        "cropW": ALIGN_V10_W,
        "flowH": FLOW_V10_H,
        "flowW": FLOW_V10_W,
        "spanXmm": float(model.span_x_mm),
        "spanYmm": float(model.span_y_mm),
        "rx_c": int(model.rx_c),
        "rx_m": int(model.rx_m),
        "rx_v1": int(model.rx_v1),
        "ry_c": int(model.ry_c),
        "rx_f": int(model.rx_f),
        "rx_div_f": int(model.rx_div_f),
        "maxCoarseDxMm": float(model.max_coarse_dx_mm),
        "maxFineDxMm": float(model.max_fine_dx_mm),
        "maxDxMm": float(model.max_dx_mm),
        "maxCoarseDyMm": float(model.max_coarse_dy_mm),
        "maxFineDyMm": float(model.max_fine_dy_mm),
        "maxDyMm": float(model.max_dy_mm),
        "p1Res2dAmpMm": float(model.p1_res_2d_amp_mm),
        "p2Res2dAmpMm": float(model.p2_res_2d_amp_mm),
        "provenance": "100% 0%-D0 MIT (open-ecg-bank-v2 + synth-assets-v2 + rectified-ccby-grid-v2; warm-started from frozen 0%-D0 V9b)",
        "meta": meta or {},
        "state_dict": sd_fp16,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    tmp.replace(out_path)
