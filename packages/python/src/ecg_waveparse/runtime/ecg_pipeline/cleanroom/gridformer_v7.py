"""WaveParse v0.7.0 `0%-D0` MIT-Safe Universal Lead Decoder (`WaveParseGridFormerV7`, 0 BatchNorm).

Drop-in 8-channel `[R, G, B, prior, y_coord, ref5, ref1, ref_div]` (`[0, 1]`, `800x1600` = `80x80 mm`
at `20.0 px/mm` X = `1.000 samp/px` @ 500 Hz, `10.0 px/mm` Y) universal decoder supporting BOTH
convolutional and shifted-window vision-transformer ImageNet-1K BSD-3-Clause `torchvision` backbones
with **ZERO BatchNorm** for diverse 2-backbone MIT ensembles:
  - `convnext_base` (`[128, 256, 512, 1024]`, Cycle 20 flagship conv)
  - `swin_v2_b`     (`[128, 256, 512, 1024]`, Cycle 21 flagship shifted-window ViT)
  - `convnext_small` / `convnext_tiny` / `swin_v2_s` (lighter options & fast tests)

Seven targeted architectural upgrades over `WaveParseGridFormerV6` (`v0.5.0`) driven directly by
the full 40-case Cycle 17 forensic autopsy:
  1. Unified pure-RGB ImageNet-1K BSD-3-Clause backbone interface (`ConvNeXt` + `SwinV2`, 0 BN).
  2. Registered internal ImageNet RGB normalization `(rgb - mean) / std` for pretrained encoder
     stages (external input stays raw `[0, 1]`, keeping `grid_tokenizer` and `s4_shift` untouched).
  3. Leak-free `DualPassGridShift2DV7`: removes `p2_skip(c1)` pre-warp feature contamination,
     widens Pass-2 20 px/mm Black-K divider anchor (`rx_div_fine = 12` = ±2.4 mm), and fuses Pass-2
     strictly from post-Pass-1 quadrature `q2`, `cdiv_f`, and coarse-warped pure-RGB `f4_rgb_al`.
  4. Coherent warping of the `s8` decoder trunk `d` before `up2` (no warped-s4 vs unwarped-s8 seam
     tearing across sharp Z-fold creases).
  5. Direct post-warp injection of unwarped canonical `[prior, y_coord, ref5, ref1, ref_div]` (5 ch)
     into `s4`, `s2`, and `s1` decoder stages so high-res `20 px/mm` decoding locks steep QRS peaks
     straight against neighboring `1-mm` rulings with zero `5-mm` NCC blur across sharp fold steps.
  6. Strictly zero-bypass pointwise `1x1` `aux_hm4_head([f4_aligned, prior, y_coord, ref_div])`
     (withholding `ref5/ref1` from the auxiliary head so `s4_shift` cannot shirk physical alignment).
  7. Global+local 1D subpixel refiner combining residual dilated `Conv1d` (`d=1,2,4,8`) at `W=1600`
     with a 2-layer mirror-symmetric-PE Transformer at `W=400` conditioned on `[ref_div, ref5, ref1]`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt
import torchvision.models as tvm

from ecg_pipeline.cleanroom.models import (
    GRIDFORMER_V6_CROP_H,
    GRIDFORMER_V6_CROP_W,
    GRIDFORMER_V6_SPAN_X_MM,
    GRIDFORMER_V6_SPAN_Y_MM,
    GridGuidedShift2D,
    WaveParseGridFormerV3,
    _ConvGnSiLU,
    FactorizedAttnBlock2D,
    GridShiftTokenizerV6,
    _PixelShuffleGnUp,
    _ResGnBlock1D,
    _TransformerBlock1D,
    _UpGnBlock,
    _extract_quad_v6_s4,
    _fixed_black_k_2ch,
    _sym_div_ncc_1d_x,
)

GRIDFORMER_V7_H: int = GRIDFORMER_V6_CROP_H
GRIDFORMER_V7_W: int = GRIDFORMER_V6_CROP_W
GRIDFORMER_V7_SPAN_X_MM: float = GRIDFORMER_V6_SPAN_X_MM
GRIDFORMER_V7_SPAN_Y_MM: float = GRIDFORMER_V6_SPAN_Y_MM

_V7_BACKBONE_DIMS: dict[str, tuple[int, int, int, int]] = {
    "convnext_tiny": (96, 192, 384, 768),
    "convnext_small": (96, 192, 384, 768),
    "convnext_base": (128, 256, 512, 1024),
    "swin_v2_s": (96, 192, 384, 768),
    "swin_v2_b": (128, 256, 512, 1024),
}


class _NHWCToNCHW(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 3, 1, 2).contiguous()


class _NCHWToNHWC(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 3, 1).contiguous()


class _DualPassGridShift2DV7(nn.Module):
    """Leak-free Dual-Pass Coarse-Legendre -> Unwrapped 1-mm + Wide Black-K Divider Shift @ s4."""

    def __init__(
        self,
        ctx_ch: int,
        rgb_s4_ch: int,
        *,
        span_x_mm: float = GRIDFORMER_V7_SPAN_X_MM,
        span_y_mm: float = GRIDFORMER_V7_SPAN_Y_MM,
        max_coarse_dx_mm: float = 1.65,
        max_fine_dx_mm: float = 0.55,
        max_dx_mm: float = 1.95,
        max_coarse_dy_mm: float = 1.00,
        max_fine_dy_mm: float = 0.30,
        max_dy_mm: float = 1.20,
        rx_div_fine: int = 12,
        shift_init_std: float = 0.012,
    ) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.max_coarse_dx_mm = float(max_coarse_dx_mm)
        self.max_fine_dx_mm = float(max_fine_dx_mm)
        self.max_dx_mm = float(max_dx_mm)
        self.max_coarse_dy_mm = float(max_coarse_dy_mm)
        self.max_fine_dy_mm = float(max_fine_dy_mm)
        self.max_dy_mm = float(max_dy_mm)
        self.rx_div_fine = int(rx_div_fine)

        # Pass 1: coarse vertical Legendre [c0, c1, c2] + Black-K divider anchor Transformer
        self.q1_proj = nn.Sequential(
            _ConvGnSiLU(12, 32, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(32, 48, k=1, s=1, p=0, groups=8),
        )
        p1_mid = 96
        self.p1_ctx = _ConvGnSiLU(ctx_ch + 48, p1_mid, k=1, s=1, p=0, groups=8)
        self.p1_col_in = nn.Sequential(
            nn.Conv1d(p1_mid * 3, p1_mid, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, p1_mid),
            nn.SiLU(inplace=True),
        )
        self.p1_pos_col = nn.Parameter(torch.zeros(1, 200, p1_mid))
        nn.init.trunc_normal_(self.p1_pos_col, std=0.02)
        self.p1_col_tf = nn.Sequential(
            _TransformerBlock1D(p1_mid, num_heads=4, mlp_ratio=2.0),
            _TransformerBlock1D(p1_mid, num_heads=4, mlp_ratio=2.0),
        )
        self.p1_col_out = nn.Sequential(
            nn.Conv1d(p1_mid, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 3, kernel_size=1),
        )
        self.p1_pred_y = nn.Sequential(
            nn.Conv1d(p1_mid, 48, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv1d(48, 32, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        nn.init.normal_(self.p1_col_out[-1].weight, std=float(shift_init_std))
        nn.init.zeros_(self.p1_col_out[-1].bias)
        nn.init.normal_(self.p1_pred_y[-1].weight, std=float(shift_init_std))
        nn.init.zeros_(self.p1_pred_y[-1].bias)

        # Pass 2 (ZERO pre-warp c1 leak!): fuses ONLY post-Pass-1 q2, widened Black-K divider NCC,
        # and coarse-warped PURE-RGB s4 features!
        cdiv_f_ch = 2 * (2 * self.rx_div_fine + 1)
        p2_mid = 64
        self.p2_rgb_proj = _ConvGnSiLU(rgb_s4_ch, 32, k=1, s=1, p=0, groups=8)
        self.p2_quad_proj = nn.Sequential(
            _ConvGnSiLU(15 + cdiv_f_ch, 48, k=1, s=1, p=0, groups=8),
            _ConvGnSiLU(48, p2_mid, k=3, s=1, p=1, groups=8),
        )
        self.p2_fuse = nn.Sequential(
            _ConvGnSiLU(p2_mid + 32, p2_mid, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(p2_mid, p2_mid, k=3, s=1, p=1, groups=8),
        )
        self.p2_x_col = nn.Sequential(
            nn.Conv1d(p2_mid * 2, 48, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv1d(48, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        self.p2_x_res = nn.Sequential(
            _ConvGnSiLU(p2_mid, 48, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(48, 32, k=3, s=1, p=1, groups=8),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.p2_y = nn.Sequential(
            nn.Conv1d(p2_mid, 32, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        nn.init.normal_(self.p2_x_col[-1].weight, std=float(shift_init_std) * 0.5)
        nn.init.zeros_(self.p2_x_col[-1].bias)
        nn.init.normal_(self.p2_x_res[-1].weight, std=float(shift_init_std) * 0.35)
        nn.init.zeros_(self.p2_x_res[-1].bias)
        nn.init.normal_(self.p2_y[-1].weight, std=float(shift_init_std) * 0.5)
        nn.init.zeros_(self.p2_y[-1].bias)

    @torch.no_grad()
    def compute_pass1_q1(self, rgb: torch.Tensor, has_grid: torch.Tensor) -> torch.Tensor:
        """Compute zero-parameter Pass-1 quadrature map reusable across flagship backbones."""
        return _extract_quad_v6_s4(rgb, has_grid, self.span_x_mm, self.span_y_mm, mode="pass1")

    def forward(
        self,
        ctx_s4: torch.Tensor,
        rgb: torch.Tensor,
        ref_div: torch.Tensor,
        feat_s4: torch.Tensor,
        has_grid: torch.Tensor,
        *,
        extra_feats: list[torch.Tensor] | None = None,
        bypass: bool = False,
        has_dividers: bool | None = None,
        precomputed_q1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
        b, _, h4, w4 = feat_s4.shape
        _, _, h_in, w_in = rgb.shape
        dev = feat_s4.device
        hg = has_grid.float()
        hg_d = has_grid.to(feat_s4.dtype)

        if bypass:
            z_x = torch.zeros((b, 1, h4, w4), device=dev, dtype=torch.float32)
            z_y = torch.zeros((b, 1, 1, w4), device=dev, dtype=torch.float32)
            flows = {
                "s4_dx_coarse_mm": z_x,
                "s4_dy_coarse_mm": z_y,
                "s4_dx_fine_mm": z_x,
                "s4_dy_fine_mm": z_y,
                "s4_dx_mm": z_x,
                "s4_dy_mm": z_y,
            }
            return feat_s4, list(extra_feats or ()), flows

        # Pass 1
        with torch.no_grad():
            q1 = (
                precomputed_q1.to(device=dev)
                if precomputed_q1 is not None
                else _extract_quad_v6_s4(rgb, has_grid, self.span_x_mm, self.span_y_mm, mode="pass1")
            )
            if q1.shape[-2:] != (h4, w4):
                q1 = F.interpolate(q1, size=(h4, w4), mode="bilinear", align_corners=False)
        q1_f = self.q1_proj(q1.to(feat_s4.dtype)) * hg_d
        if ctx_s4.shape[-2:] != (h4, w4):
            ctx_s4 = F.interpolate(ctx_s4, size=(h4, w4), mode="bilinear", align_corners=False)
        c1 = self.p1_ctx(torch.cat([ctx_s4, q1_f], dim=1))

        yn = (((torch.arange(h4, device=dev, dtype=torch.float32) + 0.5) / float(h4)) * 2.0 - 1.0).view(1, 1, h4, 1)
        p0 = torch.ones_like(yn)
        p1 = yn
        p2 = 0.5 * (3.0 * yn * yn - 1.0)
        c1_f = c1.float()
        m0 = c1_f.mean(dim=2)
        m1 = (c1_f * p1).mean(dim=2) * 3.0
        m2 = (c1_f * p2).mean(dim=2) * 5.0
        col_feat = self.p1_col_in(torch.cat([m0, m1, m2], dim=1).to(c1.dtype))
        col_ds = F.avg_pool1d(col_feat, kernel_size=2, stride=2) if (w4 >= 4 and w4 % 2 == 0) else col_feat
        pos_sym = 0.5 * (self.p1_pos_col + torch.flip(self.p1_pos_col, dims=[1]))
        pos_c = WaveParseGridFormerV3._interp_1d_pos(pos_sym, col_ds.shape[-1]).to(col_ds.dtype)
        col_tf = self.p1_col_tf(col_ds.transpose(1, 2) + pos_c).transpose(1, 2)
        if col_tf.shape[-1] != w4:
            col_tf = F.interpolate(col_tf, size=w4, mode="linear", align_corners=False)
        modes = self.p1_col_out(col_feat + col_tf).float()
        dx_c_raw = modes[:, 0:1].unsqueeze(2) * p0 + modes[:, 1:2].unsqueeze(2) * p1 + modes[:, 2:3].unsqueeze(2) * p2
        dx_coarse_mm = (self.max_coarse_dx_mm * torch.tanh(dx_c_raw)) * hg
        dy_coarse_mm = (self.max_coarse_dy_mm * torch.tanh(self.p1_pred_y(m0.to(c1.dtype)).float())).unsqueeze(2) * hg

        # Pass 2 (strictly post-Pass-1 aligned inputs — zero pre-warp c1 contamination;
        # unconditional tensor mask avoids GPU->CPU sync stalls and torch.compile graph breaks!)
        with torch.no_grad():
            dx_c_rgb = F.interpolate(dx_coarse_mm.detach(), size=(h_in, w_in), mode="bilinear", align_corners=False) * (
                float(w_in) / self.span_x_mm
            )
            dy_c_rgb = F.interpolate(dy_coarse_mm.detach(), size=(1, w_in), mode="bilinear", align_corners=False).expand(
                b, 1, h_in, w_in
            ) * (float(h_in) / self.span_y_mm)
            rgb_al = GridGuidedShift2D._mps_bilinear_warp_2d(rgb.float(), dx_c_rgb, dy_c_rgb)
            rgb_al = hg * rgb_al + (1.0 - hg) * rgb.float()
            q2 = _extract_quad_v6_s4(rgb_al, has_grid, self.span_x_mm, self.span_y_mm, mode="pass2")
            if q2.shape[-2:] != (h4, w4):
                q2 = F.interpolate(q2, size=(h4, w4), mode="bilinear", align_corners=False)
            if has_dividers is False:
                cdiv_f = torch.zeros((b, 2 * (2 * self.rx_div_fine + 1), h4, w4), device=dev, dtype=torch.float32)
            else:
                k_al = _fixed_black_k_2ch(rgb_al)
                cdiv_f = _sym_div_ncc_1d_x(ref_div.float(), k_al, self.rx_div_fine, (4, 4), (5, 3)) * hg
                if cdiv_f.shape[-2:] != (h4, w4):
                    cdiv_f = F.interpolate(cdiv_f, size=(h4, w4), mode="bilinear", align_corners=False)
            p2_in = torch.cat([q2, cdiv_f], dim=1)

        dx_c_s4_px = dx_coarse_mm.detach() * (float(w4) / self.span_x_mm)
        dy_c_s4_px = dy_coarse_mm.detach().expand(b, 1, h4, w4) * (float(h4) / self.span_y_mm)
        rgb_s4_al = GridGuidedShift2D._mps_bilinear_warp_2d(self.p2_rgb_proj(feat_s4), dx_c_s4_px, dy_c_s4_px)
        c2 = self.p2_fuse(torch.cat([self.p2_quad_proj(p2_in.to(feat_s4.dtype)), rgb_s4_al], dim=1)) * hg_d

        c2_col = torch.cat([c2.mean(dim=2), c2.amax(dim=2)], dim=1)
        dx_f_col = self.p2_x_col(c2_col).float().unsqueeze(2)
        dx_f_res = self.p2_x_res(c2).float()
        dx_f_res = dx_f_res - dx_f_res.mean(dim=2, keepdim=True)
        dx_fine_mm = (self.max_fine_dx_mm * torch.tanh(dx_f_col + dx_f_res)) * hg
        dy_fine_mm = (self.max_fine_dy_mm * torch.tanh(self.p2_y(c2.mean(dim=2)).float())).unsqueeze(2) * hg

        # Exact single-remap pull-back composition
        dx_f_px = dx_fine_mm * (float(w4) / self.span_x_mm)
        dy_f_px = dy_fine_mm.expand(b, 1, h4, w4) * (float(h4) / self.span_y_mm)
        dx_c_at_f = GridGuidedShift2D._mps_bilinear_warp_2d(dx_coarse_mm, dx_f_px, dy_f_px)
        dx_f_1d_px = dx_f_px.mean(dim=2, keepdim=True)
        dy_c_at_f = GridGuidedShift2D._mps_bilinear_warp_2d(dy_coarse_mm, dx_f_1d_px, torch.zeros_like(dx_f_1d_px))
        dx_total_mm = (dx_fine_mm + dx_c_at_f).clamp(-self.max_dx_mm, self.max_dx_mm) * hg
        dy_total_mm = (dy_fine_mm + dy_c_at_f).clamp(-self.max_dy_mm, self.max_dy_mm) * hg

        dx_s4_px = dx_total_mm * (float(w4) / self.span_x_mm)
        dy_s4_px = dy_total_mm.expand(b, 1, h4, w4) * (float(h4) / self.span_y_mm)
        out_s4 = hg_d * GridGuidedShift2D._mps_bilinear_warp_2d(feat_s4, dx_s4_px, dy_s4_px) + (1.0 - hg_d) * feat_s4

        use_ckpt_mps = self.training and (feat_s4.device.type == "mps")
        warped_extras: list[torch.Tensor] = []
        for ef in (extra_feats or ()):
            _, _, he, we = ef.shape
            dx_e = F.interpolate(dx_total_mm, size=(he, we), mode="bilinear", align_corners=False) * (float(we) / self.span_x_mm)
            dy_e = F.interpolate(dy_total_mm, size=(1, we), mode="bilinear", align_corners=False).expand(b, 1, he, we) * (
                float(he) / self.span_y_mm
            )
            if use_ckpt_mps and (he * we >= 300_000) and (ef.requires_grad or dx_e.requires_grad or dy_e.requires_grad):
                wf = _grad_ckpt(GridGuidedShift2D._mps_bilinear_warp_2d, ef, dx_e, dy_e, use_reentrant=False)
            else:
                wf = GridGuidedShift2D._mps_bilinear_warp_2d(ef, dx_e, dy_e)
            hge = has_grid.to(ef.dtype)
            warped_extras.append(hge * wf + (1.0 - hge) * ef)

        flows = {
            "s4_dx_coarse_mm": dx_coarse_mm,
            "s4_dy_coarse_mm": dy_coarse_mm,
            "s4_dx_fine_mm": dx_fine_mm,
            "s4_dy_fine_mm": dy_fine_mm,
            "s4_dx_mm": dx_total_mm,
            "s4_dy_mm": dy_total_mm,
        }
        return out_s4, warped_extras, flows


class WaveParseGridFormerV7(nn.Module):
    """Unified ConvNeXt / SwinV2 0%-D0 MIT Flagship Universal Lead Decoder (`800x1600`, 0 BatchNorm)."""

    def __init__(
        self,
        in_chans: int = 8,
        *,
        backbone: str = "convnext_base",
        pretrained: bool = True,
        tf_depth: str = "deep",
        fine_ch: tuple[int, int] = (32, 48),
        s1_dim: int = 32,
        use_refine_1d: bool = True,
        span_x_mm: float = GRIDFORMER_V7_SPAN_X_MM,
        span_y_mm: float = GRIDFORMER_V7_SPAN_Y_MM,
        max_coarse_dx_mm: float = 1.65,
        max_fine_dx_mm: float = 0.55,
        max_dx_mm: float = 1.95,
        max_coarse_dy_mm: float = 1.00,
        max_fine_dy_mm: float = 0.30,
        max_dy_mm: float = 1.20,
        rx_div_fine: int = 12,
        shift_init_std: float = 0.012,
        drop_path_rate: float = 0.10,
        use_grad_ckpt: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = str(backbone)
        if self.backbone_name not in _V7_BACKBONE_DIMS:
            raise ValueError(
                f"Unsupported GridFormerV7 backbone={self.backbone_name!r}; expected one of {sorted(_V7_BACKBONE_DIMS)}."
            )
        c4, c8, c16, c32 = _V7_BACKBONE_DIMS[self.backbone_name]
        self.in_chans = int(in_chans)
        self.tf_depth = str(tf_depth)
        self.fine_ch = (int(fine_ch[0]), int(fine_ch[1]))
        self.s1_dim = int(s1_dim)
        self.use_refine_1d = bool(use_refine_1d)
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.max_coarse_dx_mm = float(max_coarse_dx_mm)
        self.max_fine_dx_mm = float(max_fine_dx_mm)
        self.max_dx_mm = float(max_dx_mm)
        self.max_coarse_dy_mm = float(max_coarse_dy_mm)
        self.max_fine_dy_mm = float(max_fine_dy_mm)
        self.max_dy_mm = float(max_dy_mm)
        self.rx_div_fine = int(rx_div_fine)
        self.use_grad_ckpt = bool(use_grad_ckpt)
        self.is_swin = self.backbone_name.startswith("swin_v2_")

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        if self.backbone_name == "convnext_tiny":
            cn = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None, stochastic_depth_prob=drop_path_rate)
            f_seq = cn.features
        elif self.backbone_name == "convnext_small":
            cn = tvm.convnext_small(weights=tvm.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None, stochastic_depth_prob=drop_path_rate)
            f_seq = cn.features
        elif self.backbone_name == "convnext_base":
            cn = tvm.convnext_base(weights=tvm.ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None, stochastic_depth_prob=drop_path_rate)
            f_seq = cn.features
        elif self.backbone_name == "swin_v2_s":
            sw = tvm.swin_v2_s(weights=tvm.Swin_V2_S_Weights.IMAGENET1K_V1 if pretrained else None)
            _sd_max = max((float(mod.p) for mod in sw.modules() if mod.__class__.__name__ == "StochasticDepth"), default=0.0)
            if _sd_max > 1e-6:
                _sd_sc = float(drop_path_rate) / _sd_max
                for mod in sw.modules():
                    if mod.__class__.__name__ == "StochasticDepth":
                        mod.p = float(mod.p) * _sd_sc
            f_seq = sw.features
        else:
            sw = tvm.swin_v2_b(weights=tvm.Swin_V2_B_Weights.IMAGENET1K_V1 if pretrained else None)
            _sd_max = max((float(mod.p) for mod in sw.modules() if mod.__class__.__name__ == "StochasticDepth"), default=0.0)
            if _sd_max > 1e-6:
                _sd_sc = float(drop_path_rate) / _sd_max
                for mod in sw.modules():
                    if mod.__class__.__name__ == "StochasticDepth":
                        mod.p = float(mod.p) * _sd_sc
            f_seq = sw.features

        if self.is_swin:
            self.stage4 = nn.Sequential(f_seq[0], f_seq[1], _NHWCToNCHW())
            self.stage8 = nn.Sequential(_NCHWToNHWC(), f_seq[2], f_seq[3], _NHWCToNCHW())
            self.stage16 = nn.Sequential(_NCHWToNHWC(), f_seq[4], f_seq[5], _NHWCToNCHW())
            self.stage32 = nn.Sequential(_NCHWToNHWC(), f_seq[6], f_seq[7], _NHWCToNCHW())
        else:
            self.stage4 = nn.Sequential(f_seq[0], f_seq[1])
            self.stage8 = nn.Sequential(f_seq[2], f_seq[3])
            self.stage16 = nn.Sequential(f_seq[4], f_seq[5])
            self.stage32 = nn.Sequential(f_seq[6], f_seq[7])

        # Project s4 pure-RGB to compact internal channel width 128 for uniform ConvNeXt/SwinV2 decoder
        s4_dec = 128
        self.proj_s4_rgb = nn.Identity() if c4 == s4_dec else _ConvGnSiLU(c4, s4_dec, k=1, s=1, p=0, groups=8)

        # Zero-init injection of canonical [prior, y_coord, ref_div] into UPPER encoder trunk only
        self.canon_enc_s4 = nn.Sequential(
            _ConvGnSiLU(3, 24, k=3, s=1, p=1, groups=8),
            nn.Conv2d(24, c4, kernel_size=1),
        )
        nn.init.zeros_(self.canon_enc_s4[-1].weight)
        nn.init.zeros_(self.canon_enc_s4[-1].bias)

        # Co-warped high-resolution pure-RGB fine skips
        f1, f2 = self.fine_ch
        self.fine_s1 = nn.Sequential(
            _ConvGnSiLU(3, f1, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(f1, f1, k=3, s=1, p=1, groups=8),
        )
        self.fine_s2 = nn.Sequential(
            _ConvGnSiLU(f1, f2, k=3, s=2, p=1, groups=8),
            _ConvGnSiLU(f2, f2, k=3, s=1, p=1, groups=8),
        )

        # Multi-scale mirror-symmetric explicit grid + divider correlation tokenizer
        self.grid_tokenizer = GridShiftTokenizerV6(rx_c=8, rx_m=6, rx_f5=6, rx_f1=5, ry_c=6)
        self.proj32 = _ConvGnSiLU(c32, 384, k=1, s=1, p=0, groups=8)
        self.fuse_s16 = _ConvGnSiLU(c16 + 96, 384, k=1, s=1, p=0, groups=8)
        self.fuse_s8 = _ConvGnSiLU(c8 + 64, 224, k=1, s=1, p=0, groups=8)

        self.pos32 = nn.Parameter(torch.zeros(1, 384, 25, 50))
        nn.init.trunc_normal_(self.pos32, std=0.02)

        d32, d16_h, d16_v, d8_h, d8_v = (4, 3, 2, 2, 2) if self.tf_depth == "deep" else (2, 2, 1, 1, 1)
        self.global_tf32 = nn.Sequential(*[_TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0) for _ in range(d32)])
        self.horiz_tf16 = nn.Sequential(*[_TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0) for _ in range(d16_h)])
        self.vert_tf16 = nn.Sequential(*[_TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0) for _ in range(d16_v)])
        self.horiz_tf8 = nn.Sequential(*[_TransformerBlock1D(224, num_heads=7, mlp_ratio=2.0) for _ in range(d8_h)])
        self.vert_tf8 = nn.Sequential(*[_TransformerBlock1D(224, num_heads=7, mlp_ratio=2.0) for _ in range(d8_v)])

        self.pos_x16 = nn.Parameter(torch.zeros(1, 100, 384))
        self.pos_y16 = nn.Parameter(torch.zeros(1, 50, 384))
        self.pos_x8 = nn.Parameter(torch.zeros(1, 200, 224))
        self.pos_y8 = nn.Parameter(torch.zeros(1, 100, 224))
        for p_emb in (self.pos_x16, self.pos_y16, self.pos_x8, self.pos_y8):
            nn.init.trunc_normal_(p_emb, std=0.02)

        self.fa4 = FactorizedAttnBlock2D(s4_dec, num_heads=4, mlp_ratio=2.0)

        self.up4 = _UpGnBlock(384, 384, 256, groups=8)   # s16
        self.up3 = _UpGnBlock(256, 224, 160, groups=8)   # s8

        self.s4_shift = _DualPassGridShift2DV7(
            ctx_ch=160 + s4_dec + 48 + 24,
            rgb_s4_ch=s4_dec,
            span_x_mm=self.span_x_mm,
            span_y_mm=self.span_y_mm,
            max_coarse_dx_mm=self.max_coarse_dx_mm,
            max_fine_dx_mm=self.max_fine_dx_mm,
            max_dx_mm=self.max_dx_mm,
            max_coarse_dy_mm=self.max_coarse_dy_mm,
            max_fine_dy_mm=self.max_fine_dy_mm,
            max_dy_mm=self.max_dy_mm,
            rx_div_fine=self.rx_div_fine,
            shift_init_std=shift_init_std,
        )

        # Auxiliary zero-bypass 1x1 heatmap gets ONLY [prior, y_coord, ref_div] (forces real s4_shift alignment!)
        self.canon_aux_s4 = _ConvGnSiLU(3, 16, k=1, s=1, p=0, groups=4)
        self.aux_hm4_head = nn.Sequential(
            _ConvGnSiLU(s4_dec + 16, 64, k=1, s=1, p=0, groups=8),
            nn.Conv2d(64, 1, kernel_size=1),
        )

        # Main decoder gets FULL unwarped canonical 5-ch [prior, y_coord, ref5, ref1, ref_div] at s4, s2, AND s1!
        self.canon_grid_s4 = _ConvGnSiLU(5, 24, k=1, s=1, p=0, groups=8)
        self.up2 = _UpGnBlock(160, s4_dec + 24, 112, groups=8)          # s4 (200x400)
        self.up1 = _PixelShuffleGnUp(112, 56, groups=8)                 # s2 (400x800)
        self.up0 = _PixelShuffleGnUp(56, self.s1_dim, groups=8)         # s1 (800x1600)

        # Post-warp fine skip fusion with canonical 5-ch [prior, y_coord, ref5, ref1, ref_div]
        self.fuse_fine_s2 = nn.Sequential(
            _ConvGnSiLU(56 + f2 + 5, 48, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(48, 48, k=3, s=1, p=1, groups=8),
            nn.Conv2d(48, 56, kernel_size=1),
        )
        nn.init.zeros_(self.fuse_fine_s2[-1].weight)
        nn.init.zeros_(self.fuse_fine_s2[-1].bias)

        self.fuse_fine_s1 = nn.Sequential(
            _ConvGnSiLU(self.s1_dim + f1 + 5, 32, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(32, 32, k=3, s=1, p=1, groups=8),
            nn.Conv2d(32, self.s1_dim, kernel_size=1),
        )
        nn.init.zeros_(self.fuse_fine_s1[-1].weight)
        nn.init.zeros_(self.fuse_fine_s1[-1].bias)

        self.heatmap_head = nn.Conv2d(self.s1_dim, 1, kernel_size=1)
        self.vis_head = nn.Sequential(
            nn.Conv1d(self.s1_dim * 2, 48, kernel_size=7, padding=3, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv1d(48, 1, kernel_size=1),
        )

        if self.use_refine_1d:
            # 7 scalar priors = [y_norm, std_norm, dy_prev, dy_next, ref_div_col, ref5_col, ref1_col] + f_att(s1_dim)
            self.refine_1d_in = nn.Sequential(
                nn.Conv1d(7 + self.s1_dim, 80, kernel_size=5, padding=2, bias=False),
                nn.GroupNorm(8, 80),
                nn.SiLU(inplace=True),
            )
            self.refine_1d_local1 = nn.Sequential(
                _ResGnBlock1D(80, dilation=1, groups=8),
                _ResGnBlock1D(80, dilation=2, groups=8),
            )
            self.refine_1d_pos = nn.Parameter(torch.zeros(1, 400, 80))
            nn.init.trunc_normal_(self.refine_1d_pos, std=0.02)
            self.refine_1d_tf = nn.Sequential(
                _TransformerBlock1D(80, num_heads=4, mlp_ratio=2.0),
                _TransformerBlock1D(80, num_heads=4, mlp_ratio=2.0),
            )
            self.refine_1d_local2 = nn.Sequential(
                _ResGnBlock1D(80, dilation=4, groups=8),
                _ResGnBlock1D(80, dilation=8, groups=8),
            )
            self.refine_1d_out = nn.Conv1d(80, 1, kernel_size=1)
            nn.init.normal_(self.refine_1d_out.weight, std=1e-3)
            nn.init.zeros_(self.refine_1d_out.bias)

    def config_dict(self) -> dict[str, object]:
        return {
            "arch": "WaveParseGridFormerV7",
            "in_chans": self.in_chans,
            "backbone": self.backbone_name,
            "tf_depth": self.tf_depth,
            "fine_ch": list(self.fine_ch),
            "s1_dim": self.s1_dim,
            "use_refine_1d": self.use_refine_1d,
            "span_x_mm": self.span_x_mm,
            "span_y_mm": self.span_y_mm,
            "max_coarse_dx_mm": self.max_coarse_dx_mm,
            "max_fine_dx_mm": self.max_fine_dx_mm,
            "max_dx_mm": self.max_dx_mm,
            "max_coarse_dy_mm": self.max_coarse_dy_mm,
            "max_fine_dy_mm": self.max_fine_dy_mm,
            "max_dy_mm": self.max_dy_mm,
            "rx_div_fine": self.rx_div_fine,
        }

    def refine_from_features(
        self,
        d0: torch.Tensor,
        heatmap_logits: torch.Tensor,
        ref_div_col: torch.Tensor,
        ref5_col: torch.Tensor | None = None,
        ref1_col: torch.Tensor | None = None,
        *,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, h, w = heatmap_logits.shape
        hm = heatmap_logits.squeeze(1).float()
        if hm_mask is not None:
            hm = hm.masked_fill(~hm_mask.to(device=hm.device, dtype=torch.bool), -1e4)
        elif y_min_ok > 0 or (y_max_ok is not None and y_max_ok < h):
            hm = hm.clone()
            if y_min_ok > 0:
                hm[:, :y_min_ok, :] = -1e4
            if y_max_ok is not None and y_max_ok < h:
                hm[:, y_max_ok:, :] = -1e4
        prob = F.softmax(hm, dim=1)
        y_grid = torch.arange(h, device=hm.device, dtype=torch.float32).view(1, h, 1)
        y_exp = (prob * y_grid).sum(dim=1)
        y_std = torch.sqrt((prob * ((y_grid - y_exp.unsqueeze(1)) ** 2)).sum(dim=1).clamp_min(1e-4))
        if not self.use_refine_1d:
            return y_exp, y_exp
        f_att = (d0.float() * prob.unsqueeze(1)).sum(dim=2)
        y_norm = (y_exp - (h / 2.0)) / (h / 2.0)
        std_norm = (y_std / 48.0).clamp(0.0, 4.0)
        dy_prev = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (1, 0)) / 24.0
        dy_next = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (0, 1)) / 24.0
        r5c = ref5_col.float() if ref5_col is not None else torch.zeros_like(ref_div_col.float())
        r1c = ref1_col.float() if ref1_col is not None else torch.zeros_like(ref_div_col.float())
        feat_1d = torch.cat(
            [y_norm.unsqueeze(1), std_norm.unsqueeze(1), dy_prev.unsqueeze(1), dy_next.unsqueeze(1), ref_div_col.float(), r5c, r1c, f_att],
            dim=1,
        ).to(d0.dtype)
        h1 = self.refine_1d_local1(self.refine_1d_in(feat_1d))
        h_ds = F.avg_pool1d(h1, kernel_size=4, stride=4) if (w >= 8 and w % 4 == 0) else h1
        pos_sym = 0.5 * (self.refine_1d_pos + torch.flip(self.refine_1d_pos, dims=[1]))
        pos_r = WaveParseGridFormerV3._interp_1d_pos(pos_sym, h_ds.shape[-1]).to(h_ds.dtype)
        h_tf = self.refine_1d_tf(h_ds.transpose(1, 2) + pos_r).transpose(1, 2)
        if h_tf.shape[-1] != w:
            h_tf = F.interpolate(h_tf, size=w, mode="linear", align_corners=False)
        h2 = self.refine_1d_local2(h1 + h_tf)
        delta_y = 18.0 * torch.tanh(self.refine_1d_out(h2).float().squeeze(1))
        return y_exp, (y_exp + delta_y).clamp(0.0, float(h - 1))

    def forward(
        self,
        x: torch.Tensor,
        *,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
        return_s4_flow: bool = False,
        bypass_s4_shift: bool = False,
        include_aux: bool = True,
        return_refine_features: bool = False,
        precomputed_ncc: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        has_dividers: bool | None = None,
        precomputed_q1: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, _, h_in, w_in = x.shape
        use_ckpt = self.training and torch.is_grad_enabled() and (self.use_grad_ckpt or x.device.type == "mps")
        rgb = x[:, :3]
        prior = x[:, 3:4] if x.shape[1] >= 4 else torch.zeros_like(x[:, 0:1])
        y_coord = x[:, 4:5] if x.shape[1] >= 5 else torch.zeros_like(x[:, 0:1])
        ref5 = x[:, 5:6] if x.shape[1] >= 6 else torch.zeros_like(x[:, 0:1])
        ref1 = x[:, 6:7] if x.shape[1] >= 7 else torch.zeros_like(x[:, 0:1])
        ref_div = x[:, 7:8] if x.shape[1] >= 8 else torch.zeros_like(x[:, 0:1])
        canon3 = torch.cat([prior, y_coord, ref_div], dim=1)
        canon5 = torch.cat([prior, y_coord, ref5, ref1, ref_div], dim=1)

        gc_s16, gc_s8, gc_s4, div_s4, has_grid = self.grid_tokenizer(
            rgb, ref5, ref1, ref_div, precomputed_ncc=precomputed_ncc, has_dividers=has_dividers
        )

        rgb_fine = (rgb - 0.5) * 2.0
        rgb_norm = (rgb - self.im_mean.to(device=rgb.device, dtype=rgb.dtype)) / self.im_std.to(device=rgb.device, dtype=rgb.dtype)

        if use_ckpt and (h_in * w_in >= 250_000):
            f1_fine = _grad_ckpt(self.fine_s1, rgb_fine, use_reentrant=False)
            f2_fine = _grad_ckpt(self.fine_s2, f1_fine, use_reentrant=False)
            s4_raw = _grad_ckpt(self.stage4, rgb_norm, use_reentrant=False)
        else:
            f1_fine = self.fine_s1(rgb_fine)
            f2_fine = self.fine_s2(f1_fine)
            s4_raw = self.stage4(rgb_norm)

        _, _, h4, w4 = s4_raw.shape
        canon3_s4 = F.avg_pool2d(canon3, kernel_size=4, stride=4)
        canon5_s4 = F.avg_pool2d(canon5, kernel_size=4, stride=4)
        if canon3_s4.shape[-2:] != (h4, w4):
            canon3_s4 = F.interpolate(canon3_s4, size=(h4, w4), mode="bilinear", align_corners=False)
            canon5_s4 = F.interpolate(canon5_s4, size=(h4, w4), mode="bilinear", align_corners=False)

        s4_enc = s4_raw + self.canon_enc_s4(canon3_s4)
        if use_ckpt and (h_in * w_in >= 250_000):
            s8 = _grad_ckpt(self.stage8, s4_enc, use_reentrant=False)
            s16 = _grad_ckpt(self.stage16, s8, use_reentrant=False)
            s32 = _grad_ckpt(self.stage32, s16, use_reentrant=False)
        else:
            s8 = self.stage8(s4_enc)
            s16 = self.stage16(s8)
            s32 = self.stage32(s16)

        _, _, h32, w32 = s32.shape
        g32 = self.proj32(s32)
        pos32_sym = 0.5 * (self.pos32 + torch.flip(self.pos32, dims=[-1]))
        if pos32_sym.shape[-2:] != (h32, w32):
            pos32_sym = F.interpolate(pos32_sym, size=(h32, w32), mode="bilinear", align_corners=False)
        t32 = self.global_tf32((g32 + pos32_sym.to(g32.dtype)).flatten(2).transpose(1, 2))
        g32 = t32.transpose(1, 2).reshape(b, 384, h32, w32)

        _, _, h16, w16 = s16.shape
        if gc_s16.shape[-2:] != (h16, w16):
            gc_s16 = F.interpolate(gc_s16, size=(h16, w16), mode="bilinear", align_corners=False)
        f16 = self.fuse_s16(torch.cat([s16, gc_s16], dim=1))
        px16 = WaveParseGridFormerV3._interp_1d_pos(0.5 * (self.pos_x16 + torch.flip(self.pos_x16, dims=[1])), w16).to(f16.dtype)
        t16 = self.horiz_tf16(f16.permute(0, 2, 3, 1).reshape(b * h16, w16, 384) + px16)
        g16 = t16.reshape(b, h16, w16, 384).permute(0, 3, 1, 2).contiguous()
        py16 = WaveParseGridFormerV3._interp_1d_pos(self.pos_y16, h16).to(g16.dtype)
        tv16 = self.vert_tf16(g16.permute(0, 3, 2, 1).reshape(b * w16, h16, 384) + py16)
        g16 = tv16.reshape(b, w16, h16, 384).permute(0, 3, 2, 1).contiguous()

        _, _, h8, w8 = s8.shape
        if gc_s8.shape[-2:] != (h8, w8):
            gc_s8 = F.interpolate(gc_s8, size=(h8, w8), mode="bilinear", align_corners=False)
        f8 = self.fuse_s8(torch.cat([s8, gc_s8], dim=1))
        px8 = WaveParseGridFormerV3._interp_1d_pos(0.5 * (self.pos_x8 + torch.flip(self.pos_x8, dims=[1])), w8).to(f8.dtype)
        t8 = self.horiz_tf8(f8.permute(0, 2, 3, 1).reshape(b * h8, w8, 224) + px8)
        g8 = t8.reshape(b, h8, w8, 224).permute(0, 3, 1, 2).contiguous()
        py8 = WaveParseGridFormerV3._interp_1d_pos(self.pos_y8, h8).to(g8.dtype)
        tv8 = self.vert_tf8(g8.permute(0, 3, 2, 1).reshape(b * w8, h8, 224) + py8)
        g8 = tv8.reshape(b, w8, h8, 224).permute(0, 3, 2, 1).contiguous()

        d_s8 = self.up4(g32, g16)
        d_s8 = self.up3(d_s8, g8)

        s4_rgb = self.proj_s4_rgb(s4_raw)
        f4_rgb = _grad_ckpt(self.fa4, s4_rgb, use_reentrant=False) if (use_ckpt and h4 * w4 >= 40_000) else self.fa4(s4_rgb)

        if gc_s4.shape[-2:] != (h4, w4):
            gc_s4 = F.interpolate(gc_s4, size=(h4, w4), mode="bilinear", align_corners=False)
        if div_s4.shape[-2:] != (h4, w4):
            div_s4 = F.interpolate(div_s4, size=(h4, w4), mode="bilinear", align_corners=False)
        d_s4_ctx = torch.cat(
            [F.interpolate(d_s8, size=(h4, w4), mode="bilinear", align_corners=False), f4_rgb, gc_s4, div_s4],
            dim=1,
        )

        # Single coherent warp of [f4_rgb, d_s8, f2_fine, f1_fine] (fixes V6 unwarped-d_s8 seam tearing!)
        f4_aligned, warped_extras, flows = self.s4_shift(
            d_s4_ctx,
            rgb,
            ref_div,
            f4_rgb,
            has_grid,
            extra_feats=[d_s8, f2_fine, f1_fine],
            bypass=bypass_s4_shift,
            has_dividers=has_dividers,
            precomputed_q1=precomputed_q1,
        )
        d_s8_aligned, f2_aligned, f1_aligned = warped_extras[0], warped_extras[1], warped_extras[2]

        # Auxiliary zero-bypass head sees only [prior, y_coord, ref_div] (skippable during pure eval)
        aux_hm4_logits = (
            self.aux_hm4_head(torch.cat([f4_aligned, self.canon_aux_s4(canon3_s4)], dim=1))
            if include_aux
            else None
        )

        # Main decoder fuses FULL canonical 5-ch [prior, y_coord, ref5, ref1, ref_div] at s4, s2, AND s1!
        d4 = self.up2(d_s8_aligned, torch.cat([f4_aligned, self.canon_grid_s4(canon5_s4)], dim=1))
        d2 = _grad_ckpt(self.up1, d4, use_reentrant=False) if (use_ckpt and d4.shape[-2] * d4.shape[-1] >= 40_000) else self.up1(d4)
        if f2_aligned.shape[-2:] != d2.shape[-2:]:
            f2_aligned = F.interpolate(f2_aligned, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        canon5_s2 = F.avg_pool2d(canon5, kernel_size=2, stride=2)
        if canon5_s2.shape[-2:] != d2.shape[-2:]:
            canon5_s2 = F.interpolate(canon5_s2, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        d2_cat = torch.cat([d2, f2_aligned, canon5_s2], dim=1)
        d2 = d2 + (_grad_ckpt(self.fuse_fine_s2, d2_cat, use_reentrant=False) if (use_ckpt and d2.shape[-2] * d2.shape[-1] >= 120_000) else self.fuse_fine_s2(d2_cat))

        d0 = _grad_ckpt(self.up0, d2, use_reentrant=False) if (use_ckpt and d2.shape[-2] * d2.shape[-1] >= 120_000) else self.up0(d2)
        if d0.shape[-2:] != (h_in, w_in):
            d0 = F.interpolate(d0, size=(h_in, w_in), mode="bilinear", align_corners=False)
        if f1_aligned.shape[-2:] != d0.shape[-2:]:
            f1_aligned = F.interpolate(f1_aligned, size=d0.shape[-2:], mode="bilinear", align_corners=False)
        d0_cat = torch.cat([d0, f1_aligned, canon5], dim=1)
        d0 = d0 + (_grad_ckpt(self.fuse_fine_s1, d0_cat, use_reentrant=False) if (use_ckpt and d0.shape[-2] * d0.shape[-1] >= 250_000) else self.fuse_fine_s1(d0_cat))

        heatmap_logits = self.heatmap_head(d0)
        vis_logits = self.vis_head(torch.cat([d0.mean(dim=2), d0.amax(dim=2)], dim=1))
        out: dict[str, torch.Tensor] = {
            "heatmap_logits": heatmap_logits,
            "visibility_logits": vis_logits,
        }
        if aux_hm4_logits is not None:
            out["aux_hm4_logits"] = aux_hm4_logits
        if return_s4_flow:
            out.update(flows)
        if self.use_refine_1d:
            ref_div_col = ref_div.amax(dim=2)
            ref5_col = ref5.mean(dim=2)
            ref1_col = ref1.mean(dim=2)
            y_exp, y_ref = self.refine_from_features(
                d0,
                heatmap_logits,
                ref_div_col,
                ref5_col=ref5_col,
                ref1_col=ref1_col,
                y_min_ok=y_min_ok,
                y_max_ok=y_max_ok,
                hm_mask=hm_mask,
            )
            out["y_exp"] = y_exp
            out["y_refined"] = y_ref
            if return_refine_features:
                out["d0"] = d0
                out["ref_div_col"] = ref_div_col
                out["ref5_col"] = ref5_col
                out["ref1_col"] = ref1_col
        return out
