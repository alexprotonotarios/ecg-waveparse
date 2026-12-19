"""Clean-room MIT-licensed PyTorch architectures for WaveParse v1.

Both models use standard torchvision ResNet-34 encoders (BSD-3-Clause ImageNet-1K
initialization) with lightweight multi-scale FPN/UNet decoders, requiring zero
third-party model repositories (no timm, no smp, no Kaggle checkpoints).

  1. WaveParseGridRectifierNet (~24M params, ~48 MB fp16):
     Layout-agnostic 2D ECG paper-grid & orientation network.
     Predicts 4-way orientation (0/90/180/270 deg), foreground paper mask,
     5-mm horizontal/vertical gridlines, 5-mm grid intersections, and local
     5-mm paper axis step vectors (dx, dy) for Thin-Plate Spline unwarping
     of curved/wrinkled phone photos in ANY layout (3x4, 6x2, 12x1, Cabrera).

  2. WaveParseLeadDecoderNet (~24M params, ~48 MB fp16):
     Universal single-lead column-heatmap & visibility decoder.
     Input: 4-channel (RGB + baseline Gaussian prior) 512x1024 crop covering
            ±4.0 mV (80 mm) vertical x 2.5 s (62.5 mm + 1.5 mm pad) horizontal.
     Output: column-wise vertical heatmap logits (B, 1, 512, 1024) +
             per-column trace visibility logits (B, 1, 1024) for honest gaps.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt
import torchvision.models as tvm


class _ConvBnSiLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1, s: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = _ConvBnSiLU(in_ch + skip_ch, out_ch)
        self.conv2 = _ConvBnSiLU(out_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv2(self.conv1(x))


def _make_resnet34_encoder(in_chans: int = 3, pretrained: bool = True) -> nn.Module:
    weights = tvm.ResNet34_Weights.DEFAULT if pretrained else None
    net = tvm.resnet34(weights=weights)
    if in_chans != 3:
        old = net.conv1
        new_conv = nn.Conv2d(
            in_chans,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old.weight)
            if in_chans > 3:
                mean_w = old.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, 3:].copy_(mean_w.repeat(1, in_chans - 3, 1, 1) * 0.25)
        net.conv1 = new_conv
    return net


class WaveParseGridRectifierNet(nn.Module):
    """Layout-agnostic 2D paper-grid & orientation rectifier network.

    Input:  (B, 3, H, W) normalized RGB (default H=W=768)
    Output dict:
      - orientation_logits: (B, 4) -> [0, 90_cw, 180, 270_cw]
      - maps: (B, 8, H//2, W//2):
          0: paper_mask logit
          1: grid_h (5 mm horizontal lines) logit
          2: grid_v (5 mm vertical lines) logit
          3: grid_intersections (5 mm x 5 mm crossings) logit
          4: step_x_dx (local +x 5mm vector dx / W_map, tanh-free linear)
          5: step_x_dy (local +x 5mm vector dy / H_map)
          6: step_y_dx (local +y 5mm vector dx / W_map)
          7: step_y_dy (local +y 5mm vector dy / H_map)
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        enc = _make_resnet34_encoder(in_chans=3, pretrained=pretrained)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # stride 2, 64 ch
        self.maxpool = enc.maxpool
        self.layer1 = enc.layer1  # stride 4, 64 ch
        self.layer2 = enc.layer2  # stride 8, 128 ch
        self.layer3 = enc.layer3  # stride 16, 256 ch
        self.layer4 = enc.layer4  # stride 32, 512 ch

        self.orient_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(512, 4),
        )

        self.up4 = _UpBlock(512, 256, 256)
        self.up3 = _UpBlock(256, 128, 128)
        self.up2 = _UpBlock(128, 64, 64)
        self.up1 = _UpBlock(64, 64, 48)  # stride 2 (384x384 for 768 input)
        self.head = nn.Sequential(
            _ConvBnSiLU(48, 48),
            nn.Conv2d(48, 8, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s2 = self.stem(x)
        s4 = self.layer1(self.maxpool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        s32 = self.layer4(s16)

        orient = self.orient_head(s32)
        d = self.up4(s32, s16)
        d = self.up3(d, s8)
        d = self.up2(d, s4)
        d = self.up1(d, s2)
        maps = self.head(d)
        return {"orientation_logits": orient, "maps": maps}


class WaveParseGridRectifierV4(nn.Module):
    """v0.3.0 High-Resolution Stride-1 Layout-Agnostic 5-mm Intersection & Phase Rectifier (100% MIT, ~49 MB fp16).

    Full-resolution stride-1 UNet (ResNet-34 + fine_s1 + up0) running at landscape 896x1152 (train)
    or 896x1152 / 1152x1440 (inference -> 20-25 px per 5-mm box, zero 1-mm grid aliasing!).

    Output dict:
      - orientation_logits: (B, 4) -> [0, 90_cw, 180, 270_cw]
      - maps: (B, 8, H, W) at FULL stride-1 resolution:
          0: paper_mask logit
          1: cos_x (tanh, 5-mm horizontal phase)
          2: sin_x (tanh, 5-mm horizontal phase)
          3: cos_y (tanh, 5-mm vertical phase)
          4: sin_y (tanh, 5-mm vertical phase)
          5: inter_hm logit (ultra-sharp sigma=1.6 px 5-mm x 5-mm intersection heatmap!)
          6: grid_v logit (5-mm vertical major lines)
          7: grid_h logit (5-mm horizontal major lines)
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        enc = _make_resnet34_encoder(in_chans=3, pretrained=pretrained)
        self.fine_s1 = nn.Sequential(
            _ConvBnSiLU(3, 24, k=3, p=1),
            _ConvBnSiLU(24, 24, k=3, p=1),
        )
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # stride 2, 64 ch
        self.maxpool = enc.maxpool
        self.layer1 = enc.layer1  # stride 4,  64 ch
        self.layer2 = enc.layer2  # stride 8,  128 ch
        self.layer3 = enc.layer3  # stride 16, 256 ch
        self.layer4 = enc.layer4  # stride 32, 512 ch

        self.orient_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(512, 4),
        )

        self.up4 = _UpBlock(512, 256, 256)
        self.up3 = _UpBlock(256, 128, 128)
        self.up2 = _UpBlock(128, 64, 64)
        self.up1 = _UpBlock(64, 64, 48)   # stride 2
        self.up0 = _UpBlock(48, 24, 32)   # stride 1 (FULL resolution!)
        self.head = nn.Sequential(
            _ConvBnSiLU(32, 32, k=3, p=1),
            nn.Conv2d(32, 8, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s1 = self.fine_s1(x)
        s2 = self.stem(x)
        s4 = self.layer1(self.maxpool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        s32 = self.layer4(s16)

        orient = self.orient_head(s32)
        d = self.up4(s32, s16)
        d = self.up3(d, s8)
        d = self.up2(d, s4)
        d = self.up1(d, s2)
        d0 = self.up0(d, s1)
        maps = self.head(d0)
        return {"orientation_logits": orient, "maps": maps}


class WaveParseLeadDecoderNet(nn.Module):
    """Universal single-lead column-heatmap & visibility decoder.

    Input:  (B, 4, H, W) where ch 0..2 = RGB [0,1] and ch 3 = baseline prior [0,1]
            Default H=512 (±4.0 mV at 6.4 px/mm), W=1024 (2.5 s = 62.5 mm active + pad at 16 px/mm)
    Output dict:
      - heatmap_logits: (B, 1, H, W) — column-wise vertical trace probability logits
      - visibility_logits: (B, 1, W) — per-column trace visibility probability logits (0 = occluded/gap)
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        enc = _make_resnet34_encoder(in_chans=4, pretrained=pretrained)
        # Keep a lightweight full-resolution stem branch so thin 1-px QRS spikes never blur out!
        self.fine_stem = nn.Sequential(
            _ConvBnSiLU(4, 32, k=3, p=1),
            _ConvBnSiLU(32, 32, k=3, p=1),
        )
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # stride 2, 64 ch
        self.maxpool = enc.maxpool
        self.layer1 = enc.layer1  # stride 4, 64 ch
        self.layer2 = enc.layer2  # stride 8, 128 ch
        self.layer3 = enc.layer3  # stride 16, 256 ch
        self.layer4 = enc.layer4  # stride 32, 512 ch

        self.up4 = _UpBlock(512, 256, 256)
        self.up3 = _UpBlock(256, 128, 128)
        self.up2 = _UpBlock(128, 64, 64)
        self.up1 = _UpBlock(64, 64, 48)   # stride 2
        self.up0 = _UpBlock(48, 32, 32)   # stride 1 (full H x W!)

        self.heatmap_head = nn.Sequential(
            _ConvBnSiLU(32, 32, k=3, p=1),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        # Column-wise visibility head pools vertically across decoder features
        self.vis_head = nn.Sequential(
            nn.Conv1d(64, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s1 = self.fine_stem(x)
        s2 = self.stem(x)
        s4 = self.layer1(self.maxpool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        s32 = self.layer4(s16)

        d = self.up4(s32, s16)
        d = self.up3(d, s8)
        d = self.up2(d, s4)
        d = self.up1(d, s2)
        d0 = self.up0(d, s1)  # (B, 32, H, W)

        heatmap_logits = self.heatmap_head(d0)  # (B, 1, H, W)
        # Pool vertical mean + max per column for visibility prediction
        col_feat = torch.cat([d0.mean(dim=2), d0.amax(dim=2)], dim=1)  # (B, 64, W)
        vis_logits = self.vis_head(col_feat)  # (B, 1, W)
        return {"heatmap_logits": heatmap_logits, "visibility_logits": vis_logits}


class _ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = _ConvBnSiLU(in_ch, out_ch, k=3, p=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class _TransformerBlock1D(nn.Module):
    """Pre-Norm Multi-Head Self-Attention + FFN along sequence dimension (global trace context!)."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        b, seq_len, dim = h.shape
        nh = self.attn.num_heads
        hd = dim // nh
        qkv = F.linear(h, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.view(b, seq_len, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = self.attn.out_proj(attn_out.transpose(1, 2).reshape(b, seq_len, dim))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class _ResBlock1D(nn.Module):
    """Dilated 1D residual conv block for sub-sample R-peak un-blunting & vertical QRS centerline refinement."""

    def __init__(self, ch: int, dilation: int = 1) -> None:
        super().__init__()
        p = 2 * dilation  # kernel=5 -> padding = 2*dilation preserves exact length
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=5, padding=p, dilation=dilation, bias=False),
            nn.BatchNorm1d(ch),
            nn.SiLU(inplace=True),
            nn.Conv1d(ch, ch, kernel_size=5, padding=p, dilation=dilation, bias=False),
            nn.BatchNorm1d(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class _ConvGnSiLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while g > 1 and (out_ch % g) != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ResGnConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while g > 1 and (out_ch % g) != 0:
            g -= 1
        self.conv1 = _ConvGnSiLU(in_ch, out_ch, k=3, p=1, groups=g)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.GroupNorm(g, out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class InDecoderGridNCCWarp(nn.Module):
    """Zero-saddle Dual-Axis (20 px/mm X + Ink-Inpainted 6.4 px/mm Smooth-Legendre Y) + Black-K Divider NCC Warp (~1.9M params, 100% MIT).

    Designed from our 2x2 causal attribution proving that residual post-V7b local horizontal shifts
    (sharp 5-mm roller slips & local creases) and 0-1.5 Hz vertical horizontal-gridline bows live
    inside the grid-blind single-lead decoder:
      1. Horizontal `dx(y, x)` stream at NATIVE 20.0 px/mm (1.0 sample/bin!) + 10.0 px/mm capture basin:
         Windowed-NCC against canonical `ref_5mm`, `ref_1mm`, and aperiodic Black-K `ref_div`, fused by
         a 2-block 2D Axial Transformer into Legendre column modes + bounded 2D local crease residual.
      2. Structurally ink-inpainted vertical `dy(y, x)` stream at NATIVE 6.4 px/mm (15.6 uV/bin!):
         Deterministically erases and horizontally inpaints black ECG ink before ANY learned layer touches
         it, runs vertical Windowed-NCC against `ref_5mm_y` & `ref_1mm_y`, and orthogonally projects onto
         the 6 smooth Legendre bow modes {1, P1(x), P2(x), P3(x), y_norm, y_norm*P1(x)} — physically
         incapable of QRS voltage reward hacking while removing 100% of 0-0.8 Hz tilt/U-bow/edge-curl.
      3. Uses GroupNorm everywhere (zero BatchNorm train/eval or micro-batch shift), exact 0.000000
         identity initialization at Step 0 with full non-zero gradients on Step 1, and exact
         gridless/dividerless gating (flow == 0 when ref == 0).
    """

    def __init__(
        self,
        span_x_mm: float = 64.0,
        span_y_mm: float = 80.0,
        rx0: int = 6,
        rx1: int = 5,
        ry0: int = 5,
        ry1: int = 2,
    ) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.rx0, self.rx1 = int(rx0), int(rx1)
        self.ry0, self.ry1 = int(ry0), int(ry1)

        # --- Stream 1: Horizontal X + Black-K Divider (256 x 1280 = 20.0 px/mm X!) ---
        self.gx_s1 = _ConvGnSiLU(7, 12, k=3, s=1, p=1, groups=4)
        self.gx_s2 = nn.Sequential(
            _ConvGnSiLU(12, 24, k=3, s=2, p=1, groups=8),
            _ConvGnSiLU(24, 24, k=3, s=1, p=1, groups=8),
        )
        self.gx_s8 = nn.Sequential(
            _ConvGnSiLU(24, 32, k=3, s=2, p=1, groups=8),
            _ConvGnSiLU(32, 32, k=3, s=2, p=1, groups=8),
        )
        self.grid_x0_head = nn.Conv2d(12, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_x1_head = nn.Conv2d(24, 2, kernel_size=(5, 1), padding=(2, 0), bias=True)

        self.kx_s1 = _ConvGnSiLU(6, 12, k=3, s=1, p=1, groups=4)
        self.kx_s2 = _ConvGnSiLU(12, 24, k=3, s=2, p=1, groups=8)
        self.kx_s8 = nn.Sequential(
            _ConvGnSiLU(24, 24, k=3, s=2, p=1, groups=8),
            _ConvGnSiLU(24, 24, k=3, s=2, p=1, groups=8),
        )
        self.div_x0_head = nn.Conv2d(12, 2, kernel_size=(9, 1), padding=(4, 0), bias=True)
        self.div_x1_head = nn.Conv2d(24, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)

        nx0, nx1 = 2 * self.rx0 + 1, 2 * self.rx1 + 1
        self.proj_x0 = _ConvGnSiLU(6 * nx0 * 2, 48, k=1, s=1, p=0, groups=8)
        self.proj_x1 = _ConvGnSiLU(6 * nx1, 40, k=1, s=1, p=0, groups=8)
        self.proj_div = _ConvGnSiLU(4 * nx0 + 4 * nx1, 32, k=1, s=1, p=0, groups=8)

        self.fuse_x_pre = nn.Sequential(
            _ConvGnSiLU(48 + 40 + 32 + 32 + 24, 128, k=3, s=1, p=1, groups=8),
            _ResGnConvBlock(128, 128, groups=8),
        )
        self.down_x = nn.Sequential(
            _ConvGnSiLU(128, 128, k=3, s=2, p=1, groups=8),
            _ResGnConvBlock(128, 128, groups=8),
        )
        self.pos_x = nn.Parameter(torch.zeros(1, 128, 1, 80))
        nn.init.trunc_normal_(self.pos_x, std=0.02)
        self.h_tf1 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)
        self.v_tf1 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)
        self.h_tf2 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)
        self.v_tf2 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)

        self.fuse_x_post = nn.Sequential(
            _ConvGnSiLU(256, 96, k=3, s=1, p=1, groups=8),
            _ResGnConvBlock(96, 96, groups=8),
        )
        self.col_proj = nn.Sequential(
            nn.Conv1d(96 * 3, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
        )
        self.col_tf = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)

        # Symmetric center-peaked zero-weight init -> exact 0.000000 dx at Step 0 with crisp Step-1 gradients!
        self.head_x1_col = nn.Conv1d(128, nx1, kernel_size=1)
        self.head_x0_col = nn.Conv1d(128, nx0, kernel_size=1)
        for hd, rad in ((self.head_x1_col, self.rx1), (self.head_x0_col, self.rx0)):
            nn.init.zeros_(hd.weight)
            offs = torch.arange(-rad, rad + 1, dtype=torch.float32).abs()
            hd.bias.data.copy_(-0.35 * offs)

        self.head_x_modes = nn.Conv1d(128, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_x_modes.weight)
        nn.init.zeros_(self.head_x_modes.bias)

        self.head_dx_2d = nn.Conv2d(96, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_dx_2d.weight)
        nn.init.zeros_(self.head_dx_2d.bias)

        # --- Stream 2: Structurally Ink-Inpainted Smooth Vertical Y (512 x 320 = 6.4 px/mm = 15.6 uV/bin!) ---
        self.gy_enc = nn.Sequential(
            _ConvGnSiLU(4, 16, k=3, s=1, p=1, groups=4),
            nn.Conv2d(16, 2, kernel_size=(1, 9), padding=(0, 4), bias=True),
        )
        ny0, ny1 = 2 * self.ry0 + 1, 2 * self.ry1 + 1
        self.fuse_y = nn.Sequential(
            _ConvGnSiLU(6 * ny0 + 6 * ny1, 64, k=3, s=1, p=1, groups=8),
            _ResGnConvBlock(64, 64, groups=8),
        )
        self.head_y0 = nn.Conv2d(64, ny0, kernel_size=1)
        nn.init.zeros_(self.head_y0.weight)
        offs_y = torch.arange(-self.ry0, self.ry0 + 1, dtype=torch.float32).abs()
        self.head_y0.bias.data.copy_(-0.35 * offs_y)

        self.head_res_y = nn.Conv2d(64, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_res_y.weight)
        nn.init.zeros_(self.head_res_y.bias)

        # Precompute exact orthonormalized 6-mode smooth Legendre basis on (32, 80):
        # {1, P1(x), P2(x), P3(x), y, y*P1(x)} -> physically cannot oscillate on QRS complexes!
        self.register_buffer("_dy_basis", self._build_legendre_basis_2d(32, 80), persistent=False)

    @staticmethod
    def _build_legendre_basis_2d(h: int, w: int) -> torch.Tensor:
        xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, dtype=torch.float32)
        ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        p0 = torch.ones_like(xx)
        p1 = xx
        p2 = 1.5 * xx * xx - 0.5
        p3 = 2.5 * xx * xx * xx - 1.5 * xx
        raw = [p0, p1, p2, p3, yy, yy * p1]
        # Exact Gram-Schmidt orthonormalization on the discrete (h, w) lattice
        ortho: list[torch.Tensor] = []
        for v in raw:
            u = v.clone()
            for q in ortho:
                u = u - (u * q).sum() * q
            u = u / u.norm().clamp_min(1e-8)
            ortho.append(u)
        return torch.stack(ortho, dim=0).unsqueeze(0)  # (1, 6, h, w)

    @staticmethod
    def _spatial_zscore(t: torch.Tensor) -> torch.Tensor:
        t32 = t.float()
        c = t32 - t32.mean(dim=(2, 3), keepdim=True)
        rms = torch.sqrt((c * c).mean(dim=(2, 3), keepdim=True).clamp_min(1e-5))
        return c / rms

    @staticmethod
    def _fixed_grid_channels(rgb: torch.Tensor) -> torch.Tensor:
        r, g, b = rgb[:, 0:1].float(), rgb[:, 1:2].float(), rgb[:, 2:3].float()
        pink = F.relu(r - 0.5 * (g + b))
        blue = F.relu(b - 0.5 * (r + g))
        green = F.relu(g - 0.5 * (r + b))
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bg_l = F.avg_pool2d(F.avg_pool2d(lum, (21, 1), 1, (10, 0)), (1, 21), 1, (0, 10))
        dark = F.relu(bg_l - lum)
        dark_grid = dark * (dark < 0.28).float()
        return torch.cat([pink, blue, green, dark_grid], dim=1)

    @staticmethod
    def _fixed_black_k_channels(rgb: torch.Tensor) -> torch.Tensor:
        r, g, b = rgb[:, 0:1].float(), rgb[:, 1:2].float(), rgb[:, 2:3].float()
        max_c = torch.maximum(torch.maximum(r, g), b)
        min_c = torch.minimum(torch.minimum(r, g), b)
        chroma = max_c - min_c
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bg_l = F.avg_pool2d(F.avg_pool2d(lum, (25, 1), 1, (12, 0)), (1, 25), 1, (0, 12))
        black_od = F.relu(bg_l - lum) * torch.exp(-5.0 * chroma)
        v_bar = F.avg_pool2d(black_od, kernel_size=(11, 1), stride=1, padding=(5, 0))
        return torch.cat([black_od, v_bar], dim=1)

    @staticmethod
    def _ink_inpainted_grid_channels(rgb: torch.Tensor) -> torch.Tensor:
        """Deterministically erase & horizontally inpaint black ECG trace ink so `dy` is 100% ink-blind."""
        r, g, b = rgb[:, 0:1].float(), rgb[:, 1:2].float(), rgb[:, 2:3].float()
        max_c = torch.maximum(torch.maximum(r, g), b)
        min_c = torch.minimum(torch.minimum(r, g), b)
        chroma = max_c - min_c
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bg_l = F.avg_pool2d(F.avg_pool2d(lum, (21, 1), 1, (10, 0)), (1, 21), 1, (0, 10))
        dark = F.relu(bg_l - lum)
        # Colored paper gridlines keep max(R,G,B) near paper brightness, while black ECG ink drops ALL channels.
        ink_raw = (
            (F.relu(bg_l - max_c) > torch.maximum(torch.full_like(bg_l, 0.12), 0.14 * bg_l))
            & ((chroma >= 0.06) | (dark > torch.maximum(torch.full_like(bg_l, 0.20), 0.22 * bg_l)))
        ).float()
        ink = F.max_pool2d(ink_raw, kernel_size=5, stride=1, padding=2)
        valid = (1.0 - ink).clamp(0.0, 1.0)
        det_g = InDecoderGridNCCWarp._fixed_grid_channels(rgb)
        # 1D horizontal normalized convolution (k=25 at 5 px/mm = 5.0 mm bridge across vertical QRS strokes!)
        num = F.avg_pool2d(det_g * valid, kernel_size=(1, 25), stride=1, padding=(0, 12))
        den = F.avg_pool2d(valid, kernel_size=(1, 25), stride=1, padding=(0, 12))
        has_support = (den > 0.05).float()
        inpainted = (num / den.clamp_min(0.05)) * has_support
        return valid * det_g + (1.0 - valid) * inpainted

    @staticmethod
    def _windowed_ncc_1d_x(
        ref_x_1d: torch.Tensor,
        g_x: torch.Tensor,
        radius: int,
        win_hw: tuple[int, int],
        out_stride: int,
    ) -> torch.Tensor:
        kh, kw = win_hw
        ph, pw = kh // 2, kw // 2
        g_y = F.avg_pool2d(g_x, kernel_size=(kh, 1), stride=(out_stride, 1), padding=(ph, 0))
        w = g_y.shape[-1]
        pad = F.pad(g_y, (radius, radius, 0, 0), mode="replicate")
        vols = []
        for k in range(2 * radius + 1):
            prod = ref_x_1d * pad[:, :, :, k : k + w]
            vols.append(F.avg_pool2d(prod, kernel_size=(1, kw), stride=(1, out_stride), padding=(0, pw)))
        return torch.cat(vols, dim=1)

    @staticmethod
    def _windowed_ncc_1d_y(
        ref_y_1d: torch.Tensor,
        g_y: torch.Tensor,
        radius: int,
        win_hw: tuple[int, int],
        out_stride: tuple[int, int],
    ) -> torch.Tensor:
        kh, kw = win_hw
        ph, pw = kh // 2, kw // 2
        sh, sw = out_stride
        g_x = F.avg_pool2d(g_y, kernel_size=(1, kw), stride=(1, sw), padding=(0, pw))
        h = g_x.shape[-2]
        pad = F.pad(g_x, (0, 0, radius, radius), mode="replicate")
        vols = []
        for m in range(2 * radius + 1):
            prod = ref_y_1d * pad[:, :, m : m + h, :]
            vols.append(F.avg_pool2d(prod, kernel_size=(kh, 1), stride=(sh, 1), padding=(ph, 0)))
        return torch.cat(vols, dim=1)

    @staticmethod
    def _aperiodic_div_ncc_x(
        ref_div: torch.Tensor,
        k_feat: torch.Tensor,
        radius: int,
        win_hw: tuple[int, int],
        out_stride: int,
    ) -> torch.Tensor:
        kf = k_feat.float()
        rms = torch.sqrt((kf * kf).mean(dim=(2, 3), keepdim=True).clamp_min(1e-5))
        kn = kf / rms
        y_env = ref_div.amax(dim=3, keepdim=True)
        x_prof = ref_div.amax(dim=2, keepdim=True)
        kh, kw = win_hw
        ph, pw = kh // 2, kw // 2
        kn_y = F.avg_pool2d(kn * y_env, kernel_size=(kh, 1), stride=(out_stride, 1), padding=(ph, 0))
        w = kn_y.shape[-1]
        pad = F.pad(kn_y, (radius, radius, 0, 0), mode="replicate")
        vols = []
        for k in range(2 * radius + 1):
            prod = x_prof * pad[:, :, :, k : k + w]
            vols.append(F.avg_pool2d(prod, kernel_size=(1, kw), stride=(1, out_stride), padding=(0, pw)))
        return torch.cat(vols, dim=1)

    def forward(
        self,
        rgb: torch.Tensor,
        ref5: torch.Tensor,
        ref1: torch.Tensor,
        ref_div: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        # Exact presence mask for strict gridless safety (gridded pages fuse ref_5mm + ref_1mm + Black-K ref_div;
        # gridless white-paper ECGs keep flow == 0 identically while still passing ref_div on ch 7 to V2e!)
        has_grid = (ref5.abs().amax(dim=(1, 2, 3), keepdim=True) > 0.05).float()

        # ==================== STREAM 1: HORIZONTAL X (256 x 1280 = 20.0 px/mm!) ====================
        rgb_x = F.avg_pool2d(rgb, kernel_size=(2, 1), stride=(2, 1))
        ref5_x = F.avg_pool2d(ref5.float(), kernel_size=(2, 1), stride=(2, 1))
        ref1_x = F.avg_pool2d(ref1.float(), kernel_size=(2, 1), stride=(2, 1))
        rdiv_x = F.avg_pool2d(ref_div.float(), kernel_size=(2, 1), stride=(2, 1))

        det_g0 = self._fixed_grid_channels(rgb_x)
        det_k0 = self._fixed_black_k_channels(rgb_x)

        g1 = self.gx_s1(torch.cat([rgb_x, det_g0.to(rgb_x.dtype)], dim=1))
        g2 = self.gx_s2(g1)
        g8 = self.gx_s8(g2)  # (B, 32, 32, 160)

        k1 = self.kx_s1(torch.cat([rgb_x, det_k0.to(rgb_x.dtype), rdiv_x.to(rgb_x.dtype)], dim=1))
        k2 = self.kx_s2(k1)
        k8 = self.kx_s8(k2)  # (B, 24, 32, 160)

        zsc = self._spatial_zscore
        gx0 = zsc(torch.cat([det_g0, self.grid_x0_head(g1).float()], dim=1))
        ref5_x0 = zsc(ref5_x.mean(dim=2, keepdim=True))
        ref1_x0 = zsc(ref1_x.mean(dim=2, keepdim=True))
        cx0_5 = self._windowed_ncc_1d_x(ref5_x0, gx0, self.rx0, win_hw=(25, 101), out_stride=8)
        cx0_1 = self._windowed_ncc_1d_x(ref1_x0, gx0, self.rx0, win_hw=(25, 41), out_stride=8)

        det_g1 = F.avg_pool2d(det_g0, 2, 2)
        det_k1 = F.avg_pool2d(det_k0, 2, 2)
        ref5_1 = F.avg_pool2d(ref5_x, 2, 2)
        rdiv_1 = F.avg_pool2d(rdiv_x, 2, 2)
        gx1 = zsc(torch.cat([det_g1, self.grid_x1_head(g2).float()], dim=1))
        cx1_5 = self._windowed_ncc_1d_x(zsc(ref5_1.mean(dim=2, keepdim=True)), gx1, self.rx1, win_hw=(13, 51), out_stride=4)

        kd0 = torch.cat([det_k0, self.div_x0_head(k1).float()], dim=1)
        kd1 = torch.cat([det_k1, self.div_x1_head(k2).float()], dim=1)
        cdiv0 = self._aperiodic_div_ncc_x(rdiv_x, kd0, self.rx0, win_hw=(25, 21), out_stride=8)
        cdiv1 = self._aperiodic_div_ncc_x(rdiv_1, kd1, self.rx1, win_hw=(13, 11), out_stride=4)

        fx = self.fuse_x_pre(
            torch.cat(
                [
                    self.proj_x0(torch.cat([cx0_5, cx0_1], dim=1).to(g8.dtype)),
                    self.proj_x1(cx1_5.to(g8.dtype)),
                    self.proj_div(torch.cat([cdiv0, cdiv1], dim=1).to(g8.dtype)),
                    g8,
                    k8,
                ],
                dim=1,
            )
        )
        fx8 = self.down_x(fx)  # (B, 128, 16, 80)
        bs, c8, h8, w8 = fx8.shape
        pos = self.pos_x if self.pos_x.shape[-1] == w8 else F.interpolate(self.pos_x, size=(1, w8), mode="bilinear", align_corners=False)
        fx8 = fx8 + pos.to(fx8.dtype)
        for h_tf, v_tf in ((self.h_tf1, self.v_tf1), (self.h_tf2, self.v_tf2)):
            th = h_tf(fx8.permute(0, 2, 3, 1).reshape(bs * h8, w8, c8))
            fx8 = th.reshape(bs, h8, w8, c8).permute(0, 3, 1, 2).contiguous()
            tv = v_tf(fx8.permute(0, 3, 2, 1).reshape(bs * w8, h8, c8))
            fx8 = tv.reshape(bs, w8, h8, c8).permute(0, 3, 2, 1).contiguous()

        dx_feat = self.fuse_x_post(
            torch.cat([F.interpolate(fx8, size=fx.shape[-2:], mode="bilinear", align_corners=False), fx], dim=1)
        )  # (B, 96, 32, 160)

        _, _, Hx, Wx = dx_feat.shape
        y_lin = torch.linspace(-1.0 + 1.0 / Hx, 1.0 - 1.0 / Hx, Hx, device=rgb.device, dtype=torch.float32)
        p1 = y_lin.view(1, 1, Hx, 1)
        p2 = (1.5 * y_lin * y_lin - 0.5).view(1, 1, Hx, 1)
        dxf = dx_feat.float()
        col_feat = torch.cat(
            [dxf.mean(dim=2), (dxf * p1).mean(dim=2) * 3.0, (dxf * p2).mean(dim=2) * 5.0],
            dim=1,
        ).to(dx_feat.dtype)
        c1d = self.col_proj(col_feat)
        c1d = self.col_tf(c1d.transpose(1, 2)).transpose(1, 2).contiguous()

        logits_x1_col = self.head_x1_col(c1d).float()
        logits_x0_col = self.head_x0_col(c1d).float()
        modes = self.head_x_modes(c1d).float()
        res_col = 0.08 * torch.tanh(modes[:, 0])
        dx_tilt = 0.40 * torch.tanh(modes[:, 1])
        dx_bend = 0.25 * torch.tanh(modes[:, 2])

        px0_x = float(rgb_x.shape[-1]) / self.span_x_mm      # 20.0 px/mm = 1.0 sample/bin!
        px1_x = float(rgb_x.shape[-1] // 2) / self.span_x_mm  # 10.0 px/mm = 2.0 samples/bin
        kx0 = torch.arange(-self.rx0, self.rx0 + 1, device=rgb.device, dtype=torch.float32).view(1, -1, 1)
        kx1 = torch.arange(-self.rx1, self.rx1 + 1, device=rgb.device, dtype=torch.float32).view(1, -1, 1)
        dx_coarse_col = (F.softmax(logits_x1_col, dim=1) * kx1).sum(dim=1) / px1_x
        dx_fine_col = (F.softmax(logits_x0_col, dim=1) * kx0).sum(dim=1) / px0_x
        w_fine = torch.sigmoid((0.26 - dx_coarse_col.abs()) * 22.0)
        dx_col = (1.0 - w_fine) * dx_coarse_col + w_fine * dx_fine_col + res_col

        dx_2d_res = 0.16 * torch.tanh(self.head_dx_2d(dx_feat).float().squeeze(1))
        dx_mm = (
            dx_col.unsqueeze(1)
            + y_lin.view(1, Hx, 1) * dx_tilt.unsqueeze(1)
            + (1.5 * y_lin * y_lin - 0.5).view(1, Hx, 1) * dx_bend.unsqueeze(1)
            + dx_2d_res
        ).clamp(-0.55, 0.55) * has_grid.squeeze(1)

        # ==================== STREAM 2: INK-INPAINTED SMOOTH VERTICAL Y (512 x 320 = 6.4 px/mm!) ====================
        rgb_y = F.avg_pool2d(rgb, kernel_size=(1, 4), stride=(1, 4))
        ref5_y = F.avg_pool2d(ref5.float(), kernel_size=(1, 4), stride=(1, 4))
        ref1_y = F.avg_pool2d(ref1.float(), kernel_size=(1, 4), stride=(1, 4))
        det_g_inp = self._ink_inpainted_grid_channels(rgb_y)
        gy_learned = self.gy_enc(det_g_inp.to(rgb.dtype)).float()
        gy0 = zsc(torch.cat([det_g_inp, gy_learned], dim=1))  # (B, 6, 512, 320), ZERO raw RGB!

        cy0_5 = self._windowed_ncc_1d_y(zsc(ref5_y.mean(dim=3, keepdim=True)), gy0, self.ry0, win_hw=(33, 41), out_stride=(16, 4))
        cy0_1 = self._windowed_ncc_1d_y(zsc(ref1_y.mean(dim=3, keepdim=True)), gy0, self.ry1, win_hw=(13, 41), out_stride=(16, 4))
        dy_feat = self.fuse_y(torch.cat([cy0_5, cy0_1], dim=1).to(rgb.dtype))  # (B, 64, 32, 80)

        logits_y0 = self.head_y0(dy_feat).float()
        ky0 = torch.arange(-self.ry0, self.ry0 + 1, device=rgb.device, dtype=torch.float32).view(1, -1, 1, 1)
        px0_y = float(rgb_y.shape[-2]) / self.span_y_mm  # 6.4 px/mm = 15.625 uV/bin!
        dy_raw = (F.softmax(logits_y0, dim=1) * ky0).sum(dim=1) / px0_y + 0.10 * torch.tanh(self.head_res_y(dy_feat).float().squeeze(1))

        # Exact orthogonal Legendre projection onto 6 smooth bow modes (impossible to hack QRS spikes!)
        basis = self._dy_basis.to(device=rgb.device, dtype=torch.float32)
        if basis.shape[-2:] != dy_raw.shape[-2:]:
            basis = self._build_legendre_basis_2d(dy_raw.shape[-2], dy_raw.shape[-1]).to(device=rgb.device, dtype=torch.float32)
        coeffs = (dy_raw.unsqueeze(1) * basis).sum(dim=(2, 3))  # (B, 6)
        dy_smooth_lo = (coeffs[:, :, None, None] * basis).sum(dim=1).clamp(-0.45, 0.45)  # (B, 32, 80)
        dy_mm = F.interpolate(dy_smooth_lo.unsqueeze(1), size=(Hx, Wx), mode="bilinear", align_corners=False).squeeze(1) * has_grid.squeeze(1)

        flow_mm = torch.stack([dx_mm, dy_mm], dim=1)  # (B, 2, 32, 160)
        rgb_aligned = MicroGridSTN.warp_rgb_with_flow_mm(rgb, flow_mm, span_x_mm=self.span_x_mm, span_y_mm=self.span_y_mm)
        aux = {
            "dx_col_mm": dx_col,
            "dx_2d_res_mm": dx_2d_res,
            "dy_raw_mm": dy_raw,
            "dy_coeffs": coeffs,
            "logits_x0_col": logits_x0_col,
            "logits_x1_col": logits_x1_col,
            "logits_y0": logits_y0,
        }
        return rgb_aligned, flow_mm, aux


class InDecoderGridNCCWarpV2(nn.Module):
    """Cycle 6 Sub-Box Individual-Gridline Dual-Axis NCC Warp (~2.9M params / ~5.8 MB fp16, GroupNorm-only, 100% MIT).

    Upgrades `InDecoderGridNCCWarp` directly from Cycle 5 causal autopsy (`task-869`, `task-873`, `task-909`, `task-1053`, `task-1061`):
      1. Sub-Box Individual-Line Narrow NCC at NATIVE 20.0 px/mm (`win_hw=(25, 25)` = 1.25 mm on `ref_5mm` +
         `win_hw=(25, 21)` = 1.05 mm on `ref_1mm`) with a dedicated NON-downsampled 32x160 (`0.40 mm/col`) local
         high-frequency skip path (`proj_hf -> hf_block -> hf_col_net`) alongside the wide `5.05 mm` / `10 px/mm`
         capture basin + 2D Axial Transformer + Black-K divider NCC — resolving sharp 5.0 mm single-box bipolar
         scanner roller pinches (`+0.10 / -0.10 mm`) without averaging adjacent 5-mm lines to zero!
      2. Pure 4-mode structurally ink-inpainted vertical bow `dy(y, x) = sum_{m=0..3} c_m P_m(x)` (`d(dy)/dy == 0`
         identically everywhere) — removes 0-0.8 Hz tilt/U-bow/right-edge curl with mathematically ZERO vertical
         QRS amplitude scaling distortion and zero QRS ink leak.
      3. Designed to feed STRICTLY FROZEN 5-ch `Stage-2 V2e step2400` (`backbone_in_chans=5`), preserving 100% of
         V2e's sharp narrow QRS peaks with exact `0.000000` Step-0 parity and exact `0.0` gridless flow.
    """

    def __init__(
        self,
        span_x_mm: float = 64.0,
        span_y_mm: float = 80.0,
        rx0: int = 7,
        rx1: int = 5,
        ry0: int = 5,
        ry1: int = 2,
    ) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.rx0, self.rx1 = int(rx0), int(rx1)
        self.ry0, self.ry1 = int(ry0), int(ry1)

        # --- Stream 1: Sub-Box Individual-Line + Wide Context Horizontal X (256 x 1280 = 20.0 px/mm X!) ---
        self.gx_s1 = _ConvGnSiLU(7, 12, k=3, s=1, p=1, groups=4)
        self.gx_s2 = nn.Sequential(
            _ConvGnSiLU(12, 24, k=3, s=2, p=1, groups=8),
            _ConvGnSiLU(24, 24, k=3, s=1, p=1, groups=8),
        )
        self.gx_s8 = nn.Sequential(
            _ConvGnSiLU(24, 32, k=3, s=2, p=1, groups=8),
            _ConvGnSiLU(32, 32, k=3, s=2, p=1, groups=8),
        )
        self.grid_x0_head = nn.Conv2d(12, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_x1_head = nn.Conv2d(24, 2, kernel_size=(5, 1), padding=(2, 0), bias=True)

        self.kx_s1 = _ConvGnSiLU(6, 12, k=3, s=1, p=1, groups=4)
        self.kx_s2 = _ConvGnSiLU(12, 24, k=3, s=2, p=1, groups=8)
        self.kx_s8 = nn.Sequential(
            _ConvGnSiLU(24, 24, k=3, s=2, p=1, groups=8),
            _ConvGnSiLU(24, 24, k=3, s=2, p=1, groups=8),
        )
        self.div_x0_head = nn.Conv2d(12, 2, kernel_size=(9, 1), padding=(4, 0), bias=True)
        self.div_x1_head = nn.Conv2d(24, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)

        nx0, nx1 = 2 * self.rx0 + 1, 2 * self.rx1 + 1
        # Dedicated sub-box narrow-window HF branch (1.25 mm 5-mm line + 1.05 mm 1-mm Vernier) — NEVER downsampled!
        self.proj_hf = _ConvGnSiLU(6 * nx0 * 2, 48, k=1, s=1, p=0, groups=8)
        self.hf_block = _ResGnConvBlock(48, 48, groups=8)

        # Wide context NCC branches (5.05 mm 5-mm + 10 px/mm +-0.50 mm basin + Black-K divider)
        self.proj_x0_wide = _ConvGnSiLU(6 * nx0, 32, k=1, s=1, p=0, groups=8)
        self.proj_x1 = _ConvGnSiLU(6 * nx1, 40, k=1, s=1, p=0, groups=8)
        self.proj_div = _ConvGnSiLU(4 * nx0 + 4 * nx1, 32, k=1, s=1, p=0, groups=8)

        self.fuse_x_pre = nn.Sequential(
            _ConvGnSiLU(48 + 32 + 40 + 32 + 32 + 24, 128, k=3, s=1, p=1, groups=8),
            _ResGnConvBlock(128, 128, groups=8),
        )
        self.down_x = nn.Sequential(
            _ConvGnSiLU(128, 128, k=3, s=2, p=1, groups=8),
            _ResGnConvBlock(128, 128, groups=8),
        )
        self.pos_x = nn.Parameter(torch.zeros(1, 128, 1, 80))
        nn.init.trunc_normal_(self.pos_x, std=0.02)
        self.h_tf1 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)
        self.v_tf1 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)
        self.h_tf2 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)
        self.v_tf2 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)

        self.fuse_x_post = nn.Sequential(
            _ConvGnSiLU(128 + 128 + 48, 96, k=3, s=1, p=1, groups=8),
            _ResGnConvBlock(96, 96, groups=8),
        )
        self.col_proj = nn.Sequential(
            nn.Conv1d(96 * 3, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
        )
        self.col_tf = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)

        # Strictly local 1D HF branch (~2.8 mm RF at 0.40 mm/col) so 5-mm bipolar pinches bypass global smoothing!
        self.hf_col_net = nn.Sequential(
            nn.Conv1d(48 * 2, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )

        # Symmetric center-peaked zero-weight init -> exact 0.000000 dx at Step 0 with crisp Step-1 gradients!
        self.head_x1_col = nn.Conv1d(128 + 64, nx1, kernel_size=1)
        self.head_x0_col = nn.Conv1d(128 + 64, nx0, kernel_size=1)
        for hd, rad in ((self.head_x1_col, self.rx1), (self.head_x0_col, self.rx0)):
            nn.init.zeros_(hd.weight)
            offs = torch.arange(-rad, rad + 1, dtype=torch.float32).abs()
            hd.bias.data.copy_(-0.20 * offs)

        self.head_x_modes = nn.Conv1d(128 + 64, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_x_modes.weight)
        nn.init.zeros_(self.head_x_modes.bias)

        self.head_dx_2d = nn.Conv2d(96, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_dx_2d.weight)
        nn.init.zeros_(self.head_dx_2d.bias)

        # --- Stream 2: Structurally Ink-Inpainted PURE 4-Mode Vertical Bow Y (512 x 320 = 6.4 px/mm!) ---
        self.gy_enc = nn.Sequential(
            _ConvGnSiLU(4, 16, k=3, s=1, p=1, groups=4),
            nn.Conv2d(16, 2, kernel_size=(1, 9), padding=(0, 4), bias=True),
        )
        ny0, ny1 = 2 * self.ry0 + 1, 2 * self.ry1 + 1
        self.fuse_y = nn.Sequential(
            _ConvGnSiLU(6 * ny0 + 6 * ny1, 64, k=3, s=1, p=1, groups=8),
            _ResGnConvBlock(64, 64, groups=8),
        )
        self.head_y0 = nn.Conv2d(64, ny0, kernel_size=1)
        nn.init.zeros_(self.head_y0.weight)
        offs_y = torch.arange(-self.ry0, self.ry0 + 1, dtype=torch.float32).abs()
        self.head_y0.bias.data.copy_(-0.20 * offs_y)

        self.head_res_y = nn.Conv2d(64, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_res_y.weight)
        nn.init.zeros_(self.head_res_y.bias)

        # Pure 1D 4-mode Legendre basis {1, P1(x), P2(x), P3(x)} broadcast across y -> exact d(dy)/dy == 0!
        self.register_buffer("_dy_basis_1d", self._build_legendre_basis_1d(80), persistent=False)

    @staticmethod
    def _build_legendre_basis_1d(w: int) -> torch.Tensor:
        xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, dtype=torch.float32)
        raw = [
            torch.ones_like(xs),
            xs,
            1.5 * xs * xs - 0.5,
            2.5 * xs * xs * xs - 1.5 * xs,
        ]
        ortho: list[torch.Tensor] = []
        for v in raw:
            u = v.clone()
            for q in ortho:
                u = u - (u * q).sum() * q
            u = u / u.norm().clamp_min(1e-8)
            ortho.append(u)
        return torch.stack(ortho, dim=0).unsqueeze(0)  # (1, 4, w)

    def forward(
        self,
        rgb: torch.Tensor,
        ref5: torch.Tensor,
        ref1: torch.Tensor,
        ref_div: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        has_grid = (ref5.abs().amax(dim=(1, 2, 3), keepdim=True) > 0.05).float()

        # ==================== STREAM 1: SUB-BOX INDIVIDUAL-LINE HORIZONTAL X (20.0 px/mm) ====================
        rgb_x = F.avg_pool2d(rgb, kernel_size=(2, 1), stride=(2, 1))
        ref5_x = F.avg_pool2d(ref5.float(), kernel_size=(2, 1), stride=(2, 1))
        ref1_x = F.avg_pool2d(ref1.float(), kernel_size=(2, 1), stride=(2, 1))
        rdiv_x = F.avg_pool2d(ref_div.float(), kernel_size=(2, 1), stride=(2, 1))

        det_g0 = InDecoderGridNCCWarp._fixed_grid_channels(rgb_x)
        det_k0 = InDecoderGridNCCWarp._fixed_black_k_channels(rgb_x)

        g1 = self.gx_s1(torch.cat([rgb_x, det_g0.to(rgb_x.dtype)], dim=1))
        g2 = self.gx_s2(g1)
        g8 = self.gx_s8(g2)  # (B, 32, 32, 160)

        k1 = self.kx_s1(torch.cat([rgb_x, det_k0.to(rgb_x.dtype), rdiv_x.to(rgb_x.dtype)], dim=1))
        k2 = self.kx_s2(k1)
        k8 = self.kx_s8(k2)  # (B, 24, 32, 160)

        zsc = InDecoderGridNCCWarp._spatial_zscore
        gx0 = zsc(torch.cat([det_g0, self.grid_x0_head(g1).float()], dim=1))
        ref5_x0 = zsc(ref5_x.mean(dim=2, keepdim=True))
        ref1_x0 = zsc(ref1_x.mean(dim=2, keepdim=True))

        # Sub-box individual-line NCC (1.25 mm 5-mm + 1.05 mm 1-mm) + wide 5.05 mm context NCC!
        cx0_5_narrow = InDecoderGridNCCWarp._windowed_ncc_1d_x(ref5_x0, gx0, self.rx0, win_hw=(25, 25), out_stride=8)
        cx0_1_narrow = InDecoderGridNCCWarp._windowed_ncc_1d_x(ref1_x0, gx0, self.rx0, win_hw=(25, 21), out_stride=8)
        cx0_5_wide = InDecoderGridNCCWarp._windowed_ncc_1d_x(ref5_x0, gx0, self.rx0, win_hw=(25, 101), out_stride=8)

        det_g1 = F.avg_pool2d(det_g0, 2, 2)
        det_k1 = F.avg_pool2d(det_k0, 2, 2)
        ref5_1 = F.avg_pool2d(ref5_x, 2, 2)
        rdiv_1 = F.avg_pool2d(rdiv_x, 2, 2)
        gx1 = zsc(torch.cat([det_g1, self.grid_x1_head(g2).float()], dim=1))
        cx1_5 = InDecoderGridNCCWarp._windowed_ncc_1d_x(
            zsc(ref5_1.mean(dim=2, keepdim=True)), gx1, self.rx1, win_hw=(13, 51), out_stride=4
        )

        kd0 = torch.cat([det_k0, self.div_x0_head(k1).float()], dim=1)
        kd1 = torch.cat([det_k1, self.div_x1_head(k2).float()], dim=1)
        cdiv0 = InDecoderGridNCCWarp._aperiodic_div_ncc_x(rdiv_x, kd0, self.rx0, win_hw=(25, 21), out_stride=8)
        cdiv1 = InDecoderGridNCCWarp._aperiodic_div_ncc_x(rdiv_1, kd1, self.rx1, win_hw=(13, 11), out_stride=4)

        hf_feat = self.hf_block(self.proj_hf(torch.cat([cx0_5_narrow, cx0_1_narrow], dim=1).to(g8.dtype)))  # (B, 48, 32, 160)
        fx = self.fuse_x_pre(
            torch.cat(
                [
                    hf_feat,
                    self.proj_x0_wide(cx0_5_wide.to(g8.dtype)),
                    self.proj_x1(cx1_5.to(g8.dtype)),
                    self.proj_div(torch.cat([cdiv0, cdiv1], dim=1).to(g8.dtype)),
                    g8,
                    k8,
                ],
                dim=1,
            )
        )
        fx8 = self.down_x(fx)  # (B, 128, 16, 80)
        bs, c8, h8, w8 = fx8.shape
        pos = self.pos_x if self.pos_x.shape[-1] == w8 else F.interpolate(self.pos_x, size=(1, w8), mode="bilinear", align_corners=False)
        fx8 = fx8 + pos.to(fx8.dtype)
        for h_tf, v_tf in ((self.h_tf1, self.v_tf1), (self.h_tf2, self.v_tf2)):
            th = h_tf(fx8.permute(0, 2, 3, 1).reshape(bs * h8, w8, c8))
            fx8 = th.reshape(bs, h8, w8, c8).permute(0, 3, 1, 2).contiguous()
            tv = v_tf(fx8.permute(0, 3, 2, 1).reshape(bs * w8, h8, c8))
            fx8 = tv.reshape(bs, w8, h8, c8).permute(0, 3, 2, 1).contiguous()

        dx_feat = self.fuse_x_post(
            torch.cat([F.interpolate(fx8, size=fx.shape[-2:], mode="bilinear", align_corners=False), fx, hf_feat], dim=1)
        )  # (B, 96, 32, 160)

        _, _, Hx, Wx = dx_feat.shape
        y_lin = torch.linspace(-1.0 + 1.0 / Hx, 1.0 - 1.0 / Hx, Hx, device=rgb.device, dtype=torch.float32)
        p1 = y_lin.view(1, 1, Hx, 1)
        p2 = (1.5 * y_lin * y_lin - 0.5).view(1, 1, Hx, 1)
        dxf = dx_feat.float()
        col_feat = torch.cat(
            [dxf.mean(dim=2), (dxf * p1).mean(dim=2) * 3.0, (dxf * p2).mean(dim=2) * 5.0],
            dim=1,
        ).to(dx_feat.dtype)
        c1d = self.col_proj(col_feat)
        c1d = self.col_tf(c1d.transpose(1, 2)).transpose(1, 2).contiguous()

        # Non-smoothed local HF 1D branch concatenated directly into the sub-box displacement heads!
        hf_1d = self.hf_col_net(torch.cat([hf_feat.mean(dim=2), hf_feat.amax(dim=2)], dim=1))
        c1d_full = torch.cat([c1d, hf_1d], dim=1)  # (B, 192, 160)

        logits_x1_col = self.head_x1_col(c1d_full).float()
        logits_x0_col = self.head_x0_col(c1d_full).float()
        modes = self.head_x_modes(c1d_full).float()
        res_col = 0.12 * torch.tanh(modes[:, 0])
        dx_tilt = 0.40 * torch.tanh(modes[:, 1])
        dx_bend = 0.25 * torch.tanh(modes[:, 2])

        px0_x = float(rgb_x.shape[-1]) / self.span_x_mm      # 20.0 px/mm = 1.0 sample/bin!
        px1_x = float(rgb_x.shape[-1] // 2) / self.span_x_mm  # 10.0 px/mm = 2.0 samples/bin
        kx0 = torch.arange(-self.rx0, self.rx0 + 1, device=rgb.device, dtype=torch.float32).view(1, -1, 1)
        kx1 = torch.arange(-self.rx1, self.rx1 + 1, device=rgb.device, dtype=torch.float32).view(1, -1, 1)
        dx_coarse_col = (F.softmax(logits_x1_col, dim=1) * kx1).sum(dim=1) / px1_x
        dx_fine_col = (F.softmax(logits_x0_col, dim=1) * kx0).sum(dim=1) / px0_x
        w_fine = torch.sigmoid((0.30 - dx_coarse_col.abs()) * 22.0)
        dx_col = (1.0 - w_fine) * dx_coarse_col + w_fine * dx_fine_col + res_col

        # Strictly zero-mean across y -> 100% orthogonal to dx_col (impossible to double-count column shift!)
        dx_2d_raw = 0.16 * torch.tanh(self.head_dx_2d(dx_feat).float().squeeze(1))
        dx_2d_res = dx_2d_raw - dx_2d_raw.mean(dim=1, keepdim=True)
        dx_mm = (
            dx_col.unsqueeze(1)
            + y_lin.view(1, Hx, 1) * dx_tilt.unsqueeze(1)
            + (1.5 * y_lin * y_lin - 0.5).view(1, Hx, 1) * dx_bend.unsqueeze(1)
            + dx_2d_res
        ).clamp(-0.55, 0.55) * has_grid.squeeze(1)

        # ==================== STREAM 2: INK-INPAINTED PURE 4-MODE VERTICAL BOW Y (6.4 px/mm) ====================
        rgb_y = F.avg_pool2d(rgb, kernel_size=(1, 4), stride=(1, 4))
        ref5_y = F.avg_pool2d(ref5.float(), kernel_size=(1, 4), stride=(1, 4))
        ref1_y = F.avg_pool2d(ref1.float(), kernel_size=(1, 4), stride=(1, 4))
        det_g_inp = InDecoderGridNCCWarp._ink_inpainted_grid_channels(rgb_y)
        gy_learned = self.gy_enc(det_g_inp.to(rgb.dtype)).float()
        gy0 = zsc(torch.cat([det_g_inp, gy_learned], dim=1))

        cy0_5 = InDecoderGridNCCWarp._windowed_ncc_1d_y(
            zsc(ref5_y.mean(dim=3, keepdim=True)), gy0, self.ry0, win_hw=(33, 41), out_stride=(16, 4)
        )
        cy0_1 = InDecoderGridNCCWarp._windowed_ncc_1d_y(
            zsc(ref1_y.mean(dim=3, keepdim=True)), gy0, self.ry1, win_hw=(13, 41), out_stride=(16, 4)
        )
        dy_feat = self.fuse_y(torch.cat([cy0_5, cy0_1], dim=1).to(rgb.dtype))  # (B, 64, 32, 80)

        logits_y0 = self.head_y0(dy_feat).float()
        ky0 = torch.arange(-self.ry0, self.ry0 + 1, device=rgb.device, dtype=torch.float32).view(1, -1, 1, 1)
        px0_y = float(rgb_y.shape[-2]) / self.span_y_mm  # 6.4 px/mm = 15.625 uV/bin!
        dy_raw = (F.softmax(logits_y0, dim=1) * ky0).sum(dim=1) / px0_y + 0.10 * torch.tanh(self.head_res_y(dy_feat).float().squeeze(1))

        # Exact orthogonal projection onto 1D 4-mode Legendre bow {1, P1(x), P2(x), P3(x)} -> EXACT d(dy)/dy == 0!
        dy_1d_raw = dy_raw.mean(dim=1)  # (B, 80)
        basis1d = self._dy_basis_1d.to(device=rgb.device, dtype=torch.float32)
        if basis1d.shape[-1] != dy_1d_raw.shape[-1]:
            basis1d = self._build_legendre_basis_1d(dy_1d_raw.shape[-1]).to(device=rgb.device, dtype=torch.float32)
        coeffs = (dy_1d_raw.unsqueeze(1) * basis1d).sum(dim=2)  # (B, 4)
        dy_1d_smooth = (coeffs.unsqueeze(2) * basis1d).sum(dim=1).clamp(-0.45, 0.45)  # (B, 80)
        dy_1d_full = F.interpolate(dy_1d_smooth.unsqueeze(1), size=Wx, mode="linear", align_corners=False).squeeze(1)  # (B, 160)
        dy_mm = dy_1d_full.unsqueeze(1).expand(-1, Hx, -1).contiguous() * has_grid.squeeze(1)

        flow_mm = torch.stack([dx_mm, dy_mm], dim=1)  # (B, 2, 32, 160)
        rgb_aligned = MicroGridSTN.warp_rgb_with_flow_mm(rgb, flow_mm, span_x_mm=self.span_x_mm, span_y_mm=self.span_y_mm)
        aux = {
            "dx_col_mm": dx_col,
            "dx_2d_res_mm": dx_2d_res,
            "dy_raw_mm": dy_raw,
            "dy_coeffs": coeffs,
            "logits_x0_col": logits_x0_col,
            "logits_x1_col": logits_x1_col,
            "logits_y0": logits_y0,
        }
        return rgb_aligned, flow_mm, aux


class _ConvGnSiLUAniso(nn.Module):
    """Anisotropic GroupNorm Conv block for native-resolution horizontal/vertical grid-locked feature shifting."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: tuple[int, int] = (3, 5),
        p: tuple[int, int] = (1, 2),
        d: tuple[int, int] = (1, 1),
        groups: int = 8,
    ) -> None:
        super().__init__()
        gn = min(groups, out_ch)
        while out_ch % gn != 0 and gn > 1:
            gn -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, dilation=d, bias=False),
            nn.GroupNorm(gn, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DwSepGnSiLUAniso(nn.Module):
    """Fast MPS-friendly anisotropic depthwise-separable GroupNorm Conv block for native 512x1280 refinement."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: tuple[int, int] = (3, 5),
        p: tuple[int, int] = (1, 2),
        d: tuple[int, int] = (1, 1),
        groups: int = 8,
    ) -> None:
        super().__init__()
        gn = min(groups, out_ch)
        while out_ch % gn != 0 and gn > 1:
            gn -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=k, padding=p, dilation=d, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DirectGridCorrPyramid(nn.Module):
    """Cycle 7 Full-Box-Bridging Local 2D Grid-Correlation Pyramid (~0.48M params, GroupNorm-only, 100% MIT).

    Computes local 2D windowed NCC between deterministic ink-resistant RGB grid evidence and canonical
    `(ref_5mm, ref_1mm)` templates at:
      - 20.0 px/mm narrow individual-line X (`1.25 mm` 5-mm + `1.05 mm` 1-mm, `±0.30 mm` = 13 lags),
      - 10.0 px/mm wide X (`±0.50 mm` = 11 lags),
      - 6.4 px/mm structurally ink-inpainted Y (`±0.625 mm` = 9 lags, zero QRS ink leak!),
    bridges full `5.0 mm` boxes via `±6.0 mm` dilated horizontal RF on `(32, 160)`, strictly zero-gates
    when `has_grid == 0`, and outputs BOTH:
      1. Multi-scale conditioning features `(gc_s4, gc_s2, gc_s1)` for `s4, s2, s1, d0`, AND
      2. A pure-waveform-supervised (ZERO `flow_gt` supervision, ZERO deadzone!) feature-space sub-pixel
         displacement `feat_flow_mm (B, 2, 32, 160)` applied to `d0` features (NOT raw RGB!) with exact
         4-mode Legendre vertical bow (`d(feat_dy)/dy == 0`, zero QRS amplitude scaling, zero QRS ink leak!).
    """

    def __init__(self, rx0: int = 6, rx1: int = 5, ry0: int = 4) -> None:
        super().__init__()
        self.rx0 = int(rx0)
        self.rx1 = int(rx1)
        self.ry0 = int(ry0)
        nx0 = 2 * self.rx0 + 1
        nx1 = 2 * self.rx1 + 1
        ny0 = 2 * self.ry0 + 1
        in_x = 4 * nx0 * 2 + 4 * nx1  # 52 + 52 + 44 = 148
        in_y = 4 * ny0                # 36
        # Full-box-bridging horizontal RF (±15 cols = ±6.0 mm > 5.0 mm box!) on (32, 160)
        self.fuse = nn.Sequential(
            _ConvGnSiLU(in_x + in_y, 64, k=1, s=1, p=0, groups=8),
            _ConvGnSiLUAniso(64, 64, k=(3, 5), p=(1, 2), d=(1, 1), groups=8),
            _ConvGnSiLUAniso(64, 64, k=(3, 5), p=(1, 4), d=(1, 2), groups=8),
            _ConvGnSiLUAniso(64, 64, k=(3, 5), p=(1, 8), d=(1, 4), groups=8),
            _ConvGnSiLU(64, 32, k=3, s=1, p=1, groups=8),
        )
        # Dedicated ink-inpainted vertical stream (sees ONLY cy5 -> zero QRS ink leak!)
        self.fuse_y = nn.Sequential(
            _ConvGnSiLU(in_y, 32, k=1, s=1, p=0, groups=8),
            _ResGnConvBlock(32, 32, groups=8),
        )
        # Zero-init pure-waveform-supervised feature-space alignment heads (exact 0.0 at Step 0!)
        self.feat_dx_head = nn.Conv2d(32, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.feat_dx_head.weight)
        nn.init.zeros_(self.feat_dx_head.bias)
        self.feat_dy_head = nn.Conv2d(32, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.feat_dy_head.weight)
        nn.init.zeros_(self.feat_dy_head.bias)
        self.register_buffer("_dy_basis_1d", InDecoderGridNCCWarpV2._build_legendre_basis_1d(80), persistent=False)

        self.to_s2 = nn.Conv2d(32, 24, kernel_size=1, bias=False)
        self.to_s1 = nn.Conv2d(32, 16, kernel_size=1, bias=False)

    def forward(
        self,
        rgb: torch.Tensor,
        ref5: torch.Tensor,
        ref1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, H, W = rgb.shape
        has_grid = (ref5.abs().amax(dim=(1, 2, 3), keepdim=True) > 0.05).float()
        zsc = InDecoderGridNCCWarp._spatial_zscore

        # Local 2D Horizontal X NCC at native 20 px/mm (narrow 1.25 mm / 1.05 mm) + 10 px/mm wide
        rgb_x = F.avg_pool2d(rgb, kernel_size=(2, 1), stride=(2, 1))
        ref5_x = F.avg_pool2d(ref5.float(), kernel_size=(2, 1), stride=(2, 1))
        ref1_x = F.avg_pool2d(ref1.float(), kernel_size=(2, 1), stride=(2, 1))
        det_g0 = InDecoderGridNCCWarp._fixed_grid_channels(rgb_x)
        gx0 = zsc(det_g0)
        r5_x0 = zsc(ref5_x.mean(dim=2, keepdim=True))
        r1_x0 = zsc(ref1_x.mean(dim=2, keepdim=True))
        cx5_n = InDecoderGridNCCWarp._windowed_ncc_1d_x(r5_x0, gx0, self.rx0, win_hw=(17, 25), out_stride=8)
        cx1_n = InDecoderGridNCCWarp._windowed_ncc_1d_x(r1_x0, gx0, self.rx0, win_hw=(17, 21), out_stride=8)

        det_g1 = F.avg_pool2d(det_g0, 2, 2)
        ref5_1 = F.avg_pool2d(ref5_x, 2, 2)
        cx5_w = InDecoderGridNCCWarp._windowed_ncc_1d_x(
            zsc(ref5_1.mean(dim=2, keepdim=True)), zsc(det_g1), self.rx1, win_hw=(9, 25), out_stride=4
        )

        # Local 2D Structurally Ink-Inpainted Vertical Y NCC at 6.4 px/mm (zero QRS ink leak!)
        rgb_y = F.avg_pool2d(rgb, kernel_size=(1, 4), stride=(1, 4))
        ref5_y = F.avg_pool2d(ref5.float(), kernel_size=(1, 4), stride=(1, 4))
        det_gy = InDecoderGridNCCWarp._ink_inpainted_grid_channels(rgb_y)
        cy5_lo = InDecoderGridNCCWarp._windowed_ncc_1d_y(
            zsc(ref5_y.mean(dim=3, keepdim=True)), zsc(det_gy), self.ry0, win_hw=(33, 21), out_stride=(16, 4)
        )
        cy5 = F.interpolate(cy5_lo, size=cx5_n.shape[-2:], mode="bilinear", align_corners=False)

        raw_corr = torch.cat([cx5_n, cx1_n, cx5_w, cy5], dim=1) * has_grid
        gc_base = self.fuse(raw_corr.to(rgb.dtype)) * has_grid.to(rgb.dtype)
        # Pure-waveform-supervised 2D local X offset (ZERO flow_gt deadzone!)
        feat_dx_mm = 0.55 * torch.tanh(self.feat_dx_head(gc_base).float().squeeze(1)) * has_grid.squeeze(1)

        # Pure-waveform-supervised 4-mode Legendre bow Y offset (exact d(dy)/dy == 0, ink-inpainted!)
        gy_feat = self.fuse_y((cy5_lo * has_grid).to(rgb.dtype)) * has_grid.to(rgb.dtype)
        dy_raw = 0.45 * torch.tanh(self.feat_dy_head(gy_feat).float().squeeze(1))  # (B, 32, 80)
        dy_1d = dy_raw.mean(dim=1)  # (B, 80)
        b1d = self._dy_basis_1d.to(device=rgb.device, dtype=torch.float32)
        if b1d.shape[-1] != dy_1d.shape[-1]:
            b1d = InDecoderGridNCCWarpV2._build_legendre_basis_1d(dy_1d.shape[-1]).to(device=rgb.device, dtype=torch.float32)
        coeffs = (dy_1d.unsqueeze(1) * b1d).sum(dim=2)
        dy_smooth = (coeffs.unsqueeze(2) * b1d).sum(dim=1).clamp(-0.45, 0.45)  # (B, 80)
        dy_full_1d = F.interpolate(dy_smooth.unsqueeze(1), size=feat_dx_mm.shape[-1], mode="linear", align_corners=False).squeeze(1)
        feat_dy_mm = dy_full_1d.unsqueeze(1).expand_as(feat_dx_mm).contiguous() * has_grid.squeeze(1)
        feat_flow_mm = torch.stack([feat_dx_mm, feat_dy_mm], dim=1)  # (B, 2, 32, 160)

        gc_s4 = F.interpolate(gc_base, size=(H // 4, W // 4), mode="bilinear", align_corners=False)
        gc_s2 = self.to_s2(F.interpolate(gc_base, size=(H // 2, W // 2), mode="bilinear", align_corners=False)) * has_grid.to(rgb.dtype)
        gc_s1 = self.to_s1(F.interpolate(gc_base, size=(H, W), mode="bilinear", align_corners=False)) * has_grid.to(rgb.dtype)
        return gc_s4, gc_s2, gc_s1, feat_flow_mm


class WaveParseLeadDecoderV2(nn.Module):
    """v0.3.0 High-Precision Universal Single-Lead Decoder (100% clean-room MIT, ~54-58 MB fp16).

    Dual-branch ResNet-34 + Full-Resolution Stride-1 Fine Stem + Global 2D Self-Attention (stride 32)
    + Horizontal Axial Self-Attention (stride 16) at native 500 Hz resolution (512 x 1280 = 1250 active
    samples + 15 px pad on each side), PLUS optional dilated 1D temporal residual refinement head
    (`use_refine_1d=True`), optional built-in Dual-Axis Windowed-NCC warp (`use_grid_align=True`),
    or Cycle 7 Direct End-to-End Grid-Locked Feature-Space Fusion (`direct_grid_locked=True`,
    zero `flow_gt` supervision / zero deadzone!).

    Input:
      - 5-ch (legacy / Stage-2): `[R, G, B, baseline_prior, y_coord_norm]`
      - 8-ch (`use_grid_align=True` or `direct_grid_locked=True`):
        `[R, G, B, baseline_prior, y_coord_norm, ref_5mm, ref_1mm, ref_div]`
    Output: heatmap_logits (B, 1, H, W), visibility_logits (B, 1, W), optional y_refined (B, W), optional flow_mm (B, 2, 32, 160)
    """

    def __init__(
        self,
        pretrained: bool = True,
        use_refine_1d: bool = False,
        in_chans: int = 5,
        use_neighbor_aux: bool = False,
        use_grid_align: bool = False,
        grid_align_version: int = 1,
        backbone_in_chans: int | None = None,
        direct_grid_locked: bool = False,
    ) -> None:
        super().__init__()
        self.use_refine_1d = bool(use_refine_1d)
        self.in_chans = int(in_chans)
        self.use_neighbor_aux = bool(use_neighbor_aux)
        self.use_grid_align = bool(use_grid_align)
        self.grid_align_version = int(grid_align_version)
        self.direct_grid_locked = bool(direct_grid_locked)
        if self.use_grid_align and self.direct_grid_locked:
            raise ValueError("Cannot enable both use_grid_align and direct_grid_locked simultaneously")
        self.backbone_in_chans = int(backbone_in_chans) if backbone_in_chans is not None else int(in_chans)
        if self.use_grid_align:
            if self.in_chans < 8:
                raise ValueError(f"use_grid_align=True requires in_chans >= 8, got {self.in_chans}")
            if self.grid_align_version == 2:
                self.grid_aligner: nn.Module = InDecoderGridNCCWarpV2(span_x_mm=64.0, span_y_mm=80.0)
            else:
                self.grid_aligner = InDecoderGridNCCWarp(span_x_mm=64.0, span_y_mm=80.0)
        if self.direct_grid_locked:
            if self.in_chans < 8 or self.backbone_in_chans < 8:
                raise ValueError(f"direct_grid_locked=True requires in_chans >= 8 and backbone_in_chans >= 8")
            self.direct_grid_pyr = DirectGridCorrPyramid(rx0=6, rx1=5, ry0=4)
            # Fast MPS depthwise-separable Stride-1 grid-context residual into s1 (24 ch)
            self.grid_s1 = nn.Sequential(
                _DwSepGnSiLUAniso(22, 24, k=(3, 5), p=(1, 2), d=(1, 1), groups=8),
                _DwSepGnSiLUAniso(24, 24, k=(3, 5), p=(1, 4), d=(1, 2), groups=8),
            )
            self.grid_s1_out = nn.Conv2d(24, 24, kernel_size=1)
            nn.init.zeros_(self.grid_s1_out.weight)
            nn.init.zeros_(self.grid_s1_out.bias)

            # Stride-2 direct grid-shift residual into s2 (64 ch)
            self.grid_s2 = nn.Sequential(
                _DwSepGnSiLUAniso(30, 32, k=(3, 5), p=(1, 2), d=(1, 1), groups=8),
                _DwSepGnSiLUAniso(32, 32, k=(3, 5), p=(1, 4), d=(1, 2), groups=8),
            )
            self.grid_s2_out = nn.Conv2d(32, 64, kernel_size=1)
            nn.init.zeros_(self.grid_s2_out.weight)
            nn.init.zeros_(self.grid_s2_out.bias)

            # Stride-4 direct grid-context residual into s4 (64 ch)
            self.grid_s4 = _ConvGnSiLU(35, 32, k=3, s=1, p=1, groups=8)
            self.grid_s4_out = nn.Conv2d(32, 64, kernel_size=1)
            nn.init.zeros_(self.grid_s4_out.weight)
            nn.init.zeros_(self.grid_s4_out.bias)

            # Fast native 512x1280 depthwise-separable pre-heatmap residual refinement AFTER sub-pixel d0 alignment!
            self.d0_grid_refine = nn.Sequential(
                _DwSepGnSiLUAniso(51, 32, k=(3, 7), p=(1, 3), d=(1, 1), groups=8),
                _DwSepGnSiLUAniso(32, 32, k=(3, 7), p=(1, 6), d=(1, 2), groups=8),
                _DwSepGnSiLUAniso(32, 32, k=(5, 3), p=(4, 1), d=(2, 1), groups=8),
            )
            self.d0_grid_refine_out = nn.Conv2d(32, 32, kernel_size=1)
            nn.init.zeros_(self.d0_grid_refine_out.weight)
            nn.init.zeros_(self.d0_grid_refine_out.bias)
        enc = _make_resnet34_encoder(in_chans=self.backbone_in_chans, pretrained=pretrained)
        # Full-resolution stride-1 detail branch preserving razor-sharp 1-px QRS peaks!
        self.fine_s1 = nn.Sequential(
            _ConvBnSiLU(self.backbone_in_chans, 24, k=3, p=1),
            _ConvBnSiLU(24, 24, k=3, p=1),
        )
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # stride 2, 64 ch
        self.maxpool = enc.maxpool
        self.layer1 = enc.layer1  # stride 4,  64 ch
        self.layer2 = enc.layer2  # stride 8,  128 ch
        self.layer3 = enc.layer3  # stride 16, 256 ch
        self.layer4 = enc.layer4  # stride 32, 512 ch

        # Global 2D self-attention at stride 32 (16 x 40 = 640 tokens) -> eliminates row hopping!
        self.proj32 = nn.Conv2d(512, 320, kernel_size=1, bias=False)
        self.pos32 = nn.Parameter(torch.zeros(1, 320, 16, 40))
        nn.init.trunc_normal_(self.pos32, std=0.02)
        self.global_tf32 = nn.Sequential(
            _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
        )

        # Horizontal axial self-attention at stride 16 (each row attends across full 2.5s strip!)
        self.horiz_tf16 = nn.Sequential(
            _TransformerBlock1D(256, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(256, num_heads=8, mlp_ratio=2.0),
        )

        # Multi-scale UNet/FPN decoder back to full native 512 x 1280 resolution
        self.up4 = _UpBlock(320, 256, 224)  # stride 16
        self.up3 = _UpBlock(224, 128, 128)  # stride 8
        self.up2 = _UpBlock(128, 64, 64)    # stride 4
        self.up1 = _UpBlock(64, 64, 48)     # stride 2
        self.up0 = _UpBlock(48, 24, 32)     # stride 1 (full 512 x 1280!)

        self.heatmap_head = nn.Sequential(
            _ConvBnSiLU(32, 32, k=3, p=1),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        if self.use_neighbor_aux:
            # Layout-agnostic 3-row mutual-exclusion crossing head: predicts [above, below] trace heatmaps
            # from d0 so crossing precordials (V4/V5/V6/Rhythm II) explicitly separate at pixel level!
            self.neighbor_head = nn.Sequential(
                _ConvBnSiLU(32, 32, k=3, p=1),
                nn.Conv2d(32, 2, kernel_size=1),
            )
        self.vis_head = nn.Sequential(
            nn.Conv1d(64, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        if self.use_refine_1d:
            # Inputs: [y_exp_norm, y_std_norm, dy_prev, dy_next, f_att(32)] = 36 channels
            self.refine_1d_in = nn.Sequential(
                nn.Conv1d(36, 64, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(64),
                nn.SiLU(inplace=True),
            )
            self.refine_1d_blocks = nn.Sequential(
                _ResBlock1D(64, dilation=1),
                _ResBlock1D(64, dilation=2),
                _ResBlock1D(64, dilation=4),
                _ResBlock1D(64, dilation=8),
            )
            self.refine_1d_out = nn.Conv1d(64, 1, kernel_size=1)
            nn.init.zeros_(self.refine_1d_out.weight)
            nn.init.zeros_(self.refine_1d_out.bias)

    def refine_from_features(
        self,
        d0: torch.Tensor,
        heatmap_logits: torch.Tensor,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (y_exp, y_refined) from stride-1 decoder features & optionally row-masked heatmap."""
        b, _, h, w = heatmap_logits.shape
        hm = heatmap_logits.squeeze(1).float()
        if hm_mask is not None:
            hm = hm.masked_fill(~hm_mask.to(device=hm.device, dtype=torch.bool), -1e4)
        elif y_min_ok > 0 or (y_max_ok is not None and y_max_ok < h):
            hm = hm.clone()
            if y_min_ok > 0:
                hm[:, :y_min_ok, :] = -1e4
            if y_max_ok is not None and y_max_ok < h:
                hm[:, y_max_ok:, :] = -1e4
        prob = F.softmax(hm, dim=1)  # (B, H, W)
        y_grid = torch.arange(h, device=hm.device, dtype=torch.float32).view(1, h, 1)
        y_exp = (prob * y_grid).sum(dim=1)  # (B, W)
        y_var = (((y_grid - y_exp.unsqueeze(1)) ** 2) * prob).sum(dim=1)
        y_std = torch.sqrt(y_var.clamp_min(1e-4))  # (B, W)
        if not self.use_refine_1d:
            return y_exp, y_exp
        # Attention-pool d0 pixel features directly along the predicted trace (ignores adjacent rows!)
        f_att = (d0.float() * prob.unsqueeze(1)).sum(dim=2)  # (B, 32, W)
        y_norm = (y_exp - (h / 2.0)) / (h / 2.0)
        std_norm = (y_std / 32.0).clamp(0.0, 4.0)
        dy_prev = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (1, 0)) / 16.0
        dy_next = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (0, 1)) / 16.0
        feat_1d = torch.cat(
            [y_norm.unsqueeze(1), std_norm.unsqueeze(1), dy_prev.unsqueeze(1), dy_next.unsqueeze(1), f_att],
            dim=1,
        )
        delta_y = 12.0 * torch.tanh(self.refine_1d_out(self.refine_1d_blocks(self.refine_1d_in(feat_1d))).squeeze(1))
        y_ref = (y_exp + delta_y).clamp(0.0, float(h - 1))
        return y_exp, y_ref

    def warm_start_from_5ch_state_dict(self, sd_5ch: dict[str, torch.Tensor]) -> None:
        """Warm-start an 8-ch (`use_grid_align=True`) decoder from a locked 5-ch `Stage-2 V2e` state_dict.

        Copies all 5-ch weights and frozen BN stats bit-for-bit, zero-initializing input channels `5..7`
        of `fine_s1.0.block.0.weight` and `stem.0.weight` so Step 0 is 0.000000 px identical to 5-ch V2e.
        """
        cur = self.state_dict()
        updated: dict[str, torch.Tensor] = {}
        loaded_keys: set[str] = set()
        for k, v in cur.items():
            if k.startswith(("grid_aligner.", "direct_grid_pyr.", "grid_s1.", "grid_s1_out.", "grid_s2.", "grid_s2_out.", "grid_s4.", "grid_s4_out.", "d0_grid_refine.", "d0_grid_refine_out.")):
                updated[k] = v
                continue
            if k not in sd_5ch:
                raise KeyError(f"Missing expected V2e key in 5-ch state_dict: {k}")
            src = sd_5ch[k].float()
            if src.shape == v.shape:
                updated[k] = src.to(dtype=v.dtype)
            elif k in ("fine_s1.0.block.0.weight", "stem.0.weight") and src.ndim == 4 and v.ndim == 4 and src.shape[0] == v.shape[0] and src.shape[2:] == v.shape[2:] and src.shape[1] < v.shape[1]:
                w_new = torch.zeros_like(v, dtype=torch.float32)
                w_new[:, : src.shape[1]] = src
                updated[k] = w_new.to(dtype=v.dtype)
            else:
                raise ValueError(f"Incompatible shape for {k}: src={tuple(src.shape)} vs dst={tuple(v.shape)}")
            loaded_keys.add(k)
        missing_src = set(sd_5ch.keys()) - loaded_keys
        if missing_src:
            raise ValueError(f"Unconsumed keys from 5-ch state_dict: {sorted(missing_src)}")
        self.load_state_dict(updated, strict=True)

    def forward(
        self,
        x: torch.Tensor,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        flow_mm: torch.Tensor | None = None
        align_aux: dict[str, torch.Tensor] | None = None
        if self.use_grid_align:
            rgb_al, flow_mm, align_aux = self.grid_aligner(x[:, :3], x[:, 5:6], x[:, 6:7], x[:, 7:8])
            if self.backbone_in_chans == 5:
                x_in = torch.cat([rgb_al, x[:, 3:5]], dim=1)
            else:
                x_in = torch.cat([rgb_al, x[:, 3 : self.backbone_in_chans]], dim=1)
        else:
            x_in = x
        gc_s4: torch.Tensor | None = None
        gc_s2: torch.Tensor | None = None
        gc_s1: torch.Tensor | None = None
        feat_flow_mm: torch.Tensor | None = None
        if self.direct_grid_locked:
            gc_s4, gc_s2, gc_s1, feat_flow_mm = self.direct_grid_pyr(x[:, :3], x[:, 5:6], x[:, 6:7])
        s1 = self.fine_s1(x_in)
        if self.direct_grid_locked and gc_s1 is not None:
            s1 = s1 + self.grid_s1_out(self.grid_s1(torch.cat([x[:, :3], x[:, 5:8], gc_s1], dim=1)))
        s2 = self.stem(x_in)
        if self.direct_grid_locked and gc_s2 is not None:
            rgb_r_s2 = F.avg_pool2d(torch.cat([x[:, :3], x[:, 5:8]], dim=1), 2, 2)
            s2 = s2 + self.grid_s2_out(self.grid_s2(torch.cat([rgb_r_s2, gc_s2], dim=1)))
        s4 = self.layer1(self.maxpool(s2))
        if self.direct_grid_locked and gc_s4 is not None:
            r_s4 = F.avg_pool2d(x[:, 5:8], 4, 4)
            s4 = s4 + self.grid_s4_out(self.grid_s4(torch.cat([r_s4, gc_s4], dim=1)))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        s32 = self.layer4(s16)

        # Global 2D attention at stride 32
        b, _, h32, w32 = s32.shape
        g32 = self.proj32(s32)
        pos = F.interpolate(self.pos32, size=(h32, w32), mode="bilinear", align_corners=False)
        t32 = (g32 + pos).flatten(2).transpose(1, 2)  # (B, H32*W32, 320)
        t32 = self.global_tf32(t32)
        g32 = t32.transpose(1, 2).reshape(b, 320, h32, w32)

        # Horizontal axial attention at stride 16 (tracks continuous trace across overlapping spikes!)
        _, _, h16, w16 = s16.shape
        t16 = s16.permute(0, 2, 3, 1).reshape(b * h16, w16, 256)
        t16 = self.horiz_tf16(t16)
        g16 = t16.reshape(b, h16, w16, 256).permute(0, 3, 1, 2).contiguous()

        d = self.up4(g32, g16)
        d = self.up3(d, s8)
        d = self.up2(d, s4)
        d = self.up1(d, s2)
        d0 = self.up0(d, s1)  # (B, 32, H, W)
        if self.direct_grid_locked and gc_s1 is not None and feat_flow_mm is not None:
            # Pure-waveform-supervised feature-space sub-pixel shift on d0 (NOT raw RGB! zero image blur, zero flow_gt deadzone!)
            d0 = MicroGridSTN.warp_rgb_with_flow_mm(d0, feat_flow_mm, span_x_mm=64.0, span_y_mm=80.0)
            d0 = d0 + self.d0_grid_refine_out(self.d0_grid_refine(torch.cat([d0, x[:, 5:8], gc_s1], dim=1)))

        heatmap_logits = self.heatmap_head(d0)  # (B, 1, H, W)
        col_feat = torch.cat([d0.mean(dim=2), d0.amax(dim=2)], dim=1)  # (B, 64, W)
        vis_logits = self.vis_head(col_feat)  # (B, 1, W)
        out: dict[str, Any] = {"heatmap_logits": heatmap_logits, "visibility_logits": vis_logits}
        if flow_mm is not None:
            out["flow_mm"] = flow_mm
        if align_aux is not None:
            out["align_aux"] = align_aux
        if self.use_neighbor_aux:
            out["neighbor_logits"] = self.neighbor_head(d0)  # (B, 2, H, W) -> [above, below]
        if self.use_refine_1d:
            y_exp, y_ref = self.refine_from_features(
                d0,
                heatmap_logits,
                y_min_ok=y_min_ok,
                y_max_ok=y_max_ok,
                hm_mask=hm_mask,
            )
            out["y_exp"] = y_exp
            out["y_refined"] = y_ref
        return out


class WaveParseCropPhaseAlignNet(nn.Module):
    """v0.3.0 High-Resolution In-Crop 5-mm Grid Phase Micro-Aligner (100% clean-room MIT, ~24 MB fp16).

    Operates on each 64 mm x 80 mm lead crop at 320 x 640 (10.0 px/mm horizontal, 4.0 px/mm vertical —
    2.2x finer than whole-page rectification!) and predicts dense [grid_logit, cos_x, sin_x, cos_y, sin_y]
    for the paper's true 5-mm grid phase. Closed-form complex phase differencing yields the exact sub-0.02 mm
    residual 2D displacement field (dx_mm, dy_mm) to compose into the single-warp Lanczos crop before
    WaveParseLeadDecoderV2 — eliminating residual Stage-1 wrinkles, scale drift, and per-box printer jitter!
    """

    def __init__(
        self,
        pretrained: bool = True,
        out_chans: int = 9,
        backbone: str = "resnet18",
        tf_layers: int = 1,
        use_tf8: bool = False,
    ) -> None:
        super().__init__()
        self.out_chans = int(out_chans)
        self.backbone = str(backbone)
        self.tf_layers = int(tf_layers)
        self.use_tf8 = bool(use_tf8)
        if self.backbone == "resnet34":
            weights = tvm.ResNet34_Weights.DEFAULT if pretrained else None
            enc = tvm.resnet34(weights=weights)
        else:
            weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
            enc = tvm.resnet18(weights=weights)
        self.fine_s1 = nn.Sequential(
            _ConvBnSiLU(3, 24, k=3, p=1),
            _ConvBnSiLU(24, 24, k=3, p=1),
        )
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # stride 2, 64 ch
        self.maxpool = enc.maxpool
        self.layer1 = enc.layer1  # stride 4,  64 ch
        self.layer2 = enc.layer2  # stride 8,  128 ch
        self.layer3 = enc.layer3  # stride 16, 256 ch
        self.layer4 = enc.layer4  # stride 32, 512 ch

        # Horizontal axial attention at stride 16 bridges thick black QRS complexes & text labels seamlessly
        if self.tf_layers <= 1:
            self.horiz_tf16: nn.Module = _TransformerBlock1D(256, num_heads=8, mlp_ratio=2.0)
        else:
            self.horiz_tf16 = nn.Sequential(*[_TransformerBlock1D(256, num_heads=8, mlp_ratio=2.0) for _ in range(self.tf_layers)])
        if self.use_tf8:
            self.horiz_tf8 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)

        self.up4 = _UpBlock(512, 256, 192)  # stride 16
        self.up3 = _UpBlock(192, 128, 112)  # stride 8
        self.up2 = _UpBlock(112, 64, 64)    # stride 4
        self.up1 = _UpBlock(64, 64, 48)     # stride 2
        self.up0 = _UpBlock(48, 24, 32)     # stride 1 (full 384 x 768!)

        self.head = nn.Sequential(
            _ConvBnSiLU(32, 32, k=3, p=1),
            nn.Conv2d(32, self.out_chans, kernel_size=1),  # [grid_logit, c5x, s5x, c5y, s5y, c1x, s1x, c1y, s1y]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.fine_s1(x)
        s2 = self.stem(x)
        s4 = self.layer1(self.maxpool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        s32 = self.layer4(s16)

        b, _, h16, w16 = s16.shape
        t16 = s16.permute(0, 2, 3, 1).reshape(b * h16, w16, 256)
        t16 = self.horiz_tf16(t16)
        g16 = t16.reshape(b, h16, w16, 256).permute(0, 3, 1, 2).contiguous()

        if self.use_tf8:
            _, _, h8, w8 = s8.shape
            t8 = s8.permute(0, 2, 3, 1).reshape(b * h8, w8, 128)
            t8 = self.horiz_tf8(t8)
            g8 = t8.reshape(b, h8, w8, 128).permute(0, 3, 1, 2).contiguous()
        else:
            g8 = s8

        d = self.up4(s32, g16)
        d = self.up3(d, g8)
        d = self.up2(d, s4)
        d = self.up1(d, s2)
        d0 = self.up0(d, s1)
        return self.head(d0)


class MicroGridSTN(nn.Module):
    """Differentiable in-decoder 2D micro-grid Spatial Transformer (~2.5M params, 100% MIT).

    Compares the visible ECG paper grid in RGB against the canonical 5-mm+1-mm reference grid
    (ch 5) at 192x256 with horizontal axial self-attention, predicts a bounded residual 2D flow
    (dx_mm, dy_mm) in [-0.35, +0.35] x [-0.25, +0.25] mm, and physically warps RGB via
    F.grid_sample BEFORE the stride-1 backbone — fixing narrow paper creases and local horizontal
    timing jitter end-to-end with zero stride-1 skip-connection smearing!
    """

    def __init__(self, max_dx_mm: float = 0.35, max_dy_mm: float = 0.25) -> None:
        super().__init__()
        self.max_dx_mm = float(max_dx_mm)
        self.max_dy_mm = float(max_dy_mm)
        # Operates on (B, 4, 192, 256) -> [R, G, B, ref_grid]
        self.e1 = nn.Sequential(_ConvBnSiLU(4, 32, k=3, p=1), _ConvBnSiLU(32, 32, k=3, p=1))      # 192x256
        self.e2 = nn.Sequential(_ConvBnSiLU(32, 64, k=3, s=2, p=1), _ConvBnSiLU(64, 64, k=3, p=1)) # 96x128
        self.e3 = nn.Sequential(_ConvBnSiLU(64, 128, k=3, s=2, p=1), _ConvBnSiLU(128, 128, k=3, p=1)) # 48x64
        self.e4 = nn.Sequential(_ConvBnSiLU(128, 192, k=3, s=2, p=1), _ConvBnSiLU(192, 192, k=3, p=1)) # 24x32
        self.horiz_tf = nn.Sequential(
            _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0),
            _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0),
        )
        self.u3 = _UpBlock(192, 128, 96)  # 48x64
        self.u2 = _UpBlock(96, 64, 48)    # 96x128
        self.u1 = _UpBlock(48, 32, 32)    # 192x256
        self.flow_head = nn.Conv2d(32, 2, kernel_size=3, padding=1)
        # Exact identity initialization!
        nn.init.zeros_(self.flow_head.weight)
        nn.init.zeros_(self.flow_head.bias)

    @staticmethod
    def warp_rgb_with_flow_mm(
        rgb: torch.Tensor,
        flow_mm: torch.Tensor,
        span_x_mm: float = 64.0,
        span_y_mm: float = 76.8,
    ) -> torch.Tensor:
        """Apply physical (dx_mm, dy_mm) flow to rgb (B, 3, H, W) via pure native-MPS differentiable bilinear gather."""
        b, c, h, w = rgb.shape
        if flow_mm.shape[-2:] != (h, w):
            flow_full = F.interpolate(flow_mm.float(), size=(h, w), mode="bilinear", align_corners=False)
        else:
            flow_full = flow_mm.float()
        xs = torch.arange(w, device=rgb.device, dtype=torch.float32).view(1, 1, w)
        ys = torch.arange(h, device=rgb.device, dtype=torch.float32).view(1, h, 1)
        x_f = (xs + flow_full[:, 0] * (float(w) / float(span_x_mm))).clamp(0.0, float(w - 1))
        y_f = (ys + flow_full[:, 1] * (float(h) / float(span_y_mm))).clamp(0.0, float(h - 1))

        x0 = x_f.floor().long()
        y0 = y_f.floor().long()
        x1 = (x0 + 1).clamp_max(w - 1)
        y1 = (y0 + 1).clamp_max(h - 1)

        wx = (x_f - x0.float()).unsqueeze(1)  # (B, 1, H, W)
        wy = (y_f - y0.float()).unsqueeze(1)

        flat = rgb.float().reshape(b, c, h * w)
        i00 = (y0 * w + x0).reshape(b, 1, h * w).expand(-1, c, -1)
        i01 = (y0 * w + x1).reshape(b, 1, h * w).expand(-1, c, -1)
        i10 = (y1 * w + x0).reshape(b, 1, h * w).expand(-1, c, -1)
        i11 = (y1 * w + x1).reshape(b, 1, h * w).expand(-1, c, -1)

        v00 = flat.gather(2, i00).reshape(b, c, h, w)
        v01 = flat.gather(2, i01).reshape(b, c, h, w)
        v10 = flat.gather(2, i10).reshape(b, c, h, w)
        v11 = flat.gather(2, i11).reshape(b, c, h, w)

        out = (
            v00 * ((1.0 - wx) * (1.0 - wy))
            + v01 * (wx * (1.0 - wy))
            + v10 * ((1.0 - wx) * wy)
            + v11 * (wx * wy)
        )
        return out.to(rgb.dtype)

    def forward(
        self,
        rgb: torch.Tensor,
        ref_grid: torch.Tensor,
        span_x_mm: float = 64.0,
        span_y_mm: float = 76.8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Downsample [RGB, ref_grid] -> (B, 4, 192, 256)
        x4 = torch.cat([rgb, ref_grid], dim=1)
        x_lo = F.interpolate(x4, size=(192, 256), mode="bilinear", align_corners=False)
        s1 = self.e1(x_lo)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        b, c, h4, w4 = s4.shape
        t4 = self.horiz_tf(s4.permute(0, 2, 3, 1).reshape(b * h4, w4, c))
        g4 = t4.reshape(b, h4, w4, c).permute(0, 3, 1, 2).contiguous()
        d = self.u3(g4, s3)
        d = self.u2(d, s2)
        d = self.u1(d, s1)
        raw = self.flow_head(d).float()
        dx_mm = self.max_dx_mm * torch.tanh(raw[:, 0:1])
        dy_mm = self.max_dy_mm * torch.tanh(raw[:, 1:2])
        # Exact identity gate when ref_grid is zero (gridless paper)
        has_ref = (ref_grid.abs().amax(dim=(1, 2, 3), keepdim=True) > 0.05).float()
        flow_mm = torch.cat([dx_mm, dy_mm], dim=1) * has_ref  # (B, 2, 192, 256)
        rgb_aligned = self.warp_rgb_with_flow_mm(rgb, flow_mm, span_x_mm=span_x_mm, span_y_mm=span_y_mm)
        return rgb_aligned, flow_mm


class WaveParseLeadDecoderV3(nn.Module):
    """v0.3.0 High-Resolution ConvNeXt-Tiny + Differentiable MicroGridSTN Lead Decoder (~68 MB fp16, 100% MIT).

    Upgrades over V2:
      1. Near-isotropic 768 x 1024 geometry (10.0 px/mm = 10.0 uV/px vertical, 16.0 px/mm horizontal,
         covering ±3.84 mV with 1.56x sharper vertical voltage precision and zero LVH clipping).
      2. Differentiable `MicroGridSTN` predicts dense sub-pixel residual (dx_mm, dy_mm) from [RGB, ref_grid]
         and physically `grid_sample`s RGB BEFORE the stride-1 backbone — fixing narrow flatbed creases and
         local horizontal timing jitter end-to-end without stride-1 skip-connection smearing!
      3. `torchvision` ConvNeXt-Tiny (7x7 depthwise blocks at strides 4/8/16/32) + full-res stride-1/2 detail
         stems + Global 2D & Horizontal Axial Transformers + dilated 1D residual refinement head.

    Input:  (B, 6, 768, 1024) -> [R, G, B, baseline_prior, y_coord_norm, ref_grid_5mm_1mm]
    Output: dict with heatmap_logits (B,1,H,W), visibility_logits (B,1,W), y_exp (B,W), y_refined (B,W), flow_mm (B,2,192,256)
    """

    def __init__(self, pretrained: bool = True, span_x_mm: float = 64.0, span_y_mm: float = 76.8) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.stn = MicroGridSTN(max_dx_mm=0.35, max_dy_mm=0.25)

        weights = tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        cn = tvm.convnext_tiny(weights=weights)
        # Expand ConvNeXt stem conv (3 -> 5 channels: [R_al, G_al, B_al, prior, y_coord])
        old_conv = cn.features[0][0]
        new_conv = nn.Conv2d(5, old_conv.out_channels, kernel_size=old_conv.kernel_size, stride=old_conv.stride, padding=old_conv.padding, bias=(old_conv.bias is not None))
        with torch.no_grad():
            new_conv.weight.zero_()
            new_conv.weight[:, :3].copy_(old_conv.weight)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        cn.features[0][0] = new_conv

        self.stage4 = nn.Sequential(cn.features[0], cn.features[1])   # stride 4,  96 ch
        self.stage8 = nn.Sequential(cn.features[2], cn.features[3])   # stride 8,  192 ch
        self.stage16 = nn.Sequential(cn.features[4], cn.features[5])  # stride 16, 384 ch
        self.stage32 = nn.Sequential(cn.features[6], cn.features[7])  # stride 32, 768 ch

        # Full-resolution stride-1 & stride-2 stems preserving razor-sharp 1-px QRS spikes!
        self.fine_s1 = nn.Sequential(_ConvBnSiLU(5, 24, k=3, p=1), _ConvBnSiLU(24, 24, k=3, p=1))
        self.fine_s2 = nn.Sequential(_ConvBnSiLU(24, 48, k=3, s=2, p=1), _ConvBnSiLU(48, 48, k=3, p=1))

        # Global 2D self-attention at stride 32 (24 x 32 = 768 tokens)
        self.proj32 = nn.Conv2d(768, 320, kernel_size=1, bias=False)
        self.pos32 = nn.Parameter(torch.zeros(1, 320, 24, 32))
        nn.init.trunc_normal_(self.pos32, std=0.02)
        self.global_tf32 = nn.Sequential(
            _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
        )
        # Horizontal axial self-attention at stride 16 (384 ch)
        self.horiz_tf16 = nn.Sequential(
            _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
        )

        self.up4 = _UpBlock(320, 384, 224)  # stride 16
        self.up3 = _UpBlock(224, 192, 128)  # stride 8
        self.up2 = _UpBlock(128, 96, 64)    # stride 4
        self.up1 = _UpBlock(64, 48, 48)     # stride 2
        self.up0 = _UpBlock(48, 24, 32)     # stride 1 (768 x 1024!)

        self.heatmap_head = nn.Sequential(
            _ConvBnSiLU(32, 32, k=3, p=1),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.vis_head = nn.Sequential(
            nn.Conv1d(64, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        self.refine_1d_in = nn.Sequential(
            nn.Conv1d(36, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
        )
        self.refine_1d_blocks = nn.Sequential(
            _ResBlock1D(64, dilation=1),
            _ResBlock1D(64, dilation=2),
            _ResBlock1D(64, dilation=4),
            _ResBlock1D(64, dilation=8),
        )
        self.refine_1d_out = nn.Conv1d(64, 1, kernel_size=1)
        nn.init.zeros_(self.refine_1d_out.weight)
        nn.init.zeros_(self.refine_1d_out.bias)

    def refine_from_features(
        self,
        d0: torch.Tensor,
        heatmap_logits: torch.Tensor,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = heatmap_logits.shape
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
        y_var = (prob * ((y_grid - y_exp.unsqueeze(1)) ** 2)).sum(dim=1)
        y_std = torch.sqrt(y_var.clamp_min(1e-6))
        f_att = (d0.float() * prob.unsqueeze(1)).sum(dim=2)
        dy_prev = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (1, 0)) / 30.0
        dy_next = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (0, 1)) / 30.0
        feat_1d = torch.cat(
            [
                ((y_exp / float(h)) * 2.0 - 1.0).unsqueeze(1),
                (y_std / 30.0).unsqueeze(1),
                dy_prev.unsqueeze(1),
                dy_next.unsqueeze(1),
                f_att,
            ],
            dim=1,
        )
        delta_px = 18.0 * torch.tanh(self.refine_1d_out(self.refine_1d_blocks(self.refine_1d_in(feat_1d))).squeeze(1))
        y_refined = (y_exp + delta_px).clamp(0.0, float(h - 1))
        return y_exp, y_refined

    def forward(
        self,
        x: torch.Tensor,
        *,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        rgb = x[:, :3]
        prior_y = x[:, 3:5]
        ref_grid = x[:, 5:6]
        rgb_aligned, flow_mm = self.stn(rgb, ref_grid, span_x_mm=self.span_x_mm, span_y_mm=self.span_y_mm)
        x5 = torch.cat([rgb_aligned, prior_y], dim=1)

        s1 = self.fine_s1(x5)
        s2 = self.fine_s2(s1)
        s4 = self.stage4(x5)
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)
        s32 = self.stage32(s16)

        b, _, h32, w32 = s32.shape
        g32 = self.proj32(s32)
        pos = self.pos32
        if pos.shape[-2:] != (h32, w32):
            pos = F.interpolate(pos, size=(h32, w32), mode="bilinear", align_corners=False)
        t32 = (g32 + pos).flatten(2).transpose(1, 2)
        t32 = self.global_tf32(t32)
        g32 = t32.transpose(1, 2).reshape(b, 320, h32, w32)

        _, _, h16, w16 = s16.shape
        t16 = s16.permute(0, 2, 3, 1).reshape(b * h16, w16, 384)
        t16 = self.horiz_tf16(t16)
        g16 = t16.reshape(b, h16, w16, 384).permute(0, 3, 1, 2).contiguous()

        d = self.up4(g32, g16)
        d = self.up3(d, s8)
        d = self.up2(d, s4)
        d = self.up1(d, s2)
        d0 = self.up0(d, s1)

        heatmap_logits = self.heatmap_head(d0)
        col_feat = torch.cat([d0.mean(dim=2), d0.amax(dim=2)], dim=1)
        vis_logits = self.vis_head(col_feat)
        y_exp, y_ref = self.refine_from_features(
            d0,
            heatmap_logits,
            y_min_ok=y_min_ok,
            y_max_ok=y_max_ok,
            hm_mask=hm_mask,
        )
        return {
            "heatmap_logits": heatmap_logits,
            "visibility_logits": vis_logits,
            "y_exp": y_exp,
            "y_refined": y_ref,
            "flow_mm": flow_mm,
        }


class ShiftAlignGate2D(nn.Module):
    """Pure native-MPS differentiable separable 1D-X + 1D-Y softmax shift alignment (100% MIT, zero grid_sample!).

    Predicts per-pixel discrete shift distributions over [-rx..+rx] horizontally and [-ry..+ry] vertically
    from coarse grid-matched decoder context `ctx`, then applies them separably to high-resolution encoder
    features `feat`. This allows sharp stride-2/4 QRS ink to shift sideways by up to ±1.25 mm to lock
    onto the canonical `ref_grid` coordinate without any stride-1 raw-RGB shortcut or synthetic flow loss.
    """

    def __init__(self, ctx_ch: int, feat_ch: int, rx: int = 5, ry: int = 1) -> None:
        super().__init__()
        self.rx = int(rx)
        self.ry = int(ry)
        kx = 2 * self.rx + 1
        ky = 2 * self.ry + 1
        mid = max(24, ctx_ch // 2)
        self.pred_x = nn.Sequential(
            nn.Conv2d(ctx_ch, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, kx, kernel_size=1),
        )
        self.pred_y = nn.Sequential(
            nn.Conv2d(ctx_ch, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ky, kernel_size=1),
        )
        nn.init.normal_(self.pred_x[-1].weight, std=0.01)
        nn.init.zeros_(self.pred_x[-1].bias)
        self.pred_x[-1].bias.data[self.rx] = 2.0
        nn.init.normal_(self.pred_y[-1].weight, std=0.01)
        nn.init.zeros_(self.pred_y[-1].bias)
        self.pred_y[-1].bias.data[self.ry] = 2.0

    def forward(
        self,
        ctx: torch.Tensor,
        feat: torch.Tensor,
        *,
        return_flow: bool = False,
        px_per_mm_x: float = 4.0,
        px_per_mm_y: float = 2.5,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if ctx.shape[-2:] != feat.shape[-2:]:
            ctx = F.interpolate(ctx, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        logits_x = self.pred_x(ctx).float()
        wx = F.softmax(logits_x, dim=1)
        wx_d = wx.to(feat.dtype)
        w_dim = feat.shape[-1]
        fp_x = F.pad(feat, (self.rx, self.rx, 0, 0), mode="replicate")
        out_x = wx_d[:, 0:1] * fp_x[:, :, :, 0:w_dim]
        for k in range(1, 2 * self.rx + 1):
            out_x = out_x + wx_d[:, k : k + 1] * fp_x[:, :, :, k : k + w_dim]

        logits_y = self.pred_y(ctx).float()
        wy = F.softmax(logits_y, dim=1)
        wy_d = wy.to(feat.dtype)
        h_dim = out_x.shape[-2]
        fp_y = F.pad(out_x, (0, 0, self.ry, self.ry), mode="replicate")
        out = wy_d[:, 0:1] * fp_y[:, :, 0:h_dim, :]
        for m in range(1, 2 * self.ry + 1):
            out = out + wy_d[:, m : m + 1] * fp_y[:, :, m : m + h_dim, :]
        if not return_flow:
            return out
        kx = torch.arange(-self.rx, self.rx + 1, device=ctx.device, dtype=torch.float32).view(1, -1, 1, 1)
        ky = torch.arange(-self.ry, self.ry + 1, device=ctx.device, dtype=torch.float32).view(1, -1, 1, 1)
        dx_mm = (wx * kx).sum(dim=1) / float(px_per_mm_x)
        dy_mm = (wy * ky).sum(dim=1) / float(px_per_mm_y)
        flow_mm = torch.stack([dx_mm, dy_mm], dim=1)
        return out, flow_mm, {"logits_x": logits_x, "logits_y": logits_y}


class CascadedShiftAlign2D(nn.Module):
    """Fast native-MPS 2-stage (coarse strided + fine 1-px) separable 2D softmax shift alignment (100% MIT).

    Covers ±(rx_c * step_x + rx_f) pixels horizontally (e.g., rx_c=4, step_x=3, rx_f=2 -> ±14 px = ±1.75 mm
    at stride 2) and ±ry pixels vertically in only (2*rx_c+1) + (2*rx_f+1) + (2*ry+1) lightweight slices,
    avoiding any grid_sample or int64 MPS gather overhead!
    """

    def __init__(
        self,
        ctx_ch: int,
        feat_ch: int,
        rx_c: int = 4,
        step_x: int = 3,
        rx_f: int = 2,
        ry: int = 3,
    ) -> None:
        super().__init__()
        self.rx_c = int(rx_c)
        self.step_x = int(step_x)
        self.rx_f = int(rx_f)
        self.ry = int(ry)
        kxc = 2 * self.rx_c + 1
        kxf = 2 * self.rx_f + 1
        ky = 2 * self.ry + 1
        mid = max(24, ctx_ch // 2)
        self.pred_xc = nn.Sequential(
            nn.Conv2d(ctx_ch, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, kxc, kernel_size=1),
        )
        self.pred_xf = nn.Sequential(
            nn.Conv2d(ctx_ch, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, kxf, kernel_size=1),
        )
        self.pred_y = nn.Sequential(
            nn.Conv2d(ctx_ch, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ky, kernel_size=1),
        )
        for head, center in ((self.pred_xc[-1], self.rx_c), (self.pred_xf[-1], self.rx_f), (self.pred_y[-1], self.ry)):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
            head.bias.data[center] = 2.0

    def forward(
        self,
        ctx: torch.Tensor,
        feat: torch.Tensor,
        *,
        return_flow: bool = False,
        px_per_mm_x: float = 8.0,
        px_per_mm_y: float = 5.0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if ctx.shape[-2:] != feat.shape[-2:]:
            ctx = F.interpolate(ctx, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        # Stage 1: coarse strided horizontal shift {-rx_c*step_x .. +rx_c*step_x}
        logits_xc = self.pred_xc(ctx).float()
        wxc = F.softmax(logits_xc, dim=1)
        wxc_d = wxc.to(feat.dtype)
        w_dim = feat.shape[-1]
        pad_c = self.rx_c * self.step_x
        fp_c = F.pad(feat, (pad_c, pad_c, 0, 0), mode="replicate")
        out_c = wxc_d[:, 0:1] * fp_c[:, :, :, 0:w_dim]
        for k in range(1, 2 * self.rx_c + 1):
            off = k * self.step_x
            out_c = out_c + wxc_d[:, k : k + 1] * fp_c[:, :, :, off : off + w_dim]

        # Stage 2: fine 1-px horizontal shift {-rx_f .. +rx_f}
        logits_xf = self.pred_xf(ctx).float()
        wxf = F.softmax(logits_xf, dim=1)
        wxf_d = wxf.to(feat.dtype)
        fp_f = F.pad(out_c, (self.rx_f, self.rx_f, 0, 0), mode="replicate")
        out_x = wxf_d[:, 0:1] * fp_f[:, :, :, 0:w_dim]
        for k in range(1, 2 * self.rx_f + 1):
            out_x = out_x + wxf_d[:, k : k + 1] * fp_f[:, :, :, k : k + w_dim]

        # Stage 3: fine 1-px vertical shift {-ry .. +ry}
        logits_y = self.pred_y(ctx).float()
        wy = F.softmax(logits_y, dim=1)
        wy_d = wy.to(feat.dtype)
        h_dim = out_x.shape[-2]
        fp_y = F.pad(out_x, (0, 0, self.ry, self.ry), mode="replicate")
        out = wy_d[:, 0:1] * fp_y[:, :, 0:h_dim, :]
        for m in range(1, 2 * self.ry + 1):
            out = out + wy_d[:, m : m + 1] * fp_y[:, :, m : m + h_dim, :]
        if not return_flow:
            return out
        kxc = (torch.arange(-self.rx_c, self.rx_c + 1, device=ctx.device, dtype=torch.float32) * float(self.step_x)).view(1, -1, 1, 1)
        kxf = torch.arange(-self.rx_f, self.rx_f + 1, device=ctx.device, dtype=torch.float32).view(1, -1, 1, 1)
        ky = torch.arange(-self.ry, self.ry + 1, device=ctx.device, dtype=torch.float32).view(1, -1, 1, 1)
        dx_mm = ((wxc * kxc).sum(dim=1) + (wxf * kxf).sum(dim=1)) / float(px_per_mm_x)
        dy_mm = (wy * ky).sum(dim=1) / float(px_per_mm_y)
        flow_mm = torch.stack([dx_mm, dy_mm], dim=1)
        return out, flow_mm, {"logits_xc": logits_xc, "logits_xf": logits_xf, "logits_y": logits_y}


class WaveParseLeadDecoderV4(nn.Module):
    """v0.3.0 Grid-Aligned Multi-Scale Transformer + ShiftAlignGate2D Decoder (100% clean-room MIT, ~72 MB fp16).

    Input:  (B, 6, 768, 1024) -> [R, G, B, baseline_prior, y_coord_norm, ref_grid_5mm_1mm]
            at 10.0 px/mm vertical (10.0 uV/px, ±3.84 mV) and 16.0 px/mm horizontal (L=1000 active = 62.5 mm).
    Design:
      - Pretrained ConvNeXt-Tiny backbone (strides 4/8/16/32) + lightweight stride-2 detail stem (NO raw stride-1 bypass!).
      - Global 2D Self-Attention at stride 32 + Horizontal Axial Self-Attention at stride 16 AND stride 8
        match the real paper grid in RGB against `ref_grid` across the full 64-mm strip.
      - Separable ShiftAlignGate2D at stride 4 (±1.25 mm X, ±0.8 mm Y) and stride 2 (±0.625 mm X, ±0.2 mm Y)
        delivers razor-sharp grid-aligned QRS peaks into canonical column x without any brittle STN flow loss.
      - Pure expected-value vertical heatmap readout (`y_exp`) + gap visibility logits.
    """

    def __init__(self, pretrained: bool = True, span_x_mm: float = 64.0, span_y_mm: float = 76.8) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.in_chans = 6

        weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        cn = tvm.convnext_tiny(weights=weights)
        old_conv = cn.features[0][0]
        new_conv = nn.Conv2d(
            6,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old_conv.weight)
            nn.init.normal_(new_conv.weight[:, 3:], std=0.02)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        cn.features[0][0] = new_conv

        self.stage4 = nn.Sequential(cn.features[0], cn.features[1])   # stride 4,  96 ch
        self.stage8 = nn.Sequential(cn.features[2], cn.features[3])   # stride 8,  192 ch
        self.stage16 = nn.Sequential(cn.features[4], cn.features[5])  # stride 16, 384 ch
        self.stage32 = nn.Sequential(cn.features[6], cn.features[7])  # stride 32, 768 ch

        # Lightweight stride-2 detail stem (32 ch) — NEVER bypasses raw stride-1 RGB directly to output!
        self.fine_s2 = nn.Sequential(
            _ConvBnSiLU(6, 24, k=3, s=2, p=1),
            _ConvBnSiLU(24, 32, k=3, s=1, p=1),
        )

        # Multi-scale grid-to-template attention: Global 2D @ s32 + Horizontal Axial @ s16 and s8
        self.proj32 = nn.Conv2d(768, 320, kernel_size=1, bias=False)
        self.pos32 = nn.Parameter(torch.zeros(1, 320, 24, 32))
        nn.init.trunc_normal_(self.pos32, std=0.02)
        self.global_tf32 = nn.Sequential(
            _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
        )
        self.horiz_tf16 = nn.Sequential(
            _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
        )
        self.horiz_tf8 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)

        self.up4 = _UpBlock(320, 384, 224)  # stride 16
        self.up3 = _UpBlock(224, 192, 128)  # stride 8

        # Grid-aligned feature shifting on stride 4 and stride 2 skips!
        self.align_s4 = ShiftAlignGate2D(ctx_ch=128, feat_ch=96, rx=5, ry=2)
        self.up2 = _UpBlock(128, 96, 64)    # stride 4
        self.align_s2 = ShiftAlignGate2D(ctx_ch=64, feat_ch=32, rx=5, ry=1)
        self.up1 = _UpBlock(64, 32, 48)     # stride 2

        # Clean upsample from aligned stride-2 (384x512) -> full 768x1024 (NO un-shifted stride-1 shortcut!)
        self.up0 = nn.Sequential(
            _ConvBnSiLU(48, 32, k=3, p=1),
            _ResConvBlock(32, 32),
        )
        self.heatmap_head = nn.Sequential(
            _ConvBnSiLU(32, 32, k=3, p=1),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.vis_head = nn.Sequential(
            nn.Conv1d(64, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h_in, w_in = x.shape[-2], x.shape[-1]
        s2 = self.fine_s2(x)
        s4 = self.stage4(x)
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)
        s32 = self.stage32(s16)

        b, _, h32, w32 = s32.shape
        g32 = self.proj32(s32)
        pos = self.pos32
        if pos.shape[-2:] != (h32, w32):
            pos = F.interpolate(pos, size=(h32, w32), mode="bilinear", align_corners=False)
        t32 = self.global_tf32((g32 + pos).flatten(2).transpose(1, 2))
        g32 = t32.transpose(1, 2).reshape(b, 320, h32, w32)

        _, _, h16, w16 = s16.shape
        t16 = self.horiz_tf16(s16.permute(0, 2, 3, 1).reshape(b * h16, w16, 384))
        g16 = t16.reshape(b, h16, w16, 384).permute(0, 3, 1, 2).contiguous()

        _, _, h8, w8 = s8.shape
        t8 = self.horiz_tf8(s8.permute(0, 2, 3, 1).reshape(b * h8, w8, 192))
        g8 = t8.reshape(b, h8, w8, 192).permute(0, 3, 1, 2).contiguous()

        d16 = self.up4(g32, g16)
        d8 = self.up3(d16, g8)

        s4_aligned = self.align_s4(d8, s4)
        d4 = self.up2(d8, s4_aligned)

        s2_aligned = self.align_s2(d4, s2)
        d2 = self.up1(d4, s2_aligned)

        d0 = self.up0(F.interpolate(d2, size=(h_in, w_in), mode="bilinear", align_corners=False))
        heatmap_logits = self.heatmap_head(d0)
        col_feat = torch.cat([d0.mean(dim=2), d0.amax(dim=2)], dim=1)
        vis_logits = self.vis_head(col_feat)
        return {
            "heatmap_logits": heatmap_logits,
            "visibility_logits": vis_logits,
        }


class WaveParseLeadDecoderConvNeXt(nn.Module):
    """v0.3.0 High-Resolution Decoupled ConvNeXt-Tiny Lead Decoder (100% clean-room MIT, ~70 MB fp16).

    Combines WaveParseLeadDecoderV2's proven aligned stride-1/2/4/8/16/32 + Global-2D/Axial-16 Transformer +
    dilated 1D QRS un-blunting head (`refine_1d`) with an ImageNet-1K pretrained ConvNeXt-Tiny backbone
    (7x7 depthwise kernels) at 1.56x finer vertical resolution (768 x 1024 = 10.0 uV/px, ±3.84 mV).

    Input:  (B, 5, 768, 1024) -> [R, G, B, baseline_prior, y_coord_norm]
    Output: heatmap_logits (B, 1, H, W), visibility_logits (B, 1, W), y_exp (B, W), y_refined (B, W)
    """

    def __init__(
        self,
        pretrained: bool = True,
        use_refine_1d: bool = True,
        in_chans: int = 5,
        use_feature_flow: bool = False,
        use_wide_gridlock: bool = False,
        use_shift_align: bool = False,
        span_x_mm: float = 64.0,
        span_y_mm: float = 76.8,
        max_flow_x_mm: float = 0.45,
        max_flow_y_mm: float = 0.30,
    ) -> None:
        super().__init__()
        self.use_refine_1d = bool(use_refine_1d)
        self.in_chans = int(in_chans)
        self.use_feature_flow = bool(use_feature_flow)
        self.use_wide_gridlock = bool(use_wide_gridlock or use_shift_align)
        self.use_shift_align = bool(use_shift_align)
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.max_flow_x_mm = float(max_flow_x_mm)
        self.max_flow_y_mm = float(max_flow_y_mm)
        # When use_feature_flow=True, channel 5 (ref_grid) goes into dedicated high-res `grid_stem`,
        # keeping the pretrained ConvNeXt backbone cleanly 5-ch (zero double-zero deadlock on warm-start!).
        # When use_wide_gridlock=True / use_shift_align=True, ALL 6 channels [RGB, prior, y_coord, ref_grid]
        # feed directly into ConvNeXt + multi-scale 2D attention (zero STN, zero raw stride-1 shortcut!).
        self.backbone_in_chans = 5 if (self.use_feature_flow and self.in_chans == 6) else self.in_chans

        weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        cn = tvm.convnext_tiny(weights=weights)
        old_conv = cn.features[0][0]
        new_conv = nn.Conv2d(
            self.backbone_in_chans,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old_conv.weight)
            if self.backbone_in_chans > 3:
                nn.init.normal_(new_conv.weight[:, 3:], std=0.02)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        cn.features[0][0] = new_conv

        if self.use_shift_align:
            # Zero unshifted stride-1 raw-RGB bypass! High-res stride-2 detail (384x512 = 8 px/mm X, 5 px/mm Y)
            # is shifted by CascadedShiftAlign2D (±1.75 mm X, ±0.60 mm Y) controlled by the 2D Transformer!
            self.fine_s1 = None
            self.fine_s2 = nn.Sequential(
                _ConvBnSiLU(self.backbone_in_chans, 32, k=3, s=2, p=1),
                _ConvBnSiLU(32, 48, k=3, s=1, p=1),
            )
        elif self.use_wide_gridlock:
            # Wide horizontal receptive fields (±8 px = ±0.50 mm at stride 1; ±12 px = ±0.75 mm at stride 2)
            # eliminate the narrow 3x3 stride-1 raw-RGB trap so the decoder directly locks ink onto ref_grid!
            self.fine_s1 = nn.Sequential(
                _ConvBnSiLU(self.backbone_in_chans, 24, k=3, p=1),
                nn.Conv2d(24, 24, kernel_size=(5, 17), padding=(2, 8), groups=24, bias=False),
                nn.BatchNorm2d(24),
                nn.SiLU(inplace=True),
                _ConvBnSiLU(24, 24, k=1, p=0),
            )
            self.fine_s2 = nn.Sequential(
                _ConvBnSiLU(24, 48, k=3, s=2, p=1),
                nn.Conv2d(48, 48, kernel_size=(7, 13), padding=(3, 6), groups=48, bias=False),
                nn.BatchNorm2d(48),
                nn.SiLU(inplace=True),
                _ConvBnSiLU(48, 48, k=1, p=0),
            )
        else:
            self.fine_s1 = nn.Sequential(
                _ConvBnSiLU(self.backbone_in_chans, 24, k=3, p=1),
                _ConvBnSiLU(24, 24, k=3, p=1),
            )
            self.fine_s2 = nn.Sequential(
                _ConvBnSiLU(24, 48, k=3, s=2, p=1),
                _ConvBnSiLU(48, 48, k=3, s=1, p=1),
            )
        self.stage4 = nn.Sequential(cn.features[0], cn.features[1])   # stride 4,  96 ch
        self.stage8 = nn.Sequential(cn.features[2], cn.features[3])   # stride 8,  192 ch
        self.stage16 = nn.Sequential(cn.features[4], cn.features[5])  # stride 16, 384 ch
        self.stage32 = nn.Sequential(cn.features[6], cn.features[7])  # stride 32, 768 ch

        self.proj32 = nn.Conv2d(768, 320, kernel_size=1, bias=False)
        self.pos32 = nn.Parameter(torch.zeros(1, 320, 24, 32))
        nn.init.trunc_normal_(self.pos32, std=0.02)
        self.global_tf32 = nn.Sequential(
            _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
        )
        self.horiz_tf16 = nn.Sequential(
            _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
        )
        if self.use_shift_align:
            # Vertical axial attention at stride 16 completes full 2D factorized grid-vs-template attention!
            self.vert_tf16 = _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0)
        if self.use_wide_gridlock:
            self.horiz_tf8 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)

        self.up4 = _UpBlock(320, 384, 224)  # stride 16
        self.up3 = _UpBlock(224, 192, 128)  # stride 8
        if self.use_feature_flow:
            # Dedicated full-resolution [RGB, ref_grid] Vernier comparison stem + stride-8 horizontal attention:
            # compares observed 1-mm & 5-mm paper grid directly against canonical ref_grid without zero-init deadlock!
            self.grid_stem = nn.Sequential(
                _ConvBnSiLU(4, 24, k=5, s=2, p=2),    # stride 2 (384x512, 8 px/mm X)
                _ConvBnSiLU(24, 24, k=3, s=1, p=1),
                _ConvBnSiLU(24, 48, k=3, s=2, p=1),   # stride 4 (192x256)
                _ConvBnSiLU(48, 48, k=3, s=1, p=1),
                _ConvBnSiLU(48, 96, k=3, s=2, p=1),   # stride 8 (96x128)
                _ConvBnSiLU(96, 96, k=3, s=1, p=1),
            )
            self.flow_horiz_tf = _TransformerBlock1D(96, num_heads=4, mlp_ratio=2.0)
            self.flow_head = nn.Sequential(
                _ConvBnSiLU(128 + 96, 96, k=3, p=1),
                _ConvBnSiLU(96, 48, k=3, p=1),
                nn.Conv2d(48, 2, kernel_size=3, padding=1),
            )
            nn.init.zeros_(self.flow_head[-1].weight)
            nn.init.zeros_(self.flow_head[-1].bias)
        if self.use_shift_align:
            # Feed BOTH global 2D-Transformer context AND high-res [RGB, ref_grid] features into align_s4 & align_s2!
            self.align_s4 = ShiftAlignGate2D(ctx_ch=128 + 96, feat_ch=96, rx=7, ry=2)
            self.up2 = _UpBlock(128, 96, 64)    # stride 4
            self.align_s2 = CascadedShiftAlign2D(ctx_ch=64 + 48, feat_ch=48, rx_c=4, step_x=3, rx_f=2, ry=3)
            self.up1 = _UpBlock(64, 48, 48)     # stride 2
            self.up0 = nn.Sequential(
                _ConvBnSiLU(48, 32, k=3, p=1),
                _ResConvBlock(32, 32),
            )
        else:
            self.up2 = _UpBlock(128, 96, 64)    # stride 4
            self.up1 = _UpBlock(64, 48, 48)     # stride 2
            self.up0 = _UpBlock(48, 24, 32)     # stride 1 (768 x 1024!)

        self.heatmap_head = nn.Sequential(
            _ConvBnSiLU(32, 32, k=3, p=1),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.vis_head = nn.Sequential(
            nn.Conv1d(64, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        if self.use_refine_1d:
            self.refine_1d_in = nn.Sequential(
                nn.Conv1d(36, 64, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(64),
                nn.SiLU(inplace=True),
            )
            self.refine_1d_blocks = nn.Sequential(
                _ResBlock1D(64, dilation=1),
                _ResBlock1D(64, dilation=2),
                _ResBlock1D(64, dilation=4),
                _ResBlock1D(64, dilation=8),
            )
            self.refine_1d_out = nn.Conv1d(64, 1, kernel_size=1)
            nn.init.zeros_(self.refine_1d_out.weight)
            nn.init.zeros_(self.refine_1d_out.bias)

    def refine_from_features(
        self,
        d0: torch.Tensor,
        heatmap_logits: torch.Tensor,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, h, _ = heatmap_logits.shape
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
        y_var = (prob * ((y_grid - y_exp.unsqueeze(1)) ** 2)).sum(dim=1)
        y_std = torch.sqrt(y_var.clamp_min(1e-4))
        if not self.use_refine_1d:
            return y_exp, y_exp
        f_att = (d0.float() * prob.unsqueeze(1)).sum(dim=2)
        y_norm = (y_exp - (h / 2.0)) / (h / 2.0)
        std_norm = (y_std / 48.0).clamp(0.0, 4.0)
        dy_prev = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (1, 0)) / 24.0
        dy_next = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (0, 1)) / 24.0
        feat_1d = torch.cat(
            [y_norm.unsqueeze(1), std_norm.unsqueeze(1), dy_prev.unsqueeze(1), dy_next.unsqueeze(1), f_att],
            dim=1,
        )
        delta_y = 18.0 * torch.tanh(self.refine_1d_out(self.refine_1d_blocks(self.refine_1d_in(feat_1d))).squeeze(1))
        y_ref = (y_exp + delta_y).clamp(0.0, float(h - 1))
        return y_exp, y_ref

    def forward(
        self,
        x: torch.Tensor,
        *,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_in, w_in = x.shape[-2], x.shape[-1]
        x_bb = x[:, : self.backbone_in_chans]
        if self.use_shift_align:
            s1 = None
            s2 = self.fine_s2(x_bb)
        else:
            s1 = self.fine_s1(x_bb)
            s2 = self.fine_s2(s1)
        s4 = self.stage4(x_bb)
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)
        s32 = self.stage32(s16)

        b, _, h32, w32 = s32.shape
        g32 = self.proj32(s32)
        pos = self.pos32
        if pos.shape[-2:] != (h32, w32):
            pos = F.interpolate(pos, size=(h32, w32), mode="bilinear", align_corners=False)
        t32 = self.global_tf32((g32 + pos).flatten(2).transpose(1, 2))
        g32 = t32.transpose(1, 2).reshape(b, 320, h32, w32)

        _, _, h16, w16 = s16.shape
        t16 = self.horiz_tf16(s16.permute(0, 2, 3, 1).reshape(b * h16, w16, 384))
        g16 = t16.reshape(b, h16, w16, 384).permute(0, 3, 1, 2).contiguous()
        if self.use_shift_align:
            tv16 = self.vert_tf16(g16.permute(0, 3, 2, 1).reshape(b * w16, h16, 384))
            g16 = tv16.reshape(b, w16, h16, 384).permute(0, 3, 2, 1).contiguous()

        d = self.up4(g32, g16)
        if self.use_wide_gridlock:
            _, _, h8, w8 = s8.shape
            t8 = self.horiz_tf8(s8.permute(0, 2, 3, 1).reshape(b * h8, w8, 192))
            g8 = t8.reshape(b, h8, w8, 192).permute(0, 3, 1, 2).contiguous()
            d = self.up3(d, g8)
        else:
            d = self.up3(d, s8)
        flow_mm: torch.Tensor | None = None
        if self.use_feature_flow:
            ref_ch = x[:, 5:6] if x.shape[1] >= 6 else torch.zeros_like(x[:, 0:1])
            gf = self.grid_stem(torch.cat([x[:, :3], ref_ch], dim=1))
            _, _, hf, wf = gf.shape
            gf_t = self.flow_horiz_tf(gf.permute(0, 2, 3, 1).reshape(b * hf, wf, 96))
            gf = gf_t.reshape(b, hf, wf, 96).permute(0, 3, 1, 2).contiguous()
            if gf.shape[-2:] != d.shape[-2:]:
                gf = F.interpolate(gf, size=d.shape[-2:], mode="bilinear", align_corners=False)
            raw_flow = self.flow_head(torch.cat([d, gf], dim=1)).float()
            flow_mm = torch.stack(
                [self.max_flow_x_mm * torch.tanh(raw_flow[:, 0]), self.max_flow_y_mm * torch.tanh(raw_flow[:, 1])],
                dim=1,
            )
            s4 = MicroGridSTN.warp_rgb_with_flow_mm(s4, flow_mm, span_x_mm=self.span_x_mm, span_y_mm=self.span_y_mm).to(d.dtype)
            s2 = MicroGridSTN.warp_rgb_with_flow_mm(s2, flow_mm, span_x_mm=self.span_x_mm, span_y_mm=self.span_y_mm).to(d.dtype)
            if s1 is not None:
                s1 = MicroGridSTN.warp_rgb_with_flow_mm(s1, flow_mm, span_x_mm=self.span_x_mm, span_y_mm=self.span_y_mm).to(d.dtype)
        flow_s4_mm: torch.Tensor | None = None
        shift_logits_s4: dict[str, torch.Tensor] | None = None
        shift_logits_s2: dict[str, torch.Tensor] | None = None
        if self.use_shift_align:
            px_s4_x = float(s4.shape[-1]) / self.span_x_mm
            px_s4_y = float(s4.shape[-2]) / self.span_y_mm
            d_s4_ctx = torch.cat([F.interpolate(d, size=s4.shape[-2:], mode="bilinear", align_corners=False), s4], dim=1)
            s4_a, flow_s4_mm, shift_logits_s4 = self.align_s4(
                d_s4_ctx, s4, return_flow=True, px_per_mm_x=px_s4_x, px_per_mm_y=px_s4_y
            )
            d = self.up2(d, s4_a)
            px_s2_x = float(s2.shape[-1]) / self.span_x_mm
            px_s2_y = float(s2.shape[-2]) / self.span_y_mm
            d_s2_ctx = torch.cat([F.interpolate(d, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1)
            s2_a, flow_mm, shift_logits_s2 = self.align_s2(
                d_s2_ctx, s2, return_flow=True, px_per_mm_x=px_s2_x, px_per_mm_y=px_s2_y
            )
            d = self.up1(d, s2_a)
            d0 = self.up0(F.interpolate(d, size=(h_in, w_in), mode="bilinear", align_corners=False))
        else:
            d = self.up2(d, s4)
            d = self.up1(d, s2)
            d0 = self.up0(d, s1)

        heatmap_logits = self.heatmap_head(d0)
        col_feat = torch.cat([d0.mean(dim=2), d0.amax(dim=2)], dim=1)
        vis_logits = self.vis_head(col_feat)
        out: dict[str, torch.Tensor] = {"heatmap_logits": heatmap_logits, "visibility_logits": vis_logits}
        if flow_mm is not None:
            out["flow_mm"] = flow_mm
        if flow_s4_mm is not None:
            out["flow_s4_mm"] = flow_s4_mm
        if shift_logits_s4 is not None:
            out["shift_logits_s4"] = shift_logits_s4
        if shift_logits_s2 is not None:
            out["shift_logits_s2"] = shift_logits_s2
        if self.use_refine_1d:
            y_exp, y_ref = self.refine_from_features(
                d0,
                heatmap_logits,
                y_min_ok=y_min_ok,
                y_max_ok=y_max_ok,
                hm_mask=hm_mask,
            )
            out["y_exp"] = y_exp
            out["y_refined"] = y_ref
        return out


class WaveParseCostVolumeGridAligner(nn.Module):
    """100% Clean-Room MIT Windowed-NCC Cost-Volume Grid-to-Template Unwarper (~1.4M params, ~2.8 MB fp16).

    Computes multi-scale **Windowed Local Normalized Cross-Correlation (NCC)** between:
      - Fixed canonical vertical & horizontal gridline templates `ref_x_c`, `ref_y_c` (extracted directly from
        `ref_grid`, zero-mean spatially normalized — ZERO random-CNN saddle point!)
      - Multi-channel observed paper-grid responses `[4 deterministic chromatic/luminance channels + 8 learned
        CNN grid-extractor channels]` (suppresses black ECG ink/text, connects faint dotted GE grid dots!).
    Integrating `ref(x) * g(x + d)` over a 1-box (5 mm) local window via `F.avg_pool2d` gives EVERY pixel
    in the crop a razor-sharp correlation peak at `d = +dx_px` from Step 0!

    Sign convention (matching `synth_data.py` & `pipeline.py`):
      `img_warped[y, x] = img_ideal[y - dy_px, x - dx_px]`
      -> `ncc_x[d]` correlates `ref_x[x]` with `g_x[x + d]` -> peak at `d = +dx_px`!
      -> unwarping uses `map_x = x + dx_mm * px_per_mm_x`, `map_y = y + dy_mm * px_per_mm_y`!

    Input:  (B, 4, H, W) = [R, G, B, ref_grid_canonical] (default H=384, W=512 -> 64.0 x 76.8 mm)
    Output: dict with `flow_mm` (B, 2, H/2, W/2), `logits_x2`, `logits_y2`, `has_grid_logit` (B,).
    """

    def __init__(
        self,
        span_x_mm: float = 64.0,
        span_y_mm: float = 76.8,
        rx4: int = 5,
        ry4: int = 3,
        rx2: int = 7,
        ry2: int = 3,
    ) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.rx4 = int(rx4)
        self.ry4 = int(ry4)
        self.rx2 = int(rx2)
        self.ry2 = int(ry2)

        # Lightweight RGB grid-extractor CNN -> learns to erase black ECG ink & boost faint/dotted/gray grids!
        self.img_s2 = nn.Sequential(
            _ConvBnSiLU(7, 32, k=3, s=2, p=1),
            _ResConvBlock(32, 48),
            _ConvBnSiLU(48, 48, k=3, s=1, p=1),
        )
        self.img_s4 = nn.Sequential(
            _ConvBnSiLU(48, 64, k=3, s=2, p=1),
            _ResConvBlock(64, 64),
        )

        # Learned grid-line channels (8 vertical-line channels + 8 horizontal-line channels at each scale)
        self.grid_x2_head = nn.Conv2d(48, 8, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_y2_head = nn.Conv2d(48, 8, kernel_size=(1, 7), padding=(0, 3), bias=True)
        self.grid_x4_head = nn.Conv2d(64, 8, kernel_size=(5, 1), padding=(2, 0), bias=True)
        self.grid_y4_head = nn.Conv2d(64, 8, kernel_size=(1, 5), padding=(0, 2), bias=True)

        # Total NCC channels = 12 (4 deterministic + 8 learned) per lag, projected down via 1x1 convs!
        n_lag_x4 = 2 * self.rx4 + 1
        n_lag_y4 = 2 * self.ry4 + 1
        n_lag_x2 = 2 * self.rx2 + 1
        n_lag_y2 = 2 * self.ry2 + 1
        self.n_gch = 12

        self.proj_ncc_x4 = _ConvBnSiLU(self.n_gch * n_lag_x4, 64, k=1, s=1, p=0)
        self.proj_ncc_y4 = _ConvBnSiLU(self.n_gch * n_lag_y4, 48, k=1, s=1, p=0)
        self.fuse_s4 = nn.Sequential(
            _ConvBnSiLU(64 + 48 + 64, 128, k=3, s=1, p=1),
            _ResConvBlock(128, 128),
        )
        self.horiz_tf4 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)
        self.vert_tf4 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)

        self.proj_ncc_x2 = _ConvBnSiLU(self.n_gch * n_lag_x2, 64, k=1, s=1, p=0)
        self.proj_ncc_y2 = _ConvBnSiLU(self.n_gch * n_lag_y2, 48, k=1, s=1, p=0)
        self.fuse_s2 = nn.Sequential(
            _ConvBnSiLU(128 + 64 + 48 + 48, 96, k=3, s=1, p=1),
            _ResConvBlock(96, 96),
            nn.Conv2d(96, 96, kernel_size=(9, 3), padding=(4, 1), groups=96, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            _ConvBnSiLU(96, 64, k=3, s=1, p=1),
            _ResConvBlock(64, 64),
        )
        self.head_x2 = nn.Conv2d(64, n_lag_x2, kernel_size=1)
        self.head_y2 = nn.Conv2d(64, n_lag_y2, kernel_size=1)
        self.head_res = nn.Conv2d(64, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_res.weight)
        nn.init.zeros_(self.head_res.bias)

        self.has_grid_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _spatial_zscore(t: torch.Tensor) -> torch.Tensor:
        t32 = t.float()
        mu = t32.mean(dim=(2, 3), keepdim=True)
        c = t32 - mu
        rms = torch.sqrt((c * c).mean(dim=(2, 3), keepdim=True).clamp_min(1e-5))
        return c / rms

    @staticmethod
    def _windowed_ncc_1d_x(ref_x: torch.Tensor, g_x: torch.Tensor, radius: int, win_hw: tuple[int, int]) -> torch.Tensor:
        """Compute local 1-box-integrated NCC(ref_x(x), g_x(x + d)) for d in [-radius..+radius].

        ref_x: (B, 1, H, W) spatially z-scored canonical vertical gridline signal
        g_x:   (B, C, H, W) spatially z-scored observed vertical gridline channels
        returns (B, C * (2*radius+1), H, W)
        """
        w = g_x.shape[-1]
        pad = F.pad(g_x, (radius, radius, 0, 0), mode="replicate")
        kh, kw = win_hw
        ph, pw = kh // 2, kw // 2
        vols = []
        for k in range(2 * radius + 1):
            prod = ref_x * pad[:, :, :, k : k + w]
            vols.append(F.avg_pool2d(prod, kernel_size=(kh, kw), stride=1, padding=(ph, pw)))
        return torch.cat(vols, dim=1)

    @staticmethod
    def _windowed_ncc_1d_y(ref_y: torch.Tensor, g_y: torch.Tensor, radius: int, win_hw: tuple[int, int]) -> torch.Tensor:
        h = g_y.shape[-2]
        pad = F.pad(g_y, (0, 0, radius, radius), mode="replicate")
        kh, kw = win_hw
        ph, pw = kh // 2, kw // 2
        vols = []
        for m in range(2 * radius + 1):
            prod = ref_y * pad[:, :, m : m + h, :]
            vols.append(F.avg_pool2d(prod, kernel_size=(kh, kw), stride=1, padding=(ph, pw)))
        return torch.cat(vols, dim=1)

    @staticmethod
    def _fixed_grid_channels(rgb: torch.Tensor) -> torch.Tensor:
        """4 deterministic zero-training grid-response channels: [pink, blue, green, non-ink-dark]."""
        r, g, b = rgb[:, 0:1].float(), rgb[:, 1:2].float(), rgb[:, 2:3].float()
        pink = F.relu(r - 0.5 * (g + b))
        blue = F.relu(b - 0.5 * (r + g))
        green = F.relu(g - 0.5 * (r + b))
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bg_l = F.avg_pool2d(lum, kernel_size=25, stride=1, padding=12)
        dark = F.relu(bg_l - lum)
        # Suppress thick black ECG ink (> 0.28 luminance drop) so dark channel isolates gray paper gridlines!
        dark_grid = dark * (dark < 0.28).float()
        return torch.cat([pink, blue, green, dark_grid], dim=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb = x[:, :3]
        ref = x[:, 3:4].float()
        det_g = self._fixed_grid_channels(rgb)  # (B, 4, H, W)
        img_in = torch.cat([rgb, det_g.to(rgb.dtype)], dim=1)  # (B, 7, H, W)

        f_i2 = self.img_s2(img_in)  # (B, 48, H/2, W/2) = 192x256 (4 px/mm X, 2.5 px/mm Y)
        f_i4 = self.img_s4(f_i2)    # (B, 64, H/4, W/4) = 96x128  (2 px/mm X, 1.25 px/mm Y)

        # Downsample fixed channels & separate vertical/horizontal canonical ref_grid signals cleanly!
        det_s2 = F.avg_pool2d(det_g, kernel_size=2, stride=2)
        det_s4 = F.avg_pool2d(det_s2, kernel_size=2, stride=2)
        ref_s2 = F.avg_pool2d(ref, kernel_size=2, stride=2)
        ref_s4 = F.avg_pool2d(ref_s2, kernel_size=2, stride=2)
        # Pure 1D vertical-line template (mean over Y) and horizontal-line template (mean over X), spatially z-scored!
        ref_x2 = self._spatial_zscore(ref_s2.mean(dim=2, keepdim=True).expand_as(ref_s2))
        ref_y2 = self._spatial_zscore(ref_s2.mean(dim=3, keepdim=True).expand_as(ref_s2))
        ref_x4 = self._spatial_zscore(ref_s4.mean(dim=2, keepdim=True).expand_as(ref_s4))
        ref_y4 = self._spatial_zscore(ref_s4.mean(dim=3, keepdim=True).expand_as(ref_s4))

        # Scale 4 (96x128): 1-box horizontal window = 11 px (5.5 mm), vertical window = 15 px (12 mm)!
        gx4 = self._spatial_zscore(torch.cat([det_s4, self.grid_x4_head(f_i4).float()], dim=1))
        gy4 = self._spatial_zscore(torch.cat([det_s4, self.grid_y4_head(f_i4).float()], dim=1))
        ncc_x4 = self._windowed_ncc_1d_x(ref_x4, gx4, self.rx4, win_hw=(15, 11))
        ncc_y4 = self._windowed_ncc_1d_y(ref_y4, gy4, self.ry4, win_hw=(9, 19))
        d4 = self.fuse_s4(
            torch.cat([self.proj_ncc_x4(ncc_x4.to(f_i4.dtype)), self.proj_ncc_y4(ncc_y4.to(f_i4.dtype)), f_i4], dim=1)
        )

        bs, ch4, h4, w4 = d4.shape
        t_h = self.horiz_tf4(d4.permute(0, 2, 3, 1).reshape(bs * h4, w4, ch4))
        d4 = t_h.reshape(bs, h4, w4, ch4).permute(0, 3, 1, 2).contiguous()
        t_v = self.vert_tf4(d4.permute(0, 3, 2, 1).reshape(bs * w4, h4, ch4))
        d4 = t_v.reshape(bs, w4, h4, ch4).permute(0, 3, 2, 1).contiguous()

        has_grid_logit = self.has_grid_head(d4.float().mean(dim=(2, 3))).squeeze(-1)

        # Scale 2 (192x256): 1-box horizontal window = 21 px (5.25 mm), vertical window = 25 px (10 mm)!
        gx2 = self._spatial_zscore(torch.cat([det_s2, self.grid_x2_head(f_i2).float()], dim=1))
        gy2 = self._spatial_zscore(torch.cat([det_s2, self.grid_y2_head(f_i2).float()], dim=1))
        ncc_x2 = self._windowed_ncc_1d_x(ref_x2, gx2, self.rx2, win_hw=(25, 21))
        ncc_y2 = self._windowed_ncc_1d_y(ref_y2, gy2, self.ry2, win_hw=(15, 31))
        d4_up = F.interpolate(d4, size=f_i2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.fuse_s2(
            torch.cat([d4_up, self.proj_ncc_x2(ncc_x2.to(f_i2.dtype)), self.proj_ncc_y2(ncc_y2.to(f_i2.dtype)), f_i2], dim=1)
        )

        logits_x2 = self.head_x2(d2).float()
        logits_y2 = self.head_y2(d2).float()
        res_mm = 0.25 * torch.tanh(self.head_res(d2).float())

        px2_x = float(d2.shape[-1]) / self.span_x_mm
        px2_y = float(d2.shape[-2]) / self.span_y_mm
        kx = torch.arange(-self.rx2, self.rx2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        ky = torch.arange(-self.ry2, self.ry2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        dx_mm = (F.softmax(logits_x2, dim=1) * kx).sum(dim=1) / px2_x + res_mm[:, 0]
        dy_mm = (F.softmax(logits_y2, dim=1) * ky).sum(dim=1) / px2_y + res_mm[:, 1]
        flow_mm = torch.stack([dx_mm, dy_mm], dim=1)
        return {
            "flow_mm": flow_mm,
            "logits_x2": logits_x2,
            "logits_y2": logits_y2,
            "has_grid_logit": has_grid_logit,
        }


class WaveParseCostVolumeGridAlignerV3(nn.Module):
    """100% Clean-Room MIT Full-Res 12 px/mm Dual-Scale (5-mm + 1-mm Vernier) Windowed-NCC Aligner (~1.9M / 3.8 MB fp16).

    Solves v2's 0.25-mm sub-bin damping on faint dotted GE flatbeds by operating at full 384x768 (12.0 px/mm X,
    4.8 px/mm Y — matching CropPhaseAlignNet v2-vernier!) with THREE explicit Windowed-NCC scales:
      - Coarse s4 (96x192,  3.0 px/mm X, 1.2 px/mm Y): 5-mm NCC over rx4=6 (±2.00 mm), ry4=2 (±1.67 mm)
      - Mid    s2 (192x384, 6.0 px/mm X, 2.4 px/mm Y): 5-mm+1-mm NCC over rx2=9 (±1.50 mm), ry2=3 (±1.25 mm)
      - Fine   s1 (384x768, 12.0 px/mm X, 4.8 px/mm Y): sharp 0.0833-mm/bin Vernier NCC over rx1=6 (±0.50 mm)
        separately correlating BOTH 5-mm major AND 1-mm minor canonical templates against full-res RGB & learned
        grid channels (zero aliasing of faint 1-mm GE dots!).

    Input:  (B, 5, 384, 768) = [R, G, B, ref_5mm, ref_1mm] (backward-compatible 4-ch input also supported)
    Output: dict with `flow_mm` (B, 2, 192, 384), `logits_x2`, `logits_y2`, `logits_x1_res`, `has_grid_logit`.
    """

    def __init__(
        self,
        span_x_mm: float = 64.0,
        span_y_mm: float = 80.0,
        rx4: int = 6,
        ry4: int = 2,
        rx2: int = 9,
        ry2: int = 3,
        rx1: int = 6,
    ) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.rx4 = int(rx4)
        self.ry4 = int(ry4)
        self.rx2 = int(rx2)
        self.ry2 = int(ry2)
        self.rx1 = int(rx1)

        # Full-resolution stride-1 stem (12 px/mm X -> preserves 1-mm dotted GE minor dots cleanly!)
        self.img_s1 = nn.Sequential(
            _ConvBnSiLU(7, 24, k=3, s=1, p=1),
            _ConvBnSiLU(24, 24, k=3, s=1, p=1),
        )
        self.img_s2 = nn.Sequential(
            _ConvBnSiLU(24, 48, k=3, s=2, p=1),
            _ResConvBlock(48, 48),
        )
        self.img_s4 = nn.Sequential(
            _ConvBnSiLU(48, 64, k=3, s=2, p=1),
            _ResConvBlock(64, 64),
        )

        # Learned grid extractors at s1 (4 ch), s2 (8 ch), s4 (8 ch)
        self.grid_x1_head = nn.Conv2d(24, 4, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_x2_head = nn.Conv2d(48, 8, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_y2_head = nn.Conv2d(48, 8, kernel_size=(1, 7), padding=(0, 3), bias=True)
        self.grid_x4_head = nn.Conv2d(64, 8, kernel_size=(5, 1), padding=(2, 0), bias=True)
        self.grid_y4_head = nn.Conv2d(64, 8, kernel_size=(1, 5), padding=(0, 2), bias=True)

        n_x4, n_y4 = 2 * self.rx4 + 1, 2 * self.ry4 + 1
        n_x2, n_y2 = 2 * self.rx2 + 1, 2 * self.ry2 + 1
        n_x1 = 2 * self.rx1 + 1

        # s4 NCC: 12 ch (4 det + 8 learned) x (n_x4, n_y4)
        self.proj_ncc_x4 = _ConvBnSiLU(12 * n_x4, 64, k=1, s=1, p=0)
        self.proj_ncc_y4 = _ConvBnSiLU(12 * n_y4, 48, k=1, s=1, p=0)
        self.fuse_s4 = nn.Sequential(
            _ConvBnSiLU(64 + 48 + 64, 128, k=3, s=1, p=1),
            _ResConvBlock(128, 128),
        )
        self.horiz_tf4 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)
        self.vert_tf4 = _TransformerBlock1D(128, num_heads=4, mlp_ratio=2.0)

        # s2 NCC: 12 ch x n_x2 + 12 ch x n_y2, PLUS stride-1 Vernier NCC (8 ch x n_x1 for 5mm + 8 ch x n_x1 for 1mm -> pooled 2x to s2!)
        self.proj_ncc_x2 = _ConvBnSiLU(12 * n_x2, 64, k=1, s=1, p=0)
        self.proj_ncc_y2 = _ConvBnSiLU(12 * n_y2, 48, k=1, s=1, p=0)
        self.proj_ncc_v1 = _ConvBnSiLU(8 * n_x1 * 2, 64, k=1, s=1, p=0)

        self.fuse_s2 = nn.Sequential(
            _ConvBnSiLU(128 + 64 + 48 + 64 + 48, 112, k=3, s=1, p=1),
            _ResConvBlock(112, 112),
            nn.Conv2d(112, 112, kernel_size=(9, 3), padding=(4, 1), groups=112, bias=False),
            nn.BatchNorm2d(112),
            nn.SiLU(inplace=True),
            _ConvBnSiLU(112, 64, k=3, s=1, p=1),
            _ResConvBlock(64, 64),
        )
        self.head_x2 = nn.Conv2d(64, n_x2, kernel_size=1)
        self.head_y2 = nn.Conv2d(64, n_y2, kernel_size=1)
        # Fine Vernier refinement head: 0.0833-mm discrete distribution over ±0.50 mm + tiny ±0.08 mm continuous sub-pixel residual!
        self.head_x1_fine = nn.Conv2d(64, n_x1, kernel_size=1)
        self.head_res = nn.Conv2d(64, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_res.weight)
        nn.init.zeros_(self.head_res.bias)

        self.has_grid_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb = x[:, :3]
        ref5 = x[:, 3:4].float()
        ref1 = x[:, 4:5].float() if x.shape[1] >= 5 else ref5
        det_g = WaveParseCostVolumeGridAligner._fixed_grid_channels(rgb)  # (B, 4, H, W)
        img_in = torch.cat([rgb, det_g.to(rgb.dtype)], dim=1)

        f_i1 = self.img_s1(img_in)  # (B, 24, H, W)     = 384x768 (12 px/mm X)
        f_i2 = self.img_s2(f_i1)    # (B, 48, H/2, W/2) = 192x384 ( 6 px/mm X)
        f_i4 = self.img_s4(f_i2)    # (B, 64, H/4, W/4) =  96x192 ( 3 px/mm X)

        det_s2 = F.avg_pool2d(det_g, kernel_size=2, stride=2)
        det_s4 = F.avg_pool2d(det_s2, kernel_size=2, stride=2)
        ref5_s2 = F.avg_pool2d(ref5, kernel_size=2, stride=2)
        ref5_s4 = F.avg_pool2d(ref5_s2, kernel_size=2, stride=2)

        zsc = WaveParseCostVolumeGridAligner._spatial_zscore
        ncc_x = WaveParseCostVolumeGridAligner._windowed_ncc_1d_x
        ncc_y = WaveParseCostVolumeGridAligner._windowed_ncc_1d_y

        # Scale 4 (96x192, 3 px/mm X, 1.2 px/mm Y): 1-box = 15 px X, 15 px Y
        ref_x4 = zsc(ref5_s4.mean(dim=2, keepdim=True).expand_as(ref5_s4))
        ref_y4 = zsc(ref5_s4.mean(dim=3, keepdim=True).expand_as(ref5_s4))
        gx4 = zsc(torch.cat([det_s4, self.grid_x4_head(f_i4).float()], dim=1))
        gy4 = zsc(torch.cat([det_s4, self.grid_y4_head(f_i4).float()], dim=1))
        cx4 = ncc_x(ref_x4, gx4, self.rx4, win_hw=(15, 15))
        cy4 = ncc_y(ref_y4, gy4, self.ry4, win_hw=(9, 25))
        d4 = self.fuse_s4(torch.cat([self.proj_ncc_x4(cx4.to(f_i4.dtype)), self.proj_ncc_y4(cy4.to(f_i4.dtype)), f_i4], dim=1))

        bs, ch4, h4, w4 = d4.shape
        t_h = self.horiz_tf4(d4.permute(0, 2, 3, 1).reshape(bs * h4, w4, ch4))
        d4 = t_h.reshape(bs, h4, w4, ch4).permute(0, 3, 1, 2).contiguous()
        t_v = self.vert_tf4(d4.permute(0, 3, 2, 1).reshape(bs * w4, h4, ch4))
        d4 = t_v.reshape(bs, w4, h4, ch4).permute(0, 3, 2, 1).contiguous()
        has_grid_logit = self.has_grid_head(d4.float().mean(dim=(2, 3))).squeeze(-1)

        # Scale 2 (192x384, 6 px/mm X, 2.4 px/mm Y): 1-box = 31 px X, 25 px Y
        ref_x2 = zsc(ref5_s2.mean(dim=2, keepdim=True).expand_as(ref5_s2))
        ref_y2 = zsc(ref5_s2.mean(dim=3, keepdim=True).expand_as(ref5_s2))
        gx2 = zsc(torch.cat([det_s2, self.grid_x2_head(f_i2).float()], dim=1))
        gy2 = zsc(torch.cat([det_s2, self.grid_y2_head(f_i2).float()], dim=1))
        cx2 = ncc_x(ref_x2, gx2, self.rx2, win_hw=(25, 31))
        cy2 = ncc_y(ref_y2, gy2, self.ry2, win_hw=(15, 41))

        # Scale 1 (384x768, FULL 12.0 px/mm X -> 0.0833 mm/bin!!): BOTH 5-mm AND pure 1-mm Vernier NCC, then pool 2x -> s2!
        gx1 = zsc(torch.cat([det_g, self.grid_x1_head(f_i1).float()], dim=1))
        ref5_x1 = zsc(ref5.mean(dim=2, keepdim=True).expand_as(ref5))
        ref1_x1 = zsc(ref1.mean(dim=2, keepdim=True).expand_as(ref1))
        # Narrow 2.6-mm horizontal window on 1-mm Vernier (31 px @ 12 px/mm) preserves sharp Z-fold creases!
        cx1_5 = F.avg_pool2d(ncc_x(ref5_x1, gx1, self.rx1, win_hw=(31, 31)), kernel_size=2, stride=2)
        cx1_1 = F.avg_pool2d(ncc_x(ref1_x1, gx1, self.rx1, win_hw=(31, 15)), kernel_size=2, stride=2)
        v1_feat = self.proj_ncc_v1(torch.cat([cx1_5, cx1_1], dim=1).to(f_i2.dtype))

        d4_up = F.interpolate(d4, size=f_i2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.fuse_s2(
            torch.cat([d4_up, self.proj_ncc_x2(cx2.to(f_i2.dtype)), self.proj_ncc_y2(cy2.to(f_i2.dtype)), v1_feat, f_i2], dim=1)
        )

        logits_x2 = self.head_x2(d2).float()
        logits_y2 = self.head_y2(d2).float()
        logits_x1_fine = self.head_x1_fine(d2).float()
        res_mm = torch.stack(
            [0.10 * torch.tanh(self.head_res(d2).float()[:, 0]), 0.25 * torch.tanh(self.head_res(d2).float()[:, 1])],
            dim=1,
        )

        px2_x = float(d2.shape[-1]) / self.span_x_mm      # 6.0 px/mm
        px2_y = float(d2.shape[-2]) / self.span_y_mm      # 2.4 px/mm
        px1_x = float(x.shape[-1]) / self.span_x_mm       # 12.0 px/mm (0.0833 mm/bin!)
        kx2 = torch.arange(-self.rx2, self.rx2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        ky2 = torch.arange(-self.ry2, self.ry2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        kx1 = torch.arange(-self.rx1, self.rx1 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)

        # Combine coarse-to-fine: when |dx_coarse| <= 0.40 mm, smooth-blend cleanly with ultra-sharp 0.0833-mm x1_fine!
        dx_coarse = (F.softmax(logits_x2, dim=1) * kx2).sum(dim=1) / px2_x
        dx_fine = (F.softmax(logits_x1_fine, dim=1) * kx1).sum(dim=1) / px1_x
        # Smooth gate w_fine -> 1 when |dx_coarse| <= 0.35 mm, -> 0 when |dx_coarse| >= 0.48 mm
        w_fine = torch.sigmoid((0.42 - dx_coarse.abs()) * 20.0)
        dx_mm = (1.0 - w_fine) * dx_coarse + w_fine * dx_fine + res_mm[:, 0]
        dy_mm = (F.softmax(logits_y2, dim=1) * ky2).sum(dim=1) / px2_y + res_mm[:, 1]
        flow_mm = torch.stack([dx_mm, dy_mm], dim=1)
        return {
            "flow_mm": flow_mm,
            "dx_coarse_mm": dx_coarse,
            "dx_fine_mm": dx_fine,
            "logits_x2": logits_x2,
            "logits_y2": logits_y2,
            "logits_x1_fine": logits_x1_fine,
            "has_grid_logit": has_grid_logit,
        }


def _make_resnet18_encoder(in_chans: int = 3, pretrained: bool = True) -> nn.Module:
    weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
    net = tvm.resnet18(weights=weights)
    if in_chans != 3:
        old = net.conv1
        new_conv = nn.Conv2d(
            in_chans,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old.weight)
            if in_chans > 3:
                mean_w = old.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, 3:].copy_(mean_w.repeat(1, in_chans - 3, 1, 1) * 0.25)
        net.conv1 = new_conv
    return net


class WaveParseFullRowTimingNet(nn.Module):
    """Iteration 18B Full-Width 254-mm Multi-Row Differentiable WFDB-Supervised Timing Aligner (~24 MB fp16 MIT).

    Operates simultaneously across the ENTIRE 250-mm (10 s + 2 mm margin each side = 254 mm) multi-row
    post-RectifierV4+v2_PAGE ECG canvas (384 x 1024 px) for ANY layout (3x4+1r, 3x4+3r, 6x2, Cabrera, 12x1).

    Input: (B, 8, H, W) -> [R, G, B (ImageNet-norm), row_valid_mask (0/1), y_norm (-1..1), x_norm (-1..1),
                            cos5_ref(x), sin5_ref(x)] (global 5-mm reference carrier estimated on the canvas; 0 if gridless)
    Output dict at 1/8 resolution (48 x 128 -> ~1.98 mm horizontal control spacing):
      - dx_mm:   (B, 48, 128) total horizontal timing correction in mm (+dx shifts sampling right -> fixes right-shifted trace)
      - dx_col:  (B, 128) shared columnar shift across all stacked rows at column x
      - dx_tilt: (B, 128) linear vertical skew slope (y_norm * dx_tilt(x))
      - dx_res:  (B, 48, 128) constrained smooth 2D local residual

    Low-rank columnar factorization:
        dx(x, y) = dx_col(x) + y_norm * dx_tilt(x) + dx_res(x, y)
    All output heads are strictly zero-initialized so Step 0 is exact identity (dx == 0).
    """

    def __init__(
        self,
        pretrained: bool = True,
        in_chans: int = 8,
        max_col_mm: float = 2.5,
        max_tilt_mm: float = 1.2,
        max_res_mm: float = 0.6,
        pure_lowrank: bool = False,
        col_stride: int = 8,
    ) -> None:
        super().__init__()
        self.in_chans = int(in_chans)
        self.max_col_mm = float(max_col_mm)
        self.max_tilt_mm = float(max_tilt_mm)
        self.max_res_mm = float(max_res_mm)
        self.pure_lowrank = bool(pure_lowrank)
        self.col_stride = int(col_stride)
        assert self.col_stride in (4, 8), f"Unsupported col_stride={self.col_stride}"

        # Full-resolution stride-1 horizontal detail stem: preserves 4.03 px/mm 1-mm & 5-mm gridlines,
        # dotted-pink ticks, paper creases, and sharp QRS flanks WITHOUT ResNet's destructive stride-4 alias!
        self.fine_s4 = nn.Sequential(
            _ConvBnSiLU(self.in_chans, 32, k=3, p=1, s=1),                                     # 384 x 1024 (4.03 px/mm!)
            nn.Conv2d(32, 32, kernel_size=(3, 7), stride=1, padding=(1, 3), bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2), bias=False),  # 192 x 512
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2), bias=False),  # 96 x 256 (1.0 mm!)
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        if self.col_stride == 8:
            # Backward-compatible attribute structure for v2 (stride-8, 128 cols)
            self.fine_x = nn.Sequential(
                *list(self.fine_s4.children()),
                nn.Conv2d(64, 96, kernel_size=3, stride=(2, 2), padding=1, bias=False),        # 48 x 128 (2.0 mm)
                nn.BatchNorm2d(96),
                nn.SiLU(inplace=True),
            )
            del self.fine_s4
        else:
            self.fine_s8 = nn.Sequential(
                nn.Conv2d(64, 96, kernel_size=3, stride=(2, 2), padding=1, bias=False),
                nn.BatchNorm2d(96),
                nn.SiLU(inplace=True),
            )

        enc = _make_resnet18_encoder(in_chans=self.in_chans, pretrained=pretrained)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # stride 2, 64 ch
        self.maxpool = enc.maxpool
        self.layer1 = enc.layer1  # stride 4,  64 ch  (96 x 256)
        self.layer2 = enc.layer2  # stride 8,  128 ch (48 x 128)
        self.layer3 = enc.layer3  # stride 16, 256 ch (24 x 64)
        self.layer4 = enc.layer4  # stride 32, 512 ch (12 x 32)

        # Multi-scale FPN back to stride 8 (or stride 4 when col_stride==4 -> exact 1.0 mm horizontal spacing!)
        self.up4 = _UpBlock(512, 256, 192)       # stride 16
        self.up3 = _UpBlock(192, 128 + 96, 160)  # stride 8 (48 x 128)
        if self.col_stride == 4:
            self.up2 = _UpBlock(160, 64 + 64, 128)  # stride 4 (96 x 256 -> 1.0 mm!)
            feat_ch = 128
            n_cols_pos = 256
        else:
            feat_ch = 160
            n_cols_pos = 128

        # Vertical pooling into global column tokens: [mean_y, max_y, y_weighted_mean] -> 256
        self.col_proj = nn.Sequential(
            nn.Conv1d(feat_ch * 3, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
        )
        self.col_pos = nn.Parameter(torch.zeros(1, n_cols_pos, 256))
        nn.init.trunc_normal_(self.col_pos, std=0.02)
        self.col_tf = nn.Sequential(
            _TransformerBlock1D(256, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(256, num_heads=8, mlp_ratio=2.0),
        )

        # Columnar shared shift + linear vertical tilt heads (zero-init -> exact identity at step 0!)
        self.col_head = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(inplace=True),
            nn.Conv1d(128, 2, kernel_size=1),
        )
        nn.init.zeros_(self.col_head[-1].weight)
        nn.init.zeros_(self.col_head[-1].bias)

        # Small smooth 2D local residual head (disabled when pure_lowrank=True so 100% capacity goes into col+tilt!)
        if not self.pure_lowrank:
            self.res_fuse = nn.Sequential(
                _ConvBnSiLU(feat_ch + 256, 96, k=3, p=1),
                _ConvBnSiLU(96, 64, k=3, p=1),
                nn.Conv2d(64, 1, kernel_size=1),
            )
            nn.init.zeros_(self.res_fuse[-1].weight)
            nn.init.zeros_(self.res_fuse[-1].bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.col_stride == 8:
            f8 = self.fine_x(x)
            f4 = None
        else:
            f4 = self.fine_s4(x)
            f8 = self.fine_s8(f4)
        s2 = self.stem(x)
        s4 = self.layer1(self.maxpool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        s32 = self.layer4(s16)

        d16 = self.up4(s32, s16)
        if f8.shape[-2:] != s8.shape[-2:]:
            f8 = F.interpolate(f8, size=s8.shape[-2:], mode="bilinear", align_corners=False)
        d_feat = self.up3(d16, torch.cat([s8, f8], dim=1))  # (B, 160, H8, W8)
        if self.col_stride == 4:
            if f4.shape[-2:] != s4.shape[-2:]:
                f4 = F.interpolate(f4, size=s4.shape[-2:], mode="bilinear", align_corners=False)
            d_feat = self.up2(d_feat, torch.cat([s4, f4], dim=1))  # (B, 128, H4, W4) = (B, 128, 96, 256)
        b, c, hf, wf = d_feat.shape

        # Masked vertical pooling (respects row_valid_mask channel 3 when rows are masked out!)
        mask_f = F.interpolate(x[:, 3:4].float(), size=(hf, wf), mode="area").clamp(0.0, 1.0)
        y_f = torch.linspace(-1.0 + 1.0 / hf, 1.0 - 1.0 / hf, hf, device=d_feat.device, dtype=torch.float32).view(1, 1, hf, 1)
        m_sum = mask_f.sum(dim=2).clamp_min(1e-3)  # (B, 1, Wf)
        df_f = d_feat.float()
        col_mean = (df_f * mask_f).sum(dim=2) / m_sum
        col_ymean = (df_f * mask_f * y_f).sum(dim=2) / m_sum
        col_max = torch.where(mask_f > 0.1, df_f, torch.full_like(df_f, -1e4)).amax(dim=2)
        col_max = torch.where(col_max > -1e3, col_max, col_mean)

        col_in = torch.cat([col_mean, col_max, col_ymean], dim=1).to(d_feat.dtype)
        col_f = self.col_proj(col_in).transpose(1, 2)  # (B, Wf, 256)
        pos = self.col_pos
        if pos.shape[1] != wf:
            pos = F.interpolate(pos.transpose(1, 2), size=wf, mode="linear", align_corners=False).transpose(1, 2)
        col_g = self.col_tf(col_f + pos).transpose(1, 2)  # (B, 256, Wf)

        col_out = self.col_head(col_g).float()  # (B, 2, Wf)
        dx_col = self.max_col_mm * torch.tanh(col_out[:, 0, :])    # (B, Wf)
        dx_tilt = self.max_tilt_mm * torch.tanh(col_out[:, 1, :])  # (B, Wf)

        y_grid = y_f.squeeze(1)  # (1, Hf, 1)
        if self.pure_lowrank:
            dx_res = torch.zeros((b, hf, wf), device=d_feat.device, dtype=torch.float32)
            dx_mm = (dx_col.unsqueeze(1) + y_grid * dx_tilt.unsqueeze(1)).clamp(-3.0, 3.0)
        else:
            col_2d = col_g.unsqueeze(2).expand(-1, -1, hf, -1)
            dx_res = self.max_res_mm * torch.tanh(self.res_fuse(torch.cat([d_feat, col_2d], dim=1)).squeeze(1).float())
            dx_mm = (dx_col.unsqueeze(1) + y_grid * dx_tilt.unsqueeze(1) + dx_res).clamp(-3.0, 3.0)
        return {
            "dx_mm": dx_mm,
            "dx_col": dx_col,
            "dx_tilt": dx_tilt,
            "dx_res": dx_res,
        }

    @staticmethod
    def sample_dx_for_rows(
        dx_map: torch.Tensor,
        row_y_norm: torch.Tensor,
        n_samples: int = 5000,
        margin_x_mm: float = 2.0,
        span_x_mm: float = 254.0,
    ) -> torch.Tensor:
        """Sample (B, H8, W8) displacement field at exact (R, n_samples) 500 Hz row coordinates.

        Uses exact separable bilinear interpolation (bit-for-bit identical to F.grid_sample with
        mode='bilinear', padding_mode='border', align_corners=False) so both forward AND backward
        run 100% natively on Apple Silicon MPS without grid_sampler_2d_backward fallback!
        """
        b, h8, w8 = dx_map.shape
        r = row_y_norm.shape[1]
        dx_f = dx_map.float()

        # 1) Vertical bilinear sampling at exact row_y_norm -> (B, R, W8)
        y_f = ((row_y_norm.float() + 1.0) * 0.5 * float(h8) - 0.5).clamp(0.0, float(h8 - 1))
        y0 = y_f.floor().long()
        y1 = (y0 + 1).clamp(max=h8 - 1)
        wy = (y_f - y0.float()).unsqueeze(-1)  # (B, R, 1)
        idx_y0 = y0.unsqueeze(-1).expand(b, r, w8)
        idx_y1 = y1.unsqueeze(-1).expand(b, r, w8)
        row_w8 = torch.gather(dx_f, dim=1, index=idx_y0) * (1.0 - wy) + torch.gather(dx_f, dim=1, index=idx_y1) * wy

        # 2) Horizontal bilinear sampling at exact 500 Hz sample centers -> (B, R, n_samples)
        t_mm = (torch.arange(n_samples, device=dx_map.device, dtype=torch.float32) + 0.5) * (250.0 / float(n_samples))
        x_f = (((t_mm + margin_x_mm) / span_x_mm) * float(w8) - 0.5).clamp(0.0, float(w8 - 1))
        x0 = x_f.floor().long()
        x1 = (x0 + 1).clamp(max=w8 - 1)
        wx = (x_f - x0.float()).view(1, 1, n_samples)
        return row_w8[:, :, x0] * (1.0 - wx) + row_w8[:, :, x1] * wx

    @staticmethod
    def resample_1d_rows(
        pred_rows_uv: torch.Tensor,
        dx_rows_mm: torch.Tensor,
        px_per_mm_samples: float = 20.0,
    ) -> torch.Tensor:
        """Differentiable 1D linear resampling: y_corr(r, t) = pred_rows_uv(r, t + 20.0 * dx_rows_mm(r, t)).

        Matches exact 2D image remap `map_x_new = map_x + dx_mm * px_per_mm_x` with identical sign!
        """
        b, r, n = pred_rows_uv.shape
        base = torch.arange(n, device=pred_rows_uv.device, dtype=torch.float32).view(1, 1, n)
        coords = (base + dx_rows_mm.float() * float(px_per_mm_samples)).clamp(0.0, float(n - 1) - 1e-4)
        i0 = coords.floor().long()
        i1 = (i0 + 1).clamp(max=n - 1)
        w1 = coords - i0.float()
        y0 = torch.gather(pred_rows_uv.float(), dim=2, index=i0)
        y1 = torch.gather(pred_rows_uv.float(), dim=2, index=i1)
        return y0 * (1.0 - w1) + y1 * w1


class WaveParseFullPageDecoderNet(nn.Module):
    """100% Clean-Room MIT Universal Full-Width 254-mm Simultaneous 4-Row Multi-Lead Decoder.

    Eliminates 64-mm crop chopping and post-hoc warper overshoot by reading an entire unbroken
    254-mm (2.0 mm pad + 250.0 mm active + 2.0 mm pad) 4-row ECG sheet in ONE pass:
      Input: (B, 11, H, W) [default H=512, W=2048 -> 8.063 px/mm horizontally]:
        - ch 0..2:  ImageNet-normalized RGB sampled directly from untouched source via RectifierV4
        - ch 3..6:  4 explicit Gaussian row-anchor priors centered at `row_y_norm[0..3]`
                    (makes the exact same model 100% universal across 3x4+1r [1 pass],
                     3x4+3r / 6x2 / Cabrera 6x2 [2 overlapping 4-row bands], and 12x1 [3 bands]!)
        - ch 7:     normalized y coordinate in [-1, 1]
        - ch 8:     normalized x coordinate in [-1, 1]
        - ch 9..10: global 5-mm reference grid phase carrier [cos5_ref(x), sin5_ref(x)]
      Outputs (dict):
        - heatmap_logits: (B, 4, H, W) simultaneous per-row vertical trace logits
        - vis_logits:     (B, 4, W)    simultaneous per-row trace visibility logits
        - y_soft_px:      (B, 4, W)    differentiable sub-pixel soft-argmax y in [0, H-1]
        - delta_px:       (B, 4, W)    zero-initialized shared-clock 1D residual refinement in pixels
        - y_final_px:     (B, 4, W)    final sub-pixel vertical trace coordinates (y_soft_px + delta_px)
    """

    def __init__(
        self,
        pretrained: bool = True,
        in_chans: int = 11,
        num_rows: int = 4,
        max_delta_px: float = 12.0,
    ) -> None:
        super().__init__()
        self.in_chans = int(in_chans)
        self.num_rows = int(num_rows)
        self.max_delta_px = float(max_delta_px)

        # Full-resolution stride-1 detail branch preserves thin 1-2 px QRS peaks & dotted 1-mm pink grids
        self.fine_s1 = nn.Sequential(
            _ConvBnSiLU(self.in_chans, 24, k=3, p=1),
            _ConvBnSiLU(24, 24, k=3, p=1),
        )

        enc = _make_resnet34_encoder(in_chans=self.in_chans, pretrained=pretrained)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # stride 2, 64 ch
        self.maxpool = enc.maxpool
        self.layer1 = enc.layer1  # stride 4,  64 ch  (128 x 512)
        self.layer2 = enc.layer2  # stride 8,  128 ch (64 x 256 -> exact 1.0 mm cols!)
        self.layer3 = enc.layer3  # stride 16, 256 ch (32 x 128)
        self.layer4 = enc.layer4  # stride 32, 512 ch (16 x 64)

        self.up4 = _UpBlock(512, 256, 256)  # stride 16 (32 x 128)
        self.up3 = _UpBlock(256, 128, 160)  # stride 8  (64 x 256)

        # Global 254-mm cross-row horizontal clock Transformer at exact 1.0 mm spacing (256 cols!)
        self.col_proj = nn.Sequential(
            nn.Conv1d(160 * 3, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
        )
        self.col_pos = nn.Parameter(torch.zeros(1, 256, 256))
        nn.init.trunc_normal_(self.col_pos, std=0.02)
        self.col_tf = nn.Sequential(
            _TransformerBlock1D(256, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(256, num_heads=8, mlp_ratio=2.0),
            _TransformerBlock1D(256, num_heads=8, mlp_ratio=2.0),
        )
        self.fuse_s8 = _ConvBnSiLU(160 + 256, 160, k=3, p=1)

        # High-resolution FPN back to full H x W (512 x 2048)
        self.up2 = _UpBlock(160, 64, 96)  # stride 4 (128 x 512)
        self.up1 = _UpBlock(96, 64, 48)   # stride 2 (256 x 1024)
        self.up0 = _UpBlock(48, 24, 32)   # stride 1 (512 x 2048)

        self.heatmap_head = nn.Sequential(
            _ConvBnSiLU(32, 32, k=3, p=1),
            nn.Conv2d(32, self.num_rows, kernel_size=1),
        )

        # Row-attended 1D visibility + shared-clock dilated residual refinement head
        # Input per row: 32 (row-attended visual feat) + 1 (normalized y_soft) + 1 (dy_soft/dx) + 32 (global clock proj) = 66 ch
        self.clock_to_1d = nn.Sequential(
            nn.Conv1d(256, 32, kernel_size=1, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
        )
        self.vis_head = nn.Sequential(
            nn.Conv1d(64, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        self.refine_1d = nn.Sequential(
            nn.Conv1d(66, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=5, padding=4, dilation=2, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=5, padding=8, dilation=4, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        nn.init.zeros_(self.refine_1d[-1].weight)
        nn.init.zeros_(self.refine_1d[-1].bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h, w = x.shape
        s1 = self.fine_s1(x)
        s2 = self.stem(x)
        s4 = self.layer1(self.maxpool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        s32 = self.layer4(s16)

        d16 = self.up4(s32, s16)
        d8 = self.up3(d16, s8)  # (B, 160, H/8, W/8)
        h8, w8 = d8.shape[-2:]

        # Global multi-row horizontal clock attention across all W/8 columns (254 mm width!)
        y8 = torch.linspace(-1.0 + 1.0 / h8, 1.0 - 1.0 / h8, h8, device=d8.device, dtype=d8.dtype).view(1, 1, h8, 1)
        col_in = torch.cat([d8.mean(dim=2), d8.amax(dim=2), (d8 * y8).mean(dim=2)], dim=1)  # (B, 480, W8)
        col_f = self.col_proj(col_in).transpose(1, 2)  # (B, W8, 256)
        pos = self.col_pos
        if pos.shape[1] != w8:
            pos = F.interpolate(pos.transpose(1, 2), size=w8, mode="linear", align_corners=False).transpose(1, 2)
        col_g = self.col_tf(col_f + pos).transpose(1, 2)  # (B, 256, W8)

        d8_fused = self.fuse_s8(torch.cat([d8, col_g.unsqueeze(2).expand(-1, -1, h8, -1)], dim=1))
        d4 = self.up2(d8_fused, s4)
        d2 = self.up1(d4, s2)
        d0 = self.up0(d2, s1)  # (B, 32, H, W)

        heatmap_logits = self.heatmap_head(d0)  # (B, R, H, W)
        probs = torch.softmax(heatmap_logits.float(), dim=2)  # (B, R, H, W)

        y_coords = torch.arange(h, device=x.device, dtype=torch.float32).view(1, 1, h, 1)
        y_soft_px = (probs * y_coords).sum(dim=2)  # (B, R, W)

        # Attention-pooled visual features along each row's predicted trace: (B, R, 32, W)
        # Einsum keeps peak memory tiny without duplicating d0 across R rows!
        row_feat = torch.einsum("brhw,bchw->brcw", probs, d0.float())  # (B, R, 32, W)
        clk_1d = F.interpolate(self.clock_to_1d(col_g).float(), size=w, mode="linear", align_corners=False)  # (B, 32, W)
        clk_rep = clk_1d.unsqueeze(1).expand(-1, self.num_rows, -1, -1)  # (B, R, 32, W)

        # Visibility per row from row-attended visual features + global clock context
        vis_in = torch.cat([row_feat, clk_rep], dim=2).reshape(b * self.num_rows, 64, w)
        vis_logits = self.vis_head(vis_in.to(d0.dtype)).reshape(b, self.num_rows, w)

        # Shared-clock 1D refinement head (zero-initialized -> Step 0 == exact soft-argmax!)
        y_norm_1d = (y_soft_px / max(float(h - 1), 1.0)) * 2.0 - 1.0  # (B, R, W)
        dy_1d = torch.zeros_like(y_norm_1d)
        dy_1d[:, :, 1:] = (y_soft_px[:, :, 1:] - y_soft_px[:, :, :-1]).clamp(-20.0, 20.0) / 10.0
        ref_in = torch.cat(
            [row_feat, clk_rep, y_norm_1d.unsqueeze(2), dy_1d.unsqueeze(2)],
            dim=2,
        ).reshape(b * self.num_rows, 66, w)
        delta_px = self.max_delta_px * torch.tanh(self.refine_1d(ref_in.to(d0.dtype)).float()).reshape(b, self.num_rows, w)
        y_final_px = (y_soft_px + delta_px).clamp(0.0, float(h - 1))

        return {
            "heatmap_logits": heatmap_logits,
            "vis_logits": vis_logits,
            "y_soft_px": y_soft_px,
            "delta_px": delta_px,
            "y_final_px": y_final_px,
        }

    @staticmethod
    def rows_px_to_uv_5000(
        y_px: torch.Tensor,
        row_y_norm: torch.Tensor,
        span_y_mm: torch.Tensor,
        *,
        canvas_h: int = 512,
        canvas_w: int = 2048,
        margin_x_mm: float = 2.0,
        span_x_mm: float = 254.0,
        gain_mm_mv: float = 10.0,
        n_samples: int = 5000,
    ) -> torch.Tensor:
        """Convert (B, R, W) vertical trace coordinates in pixels -> exact (B, R, 5000) uV at 500 Hz."""
        b, r, w = y_px.shape
        px_per_mm_y = float(canvas_h) / span_y_mm.float().view(b, 1, 1).clamp_min(10.0)
        row_y_px = ((row_y_norm.float() + 1.0) * 0.5 * float(canvas_h)).view(b, r, 1)
        uv_w = ((row_y_px - y_px.float()) / px_per_mm_y) * (1000.0 / float(gain_mm_mv))

        # Exact differentiable 1D linear sampling at the 5000 active 500 Hz centers across [margin_x_mm, margin_x_mm + 250]
        t_mm = (torch.arange(n_samples, device=y_px.device, dtype=torch.float32) + 0.5) * (250.0 / float(n_samples))
        x_f = (((t_mm + float(margin_x_mm)) / float(span_x_mm)) * float(w) - 0.5).clamp(0.0, float(w - 1) - 1e-4)
        i0 = x_f.floor().long()
        i1 = (i0 + 1).clamp(max=w - 1)
        wx = (x_f - i0.float()).view(1, 1, n_samples)
        return uv_w[:, :, i0] * (1.0 - wx) + uv_w[:, :, i1] * wx


ALIGN_V7_H = 256
ALIGN_V7_W = 640
FLOW_V7_H = ALIGN_V7_H // 4  # 64
FLOW_V7_W = ALIGN_V7_W // 4  # 160
ALIGN_V7_SPAN_X_MM = 64.0
ALIGN_V7_SPAN_Y_MM = 80.0
ALIGN_V7_PAD_X_MM = 0.75


class WaveParseDualCostVolAlignerV7(nn.Module):
    """100% MIT Dual-Modality (Grid + Black-K Divider) Windowed-NCC + 2D Axial Transformer Aligner (~3.40M params)."""

    def __init__(
        self,
        span_x_mm: float = ALIGN_V7_SPAN_X_MM,
        span_y_mm: float = ALIGN_V7_SPAN_Y_MM,
        rx2: int = 8,
        ry2: int = 3,
        rx1: int = 6,
    ) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.rx2, self.ry2 = int(rx2), int(ry2)
        self.rx1 = int(rx1)

        self.g_s1 = _ConvBnSiLU(7, 16, k=3, s=1, p=1)
        self.g_s2 = nn.Sequential(
            _ConvBnSiLU(16, 36, k=3, s=2, p=1),
            _ConvBnSiLU(36, 36, k=3, s=1, p=1),
        )
        self.g_s4 = nn.Sequential(
            _ConvBnSiLU(36, 56, k=3, s=2, p=1),
            _ResConvBlock(56, 56),
        )
        self.grid_x1_head = nn.Conv2d(16, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_x2_head = nn.Conv2d(36, 4, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_y2_head = nn.Conv2d(36, 4, kernel_size=(1, 7), padding=(0, 3), bias=True)

        self.k_s1 = _ConvBnSiLU(6, 12, k=3, s=1, p=1)
        self.k_s2 = nn.Sequential(
            _ConvBnSiLU(12, 32, k=3, s=2, p=1),
            _ConvBnSiLU(32, 32, k=3, s=1, p=1),
        )
        self.k_s4 = nn.Sequential(
            _ConvBnSiLU(32, 48, k=3, s=2, p=1),
            _ResConvBlock(48, 48),
        )
        self.div_x1_head = nn.Conv2d(12, 2, kernel_size=(9, 1), padding=(4, 0), bias=True)
        self.div_x2_head = nn.Conv2d(32, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)

        n_x2, n_y2 = 2 * self.rx2 + 1, 2 * self.ry2 + 1
        n_x1 = 2 * self.rx1 + 1

        self.proj_gx2 = _ConvBnSiLU(8 * n_x2, 56, k=1, s=1, p=0)
        self.proj_gy2 = _ConvBnSiLU(8 * n_y2, 36, k=1, s=1, p=0)
        self.proj_v1 = _ConvBnSiLU(4 * n_x1 * 2, 56, k=1, s=1, p=0)
        self.proj_div = _ConvBnSiLU(4 * n_x2 + 4 * n_x1, 48, k=1, s=1, p=0)

        in_s4 = 56 + 36 + 56 + 48 + 56 + 48
        self.fuse_s4_pre = nn.Sequential(
            _ConvBnSiLU(in_s4, 144, k=3, s=1, p=1),
            _ResConvBlock(144, 144),
        )

        self.down_s8 = nn.Sequential(
            _ConvBnSiLU(144, 160, k=3, s=2, p=1),
            _ResConvBlock(160, 160),
        )
        self.pos_x8 = nn.Parameter(torch.zeros(1, 160, 1, 80))
        nn.init.trunc_normal_(self.pos_x8, std=0.02)
        self.h_tf1 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.v_tf1 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.h_tf2 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.v_tf2 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)

        self.fuse_s4_post = nn.Sequential(
            _ConvBnSiLU(160 + 144, 128, k=3, s=1, p=1),
            _ResConvBlock(128, 128),
            nn.Conv2d(128, 128, kernel_size=(7, 3), padding=(3, 1), groups=128, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            _ConvBnSiLU(128, 96, k=3, s=1, p=1),
            _ResConvBlock(96, 96),
        )

        self.head_x2 = nn.Conv2d(96, n_x2, kernel_size=1)
        self.head_y2 = nn.Conv2d(96, n_y2, kernel_size=1)
        self.head_x1_fine = nn.Conv2d(96, n_x1, kernel_size=1)
        self.head_res = nn.Conv2d(96, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_res.weight)
        nn.init.zeros_(self.head_res.bias)
        for head, ctr in ((self.head_x2, self.rx2), (self.head_y2, self.ry2), (self.head_x1_fine, self.rx1)):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
            head.bias.data[ctr] = 2.0

        self.has_grid_head = nn.Sequential(
            nn.Linear(160, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _spatial_zscore(t: torch.Tensor) -> torch.Tensor:
        t32 = t.float()
        mu = t32.mean(dim=(2, 3), keepdim=True)
        c = t32 - mu
        rms = torch.sqrt((c * c).mean(dim=(2, 3), keepdim=True).clamp_min(1e-5))
        return c / rms

    @staticmethod
    def _fixed_grid_channels(rgb: torch.Tensor) -> torch.Tensor:
        r, g, b = rgb[:, 0:1].float(), rgb[:, 1:2].float(), rgb[:, 2:3].float()
        pink = F.relu(r - 0.5 * (g + b))
        blue = F.relu(b - 0.5 * (r + g))
        green = F.relu(g - 0.5 * (r + b))
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bg_l = F.avg_pool2d(F.avg_pool2d(lum, (21, 1), 1, (10, 0)), (1, 21), 1, (0, 10))
        dark = F.relu(bg_l - lum)
        dark_grid = dark * (dark < 0.28).float()
        return torch.cat([pink, blue, green, dark_grid], dim=1)

    @staticmethod
    def _fixed_black_k_channels(rgb: torch.Tensor) -> torch.Tensor:
        r, g, b = rgb[:, 0:1].float(), rgb[:, 1:2].float(), rgb[:, 2:3].float()
        max_c = torch.maximum(torch.maximum(r, g), b)
        min_c = torch.minimum(torch.minimum(r, g), b)
        chroma = max_c - min_c
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bg_l = F.avg_pool2d(F.avg_pool2d(lum, (25, 1), 1, (12, 0)), (1, 25), 1, (0, 12))
        black_od = F.relu(bg_l - lum) * torch.exp(-5.0 * chroma)
        v_bar = F.avg_pool2d(black_od, kernel_size=(11, 1), stride=1, padding=(5, 0))
        return torch.cat([black_od, v_bar], dim=1)

    @staticmethod
    def _windowed_ncc_1d_x(ref_x_1d: torch.Tensor, g_x: torch.Tensor, radius: int, win_hw: tuple[int, int], out_stride: int = 1) -> torch.Tensor:
        kh, kw = win_hw
        ph, pw = kh // 2, kw // 2
        g_y = F.avg_pool2d(g_x, kernel_size=(kh, 1), stride=(out_stride, 1), padding=(ph, 0))
        w = g_y.shape[-1]
        pad = F.pad(g_y, (radius, radius, 0, 0), mode="replicate")
        vols = []
        for k in range(2 * radius + 1):
            prod = ref_x_1d * pad[:, :, :, k : k + w]
            vols.append(F.avg_pool2d(prod, kernel_size=(1, kw), stride=(1, out_stride), padding=(0, pw)))
        return torch.cat(vols, dim=1)

    @staticmethod
    def _windowed_ncc_1d_y(ref_y_1d: torch.Tensor, g_y: torch.Tensor, radius: int, win_hw: tuple[int, int], out_stride: int = 1) -> torch.Tensor:
        kh, kw = win_hw
        ph, pw = kh // 2, kw // 2
        g_x = F.avg_pool2d(g_y, kernel_size=(1, kw), stride=(1, out_stride), padding=(0, pw))
        h = g_x.shape[-2]
        pad = F.pad(g_x, (0, 0, radius, radius), mode="replicate")
        vols = []
        for m in range(2 * radius + 1):
            prod = ref_y_1d * pad[:, :, m : m + h, :]
            vols.append(F.avg_pool2d(prod, kernel_size=(kh, 1), stride=(out_stride, 1), padding=(ph, 0)))
        return torch.cat(vols, dim=1)

    @staticmethod
    def _aperiodic_div_ncc_x(ref_div: torch.Tensor, k_feat: torch.Tensor, radius: int, win_hw: tuple[int, int], out_stride: int = 1) -> torch.Tensor:
        kf = k_feat.float()
        rms = torch.sqrt((kf * kf).mean(dim=(2, 3), keepdim=True).clamp_min(1e-5))
        kn = kf / rms
        y_env = ref_div.amax(dim=3, keepdim=True)
        x_prof = ref_div.amax(dim=2, keepdim=True)
        kh, kw = win_hw
        ph, pw = kh // 2, kw // 2
        kn_y = F.avg_pool2d(kn * y_env, kernel_size=(kh, 1), stride=(out_stride, 1), padding=(ph, 0))
        w = kn_y.shape[-1]
        pad = F.pad(kn_y, (radius, radius, 0, 0), mode="replicate")
        vols = []
        for k in range(2 * radius + 1):
            prod = x_prof * pad[:, :, :, k : k + w]
            vols.append(F.avg_pool2d(prod, kernel_size=(1, kw), stride=(1, out_stride), padding=(0, pw)))
        return torch.cat(vols, dim=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb = x[:, :3]
        ref5 = x[:, 3:4].float()
        ref1 = x[:, 4:5].float()
        ref_div = x[:, 5:6].float()

        det_g = self._fixed_grid_channels(rgb)
        det_k = self._fixed_black_k_channels(rgb)

        g1 = self.g_s1(torch.cat([rgb, det_g.to(rgb.dtype)], dim=1))
        g2 = self.g_s2(g1)
        g4 = self.g_s4(g2)

        k1 = self.k_s1(torch.cat([rgb, det_k.to(rgb.dtype), ref_div.to(rgb.dtype)], dim=1))
        k2 = self.k_s2(k1)
        k4 = self.k_s4(k2)

        det_g2 = F.avg_pool2d(det_g, 2, 2)
        det_k2 = F.avg_pool2d(det_k, 2, 2)
        ref5_2 = F.avg_pool2d(ref5, 2, 2)
        rdiv_2 = F.avg_pool2d(ref_div, 2, 2)

        zsc = self._spatial_zscore
        ref_x2 = zsc(ref5_2.mean(dim=2, keepdim=True))
        ref_y2 = zsc(ref5_2.mean(dim=3, keepdim=True))
        gx2 = zsc(torch.cat([det_g2, self.grid_x2_head(g2).float()], dim=1))
        gy2 = zsc(torch.cat([det_g2, self.grid_y2_head(g2).float()], dim=1))
        cx2 = self._windowed_ncc_1d_x(ref_x2, gx2, self.rx2, win_hw=(25, 25), out_stride=2)
        cy2 = self._windowed_ncc_1d_y(ref_y2, gy2, self.ry2, win_hw=(13, 35), out_stride=2)

        gx1 = zsc(torch.cat([det_g[:, 0:1], det_g[:, 3:4], self.grid_x1_head(g1).float()], dim=1))
        ref5_x1 = zsc(ref5.mean(dim=2, keepdim=True))
        ref1_x1 = zsc(ref1.mean(dim=2, keepdim=True))
        cx1_5 = self._windowed_ncc_1d_x(ref5_x1, gx1, self.rx1, win_hw=(25, 51), out_stride=4)
        cx1_1 = self._windowed_ncc_1d_x(ref1_x1, gx1, self.rx1, win_hw=(25, 21), out_stride=4)

        kd2 = torch.cat([det_k2, self.div_x2_head(k2).float()], dim=1)
        kd1 = torch.cat([det_k, self.div_x1_head(k1).float()], dim=1)
        cdiv2 = self._aperiodic_div_ncc_x(rdiv_2, kd2, self.rx2, win_hw=(15, 7), out_stride=2)
        cdiv1 = self._aperiodic_div_ncc_x(ref_div, kd1, self.rx1, win_hw=(25, 11), out_stride=4)

        f4 = self.fuse_s4_pre(
            torch.cat(
                [
                    self.proj_gx2(cx2.to(g4.dtype)),
                    self.proj_gy2(cy2.to(g4.dtype)),
                    self.proj_v1(torch.cat([cx1_5, cx1_1], dim=1).to(g4.dtype)),
                    self.proj_div(torch.cat([cdiv2, cdiv1], dim=1).to(g4.dtype)),
                    g4,
                    k4,
                ],
                dim=1,
            )
        )

        f8 = self.down_s8(f4)
        bs, c8, h8, w8 = f8.shape
        pos = self.pos_x8 if self.pos_x8.shape[-1] == w8 else F.interpolate(self.pos_x8, size=(1, w8), mode="bilinear", align_corners=False)
        f8 = f8 + pos.to(f8.dtype)
        for h_tf, v_tf in ((self.h_tf1, self.v_tf1), (self.h_tf2, self.v_tf2)):
            th = h_tf(f8.permute(0, 2, 3, 1).reshape(bs * h8, w8, c8))
            f8 = th.reshape(bs, h8, w8, c8).permute(0, 3, 1, 2).contiguous()
            tv = v_tf(f8.permute(0, 3, 2, 1).reshape(bs * w8, h8, c8))
            f8 = tv.reshape(bs, w8, h8, c8).permute(0, 3, 2, 1).contiguous()

        has_grid_logit = self.has_grid_head(f8.float().mean(dim=(2, 3))).squeeze(-1)

        d4 = self.fuse_s4_post(
            torch.cat([F.interpolate(f8, size=f4.shape[-2:], mode="bilinear", align_corners=False), f4], dim=1)
        )

        logits_x2 = self.head_x2(d4).float()
        logits_y2 = self.head_y2(d4).float()
        logits_x1_fine = self.head_x1_fine(d4).float()
        raw_res = self.head_res(d4).float()
        res_x = 0.12 * torch.tanh(raw_res[:, 0])
        res_y = 0.25 * torch.tanh(raw_res[:, 1])

        px2_x = float(x.shape[-1] // 2) / self.span_x_mm
        px2_y = float(x.shape[-2] // 2) / self.span_y_mm
        px1_x = float(x.shape[-1]) / self.span_x_mm
        kx2 = torch.arange(-self.rx2, self.rx2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        ky2 = torch.arange(-self.ry2, self.ry2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        kx1 = torch.arange(-self.rx1, self.rx1 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)

        dx_coarse = (F.softmax(logits_x2, dim=1) * kx2).sum(dim=1) / px2_x
        dx_fine = (F.softmax(logits_x1_fine, dim=1) * kx1).sum(dim=1) / px1_x
        w_fine = torch.sigmoid((0.50 - dx_coarse.abs()) * 18.0)
        dx_mm = (1.0 - w_fine) * dx_coarse + w_fine * dx_fine + res_x
        dy_mm = (F.softmax(logits_y2, dim=1) * ky2).sum(dim=1) / px2_y + res_y
        flow_mm = torch.stack([dx_mm, dy_mm], dim=1)
        return {
            "flow_mm": flow_mm,
            "dx_coarse_mm": dx_coarse,
            "dx_fine_mm": dx_fine,
            "logits_x2": logits_x2,
            "logits_y2": logits_y2,
            "logits_x1_fine": logits_x1_fine,
            "has_grid_logit": has_grid_logit,
        }


class WaveParseDualCostVolAlignerV7b(nn.Module):
    """100% MIT Vertically-Coherent Pure-dx Dual-Modality Shift-Equivariant Timing Aligner (~3.71M params / 7.2 MB fp16)."""

    def __init__(
        self,
        span_x_mm: float = ALIGN_V7_SPAN_X_MM,
        span_y_mm: float = ALIGN_V7_SPAN_Y_MM,
        rx2: int = 8,
        ry2: int = 3,
        rx1: int = 6,
    ) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.rx2, self.ry2 = int(rx2), int(ry2)
        self.rx1 = int(rx1)

        self.g_s1 = _ConvBnSiLU(7, 16, k=3, s=1, p=1)
        self.g_s2 = nn.Sequential(
            _ConvBnSiLU(16, 36, k=3, s=2, p=1),
            _ConvBnSiLU(36, 36, k=3, s=1, p=1),
        )
        self.g_s4 = nn.Sequential(
            _ConvBnSiLU(36, 56, k=3, s=2, p=1),
            _ResConvBlock(56, 56),
        )
        self.grid_x1_head = nn.Conv2d(16, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_x2_head = nn.Conv2d(36, 4, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_y2_head = nn.Conv2d(36, 4, kernel_size=(1, 7), padding=(0, 3), bias=True)

        self.k_s1 = _ConvBnSiLU(6, 12, k=3, s=1, p=1)
        self.k_s2 = nn.Sequential(
            _ConvBnSiLU(12, 32, k=3, s=2, p=1),
            _ConvBnSiLU(32, 32, k=3, s=1, p=1),
        )
        self.k_s4 = nn.Sequential(
            _ConvBnSiLU(32, 48, k=3, s=2, p=1),
            _ResConvBlock(48, 48),
        )
        self.div_x1_head = nn.Conv2d(12, 2, kernel_size=(9, 1), padding=(4, 0), bias=True)
        self.div_x2_head = nn.Conv2d(32, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)

        n_x2, n_y2 = 2 * self.rx2 + 1, 2 * self.ry2 + 1
        n_x1 = 2 * self.rx1 + 1

        self.proj_gx2 = _ConvBnSiLU(8 * n_x2, 56, k=1, s=1, p=0)
        self.proj_gy2 = _ConvBnSiLU(8 * n_y2, 36, k=1, s=1, p=0)
        self.proj_v1 = _ConvBnSiLU(4 * n_x1 * 2, 56, k=1, s=1, p=0)
        self.proj_div = _ConvBnSiLU(4 * n_x2 + 4 * n_x1, 48, k=1, s=1, p=0)

        in_s4 = 56 + 36 + 56 + 48 + 56 + 48
        self.fuse_s4_pre = nn.Sequential(
            _ConvBnSiLU(in_s4, 144, k=3, s=1, p=1),
            _ResConvBlock(144, 144),
        )

        self.down_s8 = nn.Sequential(
            _ConvBnSiLU(144, 160, k=3, s=2, p=1),
            _ResConvBlock(160, 160),
        )
        self.pos_x8 = nn.Parameter(torch.zeros(1, 160, 1, 80))
        nn.init.trunc_normal_(self.pos_x8, std=0.02)
        self.h_tf1 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.v_tf1 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.h_tf2 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.v_tf2 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)

        self.fuse_s4_post = nn.Sequential(
            _ConvBnSiLU(160 + 144, 128, k=3, s=1, p=1),
            _ResConvBlock(128, 128),
            nn.Conv2d(128, 128, kernel_size=(7, 3), padding=(3, 1), groups=128, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            _ConvBnSiLU(128, 96, k=3, s=1, p=1),
        )

        self.col_proj = nn.Sequential(
            nn.Conv1d(96 * 3, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(160),
            nn.SiLU(inplace=True),
            nn.Conv1d(160, 160, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(160),
            nn.SiLU(inplace=True),
        )
        self.col_tf = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.head_x2_col = nn.Conv1d(160, n_x2, kernel_size=1)
        self.head_x1_fine_col = nn.Conv1d(160, n_x1, kernel_size=1)
        self.head_x_modes = nn.Conv1d(160, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_x_modes.weight)
        nn.init.zeros_(self.head_x_modes.bias)

        for head, ctr in ((self.head_x2_col, self.rx2), (self.head_x1_fine_col, self.rx1)):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
            head.bias.data[ctr] = 2.0

        self.head_y2 = nn.Conv2d(96, n_y2, kernel_size=1)
        nn.init.normal_(self.head_y2.weight, std=0.01)
        nn.init.zeros_(self.head_y2.bias)
        self.head_y2.bias.data[self.ry2] = 2.0
        self.head_res_y = nn.Conv2d(96, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_res_y.weight)
        nn.init.zeros_(self.head_res_y.bias)

        self.has_grid_head = nn.Sequential(
            nn.Linear(160, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb = x[:, :3]
        ref5 = x[:, 3:4].float()
        ref1 = x[:, 4:5].float()
        ref_div = x[:, 5:6].float()

        det_g = WaveParseDualCostVolAlignerV7._fixed_grid_channels(rgb)
        det_k = WaveParseDualCostVolAlignerV7._fixed_black_k_channels(rgb)

        g1 = self.g_s1(torch.cat([rgb, det_g.to(rgb.dtype)], dim=1))
        g2 = self.g_s2(g1)
        g4 = self.g_s4(g2)

        k1 = self.k_s1(torch.cat([rgb, det_k.to(rgb.dtype), ref_div.to(rgb.dtype)], dim=1))
        k2 = self.k_s2(k1)
        k4 = self.k_s4(k2)

        det_g2 = F.avg_pool2d(det_g, 2, 2)
        det_k2 = F.avg_pool2d(det_k, 2, 2)
        ref5_2 = F.avg_pool2d(ref5, 2, 2)
        rdiv_2 = F.avg_pool2d(ref_div, 2, 2)

        zsc = WaveParseDualCostVolAlignerV7._spatial_zscore
        ncc_x = WaveParseDualCostVolAlignerV7._windowed_ncc_1d_x
        ncc_y = WaveParseDualCostVolAlignerV7._windowed_ncc_1d_y
        div_x = WaveParseDualCostVolAlignerV7._aperiodic_div_ncc_x

        ref_x2 = zsc(ref5_2.mean(dim=2, keepdim=True))
        ref_y2 = zsc(ref5_2.mean(dim=3, keepdim=True))
        gx2 = zsc(torch.cat([det_g2, self.grid_x2_head(g2).float()], dim=1))
        gy2 = zsc(torch.cat([det_g2, self.grid_y2_head(g2).float()], dim=1))
        cx2 = ncc_x(ref_x2, gx2, self.rx2, win_hw=(25, 25), out_stride=2)
        cy2 = ncc_y(ref_y2, gy2, self.ry2, win_hw=(13, 35), out_stride=2)

        gx1 = zsc(torch.cat([det_g[:, 0:1], det_g[:, 3:4], self.grid_x1_head(g1).float()], dim=1))
        ref5_x1 = zsc(ref5.mean(dim=2, keepdim=True))
        ref1_x1 = zsc(ref1.mean(dim=2, keepdim=True))
        cx1_5 = ncc_x(ref5_x1, gx1, self.rx1, win_hw=(25, 51), out_stride=4)
        cx1_1 = ncc_x(ref1_x1, gx1, self.rx1, win_hw=(25, 21), out_stride=4)

        kd2 = torch.cat([det_k2, self.div_x2_head(k2).float()], dim=1)
        kd1 = torch.cat([det_k, self.div_x1_head(k1).float()], dim=1)
        cdiv2 = div_x(rdiv_2, kd2, self.rx2, win_hw=(15, 7), out_stride=2)
        cdiv1 = div_x(ref_div, kd1, self.rx1, win_hw=(25, 11), out_stride=4)

        f4 = self.fuse_s4_pre(
            torch.cat(
                [
                    self.proj_gx2(cx2.to(g4.dtype)),
                    self.proj_gy2(cy2.to(g4.dtype)),
                    self.proj_v1(torch.cat([cx1_5, cx1_1], dim=1).to(g4.dtype)),
                    self.proj_div(torch.cat([cdiv2, cdiv1], dim=1).to(g4.dtype)),
                    g4,
                    k4,
                ],
                dim=1,
            )
        )

        f8 = self.down_s8(f4)
        bs, c8, h8, w8 = f8.shape
        pos = self.pos_x8 if self.pos_x8.shape[-1] == w8 else F.interpolate(self.pos_x8, size=(1, w8), mode="bilinear", align_corners=False)
        f8 = f8 + pos.to(f8.dtype)
        for h_tf, v_tf in ((self.h_tf1, self.v_tf1), (self.h_tf2, self.v_tf2)):
            th = h_tf(f8.permute(0, 2, 3, 1).reshape(bs * h8, w8, c8))
            f8 = th.reshape(bs, h8, w8, c8).permute(0, 3, 1, 2).contiguous()
            tv = v_tf(f8.permute(0, 3, 2, 1).reshape(bs * w8, h8, c8))
            f8 = tv.reshape(bs, w8, h8, c8).permute(0, 3, 2, 1).contiguous()

        has_grid_logit = self.has_grid_head(f8.float().mean(dim=(2, 3))).squeeze(-1)

        d4 = self.fuse_s4_post(
            torch.cat([F.interpolate(f8, size=f4.shape[-2:], mode="bilinear", align_corners=False), f4], dim=1)
        )

        _, _, H4, W4 = d4.shape
        y_lin = torch.linspace(-1.0 + 1.0 / H4, 1.0 - 1.0 / H4, H4, device=x.device, dtype=torch.float32)
        p1 = y_lin.view(1, 1, H4, 1)
        p2 = (1.5 * y_lin * y_lin - 0.5).view(1, 1, H4, 1)

        d4_f = d4.float()
        col_feat = torch.cat(
            [
                d4_f.mean(dim=2),
                (d4_f * p1).mean(dim=2) * 3.0,
                (d4_f * p2).mean(dim=2) * 5.0,
            ],
            dim=1,
        ).to(d4.dtype)
        c1d = self.col_proj(col_feat)
        c1d = self.col_tf(c1d.transpose(1, 2)).transpose(1, 2).contiguous()

        logits_x2_col = self.head_x2_col(c1d).float()
        logits_x1_fine_col = self.head_x1_fine_col(c1d).float()
        modes = self.head_x_modes(c1d).float()
        res_col = 0.12 * torch.tanh(modes[:, 0])
        dx_tilt = 0.55 * torch.tanh(modes[:, 1])
        dx_bend = 0.35 * torch.tanh(modes[:, 2])

        px2_x = float(x.shape[-1] // 2) / self.span_x_mm
        px2_y = float(x.shape[-2] // 2) / self.span_y_mm
        px1_x = float(x.shape[-1]) / self.span_x_mm
        kx2 = torch.arange(-self.rx2, self.rx2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)
        kx1 = torch.arange(-self.rx1, self.rx1 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)
        ky2 = torch.arange(-self.ry2, self.ry2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)

        dx_coarse_col = (F.softmax(logits_x2_col, dim=1) * kx2).sum(dim=1) / px2_x
        dx_fine_col = (F.softmax(logits_x1_fine_col, dim=1) * kx1).sum(dim=1) / px1_x
        w_fine = torch.sigmoid((0.50 - dx_coarse_col.abs()) * 18.0)
        dx_col = (1.0 - w_fine) * dx_coarse_col + w_fine * dx_fine_col + res_col

        p1_hw = y_lin.view(1, H4, 1)
        p2_hw = (1.5 * y_lin * y_lin - 0.5).view(1, H4, 1)
        dx_mm = dx_col.unsqueeze(1) + p1_hw * dx_tilt.unsqueeze(1) + p2_hw * dx_bend.unsqueeze(1)

        logits_y2 = self.head_y2(d4).float()
        dy_mm = (F.softmax(logits_y2, dim=1) * ky2).sum(dim=1) / px2_y + 0.25 * torch.tanh(self.head_res_y(d4).float().squeeze(1))

        flow_mm = torch.stack([dx_mm, dy_mm], dim=1)
        return {
            "flow_mm": flow_mm,
            "dx_col_mm": dx_col,
            "dx_tilt_mm": dx_tilt,
            "dx_bend_mm": dx_bend,
            "dx_coarse_col": dx_coarse_col,
            "dx_fine_col": dx_fine_col,
            "logits_x2_col": logits_x2_col,
            "logits_x1_fine_col": logits_x1_fine_col,
            "logits_y2": logits_y2,
            "has_grid_logit": has_grid_logit,
        }


ALIGN_V7C_H = 256
ALIGN_V7C_W = 1024  # 16.0 px/mm horizontal (= 1.25 samples/px, 1.6x finer than V7b!)
FLOW_V7C_H = ALIGN_V7C_H // 4  # 64  (1.25 mm/cell vertically)
FLOW_V7C_W = ALIGN_V7C_W // 4  # 256 (0.25 mm/cell horizontally)


class WaveParseDualCostVolAlignerV7c(nn.Module):
    """100% MIT 16 px/mm Dual-Modality Aligner with Structurally Ink-Masked Low-Order Synthetic-Only `dy` (~4.3M params / ~8.6 MB fp16).

    Upgrades over V7b:
      1. 16.0 px/mm horizontal resolution (`256 x 1024`, `rx2=12` @ 8 px/mm = ±1.50 mm,
         `rx1=8` @ 16 px/mm = ±0.50 mm at 0.0625 mm/bin = 1.25 samples/bin) + faint-dotted
         contrast-normalized grid channels for GE faint-pink flatbeds.
      2. Structurally ink-isolated vertical `dy(y, x) = dy_col(x) + y_norm * dy_scale(x)` branch:
         dark trace/text ink (+ 5x5 halo) is explicitly masked out BEFORE the `dy` encoder and
         vertical NCC cost volumes (`cy2_m`, `cy1_5_m`, `cy1_1_m`), with zero shared features from
         the black-ink branch or raw RGB and zero WFDB subtraction gradient (supervised strictly on
         synthetic 3D/grid geometry + zero-flow real digital sheets).
    """

    def __init__(
        self,
        span_x_mm: float = ALIGN_V7_SPAN_X_MM,
        span_y_mm: float = ALIGN_V7_SPAN_Y_MM,
        rx2: int = 12,
        ry2: int = 4,
        rx1: int = 8,
        ry1: int = 4,
    ) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.rx2, self.ry2 = int(rx2), int(ry2)
        self.rx1, self.ry1 = int(rx1), int(ry1)

        # Horizontal dx branch: RGB (3) + 6 deterministic grid channels (4 V7b + 2 faint-dot normalized)
        self.g_s1 = _ConvBnSiLU(9, 16, k=3, s=1, p=1)
        self.g_s2 = nn.Sequential(
            _ConvBnSiLU(16, 36, k=3, s=2, p=1),
            _ConvBnSiLU(36, 36, k=3, s=1, p=1),
        )
        self.g_s4 = nn.Sequential(
            _ConvBnSiLU(36, 56, k=3, s=2, p=1),
            _ResConvBlock(56, 56),
        )
        self.grid_x1_head = nn.Conv2d(16, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_x2_head = nn.Conv2d(36, 4, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.grid_y2_head = nn.Conv2d(36, 4, kernel_size=(1, 7), padding=(0, 3), bias=True)

        # Black-K panel divider branch (identical shapes to V7b for warm-start!)
        self.k_s1 = _ConvBnSiLU(6, 12, k=3, s=1, p=1)
        self.k_s2 = nn.Sequential(
            _ConvBnSiLU(12, 32, k=3, s=2, p=1),
            _ConvBnSiLU(32, 32, k=3, s=1, p=1),
        )
        self.k_s4 = nn.Sequential(
            _ConvBnSiLU(32, 48, k=3, s=2, p=1),
            _ResConvBlock(48, 48),
        )
        self.div_x1_head = nn.Conv2d(12, 2, kernel_size=(9, 1), padding=(4, 0), bias=True)
        self.div_x2_head = nn.Conv2d(32, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)

        n_x2, n_y2 = 2 * self.rx2 + 1, 2 * self.ry2 + 1
        n_x1, n_y1 = 2 * self.rx1 + 1, 2 * self.ry1 + 1

        self.proj_gx2 = _ConvBnSiLU(9 * n_x2, 56, k=1, s=1, p=0)
        self.proj_gy2 = _ConvBnSiLU(8 * n_y2, 36, k=1, s=1, p=0)
        self.proj_v1 = _ConvBnSiLU(5 * n_x1 * 2, 56, k=1, s=1, p=0)
        self.proj_div = _ConvBnSiLU(4 * n_x2 + 4 * n_x1, 48, k=1, s=1, p=0)

        in_s4 = 56 + 36 + 56 + 48 + 56 + 48
        self.fuse_s4_pre = nn.Sequential(
            _ConvBnSiLU(in_s4, 144, k=3, s=1, p=1),
            _ResConvBlock(144, 144),
        )

        self.down_s8 = nn.Sequential(
            _ConvBnSiLU(144, 160, k=3, s=2, p=1),
            _ResConvBlock(160, 160),
        )
        self.pos_x8 = nn.Parameter(torch.zeros(1, 160, 1, FLOW_V7C_W // 2))
        nn.init.trunc_normal_(self.pos_x8, std=0.02)
        self.h_tf1 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.v_tf1 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.h_tf2 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.v_tf2 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)

        self.fuse_s4_post = nn.Sequential(
            _ConvBnSiLU(160 + 144, 128, k=3, s=1, p=1),
            _ResConvBlock(128, 128),
            nn.Conv2d(128, 128, kernel_size=(7, 3), padding=(3, 1), groups=128, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            _ConvBnSiLU(128, 96, k=3, s=1, p=1),
        )

        self.col_proj = nn.Sequential(
            nn.Conv1d(96 * 3, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(160),
            nn.SiLU(inplace=True),
            nn.Conv1d(160, 160, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(160),
            nn.SiLU(inplace=True),
        )
        self.col_tf = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.head_x2_col = nn.Conv1d(160, n_x2, kernel_size=1)
        self.head_x1_fine_col = nn.Conv1d(160, n_x1, kernel_size=1)
        self.head_x_modes = nn.Conv1d(160, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.head_x_modes.weight)
        nn.init.zeros_(self.head_x_modes.bias)

        for head, ctr in ((self.head_x2_col, self.rx2), (self.head_x1_fine_col, self.rx1)):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
            head.bias.data[ctr] = 2.0

        self.has_grid_head = nn.Sequential(
            nn.Linear(160, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

        # Structurally ink-isolated vertical dy branch (ZERO raw RGB, ZERO k4 black-ink, ZERO ink silhouette!)
        self.dy_s1 = _ConvBnSiLU(5, 12, k=3, s=1, p=1)
        self.dy_s2 = nn.Sequential(
            _ConvBnSiLU(12, 24, k=3, s=2, p=1),
            _ConvBnSiLU(24, 24, k=3, s=1, p=1),
        )
        self.dy_y1_head = nn.Conv2d(12, 2, kernel_size=(1, 9), padding=(0, 4), bias=True)
        self.dy_y2_head = nn.Conv2d(24, 3, kernel_size=(1, 7), padding=(0, 3), bias=True)
        dy_cv_ch = 8 * n_y2 + 5 * n_y1 * 2
        self.dy_fuse = nn.Sequential(
            _ConvBnSiLU(dy_cv_ch, 64, k=1, s=1, p=0),
            _ResConvBlock(64, 64),
        )
        self.dy_col_proj = nn.Sequential(
            nn.Conv1d(64 * 2, 96, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(96),
            nn.SiLU(inplace=True),
            nn.Conv1d(96, 96, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(96),
            nn.SiLU(inplace=True),
        )
        self.dy_col_tf = _TransformerBlock1D(96, num_heads=4, mlp_ratio=2.0)
        self.head_y2_col = nn.Conv1d(96, n_y2, kernel_size=1)
        self.head_y1_fine_col = nn.Conv1d(96, n_y1, kernel_size=1)
        self.head_y_modes = nn.Conv1d(96, 2, kernel_size=5, padding=2)
        nn.init.zeros_(self.head_y_modes.weight)
        nn.init.zeros_(self.head_y_modes.bias)
        for head, ctr in ((self.head_y2_col, self.ry2), (self.head_y1_fine_col, self.ry1)):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
            head.bias.data[ctr] = 2.0

    @staticmethod
    def _fixed_ink_masked_grid_channels(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (det_g_6ch, det_gy_masked_5ch, non_ink_1ch) with dark trace ink strictly zeroed in det_gy_masked."""
        r, g, b = rgb[:, 0:1].float(), rgb[:, 1:2].float(), rgb[:, 2:3].float()
        pink_raw = F.relu(r - 0.5 * (g + b))
        blue_raw = F.relu(b - 0.5 * (r + g))
        green_raw = F.relu(g - 0.5 * (r + b))
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bg_l = F.avg_pool2d(F.avg_pool2d(lum, (21, 1), 1, (10, 0)), (1, 21), 1, (0, 10))
        dark = F.relu(bg_l - lum)
        dark_grid_raw = dark * (dark < 0.28).float()

        max_c = torch.maximum(torch.maximum(r, g), b)
        min_c = torch.minimum(torch.minimum(r, g), b)
        chroma = max_c - min_c
        # Dark achromatic trace/text ink + 5x5 halo strictly masked out for ink-proof vertical dy!
        is_ink = (dark > 0.14) & (chroma < 0.18)
        ink_dil = F.max_pool2d(is_ink.float(), kernel_size=5, stride=1, padding=2) > 0.5
        non_ink = (~ink_dil).float()

        pink_m = pink_raw * non_ink
        blue_m = blue_raw * non_ink
        green_m = green_raw * non_ink
        dark_grid_m = (dark * (dark < 0.22).float()) * non_ink

        # Masked horizontal inpainting across ink strokes so horizontal gridlines continue seamlessly
        # and even the zero-hole silhouette of QRS strokes disappears from the dy branch!
        den_v = F.avg_pool2d(non_ink, (9, 1), 1, (4, 0)).clamp_min(0.15)
        den_h = F.avg_pool2d(non_ink, (1, 15), 1, (0, 7)).clamp_min(0.15)
        pink_v = F.avg_pool2d(pink_m, (9, 1), 1, (4, 0)) / den_v
        pink_h = F.avg_pool2d(pink_m, (1, 15), 1, (0, 7)) / den_h
        blue_h = F.avg_pool2d(blue_m, (1, 15), 1, (0, 7)) / den_h
        green_h = F.avg_pool2d(green_m, (1, 15), 1, (0, 7)) / den_h
        dark_h = F.avg_pool2d(dark_grid_m, (1, 15), 1, (0, 7)) / den_h

        pink_inp = torch.where(non_ink > 0.5, pink_m, pink_h)
        blue_inp = torch.where(non_ink > 0.5, blue_m, blue_h)
        green_inp = torch.where(non_ink > 0.5, green_m, green_h)
        dark_inp = torch.where(non_ink > 0.5, dark_grid_m, dark_h)

        pink_rms = torch.sqrt(F.avg_pool2d(pink_inp * pink_inp, (21, 21), 1, (10, 10)).clamp_min(1e-4))
        pink_v_norm = (pink_v / (pink_rms + 0.015)).clamp(0.0, 4.0) * 0.25
        pink_h_norm = (pink_h / (pink_rms + 0.015)).clamp(0.0, 4.0) * 0.25

        det_g = torch.cat([pink_raw, blue_raw, green_raw, dark_grid_raw, pink_v_norm, pink_h_norm], dim=1)
        det_gy_inp = torch.cat([pink_inp, blue_inp, green_inp, dark_inp, pink_h_norm], dim=1)
        return det_g, det_gy_inp, non_ink

    def dy_parameters(self) -> list[nn.Parameter]:
        """Parameters belonging exclusively to the ink-masked vertical dy branch."""
        mods = (
            self.dy_s1,
            self.dy_s2,
            self.dy_y1_head,
            self.dy_y2_head,
            self.dy_fuse,
            self.dy_col_proj,
            self.dy_col_tf,
            self.head_y2_col,
            self.head_y1_fine_col,
            self.head_y_modes,
        )
        return [p for m in mods for p in m.parameters()]

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb = x[:, :3]
        ref5 = x[:, 3:4].float()
        ref1 = x[:, 4:5].float()
        ref_div = x[:, 5:6].float()

        det_g, det_gy_m, non_ink = self._fixed_ink_masked_grid_channels(rgb)
        det_k = WaveParseDualCostVolAlignerV7._fixed_black_k_channels(rgb)

        g1 = self.g_s1(torch.cat([rgb, det_g.to(rgb.dtype)], dim=1))
        g2 = self.g_s2(g1)
        g4 = self.g_s4(g2)

        k1 = self.k_s1(torch.cat([rgb, det_k.to(rgb.dtype), ref_div.to(rgb.dtype)], dim=1))
        k2 = self.k_s2(k1)
        k4 = self.k_s4(k2)

        det_g2 = F.avg_pool2d(det_g, 2, 2)
        det_k2 = F.avg_pool2d(det_k, 2, 2)
        ref5_2 = F.avg_pool2d(ref5, 2, 2)
        rdiv_2 = F.avg_pool2d(ref_div, 2, 2)

        zsc = WaveParseDualCostVolAlignerV7._spatial_zscore
        ncc_x = WaveParseDualCostVolAlignerV7._windowed_ncc_1d_x
        ncc_y = WaveParseDualCostVolAlignerV7._windowed_ncc_1d_y
        div_x = WaveParseDualCostVolAlignerV7._aperiodic_div_ncc_x

        ref_x2 = zsc(ref5_2.mean(dim=2, keepdim=True))
        ref_y2 = zsc(ref5_2.mean(dim=3, keepdim=True))
        gx2 = zsc(torch.cat([det_g2[:, :5], self.grid_x2_head(g2).float()], dim=1))
        gy2 = zsc(torch.cat([det_g2[:, :4], self.grid_y2_head(g2).float()], dim=1))
        cx2 = ncc_x(ref_x2, gx2, self.rx2, win_hw=(25, 41), out_stride=2)
        cy2 = ncc_y(ref_y2, gy2, self.ry2, win_hw=(13, 55), out_stride=2)

        gx1 = zsc(torch.cat([det_g[:, 0:1], det_g[:, 3:5], self.grid_x1_head(g1).float()], dim=1))
        ref5_x1 = zsc(ref5.mean(dim=2, keepdim=True))
        ref1_x1 = zsc(ref1.mean(dim=2, keepdim=True))
        cx1_5 = ncc_x(ref5_x1, gx1, self.rx1, win_hw=(25, 81), out_stride=4)
        cx1_1 = ncc_x(ref1_x1, gx1, self.rx1, win_hw=(25, 33), out_stride=4)

        kd2 = torch.cat([det_k2, self.div_x2_head(k2).float()], dim=1)
        kd1 = torch.cat([det_k, self.div_x1_head(k1).float()], dim=1)
        cdiv2 = div_x(rdiv_2, kd2, self.rx2, win_hw=(15, 11), out_stride=2)
        cdiv1 = div_x(ref_div, kd1, self.rx1, win_hw=(25, 17), out_stride=4)

        f4 = self.fuse_s4_pre(
            torch.cat(
                [
                    self.proj_gx2(cx2.to(g4.dtype)),
                    self.proj_gy2(cy2.to(g4.dtype)),
                    self.proj_v1(torch.cat([cx1_5, cx1_1], dim=1).to(g4.dtype)),
                    self.proj_div(torch.cat([cdiv2, cdiv1], dim=1).to(g4.dtype)),
                    g4,
                    k4,
                ],
                dim=1,
            )
        )

        f8 = self.down_s8(f4)
        bs, c8, h8, w8 = f8.shape
        pos = self.pos_x8 if self.pos_x8.shape[-1] == w8 else F.interpolate(self.pos_x8, size=(1, w8), mode="bilinear", align_corners=False)
        f8 = f8 + pos.to(f8.dtype)
        for h_tf, v_tf in ((self.h_tf1, self.v_tf1), (self.h_tf2, self.v_tf2)):
            th = h_tf(f8.permute(0, 2, 3, 1).reshape(bs * h8, w8, c8))
            f8 = th.reshape(bs, h8, w8, c8).permute(0, 3, 1, 2).contiguous()
            tv = v_tf(f8.permute(0, 3, 2, 1).reshape(bs * w8, h8, c8))
            f8 = tv.reshape(bs, w8, h8, c8).permute(0, 3, 2, 1).contiguous()

        has_grid_logit = self.has_grid_head(f8.float().mean(dim=(2, 3))).squeeze(-1)

        d4 = self.fuse_s4_post(
            torch.cat([F.interpolate(f8, size=f4.shape[-2:], mode="bilinear", align_corners=False), f4], dim=1)
        )

        _, _, H4, W4 = d4.shape
        y_lin = torch.linspace(-1.0 + 1.0 / H4, 1.0 - 1.0 / H4, H4, device=x.device, dtype=torch.float32)
        p1 = y_lin.view(1, 1, H4, 1)
        p2 = (1.5 * y_lin * y_lin - 0.5).view(1, 1, H4, 1)

        d4_f = d4.float()
        col_feat = torch.cat(
            [
                d4_f.mean(dim=2),
                (d4_f * p1).mean(dim=2) * 3.0,
                (d4_f * p2).mean(dim=2) * 5.0,
            ],
            dim=1,
        ).to(d4.dtype)
        c1d = self.col_proj(col_feat)
        c1d = self.col_tf(c1d.transpose(1, 2)).transpose(1, 2).contiguous()

        logits_x2_col = self.head_x2_col(c1d).float()
        logits_x1_fine_col = self.head_x1_fine_col(c1d).float()
        modes = self.head_x_modes(c1d).float()
        res_col = 0.12 * torch.tanh(modes[:, 0])
        dx_tilt = 0.55 * torch.tanh(modes[:, 1])
        dx_bend = 0.35 * torch.tanh(modes[:, 2])

        px2_x = float(x.shape[-1] // 2) / self.span_x_mm
        px1_x = float(x.shape[-1]) / self.span_x_mm
        px2_y = float(x.shape[-2] // 2) / self.span_y_mm
        px1_y = float(x.shape[-2]) / self.span_y_mm
        kx2 = torch.arange(-self.rx2, self.rx2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)
        kx1 = torch.arange(-self.rx1, self.rx1 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)
        ky2 = torch.arange(-self.ry2, self.ry2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)
        ky1 = torch.arange(-self.ry1, self.ry1 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)

        dx_coarse_col = (F.softmax(logits_x2_col, dim=1) * kx2).sum(dim=1) / px2_x
        dx_fine_col = (F.softmax(logits_x1_fine_col, dim=1) * kx1).sum(dim=1) / px1_x
        w_fine = torch.sigmoid((0.42 - dx_coarse_col.abs()) * 20.0)
        dx_col = (1.0 - w_fine) * dx_coarse_col + w_fine * dx_fine_col + res_col

        p1_hw = y_lin.view(1, H4, 1)
        p2_hw = (1.5 * y_lin * y_lin - 0.5).view(1, H4, 1)
        dx_mm = dx_col.unsqueeze(1) + p1_hw * dx_tilt.unsqueeze(1) + p2_hw * dx_bend.unsqueeze(1)

        # ---- Structurally ink-isolated low-order vertical dy branch ----
        dy1 = self.dy_s1(det_gy_m.to(rgb.dtype))
        dy2 = self.dy_s2(dy1)
        det_gy2 = F.avg_pool2d(det_gy_m, 2, 2)

        gy2_m = zsc(torch.cat([det_gy2, self.dy_y2_head(dy2).float()], dim=1))
        gy1_m = zsc(torch.cat([det_gy_m[:, 0:1], det_gy_m[:, 3:5], self.dy_y1_head(dy1).float()], dim=1))
        ref5_y1 = zsc(ref5.mean(dim=3, keepdim=True))
        ref1_y1 = zsc(ref1.mean(dim=3, keepdim=True))

        cy2_m = ncc_y(ref_y2, gy2_m, self.ry2, win_hw=(13, 55), out_stride=2)
        cy1_5_m = ncc_y(ref5_y1, gy1_m, self.ry1, win_hw=(25, 81), out_stride=4)
        cy1_1_m = ncc_y(ref1_y1, gy1_m, self.ry1, win_hw=(13, 41), out_stride=4)

        dy_f4 = self.dy_fuse(torch.cat([cy2_m, cy1_5_m, cy1_1_m], dim=1).to(rgb.dtype)).float()
        dy_col_feat = torch.cat([dy_f4.mean(dim=2), (dy_f4 * p1).mean(dim=2) * 3.0], dim=1).to(rgb.dtype)
        dy_c1d = self.dy_col_proj(dy_col_feat)
        dy_c1d = self.dy_col_tf(dy_c1d.transpose(1, 2)).transpose(1, 2).contiguous()

        logits_y2_col = self.head_y2_col(dy_c1d).float()
        logits_y1_fine_col = self.head_y1_fine_col(dy_c1d).float()
        y_modes = self.head_y_modes(dy_c1d).float()
        res_y_col = 0.12 * torch.tanh(y_modes[:, 0])
        dy_scale = 0.25 * torch.tanh(y_modes[:, 1])

        dy_coarse_col = (F.softmax(logits_y2_col, dim=1) * ky2).sum(dim=1) / px2_y
        dy_fine_col = (F.softmax(logits_y1_fine_col, dim=1) * ky1).sum(dim=1) / px1_y
        w_yfine = torch.sigmoid((0.85 - dy_coarse_col.abs()) * 10.0)
        has_ref_grid = (ref5.abs().amax(dim=(1, 2, 3)) > 1e-4).float()
        dy_col = ((1.0 - w_yfine) * dy_coarse_col + w_yfine * dy_fine_col + res_y_col) * has_ref_grid.view(-1, 1)
        dy_scale = dy_scale * has_ref_grid.view(-1, 1)
        dy_mm = dy_col.unsqueeze(1) + p1_hw * dy_scale.unsqueeze(1)

        flow_mm = torch.stack([dx_mm, dy_mm], dim=1)
        return {
            "flow_mm": flow_mm,
            "dx_col_mm": dx_col,
            "dx_tilt_mm": dx_tilt,
            "dx_bend_mm": dx_bend,
            "dx_coarse_col": dx_coarse_col,
            "dx_fine_col": dx_fine_col,
            "logits_x2_col": logits_x2_col,
            "logits_x1_fine_col": logits_x1_fine_col,
            "dy_col_mm": dy_col,
            "dy_scale_mm": dy_scale,
            "dy_coarse_col": dy_coarse_col,
            "dy_fine_col": dy_fine_col,
            "logits_y2_col": logits_y2_col,
            "logits_y1_fine_col": logits_y1_fine_col,
            "has_grid_logit": has_grid_logit,
        }


def warm_start_v7c_from_v7b(model_v7c: WaveParseDualCostVolAlignerV7c, v7b_state_dict: dict[str, torch.Tensor]) -> dict[str, int]:
    """Warm-start V7c trunk from a trained V7b state_dict (exact copies + lag-axis linear resampling for resized heads)."""
    dst = model_v7c.state_dict()
    stats = {"exact": 0, "resized": 0, "skipped": 0}
    with torch.no_grad():
        for k, v_dst in dst.items():
            if k not in v7b_state_dict:
                stats["skipped"] += 1
                continue
            v_src = v7b_state_dict[k].float()
            if v_src.shape == v_dst.shape:
                v_dst.copy_(v_src.to(v_dst.dtype))
                stats["exact"] += 1
            elif k == "g_s1.block.0.weight" and v_src.shape[1] == 7 and v_dst.shape[1] == 9:
                v_dst.zero_()
                v_dst[:, :7].copy_(v_src.to(v_dst.dtype))
                stats["resized"] += 1
            elif k == "pos_x8" and v_src.ndim == 4:
                interp = F.interpolate(v_src, size=v_dst.shape[-2:], mode="bilinear", align_corners=False)
                v_dst.copy_(interp.to(v_dst.dtype))
                stats["resized"] += 1
            elif k in ("head_x2_col.weight", "head_x1_fine_col.weight") and v_src.ndim == 3:
                # Resample lag-bin axis along dim 0 (out_ch, in_ch, 1)
                res = F.interpolate(v_src.permute(1, 2, 0), size=v_dst.shape[0], mode="linear", align_corners=True).permute(2, 0, 1)
                v_dst.copy_(res.to(v_dst.dtype))
                stats["resized"] += 1
            elif k in ("head_x2_col.bias", "head_x1_fine_col.bias") and v_src.ndim == 1:
                res = F.interpolate(v_src.view(1, 1, -1), size=v_dst.shape[0], mode="linear", align_corners=True).view(-1)
                v_dst.copy_(res.to(v_dst.dtype))
                stats["resized"] += 1
            else:
                stats["skipped"] += 1
    model_v7c.load_state_dict(dst, strict=True)
    return stats


# =============================================================================
# Cycle 8: WaveParseGridFormerV3 — Fixed-Zero-Phase Direct End-to-End 2D
# Grid-Locked MIT Lead Decoder (ZERO V7b, ZERO RGB/d0 Warp, ZERO flow_gt, ZERO BN)
# =============================================================================

GRIDFORMER_V3_CROP_H = 800       # 80.0 mm @ 10.0 px/mm (10.0 uV/px, +-4.00 mV, exact 16 x 5-mm boxes!)
GRIDFORMER_V3_CROP_W = 1120      # 70.0 mm @ 16.0 px/mm (1000 px active = 62.5 mm + 7.5 mm snap margin, exact 14 x 5-mm boxes!)
GRIDFORMER_V3_ACTIVE_W = 1000    # 62.5 mm @ 16.0 px/mm (exact 1.000 mm = 16 px = stride-16 token!)
GRIDFORMER_V3_SPAN_X_MM = 70.0
GRIDFORMER_V3_SPAN_Y_MM = 80.0
GRIDFORMER_V3_PX_PER_MM_X = 16.0
GRIDFORMER_V3_PX_PER_MM_Y = 10.0


class _ResGnBlock1D(nn.Module):
    """GroupNorm-only dilated 1D residual block for sharp QRS refinement (zero BN drift)."""

    def __init__(self, ch: int, dilation: int = 1, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, ch)
        while g > 1 and (ch % g) != 0:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(g, ch),
            nn.SiLU(inplace=True),
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(g, ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class _UpGnBlock(nn.Module):
    """GroupNorm-only upsample + skip fusion block (zero BatchNorm)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            _ConvGnSiLU(in_ch + skip_ch, out_ch, k=3, s=1, p=1, groups=groups),
            _ResGnConvBlock(out_ch, out_ch, groups=groups),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class _PixelShuffleGnUp(nn.Module):
    """Sharp 2x sub-pixel (PixelShuffle) upsampler with single crisp 3x3 GroupNorm-SiLU refinement."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        self.expand = nn.Conv2d(in_ch, out_ch * 4, kernel_size=1, bias=False)
        self.ps = nn.PixelShuffle(2)
        g = min(groups, out_ch)
        while g > 1 and (out_ch % g) != 0:
            g -= 1
        self.norm = nn.GroupNorm(g, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.refine = _ConvGnSiLU(out_ch, out_ch, k=3, s=1, p=1, groups=g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.norm(self.ps(self.expand(x))))
        return y + self.refine(y)


class GridShiftTokenizer(nn.Module):
    """Parameter-free multi-scale local Windowed-NCC grid-shift tokenizer + GroupNorm projections (100% MIT).

    Computes exact zero-deadzone multi-scale local correlation between deterministic ink-resistant RGB
    grid evidence and canonical `(ref_5mm, ref_1mm)` templates directly on `768 x 1152` (`16 px/mm` X,
    `10 px/mm` Y) crops — strictly zero-gated when `has_grid == 0` — WITHOUT collapsing into a 2-ch
    `flow_mm` bottleneck or warping RGB/d0:
      - `cx5_coarse`: 4 px/mm X (`rx=6 -> +-1.50 mm`, 5-mm box window) — full RectV4_ONLY curved-phone capture
      - `cx5_mid`:    8 px/mm X (`rx=6 -> +-0.75 mm`, 2.5-mm narrow window) — sharp roller-slip cliff capture
      - `cx5_fine`:  16 px/mm X (`rx=6 -> +-0.375 mm`, 1.25-mm window) — sub-pixel 5-mm lock
      - `cx1_fine`:  16 px/mm X (`rx=5 -> +-0.3125 mm`, 1.00-mm window) — 1-mm Vernier vs 178.6-DPI beat check
      - `cy5_clean`:  5 px/mm Y (`ry=5 -> +-1.00 mm`, structurally ink-inpainted!) — vertical bow lock
    """

    def __init__(self, rx_c: int = 6, rx_m: int = 6, rx_f5: int = 6, rx_f1: int = 5, ry_c: int = 5) -> None:
        super().__init__()
        self.rx_c = int(rx_c)
        self.rx_m = int(rx_m)
        self.rx_f5 = int(rx_f5)
        self.rx_f1 = int(rx_f1)
        self.ry_c = int(ry_c)
        in_ch = 4 * ((2 * self.rx_c + 1) + (2 * self.rx_m + 1) + (2 * self.rx_f5 + 1) + (2 * self.rx_f1 + 1) + (2 * self.ry_c + 1))
        # Full-box-bridging horizontal RF (±7.5 mm > 5 mm box!) on (48, 144) (0.5 mm/col X, 1.6 mm/row Y)
        self.fuse = nn.Sequential(
            _ConvGnSiLU(in_ch, 96, k=1, s=1, p=0, groups=8),
            _ConvGnSiLUAniso(96, 96, k=(3, 5), p=(1, 2), d=(1, 1), groups=8),
            _ConvGnSiLUAniso(96, 96, k=(3, 5), p=(1, 4), d=(1, 2), groups=8),
            _ConvGnSiLUAniso(96, 96, k=(3, 5), p=(1, 8), d=(1, 4), groups=8),
            _ConvGnSiLU(96, 96, k=3, s=1, p=1, groups=8),
        )
        self.to_s16 = _ConvGnSiLU(96, 96, k=3, s=(1, 2), p=1, groups=8)
        self.to_s8 = nn.Conv2d(96, 64, kernel_size=1, bias=False)
        self.to_s4 = nn.Conv2d(96, 48, kernel_size=1, bias=False)

    def forward(
        self,
        rgb: torch.Tensor,
        ref5: torch.Tensor,
        ref1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, H, W = rgb.shape
        has_grid = (ref5.abs().amax(dim=(1, 2, 3), keepdim=True) > 0.05).float()
        zsc = InDecoderGridNCCWarp._spatial_zscore

        # 1) Fine 16 px/mm X (384 x 1152 -> out (48, 144))
        rgb_x1 = F.avg_pool2d(rgb, kernel_size=(2, 1), stride=(2, 1))
        r5_x1 = F.avg_pool2d(ref5.float(), kernel_size=(2, 1), stride=(2, 1))
        r1_x1 = F.avg_pool2d(ref1.float(), kernel_size=(2, 1), stride=(2, 1))
        g_x1 = InDecoderGridNCCWarp._fixed_grid_channels(rgb_x1)
        gx1_z = zsc(g_x1)
        r5_x1_z = zsc(r5_x1.mean(dim=2, keepdim=True))
        r1_x1_z = zsc(r1_x1.mean(dim=2, keepdim=True))
        cx5_f = InDecoderGridNCCWarp._windowed_ncc_1d_x(r5_x1_z, gx1_z, self.rx_f5, win_hw=(15, 21), out_stride=8)
        cx1_f = InDecoderGridNCCWarp._windowed_ncc_1d_x(r1_x1_z, gx1_z, self.rx_f1, win_hw=(15, 17), out_stride=8)
        tgt_hw = cx5_f.shape[-2:]  # (48, 144) for 768x1152

        # 2) Mid 8 px/mm X (192 x 576 -> out (48, 144))
        g_x2 = F.avg_pool2d(g_x1, kernel_size=2, stride=2)
        r5_x2 = F.avg_pool2d(r5_x1, kernel_size=2, stride=2)
        cx5_m = InDecoderGridNCCWarp._windowed_ncc_1d_x(
            zsc(r5_x2.mean(dim=2, keepdim=True)), zsc(g_x2), self.rx_m, win_hw=(11, 21), out_stride=4
        )
        if cx5_m.shape[-2:] != tgt_hw:
            cx5_m = F.interpolate(cx5_m, size=tgt_hw, mode="bilinear", align_corners=False)

        # 3) Coarse 4 px/mm X (96 x 288 -> out (48, 144), +-1.50 mm capture!)
        g_x4 = F.avg_pool2d(g_x2, kernel_size=2, stride=2)
        r5_x4 = F.avg_pool2d(r5_x2, kernel_size=2, stride=2)
        cx5_c = InDecoderGridNCCWarp._windowed_ncc_1d_x(
            zsc(r5_x4.mean(dim=2, keepdim=True)), zsc(g_x4), self.rx_c, win_hw=(9, 21), out_stride=2
        )
        if cx5_c.shape[-2:] != tgt_hw:
            cx5_c = F.interpolate(cx5_c, size=tgt_hw, mode="bilinear", align_corners=False)

        # 4) Structurally ink-inpainted 5 px/mm Y (384 x 288 -> out (48, 144), +-1.00 mm vertical bow!)
        rgb_y = F.avg_pool2d(rgb, kernel_size=(2, 4), stride=(2, 4))
        r5_y = F.avg_pool2d(ref5.float(), kernel_size=(2, 4), stride=(2, 4))
        gy_clean = InDecoderGridNCCWarp._ink_inpainted_grid_channels(rgb_y)
        cy5_c = InDecoderGridNCCWarp._windowed_ncc_1d_y(
            zsc(r5_y.mean(dim=3, keepdim=True)), zsc(gy_clean), self.ry_c, win_hw=(25, 17), out_stride=(8, 2)
        )
        if cy5_c.shape[-2:] != tgt_hw:
            cy5_c = F.interpolate(cy5_c, size=tgt_hw, mode="bilinear", align_corners=False)

        raw = torch.cat([cx5_c, cx5_m, cx5_f, cx1_f, cy5_c], dim=1) * has_grid
        gc = self.fuse(raw.to(rgb.dtype)) * has_grid.to(rgb.dtype)  # (B, 96, 48, 144)

        gc_s16 = self.to_s16(gc)
        if gc_s16.shape[-2:] != (H // 16, W // 16):
            gc_s16 = F.interpolate(gc_s16, size=(H // 16, W // 16), mode="bilinear", align_corners=False)
        gc_s16 = gc_s16 * has_grid.to(rgb.dtype)

        gc_s8 = self.to_s8(F.interpolate(gc, size=(H // 8, W // 8), mode="bilinear", align_corners=False)) * has_grid.to(rgb.dtype)
        gc_s4 = self.to_s4(F.interpolate(gc, size=(H // 4, W // 4), mode="bilinear", align_corners=False)) * has_grid.to(rgb.dtype)
        return gc_s16, gc_s8, gc_s4, has_grid


class GridGuidedShift2D(nn.Module):
    """Continuous MPS-native differentiable 2D bilinear feature transport at stride 4 (zero BN, zero flow_gt).

    Replaces quantized softmax offsets (which suffered gradient starvation around identity bias) with exact
    sub-pixel MPS-native `gather` bilinear transport at `s4` (`200 x 280`, 96 semantic channels) BEFORE
    `up2 -> up1(PixelShuffle) -> up0(PixelShuffle) -> heatmap_head`:
      - `dx_s4(x, y)` (2D, `+-1.60 mm`): full range for curved-phone shear, flatbed arches, roller cliffs, 5-mm bumps.
      - `dy_s4(x)` (strictly 1D vertical-invariant, `∂dy/∂y == 0`, `+-1.20 mm`): pools across all 200 rows (`5` full
        5-mm horizontal pink lines via ink-inpainted `cy5_clean` in `gc_s4`) -> 14x SNR for `0-1.5 Hz` vertical bow
        and structurally immune to QRS amplitude distortion!
      - Exact `0.000000` identity on gridless sheets (`has_grid == 0`).
      - Zero `d0` double-exposure ghosting because `up2 -> up1 -> up0` synthesize a crisp unimodal 1-px peak at `s1`.
    """

    def __init__(
        self,
        ctx_ch: int,
        max_dx_mm: float = 1.60,
        max_dy_mm: float = 1.20,
        span_x_mm: float = GRIDFORMER_V3_SPAN_X_MM,
        span_y_mm: float = GRIDFORMER_V3_SPAN_Y_MM,
        shift_init_std: float = 1e-3,
        use_col_pool_dx: bool = False,
    ) -> None:
        super().__init__()
        self.max_dx_mm = float(max_dx_mm)
        self.max_dy_mm = float(max_dy_mm)
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.use_col_pool_dx = bool(use_col_pool_dx)
        mid = 64
        self.ctx_proj = _ConvGnSiLU(ctx_ch, mid, k=1, s=1, p=0, groups=8)
        if self.use_col_pool_dx:
            # Cycle 15: full 80-mm vertical column-pooled 1D dx head (immune to tall 1,500-2,500 uV QRS ink!)
            # Strictly odd kernels (5, 9, 1) preserve bit-exact horizontal flip-TTA equivariance.
            self.pred_x_col = nn.Sequential(
                nn.Conv1d(mid * 2, 64, kernel_size=5, padding=2, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(inplace=True),
                nn.Conv1d(64, 48, kernel_size=9, padding=4, bias=False),
                nn.GroupNorm(8, 48),
                nn.SiLU(inplace=True),
                nn.Conv1d(48, 1, kernel_size=1),
            )
            nn.init.normal_(self.pred_x_col[-1].weight, std=float(shift_init_std))
            nn.init.zeros_(self.pred_x_col[-1].bias)
        self.pred_x = nn.Sequential(
            _ConvGnSiLUAniso(mid, mid, k=(3, 5), p=(1, 2), d=(1, 1), groups=8),
            _ConvGnSiLU(mid, 32, k=3, s=1, p=1, groups=8),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.pred_y = nn.Sequential(
            nn.Conv1d(mid, 48, kernel_size=9, padding=4, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv1d(48, 32, kernel_size=9, padding=4, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        # Smooth near-zero start with strong gradient flow (`shift_init_std=0.025` for active s4 alignment!)
        nn.init.normal_(self.pred_x[-1].weight, std=float(shift_init_std) * (0.5 if self.use_col_pool_dx else 1.0))
        nn.init.zeros_(self.pred_x[-1].bias)
        nn.init.normal_(self.pred_y[-1].weight, std=float(shift_init_std))
        nn.init.zeros_(self.pred_y[-1].bias)
        self._last_dx_mm: torch.Tensor | None = None
        self._last_dy_mm: torch.Tensor | None = None

    @staticmethod
    def _mps_bilinear_warp_2d(feat: torch.Tensor, dx_px: torch.Tensor, dy_px: torch.Tensor) -> torch.Tensor:
        """Differentiable bilinear warp: `out(y, x) = feat(y + dy_px, x + dx_px)`.

        Uses fused `F.grid_sample` on CUDA (train+eval) and MPS inference (`not torch.is_grad_enabled()`,
        `6x` faster, `4x` less VRAM, `<1e-6` fp32 parity with CPU/CUDA), retaining zero-expansion
        gather indexing for MPS training backward and CPU.
        """
        b, c, h, w = feat.shape
        dev = feat.device
        ys = (torch.arange(h, device=dev, dtype=torch.float32).view(1, h, 1) + dy_px.squeeze(1).float()).clamp(0.0, float(h - 1) - 1e-4)
        xs = (torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, w) + dx_px.squeeze(1).float()).clamp(0.0, float(w - 1) - 1e-4)
        if dev.type == "cuda" or (dev.type == "mps" and (not torch.is_grad_enabled())):
            gx = (2.0 * xs / max(1.0, float(w - 1))) - 1.0
            gy = (2.0 * ys / max(1.0, float(h - 1))) - 1.0
            grid = torch.stack([gx, gy], dim=-1)  # float32! Never bf16 (bf16 ULP=1/128 quantizes W=1120 by 4.4 px!)
            return F.grid_sample(feat.float(), grid, mode="bilinear", padding_mode="border", align_corners=True).to(dtype=feat.dtype)
        x0 = xs.floor().long()
        y0 = ys.floor().long()
        x1 = (x0 + 1).clamp(max=w - 1)
        y1 = (y0 + 1).clamp(max=h - 1)
        wx = (xs - x0.float()).unsqueeze(1).to(feat.dtype)
        wy = (ys - y0.float()).unsqueeze(1).to(feat.dtype)
        if b == 1:
            f2 = feat[0].reshape(c, h * w)
            y0w = y0[0] * w
            v00 = f2[:, (y0w + x0[0]).reshape(-1)].reshape(1, c, h, w)
            v01 = f2[:, (y0w + x1[0]).reshape(-1)].reshape(1, c, h, w)
            del y0w
            top = v00 * (1.0 - wx) + v01 * wx
            del v00, v01
            y1w = y1[0] * w
            v10 = f2[:, (y1w + x0[0]).reshape(-1)].reshape(1, c, h, w)
            v11 = f2[:, (y1w + x1[0]).reshape(-1)].reshape(1, c, h, w)
            del y1w, f2
            bot = v10 * (1.0 - wx) + v11 * wx
            del v10, v11
            return top * (1.0 - wy) + bot * wy
        else:
            bi = torch.arange(b, device=dev).view(b, 1, 1)
            f3 = feat.permute(0, 2, 3, 1)
            v00 = f3[bi, y0, x0].permute(0, 3, 1, 2)
            v01 = f3[bi, y0, x1].permute(0, 3, 1, 2)
            top = v00 * (1.0 - wx) + v01 * wx
            del v00, v01
            v10 = f3[bi, y1, x0].permute(0, 3, 1, 2)
            v11 = f3[bi, y1, x1].permute(0, 3, 1, 2)
            del f3, bi
            bot = v10 * (1.0 - wx) + v11 * wx
            del v10, v11
            return top * (1.0 - wy) + bot * wy

    def forward(
        self,
        ctx: torch.Tensor,
        feat: torch.Tensor,
        has_grid: torch.Tensor,
        *,
        extra_ctx: torch.Tensor | None = None,
        extra_feats: list[torch.Tensor] | None = None,
        return_flow: bool = False,
    ) -> torch.Tensor | tuple:
        if ctx.shape[-2:] != feat.shape[-2:]:
            ctx = F.interpolate(ctx, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        b, _, h, w = feat.shape
        c = self.ctx_proj(ctx)
        if extra_ctx is not None:
            ec = extra_ctx
            if ec.shape[-2:] != (h, w):
                ec = F.interpolate(ec, size=(h, w), mode="bilinear", align_corners=False)
            c = c + ec.to(c.dtype)
        hg = has_grid.float()
        if self.use_col_pool_dx:
            c_col = torch.cat([c.mean(dim=2), c.amax(dim=2)], dim=1)  # (B, 2*mid, W)
            dx_col = self.pred_x_col(c_col).float().unsqueeze(2)      # (B, 1, 1, W)
            dx_res = self.pred_x(c).float()                           # (B, 1, H, W)
            dx_res = dx_res - dx_res.mean(dim=2, keepdim=True)        # strictly zero-mean 2D shear/cliff residual
            dx_mm = (self.max_dx_mm * torch.tanh(dx_col + dx_res)) * hg
        else:
            dx_mm = (self.max_dx_mm * torch.tanh(self.pred_x(c).float())) * hg  # (B, 1, H, W)
        dy_1d = (self.max_dy_mm * torch.tanh(self.pred_y(c.mean(dim=2)).float())).unsqueeze(2) * hg  # (B, 1, 1, W)
        self._last_dx_mm = dx_mm.detach()
        self._last_dy_mm = dy_1d.detach()
        dx_px = dx_mm * (float(w) / self.span_x_mm)
        dy_px = dy_1d.expand(b, 1, h, w) * (float(h) / self.span_y_mm)
        warped = self._mps_bilinear_warp_2d(feat, dx_px, dy_px)
        hg_d = has_grid.to(feat.dtype)
        out_main = hg_d * warped + (1.0 - hg_d) * feat
        if extra_feats is None:
            return (out_main, dx_mm, dy_1d) if return_flow else out_main
        use_ckpt_mps = self.training and (feat.device.type == "mps")
        warped_extras: list[torch.Tensor] = []
        for ef in extra_feats:
            _, _, he, we = ef.shape
            dx_e = F.interpolate(dx_mm, size=(he, we), mode="bilinear", align_corners=False) * (float(we) / self.span_x_mm)
            dy_e = F.interpolate(dy_1d, size=(1, we), mode="bilinear", align_corners=False).expand(b, 1, he, we) * (float(he) / self.span_y_mm)
            if use_ckpt_mps and (he * we >= 300_000) and (ef.requires_grad or dx_e.requires_grad or dy_e.requires_grad):
                wf = _grad_ckpt(self._mps_bilinear_warp_2d, ef, dx_e, dy_e, use_reentrant=False)
            else:
                wf = self._mps_bilinear_warp_2d(ef, dx_e, dy_e)
            hge = has_grid.to(ef.dtype)
            warped_extras.append(hge * wf + (1.0 - hge) * ef)
        if return_flow:
            return out_main, warped_extras, dx_mm, dy_1d
        return out_main, warped_extras


class WaveParseGridFormerV3(nn.Module):
    """Cycle 8 Fixed-Zero-Phase Direct End-to-End 2D Grid-Locked MIT Lead Decoder (~40M / ~80 MB fp16).

    100% clean-room MIT, ZERO BatchNorm anywhere (100% LayerNorm + GroupNorm), ZERO V7b, ZERO RGB/d0
    image warping, ZERO flow_gt supervision.
    Designed to decode directly from untouched `RectV4_ONLY` crops snapped to exact canonical grid phase
    `(ph_x = 0.000 mm, ph_y = 0.000 mm)` at `800 x 1120` (`10.0 px/mm` Y = `10.0 uV/px`, `16.0 px/mm` X
    where `stride 16 == 1.000 mm` exact and `70.0 mm = 14 x 5 mm` gives bit-exact flip symmetry!).

    Input:  (B, 8, 800, 1120) -> [R, G, B, baseline_prior, y_coord_norm, ref_5mm, ref_1mm, ref_div]
    Output: dict(heatmap_logits (B,1,H,W), visibility_logits (B,1,W), y_exp (B,W), y_refined (B,W))
    """

    def __init__(
        self,
        pretrained: bool = True,
        use_refine_1d: bool = True,
        in_chans: int = 8,
        span_x_mm: float = GRIDFORMER_V3_SPAN_X_MM,
        span_y_mm: float = GRIDFORMER_V3_SPAN_Y_MM,
        max_dx_mm: float = 1.60,
        max_dy_mm: float = 1.20,
        shift_init_std: float = 1e-3,
        use_fine_skips: bool = False,
        use_quad_s4: bool = False,
        use_aux_hm4: bool = False,
        backbone: str = "convnext_tiny",
        tf_depth: str = "base",
        use_col_pool_dx: bool = False,
        fine_ch: tuple[int, int] = (16, 24),
    ) -> None:
        super().__init__()
        self.in_chans = int(in_chans)
        self.use_refine_1d = bool(use_refine_1d)
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.max_dx_mm = float(max_dx_mm)
        self.max_dy_mm = float(max_dy_mm)
        self.shift_init_std = float(shift_init_std)
        self.use_fine_skips = bool(use_fine_skips)
        self.use_quad_s4 = bool(use_quad_s4)
        self.use_aux_hm4 = bool(use_aux_hm4)
        self.backbone_name = str(backbone)
        self.tf_depth = str(tf_depth)
        self.use_col_pool_dx = bool(use_col_pool_dx)
        self.fine_ch = (int(fine_ch[0]), int(fine_ch[1]))

        # ImageNet-1K pretrained ConvNeXt backbone (100% BSD/MIT torchvision, LayerNorm-only, 0 BatchNorm!)
        if self.backbone_name == "convnext_tiny":
            weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            cn = tvm.convnext_tiny(weights=weights)
        elif self.backbone_name == "convnext_small":
            weights = tvm.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
            cn = tvm.convnext_small(weights=weights)
        else:
            raise ValueError(f"Unsupported GridFormer backbone={self.backbone_name!r}; expected 'convnext_tiny' or 'convnext_small'.")
        old_conv = cn.features[0][0]
        new_conv = nn.Conv2d(
            self.in_chans,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old_conv.weight)
            if self.in_chans > 3:
                nn.init.normal_(new_conv.weight[:, 3:], std=0.02)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        cn.features[0][0] = new_conv

        self.stage4 = nn.Sequential(cn.features[0], cn.features[1])   # stride 4:  (96, 192, 288)
        self.stage8 = nn.Sequential(cn.features[2], cn.features[3])   # stride 8:  (192, 96, 144)
        self.stage16 = nn.Sequential(cn.features[4], cn.features[5])  # stride 16: (384, 48, 72)
        self.stage32 = nn.Sequential(cn.features[6], cn.features[7])  # stride 32: (768, 24, 36)

        # Multi-scale parameter-free Windowed-NCC grid-shift tokenizer (strictly zero-gated when gridless)
        self.grid_tokenizer = GridShiftTokenizer(rx_c=6, rx_m=6, rx_f5=6, rx_f1=5, ry_c=5)
        self.fuse_s16 = _ConvGnSiLU(384 + 96, 384, k=1, s=1, p=0, groups=8)
        self.fuse_s8 = _ConvGnSiLU(192 + 64, 192, k=1, s=1, p=0, groups=8)
        self.fuse_s4 = nn.Sequential(
            _ConvGnSiLU(96 + 48, 96, k=1, s=1, p=0, groups=8),
            _ConvGnSiLUAniso(96, 96, k=(3, 5), p=(1, 2), d=(1, 1), groups=8),
        )

        # Multi-scale 2D Transformer attention: Global @ s32 (25x35), Factorized 2D Axial @ s16 (50x70 = 1.0 mm/tok) & s8 (100x140 = 0.5 mm/tok)
        self.proj32 = nn.Conv2d(768, 320, kernel_size=1, bias=False)
        self.pos32 = nn.Parameter(torch.zeros(1, 320, 25, 35))
        nn.init.trunc_normal_(self.pos32, std=0.02)
        if self.tf_depth == "deep":
            self.global_tf32 = nn.Sequential(
                _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
            )
        elif self.tf_depth == "base":
            self.global_tf32 = nn.Sequential(
                _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
            )
        else:
            raise ValueError(f"Unsupported tf_depth={self.tf_depth!r}; expected 'base' or 'deep'.")

        self.pos_x16 = nn.Parameter(torch.zeros(1, 70, 384))
        self.pos_y16 = nn.Parameter(torch.zeros(1, 50, 384))
        nn.init.trunc_normal_(self.pos_x16, std=0.02)
        nn.init.trunc_normal_(self.pos_y16, std=0.02)
        if self.tf_depth == "deep":
            self.horiz_tf16 = nn.Sequential(
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
            )
            self.vert_tf16 = nn.Sequential(
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
            )
        else:
            self.horiz_tf16 = nn.Sequential(
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
            )
            self.vert_tf16 = _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0)

        self.pos_x8 = nn.Parameter(torch.zeros(1, 140, 192))
        self.pos_y8 = nn.Parameter(torch.zeros(1, 100, 192))
        nn.init.trunc_normal_(self.pos_x8, std=0.02)
        nn.init.trunc_normal_(self.pos_y8, std=0.02)
        if self.tf_depth == "deep":
            self.horiz_tf8 = nn.Sequential(
                _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0),
                _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0),
            )
            self.vert_tf8 = nn.Sequential(
                _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0),
                _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0),
            )
        else:
            self.horiz_tf8 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)
            self.vert_tf8 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)

        # Decoder: s32 -> s16 -> s8 -> GridGuidedShift2D @ s4 -> PixelShuffle(2) s2 -> PixelShuffle(2) s1
        # ZERO unshifted raw stride-1 / stride-2 RGB bypass!
        self.up4 = _UpGnBlock(320, 384, 224, groups=8)  # s16
        self.up3 = _UpGnBlock(224, 192, 128, groups=8)  # s8
        self.s4_shift = GridGuidedShift2D(
            ctx_ch=128 + 96 + 48,
            max_dx_mm=self.max_dx_mm,
            max_dy_mm=self.max_dy_mm,
            span_x_mm=self.span_x_mm,
            span_y_mm=self.span_y_mm,
            shift_init_std=self.shift_init_std,
            use_col_pool_dx=self.use_col_pool_dx,
        )
        self.up2 = _UpGnBlock(128, 96, 96, groups=8)    # s4 (200 x 280)
        self.up1 = _PixelShuffleGnUp(96, 48, groups=8)  # s2 (400 x 560)
        self.up0 = _PixelShuffleGnUp(48, 24, groups=8)  # s1 (800 x 1120)

        if self.use_fine_skips:
            # Co-warped zero-BN lean fine encoder in lockstep with f4 via s4_shift -> 10.0 uV/px notch preservation!
            c1, c2 = self.fine_ch
            g1 = 8 if (c1 % 8 == 0 and c1 >= 24) else 4
            g2 = 8 if (c2 % 8 == 0) else 4
            self.fine_s1 = nn.Sequential(
                _ConvGnSiLU(self.in_chans, c1, k=3, s=1, p=1, groups=g1),
                _ConvGnSiLU(c1, c1, k=3, s=1, p=1, groups=g1),
            )
            self.fine_s2 = nn.Sequential(
                _ConvGnSiLU(c1, c2, k=3, s=2, p=1, groups=g2),
                _ConvGnSiLU(c2, c2, k=3, s=1, p=1, groups=g2),
            )
            self.fuse_fine_s2 = nn.Sequential(
                _ConvGnSiLU(48 + c2, 32, k=3, s=1, p=1, groups=8),
                nn.Conv2d(32, 48, kernel_size=1),
            )
            nn.init.zeros_(self.fuse_fine_s2[-1].weight)
            nn.init.zeros_(self.fuse_fine_s2[-1].bias)
            self.fuse_fine_s1 = nn.Sequential(
                _ConvGnSiLU(24 + c1, 24, k=3, s=1, p=1, groups=8),
                nn.Conv2d(24, 24, kernel_size=1),
            )
            nn.init.zeros_(self.fuse_fine_s1[-1].weight)
            nn.init.zeros_(self.fuse_fine_s1[-1].bias)

        if self.use_quad_s4:
            # Chrominance-aware dilated-ink 1-mm + 5-mm non-ink-luminance quadrature -> s4_shift ctx (zero-init!)
            # When use_col_pool_dx=True (Cycle 15 V5), appends 4 tall-column 26-mm-high channels (16 total)!
            q_in = 16 if self.use_col_pool_dx else 12
            self.quad_s4_proj = nn.Sequential(
                _ConvGnSiLU(q_in, 32, k=3, s=1, p=1, groups=8),
                _ConvGnSiLU(32, 32, k=3, s=1, p=1, groups=8),
                nn.Conv2d(32, 64, kernel_size=1),
            )
            nn.init.zeros_(self.quad_s4_proj[-1].weight)
            nn.init.zeros_(self.quad_s4_proj[-1].bias)

        if self.use_aux_hm4:
            # Direct 1-hop s4 heatmap supervision waking up s4_shift from Step 1!
            self.aux_hm4_head = nn.Conv2d(96, 1, kernel_size=1)

        self.heatmap_head = nn.Conv2d(24, 1, kernel_size=1)
        self.vis_head = nn.Sequential(
            nn.Conv1d(48, 32, kernel_size=7, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        if self.use_refine_1d:
            self.refine_1d_in = nn.Sequential(
                nn.Conv1d(28, 64, kernel_size=5, padding=2, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(inplace=True),
            )
            self.refine_1d_blocks = nn.Sequential(
                _ResGnBlock1D(64, dilation=1, groups=8),
                _ResGnBlock1D(64, dilation=2, groups=8),
                _ResGnBlock1D(64, dilation=4, groups=8),
                _ResGnBlock1D(64, dilation=8, groups=8),
            )
            self.refine_1d_out = nn.Conv1d(64, 1, kernel_size=1)
            nn.init.normal_(self.refine_1d_out.weight, std=1e-3)
            nn.init.zeros_(self.refine_1d_out.bias)

    @staticmethod
    def _interp_1d_pos(pos: torch.Tensor, length: int) -> torch.Tensor:
        if pos.shape[1] == length:
            return pos
        return F.interpolate(pos.transpose(1, 2), size=length, mode="linear", align_corners=False).transpose(1, 2)

    @staticmethod
    def _extract_quad_s4(
        rgb: torch.Tensor,
        has_grid: torch.Tensor,
        span_x_mm: float,
        span_y_mm: float,
        *,
        include_tall_col: bool = False,
    ) -> torch.Tensor:
        """Parameter-free chrominance-aware dilated-ink 1-mm + 5-mm non-ink-luminance quadrature at stride 4.

        Uses Cycle 13's verified `0.34*bg` achromatic ink threshold so dark-gray monochrome 5-mm gridlines are
        never masked while black ECG traces are cleanly replaced by local paper background before quadrature.
        Sign convention: dark gridline shifted to `x_can + dx_mm` yields `q_x = +dx_mm / (P/2) in [-1, 1]`.
        """
        b, _, h, w = rgb.shape
        dev = rgb.device
        rgb_f = rgb.float()
        r, g, bl = rgb_f[:, 0:1], rgb_f[:, 1:2], rgb_f[:, 2:3]
        lum = 0.299 * r + 0.587 * g + 0.114 * bl
        chroma = torch.maximum(torch.maximum(r, g), bl) - torch.minimum(torch.minimum(r, g), bl)
        # Local paper background estimate (wide 5-mm pooling)
        bg = F.avg_pool2d(lum, kernel_size=33, stride=1, padding=16)
        dark = (bg - lum).clamp_min(0.0)
        ink_raw = ((dark > torch.maximum(0.34 * bg, torch.full_like(bg, 46.0 / 255.0))) & (chroma < 0.14)).float()
        # Dilate ink mask ~0.7 mm Y x 0.6 mm X so QRS fringes never leak into 1-mm dot quadrature
        ink_dil = F.max_pool2d(ink_raw, kernel_size=(7, 9), stride=1, padding=(3, 4))
        w_clean = (1.0 - ink_dil).clamp(0.0, 1.0)
        # Non-ink grid darkness (luminance + pink-chroma boost) weighted by clean paper mask
        grid_sig = (dark + 0.85 * (r - 0.5 * (g + bl)).clamp_min(0.0)) * w_clean
        # Remove local DC from grid_sig over a 1-mm / 5-mm box weighted by clean paper
        eps = 1e-4

        x_mm = ((torch.arange(w, device=dev, dtype=torch.float32) + 0.5) * (float(span_x_mm) / float(w))).view(1, 1, 1, w)
        y_mm = ((torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * (float(span_y_mm) / float(h))).view(1, 1, h, 1)

        def _quad_axis(sig: torch.Tensor, w_m: torch.Tensor, coord: torch.Tensor, period_mm: float, win_s4: tuple[int, int], conf_half: float = 0.012) -> tuple[torch.Tensor, torch.Tensor]:
            ky, kx = win_s4
            py, px = ky // 2, kx // 2
            ang = (2.0 * math.pi / float(period_mm)) * coord
            c_ref = torch.cos(ang)
            s_ref = torch.sin(ang)
            # Exact flip-symmetric 4x4 box integration -> s4 (200x280), then fast stride-1 odd window smoothing!
            w4 = F.avg_pool2d(w_m, kernel_size=4, stride=4)
            s4 = F.avg_pool2d(sig, kernel_size=4, stride=4)
            sc4 = F.avg_pool2d(sig * c_ref, kernel_size=4, stride=4)
            ss4 = F.avg_pool2d(sig * s_ref, kernel_size=4, stride=4)
            wc4 = F.avg_pool2d(w_m * c_ref, kernel_size=4, stride=4)
            ws4 = F.avg_pool2d(w_m * s_ref, kernel_size=4, stride=4)
            w_sum = F.avg_pool2d(w4, kernel_size=(ky, kx), stride=1, padding=(py, px)).clamp_min(eps)
            s_mean = F.avg_pool2d(s4, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum
            re = F.avg_pool2d(sc4, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum - s_mean * F.avg_pool2d(wc4, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum
            im = F.avg_pool2d(ss4, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum - s_mean * F.avg_pool2d(ws4, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum
            mag = torch.sqrt((re * re + im * im).clamp_min(1e-10))
            conf = (mag / (mag + float(conf_half))).clamp(0.0, 1.0) * (w_sum / (w_sum + 0.08)).clamp(0.0, 1.0)
            phase = (torch.atan2(im, re + 1e-8) / math.pi) * conf
            return phase, conf

        q1x_s, a1x_s = _quad_axis(grid_sig, w_clean, x_mm, 1.0, (5, 9))
        q1x_m, a1x_m = _quad_axis(grid_sig, w_clean, x_mm, 1.0, (9, 17))
        q5x, a5x = _quad_axis(grid_sig, w_clean, x_mm, 5.0, (13, 21))
        q1y_s, a1y_s = _quad_axis(grid_sig, w_clean, y_mm, 1.0, (5, 9))
        q1y_m, a1y_m = _quad_axis(grid_sig, w_clean, y_mm, 1.0, (9, 17))
        q5y, a5y = _quad_axis(grid_sig, w_clean, y_mm, 5.0, (13, 21))
        chans = [q1x_s, q1x_m, q5x, q1y_s, q1y_m, q5y, a1x_s, a1x_m, a5x, a1y_s, a1y_m, a5y]
        if include_tall_col:
            # Cycle 15: 26-mm tall x 2.25/5.25-mm narrow non-ink-masked X quadrature -> zero collapse over 2 mV QRS ink!
            # Lower conf_half=0.0025 matches 24x lower scan-grain variance over 65x9 s4 bins so faint 1-mm pink dots stay sharp.
            q1x_t, a1x_t = _quad_axis(grid_sig, w_clean, x_mm, 1.0, (65, 9), conf_half=0.0025)
            q5x_t, a5x_t = _quad_axis(grid_sig, w_clean, x_mm, 5.0, (65, 21), conf_half=0.0025)
            chans.extend([q1x_t, q5x_t, a1x_t, a5x_t])
        out = torch.cat(chans, dim=1)
        return (out * has_grid.float()).to(rgb.dtype)

    def warm_start_from_v35_state_dict(
        self,
        sd_v35: dict[str, torch.Tensor],
        *,
        reinit_s4_shift: bool = True,
    ) -> tuple[int, int]:
        """Warm-start Cycle 14 `WaveParseGridFormerV4` cleanly from frozen Cycle 9 `v35` weights.

        Loads all matching backbone/tokenizer/transformer/decoder/vis/refine weights bit-for-bit,
        keeps Cycle 14's zero-init `fine_s1/fine_s2/fuse_fine_*/quad_s4_proj/aux_hm4_head` fresh,
        and optionally leaves `s4_shift` freshly re-initialized (`shift_init_std=0.020`) so it wakes up.
        """
        cur = self.state_dict()
        updated: dict[str, torch.Tensor] = {}
        loaded = 0
        skipped = 0
        skip_prefixes = ("fine_s1.", "fine_s2.", "fuse_fine_s2.", "fuse_fine_s1.", "quad_s4_proj.", "aux_hm4_head.")
        if reinit_s4_shift:
            skip_prefixes = skip_prefixes + ("s4_shift.",)
        for k, v in cur.items():
            if k.startswith(skip_prefixes):
                updated[k] = v
                skipped += 1
                continue
            if k in sd_v35 and sd_v35[k].shape == v.shape:
                updated[k] = sd_v35[k].float().to(dtype=v.dtype)
                loaded += 1
            else:
                updated[k] = v
                skipped += 1
        self.load_state_dict(updated, strict=True)
        return loaded, skipped

    def refine_from_features(
        self,
        d0: torch.Tensor,
        heatmap_logits: torch.Tensor,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, h, _ = heatmap_logits.shape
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
        y_var = (prob * ((y_grid - y_exp.unsqueeze(1)) ** 2)).sum(dim=1)
        y_std = torch.sqrt(y_var.clamp_min(1e-4))
        if not self.use_refine_1d:
            return y_exp, y_exp
        f_att = (d0.float() * prob.unsqueeze(1)).sum(dim=2)
        y_norm = (y_exp - (h / 2.0)) / (h / 2.0)
        std_norm = (y_std / 48.0).clamp(0.0, 4.0)
        dy_prev = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (1, 0)) / 24.0
        dy_next = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (0, 1)) / 24.0
        feat_1d = torch.cat(
            [y_norm.unsqueeze(1), std_norm.unsqueeze(1), dy_prev.unsqueeze(1), dy_next.unsqueeze(1), f_att],
            dim=1,
        ).to(d0.dtype)
        delta_y = 18.0 * torch.tanh(self.refine_1d_out(self.refine_1d_blocks(self.refine_1d_in(feat_1d))).float().squeeze(1))
        y_ref = (y_exp + delta_y).clamp(0.0, float(h - 1))
        return y_exp, y_ref

    def forward(
        self,
        x: torch.Tensor,
        *,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
        return_s4_flow: bool = False,
    ) -> dict[str, torch.Tensor]:
        b, _, h_in, w_in = x.shape
        use_ckpt_mps = self.training and (x.device.type == "mps")
        rgb = x[:, :3]
        ref5 = x[:, 5:6] if x.shape[1] >= 6 else torch.zeros_like(x[:, 0:1])
        ref1 = x[:, 6:7] if x.shape[1] >= 7 else torch.zeros_like(x[:, 0:1])

        gc_s16, gc_s8, gc_s4, has_grid = self.grid_tokenizer(rgb, ref5, ref1)

        f1_fine: torch.Tensor | None = None
        f2_fine: torch.Tensor | None = None
        if self.use_fine_skips:
            if use_ckpt_mps and (h_in * w_in >= 300_000):
                f1_fine = _grad_ckpt(self.fine_s1, x, use_reentrant=False)
                f2_fine = _grad_ckpt(self.fine_s2, f1_fine, use_reentrant=False)
            else:
                f1_fine = self.fine_s1(x)       # (B, c1, H, W)
                f2_fine = self.fine_s2(f1_fine)  # (B, c2, H/2, W/2)

        s4 = self.stage4(x)
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)
        s32 = self.stage32(s16)

        # Global 2D Transformer @ s32
        _, _, h32, w32 = s32.shape
        g32 = self.proj32(s32)
        pos32 = self.pos32
        if pos32.shape[-2:] != (h32, w32):
            pos32 = F.interpolate(pos32, size=(h32, w32), mode="bilinear", align_corners=False)
        t32 = self.global_tf32((g32 + pos32.to(g32.dtype)).flatten(2).transpose(1, 2))
        g32 = t32.transpose(1, 2).reshape(b, 320, h32, w32)

        # Factorized 2D Axial Attention @ s16 (exact 1.000 mm/token horizontally!)
        _, _, h16, w16 = s16.shape
        if gc_s16.shape[-2:] != (h16, w16):
            gc_s16 = F.interpolate(gc_s16, size=(h16, w16), mode="bilinear", align_corners=False)
        f16 = self.fuse_s16(torch.cat([s16, gc_s16], dim=1))
        px16 = self._interp_1d_pos(self.pos_x16, w16).to(f16.dtype)
        t16 = self.horiz_tf16(f16.permute(0, 2, 3, 1).reshape(b * h16, w16, 384) + px16)
        g16 = t16.reshape(b, h16, w16, 384).permute(0, 3, 1, 2).contiguous()
        py16 = self._interp_1d_pos(self.pos_y16, h16).to(g16.dtype)
        tv16 = self.vert_tf16(g16.permute(0, 3, 2, 1).reshape(b * w16, h16, 384) + py16)
        g16 = tv16.reshape(b, w16, h16, 384).permute(0, 3, 2, 1).contiguous()

        # Factorized 2D Axial Attention @ s8 (0.500 mm/token horizontally!)
        _, _, h8, w8 = s8.shape
        if gc_s8.shape[-2:] != (h8, w8):
            gc_s8 = F.interpolate(gc_s8, size=(h8, w8), mode="bilinear", align_corners=False)
        f8 = self.fuse_s8(torch.cat([s8, gc_s8], dim=1))
        px8 = self._interp_1d_pos(self.pos_x8, w8).to(f8.dtype)
        t8 = self.horiz_tf8(f8.permute(0, 2, 3, 1).reshape(b * h8, w8, 192) + px8)
        g8 = t8.reshape(b, h8, w8, 192).permute(0, 3, 1, 2).contiguous()
        py8 = self._interp_1d_pos(self.pos_y8, h8).to(g8.dtype)
        tv8 = self.vert_tf8(g8.permute(0, 3, 2, 1).reshape(b * w8, h8, 192) + py8)
        g8 = tv8.reshape(b, w8, h8, 192).permute(0, 3, 2, 1).contiguous()

        # Decoder with Grid-Guided Semantic Transport at s4 (200x280) + Co-Warped s2/s1 Fine Skips!
        d = self.up4(g32, g16)  # (B, 224, h16, w16)
        d = self.up3(d, g8)     # (B, 128, h8, w8)

        _, _, h4, w4 = s4.shape
        if gc_s4.shape[-2:] != (h4, w4):
            gc_s4 = F.interpolate(gc_s4, size=(h4, w4), mode="bilinear", align_corners=False)
        f4 = self.fuse_s4(torch.cat([s4, gc_s4], dim=1))
        d_s4_ctx = torch.cat([F.interpolate(d, size=(h4, w4), mode="bilinear", align_corners=False), f4, gc_s4], dim=1)

        extra_ctx: torch.Tensor | None = None
        if self.use_quad_s4:
            with torch.no_grad():
                q_s4 = self._extract_quad_s4(
                    rgb, has_grid, self.span_x_mm, self.span_y_mm, include_tall_col=self.use_col_pool_dx
                )
                if q_s4.shape[-2:] != (h4, w4):
                    q_s4 = F.interpolate(q_s4, size=(h4, w4), mode="bilinear", align_corners=False)
            extra_ctx = self.quad_s4_proj(q_s4) * has_grid.to(q_s4.dtype)

        f2_aligned: torch.Tensor | None = None
        f1_aligned: torch.Tensor | None = None
        s4_dx_mm: torch.Tensor | None = None
        s4_dy_mm: torch.Tensor | None = None
        if self.use_fine_skips and f2_fine is not None and f1_fine is not None:
            if return_s4_flow:
                f4_aligned, warped_extras, s4_dx_mm, s4_dy_mm = self.s4_shift(
                    d_s4_ctx, f4, has_grid, extra_ctx=extra_ctx, extra_feats=[f2_fine, f1_fine], return_flow=True
                )
            else:
                f4_aligned, warped_extras = self.s4_shift(
                    d_s4_ctx, f4, has_grid, extra_ctx=extra_ctx, extra_feats=[f2_fine, f1_fine]
                )
            f2_aligned, f1_aligned = warped_extras[0], warped_extras[1]
        else:
            if return_s4_flow:
                f4_aligned, s4_dx_mm, s4_dy_mm = self.s4_shift(
                    d_s4_ctx, f4, has_grid, extra_ctx=extra_ctx, return_flow=True
                )
            else:
                f4_aligned = self.s4_shift(d_s4_ctx, f4, has_grid, extra_ctx=extra_ctx)

        d4 = self.up2(d, f4_aligned)  # (B, 96, h4, w4)
        aux_hm4_logits = self.aux_hm4_head(d4) if self.use_aux_hm4 else None
        d2 = _grad_ckpt(self.up1, d4, use_reentrant=False) if (use_ckpt_mps and self.use_fine_skips and d4.shape[-2] * d4.shape[-1] >= 40_000) else self.up1(d4)
        if self.use_fine_skips and f2_aligned is not None:
            if f2_aligned.shape[-2:] != d2.shape[-2:]:
                f2_aligned = F.interpolate(f2_aligned, size=d2.shape[-2:], mode="bilinear", align_corners=False)
            if use_ckpt_mps and (d2.shape[-2] * d2.shape[-1] >= 150_000):
                d2 = d2 + _grad_ckpt(self.fuse_fine_s2, torch.cat([d2, f2_aligned], dim=1), use_reentrant=False)
            else:
                d2 = d2 + self.fuse_fine_s2(torch.cat([d2, f2_aligned], dim=1))
        d0 = _grad_ckpt(self.up0, d2, use_reentrant=False) if (use_ckpt_mps and self.use_fine_skips and d2.shape[-2] * d2.shape[-1] >= 150_000) else self.up0(d2)
        if d0.shape[-2:] != (h_in, w_in):
            d0 = F.interpolate(d0, size=(h_in, w_in), mode="bilinear", align_corners=False)
        if self.use_fine_skips and f1_aligned is not None:
            if f1_aligned.shape[-2:] != d0.shape[-2:]:
                f1_aligned = F.interpolate(f1_aligned, size=d0.shape[-2:], mode="bilinear", align_corners=False)
            if use_ckpt_mps and (d0.shape[-2] * d0.shape[-1] >= 300_000):
                d0 = d0 + _grad_ckpt(self.fuse_fine_s1, torch.cat([d0, f1_aligned], dim=1), use_reentrant=False)
            else:
                d0 = d0 + self.fuse_fine_s1(torch.cat([d0, f1_aligned], dim=1))

        heatmap_logits = self.heatmap_head(d0)
        col_feat = torch.cat([d0.mean(dim=2), d0.amax(dim=2)], dim=1)
        vis_logits = self.vis_head(col_feat)
        out: dict[str, torch.Tensor] = {
            "heatmap_logits": heatmap_logits,
            "visibility_logits": vis_logits,
        }
        if aux_hm4_logits is not None:
            out["aux_hm4_logits"] = aux_hm4_logits
        if return_s4_flow and s4_dx_mm is not None and s4_dy_mm is not None:
            out["s4_dx_mm"] = s4_dx_mm
            out["s4_dy_mm"] = s4_dy_mm
        if self.use_refine_1d:
            y_exp, y_ref = self.refine_from_features(
                d0,
                heatmap_logits,
                y_min_ok=y_min_ok,
                y_max_ok=y_max_ok,
                hm_mask=hm_mask,
            )
            out["y_exp"] = y_exp
            out["y_refined"] = y_ref
        return out




# ======================================================================================
# Cycle 10: Universal Full-Page 1280x2048 (8.000 px/mm isotropic) Grid-Locked Decoder
# ======================================================================================

PAGE_GRIDFORMER_H = 1280
PAGE_GRIDFORMER_W = 2048
PAGE_GRIDFORMER_SPAN_Y_MM = 160.0
PAGE_GRIDFORMER_SPAN_X_MM = 256.0
PAGE_GRIDFORMER_ACTIVE_X_MM = 250.0
PAGE_GRIDFORMER_PX_PER_MM = 8.0


class _ResGnBlock2D(nn.Module):
    """Zero-BatchNorm GroupNorm + SiLU 2D residual block."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g1 = min(groups, out_ch)
        while out_ch % g1 != 0:
            g1 -= 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g1, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g1, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)), inplace=True)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


class FactorizedAttnBlock2D(nn.Module):
    """100% MIT clean-room O(H*W*C) Factorized 2D Attention + Multi-Scale Conv Relative PE (Xu et al. ICCV 2021).

    Linear time & memory at high spatial resolutions (320x512, 160x256, 80x128, 40x64) with zero BatchNorm:
      Attn(Q, K, V) = Q * (Softmax_spatial(K)^T V) / sqrt(d) + Q * MultiScaleDWConv(V)
    """

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = float(self.head_dim) ** -0.5
        g = 8 if self.dim % 8 == 0 else 4
        self.norm1 = nn.GroupNorm(g, self.dim)
        self.qkv = nn.Conv2d(self.dim, self.dim * 3, kernel_size=1, bias=False)
        c1 = self.dim // 3
        c2 = self.dim // 3
        c3 = self.dim - c1 - c2
        self.crpe_splits = (c1, c2, c3)
        self.crpe3 = nn.Conv2d(c1, c1, kernel_size=3, padding=1, groups=c1)
        self.crpe5 = nn.Conv2d(c2, c2, kernel_size=5, padding=2, groups=c2)
        self.crpe7 = nn.Conv2d(c3, c3, kernel_size=7, padding=3, groups=c3)
        self.proj = nn.Conv2d(self.dim, self.dim, kernel_size=1)

        hid = int(round(self.dim * mlp_ratio))
        self.norm2 = nn.GroupNorm(g, self.dim)
        self.mlp = nn.Sequential(
            nn.Conv2d(self.dim, hid, kernel_size=1, bias=False),
            nn.Conv2d(hid, hid, kernel_size=3, padding=1, groups=hid, bias=False),
            nn.GELU(),
            nn.Conv2d(hid, self.dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        xn = self.norm1(x)
        q, k, v = self.qkv(xn).chunk(3, dim=1)

        qf = q.float().reshape(b, self.num_heads, self.head_dim, n)
        kf = F.softmax(k.float().reshape(b, self.num_heads, self.head_dim, n), dim=-1)
        vf = v.float().reshape(b, self.num_heads, self.head_dim, n)
        ctx = torch.einsum("bhcn,bhdn->bhcd", kf, vf)
        att = torch.einsum("bhcn,bhcd->bhdn", qf, ctx).reshape(b, c, h, w) * self.scale

        v1, v2, v3 = torch.split(v, self.crpe_splits, dim=1)
        crpe = torch.cat([self.crpe3(v1), self.crpe5(v2), self.crpe7(v3)], dim=1)
        out = (att + q.float() * crpe.float()).to(x.dtype)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class PageGridShiftTokenizer(nn.Module):
    """Parameter-free isotropic 8.000 px/mm full-page multi-scale anisotropic Windowed-NCC grid tokenizer."""

    def __init__(self) -> None:
        super().__init__()
        self.rx_f5 = 6
        self.rx_f1 = 4
        self.rx_m = 6
        self.rx_c = 5
        self.ry_c = 6
        self.ry_f1 = 4
        in_ch = 4 * (
            (2 * self.rx_f5 + 1)
            + (2 * self.rx_f1 + 1)
            + (2 * self.rx_m + 1)
            + (2 * self.rx_c + 1)
            + (2 * self.ry_c + 1)
            + (2 * self.ry_f1 + 1)
        )  # 272
        self.fuse = nn.Sequential(
            _ConvGnSiLU(in_ch, 96, k=1, s=1, p=0, groups=8),
            _ConvGnSiLUAniso(96, 96, k=(3, 5), p=(1, 2), d=(1, 1), groups=8),
            _ConvGnSiLUAniso(96, 96, k=(3, 5), p=(1, 4), d=(1, 2), groups=8),
            _ConvGnSiLUAniso(96, 96, k=(3, 5), p=(1, 8), d=(1, 4), groups=8),
            _ConvGnSiLU(96, 96, k=3, s=1, p=1, groups=8),
        )
        self.to_s16 = _ConvGnSiLU(96, 96, k=3, s=2, p=1, groups=8)
        self.to_s8 = nn.Conv2d(96, 64, kernel_size=1, bias=False)
        self.to_s4 = nn.Conv2d(96, 48, kernel_size=1, bias=False)

    def forward(
        self,
        rgb: torch.Tensor,
        ref5: torch.Tensor,
        ref1: torch.Tensor,
        has_grid_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, H, W = rgb.shape
        if has_grid_in is not None:
            has_grid = (has_grid_in.amax(dim=(1, 2, 3), keepdim=True) > 0.5).float()
        else:
            has_grid = (ref5.abs().amax(dim=(1, 2, 3), keepdim=True) > 0.05).float()
        zsc = InDecoderGridNCCWarp._spatial_zscore

        # Parameter-free multi-scale NCC inputs have no learnable weights before self.fuse -> no_grad cuts 1.5 GB VRAM!
        with torch.no_grad():
            # Un-normalize ImageNet-normalized RGB back to physical [0, 1] so pink/blue/green chrominance &
            # ink-inpainting thresholds operate on true physical paper & ink reflectance (ZERO fake blue chroma!).
            im_mean = rgb.new_tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
            im_std = rgb.new_tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
            rgb_f = (rgb.float() * im_std + im_mean).clamp(0.0, 1.0)
            ref5_f = ref5.float()
            ref1_f = ref1.float()
            tgt_hw = (H // 8, W // 8)

            # 1) Fine 8 px/mm X at (H/2, W) = (640, 2048) -> full 8 px/mm X sharpness, 2x faster!
            rgb_x1 = F.avg_pool2d(rgb_f, kernel_size=(2, 1), stride=(2, 1))
            r5_x1 = F.avg_pool2d(ref5_f, kernel_size=(2, 1), stride=(2, 1))
            r1_x1 = F.avg_pool2d(ref1_f, kernel_size=(2, 1), stride=(2, 1))
            g_x1 = InDecoderGridNCCWarp._fixed_grid_channels(rgb_x1)
            gx1_z = zsc(g_x1)
            r5_x1_z = zsc(r5_x1.mean(dim=2, keepdim=True))
            r1_x1_z = zsc(r1_x1.mean(dim=2, keepdim=True))
            cx5_f = InDecoderGridNCCWarp._windowed_ncc_1d_x(r5_x1_z, gx1_z, self.rx_f5, win_hw=(15, 11), out_stride=8)
            cx1_f = InDecoderGridNCCWarp._windowed_ncc_1d_x(r1_x1_z, gx1_z, self.rx_f1, win_hw=(15, 9), out_stride=8)
            if cx5_f.shape[-2:] != tgt_hw:
                cx5_f = F.interpolate(cx5_f, size=tgt_hw, mode="bilinear", align_corners=False)
            if cx1_f.shape[-2:] != tgt_hw:
                cx1_f = F.interpolate(cx1_f, size=tgt_hw, mode="bilinear", align_corners=False)

            # 2) Mid 4 px/mm X: (320, 1024) -> (160, 256)
            g_x2 = F.avg_pool2d(g_x1, kernel_size=2, stride=2)
            r5_x2 = F.avg_pool2d(r5_x1, kernel_size=2, stride=2)
            cx5_m = InDecoderGridNCCWarp._windowed_ncc_1d_x(
                zsc(r5_x2.mean(dim=2, keepdim=True)), zsc(g_x2), self.rx_m, win_hw=(11, 11), out_stride=4
            )
            if cx5_m.shape[-2:] != tgt_hw:
                cx5_m = F.interpolate(cx5_m, size=tgt_hw, mode="bilinear", align_corners=False)

            # 3) Coarse 2 px/mm X: (160, 512) -> (160, 256), +-2.50 mm capture!
            g_x4 = F.avg_pool2d(g_x2, kernel_size=2, stride=2)
            r5_x4 = F.avg_pool2d(r5_x2, kernel_size=2, stride=2)
            cx5_c = InDecoderGridNCCWarp._windowed_ncc_1d_x(
                zsc(r5_x4.mean(dim=2, keepdim=True)), zsc(g_x4), self.rx_c, win_hw=(9, 11), out_stride=2
            )
            if cx5_c.shape[-2:] != tgt_hw:
                cx5_c = F.interpolate(cx5_c, size=tgt_hw, mode="bilinear", align_corners=False)

            # 4) Ink-inpainted Y: fine 8 px/mm (1280x512 -> 160x256) and coarse 4 px/mm (640x512 -> 160x256)
            rgb_y1 = F.avg_pool2d(rgb_f, kernel_size=(1, 4), stride=(1, 4))
            r1_y1 = F.avg_pool2d(ref1_f, kernel_size=(1, 4), stride=(1, 4))
            gy1_clean = InDecoderGridNCCWarp._ink_inpainted_grid_channels(rgb_y1)
            cy1_f = InDecoderGridNCCWarp._windowed_ncc_1d_y(
                zsc(r1_y1.mean(dim=3, keepdim=True)), zsc(gy1_clean), self.ry_f1, win_hw=(9, 17), out_stride=(8, 2)
            )
            if cy1_f.shape[-2:] != tgt_hw:
                cy1_f = F.interpolate(cy1_f, size=tgt_hw, mode="bilinear", align_corners=False)

            gy2_clean = F.avg_pool2d(gy1_clean, kernel_size=(2, 1), stride=(2, 1))
            r5_y2 = F.avg_pool2d(ref5_f, kernel_size=(2, 4), stride=(2, 4))
            cy5_c = InDecoderGridNCCWarp._windowed_ncc_1d_y(
                zsc(r5_y2.mean(dim=3, keepdim=True)), zsc(gy2_clean), self.ry_c, win_hw=(15, 17), out_stride=(4, 2)
            )
            if cy5_c.shape[-2:] != tgt_hw:
                cy5_c = F.interpolate(cy5_c, size=tgt_hw, mode="bilinear", align_corners=False)

            raw = torch.cat([cx5_c, cx5_m, cx5_f, cx1_f, cy5_c, cy1_f], dim=1) * has_grid

        gc = self.fuse(raw.to(rgb.dtype)) * has_grid.to(rgb.dtype)  # (B, 96, H/8, W/8)

        gc_s16 = self.to_s16(gc)
        if gc_s16.shape[-2:] != (H // 16, W // 16):
            gc_s16 = F.interpolate(gc_s16, size=(H // 16, W // 16), mode="bilinear", align_corners=False)
        gc_s16 = gc_s16 * has_grid.to(rgb.dtype)

        gc_s8 = self.to_s8(gc) * has_grid.to(rgb.dtype)
        gc_s4 = self.to_s4(F.interpolate(gc, size=(H // 4, W // 4), mode="bilinear", align_corners=False)) * has_grid.to(rgb.dtype)
        return gc_s16, gc_s8, gc_s4, has_grid


class PageGridGuidedShift2D(nn.Module):
    """Full-page 2D MPS-native continuous feature transport at s4 (320x512) & s2 (640x1024)."""

    def __init__(
        self,
        ctx_ch: int,
        max_dx_mm: float = 2.20,
        max_dy_mm: float = 1.60,
        span_x_mm: float = PAGE_GRIDFORMER_SPAN_X_MM,
        span_y_mm: float = PAGE_GRIDFORMER_SPAN_Y_MM,
        shift_init_std: float = 0.03,
    ) -> None:
        super().__init__()
        self.max_dx_mm = float(max_dx_mm)
        self.max_dy_mm = float(max_dy_mm)
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        mid = 64
        self.ctx_proj = _ConvGnSiLU(ctx_ch, mid, k=1, s=1, p=0, groups=8)
        self.pred_x = nn.Sequential(
            _ConvGnSiLUAniso(mid, mid, k=(5, 5), p=(2, 2), d=(1, 1), groups=8),
            _ConvGnSiLU(mid, 32, k=3, s=1, p=1, groups=8),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.pred_y_1d = nn.Sequential(
            nn.Conv1d(mid * 2, 64, kernel_size=9, padding=4, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 32, kernel_size=9, padding=4, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 2, kernel_size=1),
        )
        self.pred_y_res = nn.Sequential(
            _ConvGnSiLU(mid, 32, k=3, s=2, p=1, groups=8),
            _ConvGnSiLU(32, 32, k=3, s=1, p=1, groups=8),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.normal_(self.pred_x[-1].weight, std=float(shift_init_std))
        nn.init.zeros_(self.pred_x[-1].bias)
        nn.init.normal_(self.pred_y_1d[-1].weight, std=float(shift_init_std))
        nn.init.zeros_(self.pred_y_1d[-1].bias)
        nn.init.normal_(self.pred_y_res[-1].weight, std=float(shift_init_std) * 0.5)
        nn.init.zeros_(self.pred_y_res[-1].bias)
        self._last_dx_mm: torch.Tensor | None = None
        self._last_dy_mm: torch.Tensor | None = None

    @staticmethod
    def _fast_mps_bilinear_warp_2d(feat: torch.Tensor, dx_px: torch.Tensor, dy_px: torch.Tensor) -> torch.Tensor:
        """Zero-expansion MPS-native bilinear warp (48x less index VRAM & 12x faster than channel-expanded gather!)."""
        b, c, h, w = feat.shape
        dev = feat.device
        ys = (torch.arange(h, device=dev, dtype=torch.float32).view(1, h, 1) + dy_px.squeeze(1).float()).clamp(0.0, float(h - 1) - 1e-4)
        xs = (torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, w) + dx_px.squeeze(1).float()).clamp(0.0, float(w - 1) - 1e-4)
        x0 = xs.floor().long()
        y0 = ys.floor().long()
        x1 = (x0 + 1).clamp(max=w - 1)
        y1 = (y0 + 1).clamp(max=h - 1)
        wx = (xs - x0.float()).unsqueeze(1).to(feat.dtype)
        wy = (ys - y0.float()).unsqueeze(1).to(feat.dtype)
        if b == 1:
            f2 = feat[0].reshape(c, h * w)
            y0w = y0[0] * w
            v00 = f2[:, (y0w + x0[0]).reshape(-1)].reshape(1, c, h, w)
            v01 = f2[:, (y0w + x1[0]).reshape(-1)].reshape(1, c, h, w)
            del y0w
            top = v00 * (1.0 - wx) + v01 * wx
            del v00, v01
            y1w = y1[0] * w
            v10 = f2[:, (y1w + x0[0]).reshape(-1)].reshape(1, c, h, w)
            v11 = f2[:, (y1w + x1[0]).reshape(-1)].reshape(1, c, h, w)
            del y1w, f2
            bot = v10 * (1.0 - wx) + v11 * wx
            del v10, v11
            return top * (1.0 - wy) + bot * wy
        else:
            bi = torch.arange(b, device=dev).view(b, 1, 1)
            f3 = feat.permute(0, 2, 3, 1)
            v00 = f3[bi, y0, x0].permute(0, 3, 1, 2)
            v01 = f3[bi, y0, x1].permute(0, 3, 1, 2)
            top = v00 * (1.0 - wx) + v01 * wx
            del v00, v01
            v10 = f3[bi, y1, x0].permute(0, 3, 1, 2)
            v11 = f3[bi, y1, x1].permute(0, 3, 1, 2)
            del f3, bi
            bot = v10 * (1.0 - wx) + v11 * wx
            del v10, v11
            return top * (1.0 - wy) + bot * wy

    def forward(
        self,
        ctx: torch.Tensor,
        f4: torch.Tensor,
        f2: torch.Tensor,
        has_grid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, h4, w4 = f4.shape
        if ctx.shape[-2:] != (h4, w4):
            ctx = F.interpolate(ctx, size=(h4, w4), mode="bilinear", align_corners=False)
        c = self.ctx_proj(ctx)
        hg = has_grid.float()

        dx_mm = (self.max_dx_mm * torch.tanh(self.pred_x(c).float())) * hg

        y_lin = torch.linspace(-1.0, 1.0, h4, device=f4.device, dtype=torch.float32).view(1, 1, h4, 1)
        c_mean = c.float().mean(dim=2)
        c_ymean = (c.float() * y_lin).mean(dim=2)
        y1d = self.pred_y_1d(torch.cat([c_mean, c_ymean], dim=1).to(c.dtype)).float()
        dy_col = y1d[:, 0:1].unsqueeze(2)
        dy_scale = y1d[:, 1:2].unsqueeze(2)
        dy_res = F.interpolate(self.pred_y_res(c).float(), size=(h4, w4), mode="bilinear", align_corners=False)
        dy_mm = (self.max_dy_mm * torch.tanh(dy_col + 0.5 * y_lin * dy_scale + 0.35 * dy_res)) * hg

        self._last_dx_mm = dx_mm.detach()
        self._last_dy_mm = dy_mm.detach()

        dx4_px = dx_mm * (float(w4) / self.span_x_mm)
        dy4_px = dy_mm * (float(h4) / self.span_y_mm)
        f4_w = self._fast_mps_bilinear_warp_2d(f4, dx4_px, dy4_px)
        hg_d4 = has_grid.to(f4.dtype)
        f4_aligned = hg_d4 * f4_w + (1.0 - hg_d4) * f4

        _, _, h2, w2 = f2.shape
        dx2_px = F.interpolate(dx_mm, size=(h2, w2), mode="bilinear", align_corners=False) * (float(w2) / self.span_x_mm)
        dy2_px = F.interpolate(dy_mm, size=(h2, w2), mode="bilinear", align_corners=False) * (float(h2) / self.span_y_mm)
        f2_w = self._fast_mps_bilinear_warp_2d(f2, dx2_px, dy2_px)
        hg_d2 = has_grid.to(f2.dtype)
        f2_aligned = hg_d2 * f2_w + (1.0 - hg_d2) * f2
        return f4_aligned, f2_aligned, dx_mm, dy_mm


class WaveParsePageGridFormerV1(nn.Module):
    """Cycle 10 Universal Full-Page 1280x2048 (8.000 px/mm isotropic) Grid-Locked MIT Decoder (~37M / ~74 MB fp16)."""

    def __init__(
        self,
        pretrained: bool = True,
        in_chans: int = 14,
        num_rows: int = 4,
        span_x_mm: float = PAGE_GRIDFORMER_SPAN_X_MM,
        span_y_mm: float = PAGE_GRIDFORMER_SPAN_Y_MM,
        active_x_mm: float = PAGE_GRIDFORMER_ACTIVE_X_MM,
        max_dx_mm: float = 2.20,
        max_dy_mm: float = 1.60,
        shift_init_std: float = 0.03,
        use_refine_1d: bool = True,
    ) -> None:
        super().__init__()
        self.in_chans = int(in_chans)
        self.num_rows = int(num_rows)
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.active_x_mm = float(active_x_mm)
        self.max_dx_mm = float(max_dx_mm)
        self.max_dy_mm = float(max_dy_mm)
        self.shift_init_std = float(shift_init_std)
        self.use_refine_1d = bool(use_refine_1d)

        # Ultra-lean full-resolution 1280x2048 (8.000 px/mm) sharp QRS-flank skip (8 ch = 42 MB bf16 -> ZERO MPS swap!)
        self.stem_s1 = _ConvGnSiLU(self.in_chans, 8, k=3, s=1, p=1, groups=4)
        self.stem_s2 = nn.Sequential(
            _ConvGnSiLU(self.in_chans, 24, k=3, s=2, p=1, groups=8),
            _ResGnBlock2D(24, 32, groups=8),
        )

        weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        cn = tvm.convnext_tiny(weights=weights)
        old_conv = cn.features[0][0]
        new_conv = nn.Conv2d(
            self.in_chans,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight.zero_()
            new_conv.weight[:, :3].copy_(old_conv.weight)
            if self.in_chans > 3:
                nn.init.normal_(new_conv.weight[:, 3:], std=0.015)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        cn.features[0][0] = new_conv

        self.stage4 = nn.Sequential(cn.features[0], cn.features[1])
        self.stage8 = nn.Sequential(cn.features[2], cn.features[3])
        self.stage16 = nn.Sequential(cn.features[4], cn.features[5])
        self.stage32 = nn.Sequential(cn.features[6], cn.features[7])

        self.grid_tokenizer = PageGridShiftTokenizer()
        self.fuse_s16 = _ConvGnSiLU(384 + 96, 384, k=1, s=1, p=0, groups=8)
        self.fuse_s8 = _ConvGnSiLU(192 + 64, 192, k=1, s=1, p=0, groups=8)
        self.fuse_s4 = _ConvGnSiLU(96 + 48, 96, k=1, s=1, p=0, groups=8)

        self.fa4 = FactorizedAttnBlock2D(96, num_heads=4, mlp_ratio=2.0)
        self.fa8 = FactorizedAttnBlock2D(192, num_heads=6, mlp_ratio=2.0)
        self.fa16 = FactorizedAttnBlock2D(384, num_heads=8, mlp_ratio=2.0)
        self.fa32 = FactorizedAttnBlock2D(768, num_heads=8, mlp_ratio=2.0)

        self.proj32 = nn.Conv2d(768, 320, kernel_size=1, bias=False)
        self.pos_x32 = nn.Parameter(torch.zeros(1, 64, 320))
        self.pos_y32 = nn.Parameter(torch.zeros(1, 40, 320))
        nn.init.trunc_normal_(self.pos_x32, std=0.02)
        nn.init.trunc_normal_(self.pos_y32, std=0.02)
        self.horiz_tf32 = _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0)
        self.vert_tf32 = _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0)

        self.pos_x16 = nn.Parameter(torch.zeros(1, 128, 384))
        self.pos_y16 = nn.Parameter(torch.zeros(1, 80, 384))
        nn.init.trunc_normal_(self.pos_x16, std=0.02)
        nn.init.trunc_normal_(self.pos_y16, std=0.02)
        self.horiz_tf16 = _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0)
        self.vert_tf16 = _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0)

        self.up32 = _UpGnBlock(320, 384, 256, groups=8)
        self.up16 = _UpGnBlock(256, 192, 160, groups=8)
        self.s4_shift = PageGridGuidedShift2D(
            ctx_ch=160 + 96 + 48,
            max_dx_mm=self.max_dx_mm,
            max_dy_mm=self.max_dy_mm,
            span_x_mm=self.span_x_mm,
            span_y_mm=self.span_y_mm,
            shift_init_std=self.shift_init_std,
        )
        self.aux_hm4_head = nn.Sequential(
            _ConvGnSiLU(96, 48, k=3, s=1, p=1, groups=8),
            nn.Conv2d(48, self.num_rows, kernel_size=1),
        )
        self.up8 = _UpGnBlock(160, 96, 96, groups=8)
        self.up4 = _UpGnBlock(96, 32, 48, groups=8)
        # Project d2 (48->12 ch) BEFORE bilinear upsampling to 1280x2048 -> concat 8-ch warped s1 skip (20 ch total = 3.2x lighter, ZERO swap, ZERO checkerboard!)
        self.d2_to_s1 = _ConvGnSiLU(48, 12, k=3, s=1, p=1, groups=4)
        self.heatmap_head = nn.Sequential(
            _ConvGnSiLU(12 + 8, 12, k=3, s=1, p=1, groups=4),
            nn.Conv2d(12, self.num_rows, kernel_size=1),
        )

        self.vis_head = nn.Sequential(
            nn.Conv1d(48, 32, kernel_size=7, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        nn.init.normal_(self.vis_head[-1].weight, std=0.01)
        nn.init.constant_(self.vis_head[-1].bias, 1.5)

        if self.use_refine_1d:
            # Per-row 1D channels: 7 scalars + 48 s2 row-attended features = 55
            self.refine_1d_in = nn.Sequential(
                nn.Conv1d(55, 64, kernel_size=5, padding=2, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(inplace=True),
            )
            self.refine_1d_blocks = nn.Sequential(
                _ResGnBlock1D(64, dilation=1, groups=8),
                _ResGnBlock1D(64, dilation=2, groups=8),
                _ResGnBlock1D(64, dilation=4, groups=8),
                _ResGnBlock1D(64, dilation=8, groups=8),
            )
            self.refine_1d_out = nn.Conv1d(64, 1, kernel_size=1)
            nn.init.normal_(self.refine_1d_out.weight, std=1e-3)
            nn.init.zeros_(self.refine_1d_out.bias)

    @staticmethod
    def _interp_1d_pos(pos: torch.Tensor, length: int) -> torch.Tensor:
        if pos.shape[1] == length:
            return pos
        return F.interpolate(pos.transpose(1, 2), size=length, mode="linear", align_corners=False).transpose(1, 2)

    @staticmethod
    def _sample_active_1d(arr: torch.Tensor, x_start_px: torch.Tensor, active_w_px: float, n_out: int = 5000) -> torch.Tensor:
        b, c, w = arr.shape
        dev = arr.device
        t = (torch.arange(n_out, device=dev, dtype=torch.float32) + 0.5) * (float(active_w_px) / float(n_out))
        xs = (x_start_px.float().view(b, 1) + t.view(1, n_out) - 0.5).clamp(0.0, float(w - 1) - 1e-4)
        x0 = xs.floor().long()
        x1 = (x0 + 1).clamp(max=w - 1)
        wx = (xs - x0.float()).unsqueeze(1)
        i0 = x0.unsqueeze(1).expand(b, c, n_out)
        i1 = x1.unsqueeze(1).expand(b, c, n_out)
        v0 = torch.gather(arr.float(), 2, i0)
        v1 = torch.gather(arr.float(), 2, i1)
        return v0 * (1.0 - wx) + v1 * wx

    def decode_heatmaps_to_5k(
        self,
        d2: torch.Tensor,
        heatmap_logits: torch.Tensor,
        *,
        row_y_px: torch.Tensor | None = None,
        x_start_px: torch.Tensor | None = None,
        col_div_mask: torch.Tensor | None = None,
        half_win_px: float = 288.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, r, h, w = heatmap_logits.shape
        dev = heatmap_logits.device
        if x_start_px is None:
            margin_px = 0.5 * (self.span_x_mm - self.active_x_mm) * (float(w) / self.span_x_mm)
            x_start_px = torch.full((b,), margin_px, device=dev, dtype=torch.float32)
        active_w_px = self.active_x_mm * (float(w) / self.span_x_mm)

        hm = heatmap_logits.float()
        y_grid = torch.arange(h, device=dev, dtype=torch.float32).view(1, 1, h, 1)
        if row_y_px is not None:
            ry = row_y_px.float().view(b, r, 1, 1)
            in_win = (y_grid - ry).abs() <= float(half_win_px)
            has_any = in_win.any(dim=2, keepdim=True)
            in_win = torch.where(has_any, in_win, torch.ones_like(in_win))
            hm = hm.masked_fill(~in_win, -1e4)

        prob = F.softmax(hm, dim=2)
        y_exp_w = (prob * y_grid).sum(dim=2)
        y_var_w = (prob * ((y_grid - y_exp_w.unsqueeze(2)) ** 2)).sum(dim=2)
        y_std_w = torch.sqrt(y_var_w.clamp_min(1e-4))
        max_prob_w = prob.amax(dim=2)
        y_mode_w = hm.argmax(dim=2).float()

        prob_s2 = F.avg_pool2d(prob, kernel_size=2, stride=2)
        prob_s2 = prob_s2 / prob_s2.sum(dim=2, keepdim=True).clamp_min(1e-5)
        f_att_s2 = torch.einsum("brhw,bchw->brcw", prob_s2, d2.float())  # (B, R, 48, W/2)
        vis_s2 = self.vis_head(f_att_s2.reshape(b * r, d2.shape[1], d2.shape[3]).to(d2.dtype)).float().reshape(b, r, -1)
        vis_5k = self._sample_active_1d(vis_s2, x_start_px * 0.5, active_w_px * 0.5, n_out=5000)

        y_exp_5k = self._sample_active_1d(y_exp_w, x_start_px, active_w_px, n_out=5000)
        if not self.use_refine_1d:
            return y_exp_5k, y_exp_5k, vis_5k

        f_att_5k = self._sample_active_1d(
            f_att_s2.reshape(b, r * d2.shape[1], d2.shape[3]), x_start_px * 0.5, active_w_px * 0.5, n_out=5000
        ).reshape(b, r, d2.shape[1], 5000)

        y_std_5k = self._sample_active_1d(y_std_w, x_start_px, active_w_px, n_out=5000)
        max_p_5k = self._sample_active_1d(max_prob_w, x_start_px, active_w_px, n_out=5000)
        y_mode_5k = self._sample_active_1d(y_mode_w, x_start_px, active_w_px, n_out=5000)

        if row_y_px is not None:
            y_rel = (y_exp_5k - row_y_px.float().view(b, r, 1)) / 128.0
        else:
            y_rel = (y_exp_5k - (float(h) * 0.5)) / (float(h) * 0.5)
        std_norm = (y_std_5k / 24.0).clamp(0.0, 4.0)
        mode_diff = ((y_mode_5k - y_exp_5k) / 16.0).clamp(-3.0, 3.0)
        dy_prev = F.pad(y_exp_5k[:, :, 1:] - y_exp_5k[:, :, :-1], (1, 0)) / 16.0
        dy_next = F.pad(y_exp_5k[:, :, 1:] - y_exp_5k[:, :, :-1], (0, 1)) / 16.0
        if col_div_mask is not None:
            div_ch = col_div_mask.float().view(b, 1, 5000).expand(b, r, 5000)
        else:
            div_ch = torch.zeros((b, r, 5000), device=dev, dtype=torch.float32)

        scalar_7 = torch.stack([y_rel, std_norm, mode_diff, max_p_5k, dy_prev, dy_next, div_ch], dim=2)
        feat_1d = torch.cat([scalar_7, f_att_5k], dim=2).reshape(b * r, 55, 5000).to(d2.dtype)
        delta_y = (24.0 * torch.tanh(self.refine_1d_out(self.refine_1d_blocks(self.refine_1d_in(feat_1d))).float())).reshape(b, r, 5000)
        y_ref_5k = (y_exp_5k + delta_y).clamp(0.0, float(h - 1))
        return y_exp_5k, y_ref_5k, vis_5k

    def _decode_s1_heatmap(
        self,
        x: torch.Tensor,
        d2: torch.Tensor,
        dx_s4_mm: torch.Tensor,
        dy_s4_mm: torch.Tensor,
        has_grid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute full-res 1280x2048 heatmap by fusing bilinear-upsampled d2 with s4_shift-warped s1 skip."""
        h_in, w_in = x.shape[-2], x.shape[-1]
        f1 = self.stem_s1(x)
        dx1_px = F.interpolate(dx_s4_mm, size=(h_in, w_in), mode="bilinear", align_corners=False) * (float(w_in) / self.span_x_mm)
        dy1_px = F.interpolate(dy_s4_mm, size=(h_in, w_in), mode="bilinear", align_corners=False) * (float(h_in) / self.span_y_mm)
        f1_w = PageGridGuidedShift2D._fast_mps_bilinear_warp_2d(f1, dx1_px, dy1_px)
        hg_d1 = has_grid.to(f1.dtype)
        f1_aligned = hg_d1 * f1_w + (1.0 - hg_d1) * f1
        d2_up = F.interpolate(self.d2_to_s1(d2), size=(h_in, w_in), mode="bilinear", align_corners=False)
        return self.heatmap_head(torch.cat([d2_up, f1_aligned], dim=1))

    def forward(
        self,
        x: torch.Tensor,
        *,
        row_y_px: torch.Tensor | None = None,
        x_start_px: torch.Tensor | None = None,
        col_div_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, _, h_in, w_in = x.shape
        rgb = x[:, :3]
        ref5 = x[:, 3:4]
        ref1 = x[:, 4:5]
        has_grid_in = x[:, 5:6]

        gc_s16, gc_s8, gc_s4, has_grid = self.grid_tokenizer(rgb, ref5, ref1, has_grid_in=has_grid_in)

        use_ckpt = self.training and torch.is_grad_enabled()
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint as _ckpt
            f2 = _ckpt(self.stem_s2, x, use_reentrant=False)
            s4 = _ckpt(self.stage4, x, use_reentrant=False)
            s8 = _ckpt(self.stage8, s4, use_reentrant=False)
            s16 = _ckpt(self.stage16, s8, use_reentrant=False)
            s32 = _ckpt(self.stage32, s16, use_reentrant=False)
        else:
            f2 = self.stem_s2(x)
            s4 = self.stage4(x)
            s8 = self.stage8(s4)
            s16 = self.stage16(s8)
            s32 = self.stage32(s16)

        g32_0 = self.fa32(s32)
        _, _, h32, w32 = g32_0.shape
        g32 = self.proj32(g32_0)
        px32 = self._interp_1d_pos(self.pos_x32, w32).to(g32.dtype)
        t32 = self.horiz_tf32(g32.permute(0, 2, 3, 1).reshape(b * h32, w32, 320) + px32)
        g32 = t32.reshape(b, h32, w32, 320).permute(0, 3, 1, 2).contiguous()
        py32 = self._interp_1d_pos(self.pos_y32, h32).to(g32.dtype)
        tv32 = self.vert_tf32(g32.permute(0, 3, 2, 1).reshape(b * w32, h32, 320) + py32)
        g32 = tv32.reshape(b, w32, h32, 320).permute(0, 3, 2, 1).contiguous()

        _, _, h16, w16 = s16.shape
        if gc_s16.shape[-2:] != (h16, w16):
            gc_s16 = F.interpolate(gc_s16, size=(h16, w16), mode="bilinear", align_corners=False)
        f16 = self.fa16(self.fuse_s16(torch.cat([s16, gc_s16], dim=1)))
        px16 = self._interp_1d_pos(self.pos_x16, w16).to(f16.dtype)
        t16 = self.horiz_tf16(f16.permute(0, 2, 3, 1).reshape(b * h16, w16, 384) + px16)
        g16 = t16.reshape(b, h16, w16, 384).permute(0, 3, 1, 2).contiguous()
        py16 = self._interp_1d_pos(self.pos_y16, h16).to(g16.dtype)
        tv16 = self.vert_tf16(g16.permute(0, 3, 2, 1).reshape(b * w16, h16, 384) + py16)
        g16 = tv16.reshape(b, w16, h16, 384).permute(0, 3, 2, 1).contiguous()

        _, _, h8, w8 = s8.shape
        if gc_s8.shape[-2:] != (h8, w8):
            gc_s8 = F.interpolate(gc_s8, size=(h8, w8), mode="bilinear", align_corners=False)
        g8_in = self.fuse_s8(torch.cat([s8, gc_s8], dim=1))
        g8 = _ckpt(self.fa8, g8_in, use_reentrant=False) if use_ckpt else self.fa8(g8_in)

        _, _, h4, w4 = s4.shape
        if gc_s4.shape[-2:] != (h4, w4):
            gc_s4 = F.interpolate(gc_s4, size=(h4, w4), mode="bilinear", align_corners=False)
        f4_in = self.fuse_s4(torch.cat([s4, gc_s4], dim=1))
        f4 = _ckpt(self.fa4, f4_in, use_reentrant=False) if use_ckpt else self.fa4(f4_in)

        d16 = _ckpt(self.up32, g32, g16, use_reentrant=False) if use_ckpt else self.up32(g32, g16)
        d8 = _ckpt(self.up16, d16, g8, use_reentrant=False) if use_ckpt else self.up16(d16, g8)

        d8_up4 = F.interpolate(d8, size=(h4, w4), mode="bilinear", align_corners=False)
        s4_ctx = torch.cat([d8_up4, f4, gc_s4], dim=1)
        if use_ckpt:
            f4_aligned, f2_aligned, dx_s4_mm, dy_s4_mm = _ckpt(self.s4_shift, s4_ctx, f4, f2, has_grid, use_reentrant=False)
        else:
            f4_aligned, f2_aligned, dx_s4_mm, dy_s4_mm = self.s4_shift(s4_ctx, f4, f2, has_grid)
        aux_hm4_logits = self.aux_hm4_head(f4_aligned)

        d4 = _ckpt(self.up8, d8, f4_aligned, use_reentrant=False) if use_ckpt else self.up8(d8, f4_aligned)
        d2 = _ckpt(self.up4, d4, f2_aligned, use_reentrant=False) if use_ckpt else self.up4(d4, f2_aligned)
        if use_ckpt:
            heatmap_logits = _ckpt(self._decode_s1_heatmap, x, d2, dx_s4_mm, dy_s4_mm, has_grid, use_reentrant=False)
        else:
            heatmap_logits = self._decode_s1_heatmap(x, d2, dx_s4_mm, dy_s4_mm, has_grid)

        y_exp_5k, y_ref_5k, vis_5k = self.decode_heatmaps_to_5k(
            d2,
            heatmap_logits,
            row_y_px=row_y_px,
            x_start_px=x_start_px,
            col_div_mask=col_div_mask,
        )
        return {
            "heatmap_logits": heatmap_logits,
            "aux_hm4_logits": aux_hm4_logits,
            "visibility_logits": vis_5k,
            "y_exp_5k": y_exp_5k,
            "y_refined_5k": y_ref_5k,
            "dx_s4_mm": dx_s4_mm,
            "dy_s4_mm": dy_s4_mm,
        }


# ======================================================================================
# Cycle 11: Full-Page 8.000 px/mm Dual-Modality 2D Physical Grid-Field Refiner
# ======================================================================================

PAGE_REFINER_PX_PER_MM = 8.0


def build_page_refiner_ref_channels(
    h: int,
    w: int,
    phase_x_mm: float,
    phase_y_mm: float,
    has_grid: float,
    *,
    px_per_mm_x: float = PAGE_REFINER_PX_PER_MM,
    px_per_mm_y: float = PAGE_REFINER_PX_PER_MM,
    div_x_px: list[float] | tuple[float, ...] = (),
    div_y_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 6 canonical reference channels for `WaveParsePageGridRefinerV1`:
    `(ref5_x, ref5_y, ref1_x, ref1_y, has_grid_map, ref_div_x)` all float32 `(H, W)`!

    Uses exact pixel-center coordinates `(idx + 0.5) / px_per_mm` matching `make_ref_grid_dual_channels`.
    """
    if has_grid < 0.5:
        z = np.zeros((h, w), dtype=np.float32)
        hg = np.zeros((h, w), dtype=np.float32)
        r5x = r5y = r1x = r1y = z
    else:
        xs_mm = (np.arange(w, dtype=np.float32) + 0.5) / float(px_per_mm_x)
        ys_mm = (np.arange(h, dtype=np.float32) + 0.5) / float(px_per_mm_y)
        px = float(phase_x_mm) % 5.0
        py = float(phase_y_mm) % 5.0
        dx5 = np.abs(((xs_mm - px + 2.5) % 5.0) - 2.5)
        dy5 = np.abs(((ys_mm - py + 2.5) % 5.0) - 2.5)
        dx1 = np.abs(((xs_mm - px + 0.5) % 1.0) - 0.5)
        dy1 = np.abs(((ys_mm - py + 0.5) % 1.0) - 0.5)
        # Sharp continuous Gaussian profiles (matches exact 5-mm & 1-mm physical gridlines)
        r5x_1d = np.exp(-0.5 * (dx5 / 0.22) ** 2).astype(np.float32)
        r5y_1d = np.exp(-0.5 * (dy5 / 0.22) ** 2).astype(np.float32)
        r1x_1d = np.exp(-0.5 * (dx1 / 0.16) ** 2).astype(np.float32)
        r1y_1d = np.exp(-0.5 * (dy1 / 0.16) ** 2).astype(np.float32)
        r5x = np.broadcast_to(r5x_1d[None, :], (h, w)).copy()
        r5y = np.broadcast_to(r5y_1d[:, None], (h, w)).copy()
        r1x = np.broadcast_to(r1x_1d[None, :], (h, w)).copy()
        r1y = np.broadcast_to(r1y_1d[:, None], (h, w)).copy()
        hg = np.ones((h, w), dtype=np.float32)

    r_div = np.zeros((h, w), dtype=np.float32)
    if div_x_px:
        xs_px = np.arange(w, dtype=np.float32) + 0.5
        sig_px = 0.22 * float(px_per_mm_x)
        x_prof = np.zeros(w, dtype=np.float32)
        for dx_c in div_x_px:
            x_prof = np.maximum(x_prof, np.exp(-0.5 * ((xs_px - float(dx_c)) / sig_px) ** 2))
        if div_y_bounds is not None:
            y0, y1 = float(div_y_bounds[0]), float(div_y_bounds[1])
            ys_px = np.arange(h, dtype=np.float32) + 0.5
            y_env = ((ys_px >= y0) & (ys_px <= y1)).astype(np.float32)
        else:
            y_env = np.ones(h, dtype=np.float32)
        r_div = (y_env[:, None] * x_prof[None, :]).astype(np.float32)

    return r5x, r5y, r1x, r1y, hg, r_div


class _LayerNorm2d(nn.Module):
    """Per-pixel fused channel LayerNorm (zero BatchNorm, zero cross-pixel outlier contamination, low VRAM!).

    Uses `eps=0.02` so exact-zero sparse pixels (e.g. off-divider regions in `proj_div`) NEVER suffer
    `1/sqrt(1e-6) = 1000x` backward gradient explosions while active `std~1` features stay unchanged (`<1%`).
    """

    def __init__(self, num_channels: int, eps: float = 0.02) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.layer_norm(
            x.permute(0, 2, 3, 1),
            (self.num_channels,),
            self.weight.to(x.dtype),
            self.bias.to(x.dtype),
            self.eps,
        )
        return y.permute(0, 3, 1, 2)


class _ConvLnSiLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            _LayerNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ConvLnSiLUAniso(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: tuple[int, int] = (3, 5),
        p: tuple[int, int] = (1, 2),
        d: tuple[int, int] = (1, 1),
        s: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, dilation=d, bias=False),
            _LayerNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ResLnBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.ln1 = _LayerNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.ln2 = _LayerNorm2d(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(self.conv1(x)), inplace=True)
        h = self.ln2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


class WaveParsePageGridRefinerV1(nn.Module):
    """Cycle 11: 100% MIT Full-Page 8.000 px/mm Dual-Modality 2D Physical Grid-Field Refiner (~7.7M params / ~15.4 MB fp16).

    Zero BatchNorm & zero spatial GroupNorm (100% per-pixel LayerNorm2d + Transformer LayerNorm -> immune to
    sparse divider/QRS outliers and 100% shift-equivariant across arbitrary HxW divisible by 32), replacing
    64-mm single-crop V7b while feeding 100% bit-frozen 20.0 px/mm Stage-2 V2e via ONE single Lanczos4 remap.

    Input: `(B, 9, H, W)` where:
      - ch 0..2: physical RGB in `[0, 1]` (UN-NORMALIZED!)
      - ch 3..4: canonical 5-mm reference lines `(ref5_x, ref5_y)`
      - ch 5..6: canonical 1-mm reference lines `(ref1_x, ref1_y)`
      - ch 7:    `has_grid` mask (`1.0` gridded, `0.0` gridless -> exact `0.000000 mm` output!)
      - ch 8:    optional aperiodic Black-K divider reference `ref_div_x` (`0.0` when absent)
    """

    def __init__(
        self,
        px_per_mm: float = PAGE_REFINER_PX_PER_MM,
        rx1: int = 4,
        ry1: int = 4,
        rx2: int = 8,
        ry2: int = 6,
        rx_div: int = 8,
        max_dx_mm: float = 2.0,
        max_dy_mm: float = 1.5,
    ) -> None:
        super().__init__()
        self.px_per_mm = float(px_per_mm)
        self.rx1 = int(rx1)
        self.ry1 = int(ry1)
        self.rx2 = int(rx2)
        self.ry2 = int(ry2)
        self.rx_div = int(rx_div)
        self.max_dx_mm = float(max_dx_mm)
        self.max_dy_mm = float(max_dy_mm)

        # Learned lightweight ink-blind grid encoder (takes 4 ink-masked grid channels + w_paper = 5 ch)
        self.g_enc_s2 = nn.Sequential(
            _ConvLnSiLU(5, 16, k=3, s=2, p=1),
            _ConvLnSiLU(16, 24, k=3, s=1, p=1),
        )
        self.g_enc_s4 = nn.Sequential(
            _ConvLnSiLU(24, 32, k=3, s=2, p=1),
            _ConvLnSiLU(32, 32, k=3, s=1, p=1),
        )
        self.g_enc_s8 = nn.Sequential(
            _ConvLnSiLU(32, 48, k=3, s=2, p=1),
            _ResLnBlock2D(48, 48),
        )
        # Learned 2-ch vertical & horizontal grid enhancers at s2 (4 px/mm) fed into 5-mm NCC!
        self.g_x2_head = nn.Conv2d(24, 2, kernel_size=(7, 1), padding=(3, 0))
        self.g_y2_head = nn.Conv2d(24, 2, kernel_size=(1, 7), padding=(0, 3))

        # Learned lightweight Black-K divider encoder (takes already-[0,1] dark_ink_od + ref_div_x = 2 ch;
        # sparse 95%-zero input -> pure Conv+SiLU avoids any zero-variance norm amplification!)
        self.k_enc_s2 = nn.Sequential(
            nn.Conv2d(2, 12, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(12, 16, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True),
        )
        self.k_enc_s8 = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 24, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )
        self.k_div2_head = nn.Conv2d(16, 2, kernel_size=(9, 1), padding=(4, 0))

        # Channel counts of explicit shift-equivariant volumes pooled to s8 (1.0 mm/cell):
        #  - Dual-scale 1-mm & 5-mm quadrature phase + exact Vernier unwrapped features:
        #      x1_sharp (4), x1_med (4), y1_sharp (4), y1_med (4),
        #      x5_med (4), y5_med (4), x5_wide (4), y5_wide (4),
        #      vernier (6: dx5_w, dxv_s, dxv_m, dy5_w, dyv_s, dyv_m) = 38 ch
        #  - 1-mm X NCC (2 ch: dot_sig + non_ink_dark) x (2*rx1+1) = 18 ch
        #  - 1-mm Y NCC (2 ch: dot_sig + non_ink_dark) x (2*ry1+1) = 18 ch
        #  - 5-mm X NCC (6 ch: 4 fixed + 2 learned g_x2) x (2*rx2+1) = 102 ch
        #  - 5-mm Y NCC (6 ch: 4 fixed + 2 learned g_y2) x (2*ry2+1) = 78 ch
        #  - Black-K Div X NCC (3 ch: 1 fixed + 2 learned k_div2) x (2*rx_div+1) = 51 ch
        nx1 = 2 * self.rx1 + 1
        ny1 = 2 * self.ry1 + 1
        nx2 = 2 * self.rx2 + 1
        ny2 = 2 * self.ry2 + 1
        ndiv = 2 * self.rx_div + 1

        self.proj_quad = _ConvLnSiLU(38, 48, k=1, s=1, p=0)
        self.proj_x1 = _ConvLnSiLU(2 * nx1, 32, k=1, s=1, p=0)
        self.proj_y1 = _ConvLnSiLU(2 * ny1, 32, k=1, s=1, p=0)
        self.proj_x2 = _ConvLnSiLU(6 * nx2, 48, k=1, s=1, p=0)
        self.proj_y2 = _ConvLnSiLU(6 * ny2, 40, k=1, s=1, p=0)
        self.proj_div = _ConvLnSiLU(3 * ndiv, 32, k=1, s=1, p=0)

        in_s8 = 48 + 32 + 32 + 48 + 40 + 32 + 48 + 24  # 304
        self.fuse_s8_pre = nn.Sequential(
            _ConvLnSiLU(in_s8, 128, k=3, s=1, p=1),
            _ConvLnSiLUAniso(128, 128, k=(3, 5), p=(1, 2), d=(1, 1)),
            _ConvLnSiLUAniso(128, 128, k=(3, 5), p=(1, 4), d=(1, 2)),
            _ResLnBlock2D(128, 128),
        )

        # s16 (2.0 mm/cell -> 80x128 tokens) with bounded Pre-LN 2D Axial Transformer (zero quadratic explosion!)
        self.down_s16 = nn.Sequential(
            _ConvLnSiLU(128, 160, k=3, s=2, p=1),
            _ResLnBlock2D(160, 160),
        )
        self.pos_x16 = nn.Parameter(torch.zeros(1, 128, 160))
        self.pos_y16 = nn.Parameter(torch.zeros(1, 80, 160))
        nn.init.trunc_normal_(self.pos_x16, std=0.02)
        nn.init.trunc_normal_(self.pos_y16, std=0.02)
        self.h_tf16 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.v_tf16 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)

        # s32 (4.0 mm/cell -> 40x64 tokens on 1280x2048!) Full-Page 2D Axial Transformer (3 blocks!)
        self.down_s32 = nn.Sequential(
            _ConvLnSiLU(160, 192, k=3, s=2, p=1),
            _ResLnBlock2D(192, 192),
        )
        self.pos_x32 = nn.Parameter(torch.zeros(1, 64, 192))
        self.pos_y32 = nn.Parameter(torch.zeros(1, 40, 192))
        nn.init.trunc_normal_(self.pos_x32, std=0.02)
        nn.init.trunc_normal_(self.pos_y32, std=0.02)
        self.h_tf1 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)
        self.v_tf1 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)
        self.h_tf2 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)
        self.v_tf2 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)
        self.h_tf3 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)
        self.v_tf3 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)

        # Decode back to s16 -> s8 (1.0 mm/cell dense flow field!) with direct quadrature skip highway!
        self.up_s16 = nn.Sequential(
            _ConvLnSiLU(192 + 160, 144, k=3, s=1, p=1),
            _ResLnBlock2D(144, 144),
        )
        self.up_s8 = nn.Sequential(
            _ConvLnSiLU(144 + 128 + 48, 128, k=3, s=1, p=1),
            _ResLnBlock2D(128, 128),
        )

        # Dedicated X branch with direct [d8, q_feat, px1, px2] highway (128+48+32+48=256 ch -> ZERO X/Y bottleneck competition!)
        self.dx_branch = nn.Sequential(
            _ConvLnSiLUAniso(128 + 48 + 32 + 48, 96, k=(7, 3), p=(3, 1), d=(1, 1)),
            _ResLnBlock2D(96, 96),
        )
        self.dx_coarse_head = nn.Conv2d(96, nx2, kernel_size=1)
        self.dx_fine_head = nn.Conv2d(96, nx1, kernel_size=1)
        self.dx_res_head = nn.Conv2d(96, 1, kernel_size=3, padding=1)

        # Dedicated Y branch with symmetric direct [d8, q_feat, py1, py2] highway (128+48+32+40=248 ch -> equal depth & SNR to X!)
        self.dy_branch = nn.Sequential(
            _ConvLnSiLUAniso(128 + 48 + 32 + 40, 96, k=(3, 7), p=(1, 3), d=(1, 1)),
            _ResLnBlock2D(96, 96),
        )
        self.dy_coarse_head = nn.Conv2d(96, ny2, kernel_size=1)
        self.dy_fine_head = nn.Conv2d(96, ny1, kernel_size=1)
        self.dy_res_head = nn.Conv2d(96, 1, kernel_size=3, padding=1)

        # Balanced near-identity initialization (strong gradients to both coarse & fine from Step 1!)
        for head, ctr in (
            (self.dx_coarse_head, self.rx2),
            (self.dx_fine_head, self.rx1),
            (self.dy_coarse_head, self.ry2),
            (self.dy_fine_head, self.ry1),
        ):
            nn.init.normal_(head.weight, std=0.03)
            nn.init.zeros_(head.bias)
            head.bias.data[ctr] = 0.5
        for rhead in (self.dx_res_head, self.dy_res_head):
            nn.init.normal_(rhead.weight, std=0.005)
            nn.init.zeros_(rhead.bias)

    @staticmethod
    def _interp_1d_pos(pos: torch.Tensor, length: int) -> torch.Tensor:
        if pos.shape[1] == length:
            return pos
        return F.interpolate(pos.transpose(1, 2), size=length, mode="linear", align_corners=False).transpose(1, 2)

    @staticmethod
    def _extract_fullres_ink_masked_grid(
        rgb_01: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract ink-masked grid channels at FULL unpooled 8.000 px/mm resolution!

        Returns:
          - grid4:    `(B, 4, H, W)` = `[non_ink_dark, pink_hp, blue_hp, green_hp]` strictly masked by `w_paper`
          - dot_sig:  `(B, 1, H, W)` = combined high-SNR 1-mm non-ink-dark + chrominance dot signal
          - w_paper:  `(B, 1, H, W)` = `[0, 1]` clean paper mask (0 on dilated dark ECG trace/label ink & white pad)
          - dark_ink: `(B, 1, H, W)` = `[0, 1]` achromatic Black-K optical density for panel dividers
        """
        r = rgb_01[:, 0:1]
        g = rgb_01[:, 1:2]
        b = rgb_01[:, 2:3]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        bg_l = F.avg_pool2d(lum, kernel_size=15, stride=1, padding=7)
        dark = bg_l - lum

        # Chrominance-aware strict dilated dark ink mask: catches dark achromatic ECG traces & labels
        # while NEVER masking colored (pink/red/orange/blue/green) or gray 5-mm gridlines!
        chroma = rgb_01.amax(dim=1, keepdim=True) - rgb_01.amin(dim=1, keepdim=True)
        ink_thresh = torch.clamp(0.24 * bg_l, min=46.0 / 255.0)
        ink_raw = ((dark > ink_thresh) & (chroma < 0.14)).float()
        ink_dil = F.max_pool2d(ink_raw, kernel_size=5, stride=1, padding=2)
        not_border_pad = (rgb_01.amin(dim=1, keepdim=True) < 0.994).float()
        w_paper = (1.0 - ink_dil) * not_border_pad

        # Non-ink dark luminance (5x-16x SNR signal on Emory dotted GE grids + full-contrast gray/colored 5-mm lines!)
        non_ink_dark = dark.clamp(-0.045, 0.22) * w_paper

        # High-passed chrominance channels (pink/red, blue, green) strictly outside dark ink
        pink = r - 0.5 * (g + b)
        blue = b - 0.5 * (r + g)
        green = g - 0.5 * (r + b)
        pink_hp = (pink - F.avg_pool2d(pink, kernel_size=15, stride=1, padding=7)).clamp(-0.06, 0.35) * w_paper
        blue_hp = (blue - F.avg_pool2d(blue, kernel_size=15, stride=1, padding=7)).clamp(-0.06, 0.35) * w_paper
        green_hp = (green - F.avg_pool2d(green, kernel_size=15, stride=1, padding=7)).clamp(-0.06, 0.35) * w_paper

        grid4 = torch.cat(
            [
                non_ink_dark * 16.0,
                pink_hp * 8.0,
                blue_hp * 8.0,
                green_hp * 8.0,
            ],
            dim=1,
        )
        dot_sig = (
            non_ink_dark * 16.0
            + pink_hp * 8.0
            + blue_hp * 6.0
            + green_hp * 6.0
        )

        # Achromatic Black-K optical density (for panel dividers / calibration pulse edge)
        dark_ink = (dark.clamp(0.0, 1.0) * (1.0 - (chroma * 3.0).clamp(0.0, 1.0))).clamp(0.0, 1.0)
        return grid4, dot_sig, w_paper, dark_ink

    @staticmethod
    def _quadrature_features_at_s8(
        sig: torch.Tensor,
        w_paper: torch.Tensor,
        ref_line: torch.Tensor,
        period_px: float,
        axis: int,
        win_hw_s8: tuple[int, int],
    ) -> torch.Tensor:
        """Compute exact zero-pooling-loss quadrature phase `(cos_norm, sin_norm, log_mag, phase_norm)` at `s8`.

        Recovers the exact reference carrier `(cos_ref, sin_ref)` directly from `ref_line` so this module
        works identically for ANY global `(phase_x_mm, phase_y_mm)` without passing scalar phase metadata!
        """
        # Estimate reference carrier phase phi_ref directly from canonical ref_line (noiseless analytic pulse train!)
        # ref_line(u) peaks at u = k*P + phase -> exact Fourier harmonic at period P gives cos(2pi*(u-phase)/P), sin(2pi*(u-phase)/P)!
        b, _, h, w = sig.shape
        device = sig.device
        if axis == 1:
            u = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, 1, w) + 0.5
            r1d = ref_line.mean(dim=2, keepdim=True)  # (B, 1, 1, W)
            ang = (2.0 * math.pi / float(period_px)) * u
            c_base = torch.cos(ang)
            s_base = torch.sin(ang)
            # Global ref phase: c_r = mean(r1d * cos), s_r = mean(r1d * sin)
            c_r = (r1d * c_base).mean(dim=-1, keepdim=True)
            s_r = (r1d * s_base).mean(dim=-1, keepdim=True)
            n_r = torch.hypot(c_r, s_r).clamp_min(1e-6)
            c_r, s_r = c_r / n_r, s_r / n_r
            # Exact shifted carrier: cos(ang - phi_r) = cos(ang)*c_r + sin(ang)*s_r
            cos_ref = c_base * c_r + s_base * s_r
            sin_ref = s_base * c_r - c_base * s_r
        else:
            u = torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h, 1) + 0.5
            r1d = ref_line.mean(dim=3, keepdim=True)  # (B, 1, H, 1)
            ang = (2.0 * math.pi / float(period_px)) * u
            c_base = torch.cos(ang)
            s_base = torch.sin(ang)
            c_r = (r1d * c_base).mean(dim=-2, keepdim=True)
            s_r = (r1d * s_base).mean(dim=-2, keepdim=True)
            n_r = torch.hypot(c_r, s_r).clamp_min(1e-6)
            c_r, s_r = c_r / n_r, s_r / n_r
            cos_ref = c_base * c_r + s_base * s_r
            sin_ref = s_base * c_r - c_base * s_r

        # Multiply at FULL 8.000 px/mm resolution (ZERO dot dilution!), then pool to s8 (1.0 mm/cell)
        c_s8 = F.avg_pool2d(sig * cos_ref, kernel_size=8, stride=8)
        s_s8 = F.avg_pool2d(sig * sin_ref, kernel_size=8, stride=8)
        w_s8 = F.avg_pool2d(w_paper, kernel_size=8, stride=8)

        kh, kw = int(win_hw_s8[0]), int(win_hw_s8[1])
        c_sm = F.avg_pool2d(c_s8, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2))
        s_sm = F.avg_pool2d(s_s8, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2))
        w_sm = F.avg_pool2d(w_s8, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2)).clamp_min(1e-4)

        cn = c_sm / w_sm
        sn = s_sm / w_sm
        mag = torch.hypot(cn, sn)
        # Scale noise floor inversely with period_px (thin 5-mm lines have ~5x lower duty cycle than 1-mm dots!)
        eps = 0.025 * (8.0 / float(period_px))
        # Unit-norm phasor + dimensionless log-SNR + wrapped signed offset in [-1, +1] half-periods
        u_c = cn / (mag + eps)
        u_s = sn / (mag + eps)
        log_m = torch.log1p((mag / eps).clamp_min(0.0))
        conf = (mag / (mag + 1.5 * eps)).clamp(0.0, 1.0)
        ang_norm = (torch.atan2(sn, cn) / math.pi) * conf
        return torch.cat([u_c, u_s, log_m, ang_norm], dim=1)

    @staticmethod
    def _vernier_unwrap_norm(
        q5: torch.Tensor,
        q1: torch.Tensor,
        period5_mm: float = 5.0,
        period1_mm: float = 1.0,
        scale_mm: float = 2.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact 5-mm-unwrapped 1-mm Vernier displacement `(d5_norm, d_vernier_norm)` across `+-2.50 mm`!

        Uses `q5` (unambiguous across `+-2.50 mm`) to select the exact integer 1-mm branch of `q1` (exact to
        `< 0.005 mm` modulo `1.0 mm`), canceling 100% of 5-mm noise whenever `|d5 - true| < 0.50 mm` while
        falling back smoothly to `d5` on `5-mm-only` grids!
        """
        snr5 = torch.expm1(q5[:, 2:3].clamp_min(0.0))
        snr1 = torch.expm1(q1[:, 2:3].clamp_min(0.0))
        c5 = ((snr5 - 0.10) / 0.40).clamp(0.0, 1.0)
        c1 = ((snr1 - 0.15) / 0.60).clamp(0.0, 1.0)
        d5_mm = (torch.atan2(q5[:, 1:2], q5[:, 0:1]) * (period5_mm / (2.0 * math.pi))) * c5
        d1_mm = torch.atan2(q1[:, 1:2], q1[:, 0:1]) * (period1_mm / (2.0 * math.pi))
        ang_diff = (d1_mm - d5_mm) * (2.0 * math.pi / period1_mm)
        wrap_mm = torch.atan2(torch.sin(ang_diff), torch.cos(ang_diff)) * (period1_mm / (2.0 * math.pi))
        d_vernier_mm = d5_mm + c1 * wrap_mm
        return (d5_mm / scale_mm).clamp(-1.35, 1.35), (d_vernier_mm / scale_mm).clamp(-1.35, 1.35)

    @staticmethod
    def _aperiodic_div_ncc_x(
        ref_div: torch.Tensor,
        feat_k: torch.Tensor,
        radius: int,
        win_hw: tuple[int, int],
        out_stride: int,
    ) -> torch.Tensor:
        """Separable aperiodic local correlation between Black-K features and canonical `ref_div_x`."""
        b, c, h, w = feat_k.shape
        kh, kw = int(win_hw[0]), int(win_hw[1])
        pad_h, pad_w = kh // 2, kw // 2
        ref_norm = torch.sqrt(
            F.avg_pool2d(ref_div * ref_div, kernel_size=(kh, kw), stride=out_stride, padding=(pad_h, pad_w)).clamp_min(1e-6)
        )
        # Presence gate: zero where no divider exists!
        has_div = (
            F.avg_pool2d(ref_div, kernel_size=(kh, kw), stride=out_stride, padding=(pad_h, pad_w)) > 0.01
        ).float()
        fp = F.pad(feat_k, (radius, radius, 0, 0), mode="replicate")
        vols = []
        for d in range(-radius, radius + 1):
            shifted = fp[:, :, :, radius + d : radius + d + w]
            num = F.avg_pool2d(ref_div * shifted, kernel_size=(kh, kw), stride=out_stride, padding=(pad_h, pad_w))
            den = torch.sqrt(
                F.avg_pool2d(shifted * shifted, kernel_size=(kh, kw), stride=out_stride, padding=(pad_h, pad_w)).clamp_min(1e-6)
            )
            vols.append((num / (ref_norm * den + 1e-4)).clamp(-1.0, 1.0) * has_div)
        return torch.cat(vols, dim=1)

    @staticmethod
    def _ncc_1d_x(
        ref_x_1d: torch.Tensor,
        g_x: torch.Tensor,
        radius: int,
        win_hw: tuple[int, int],
        out_stride: tuple[int, int],
    ) -> torch.Tensor:
        kh, kw = int(win_hw[0]), int(win_hw[1])
        ph, pw = kh // 2, kw // 2
        sh, sw = int(out_stride[0]), int(out_stride[1])
        g_y = F.avg_pool2d(g_x, kernel_size=(kh, 1), stride=(sh, 1), padding=(ph, 0))
        w = g_y.shape[-1]
        pad = F.pad(g_y, (radius, radius, 0, 0), mode="replicate")
        vols = []
        for k in range(2 * radius + 1):
            prod = ref_x_1d * pad[:, :, :, k : k + w]
            vols.append(F.avg_pool2d(prod, kernel_size=(1, kw), stride=(1, sw), padding=(0, pw)))
        return torch.cat(vols, dim=1)

    @staticmethod
    def _ncc_1d_y(
        ref_y_1d: torch.Tensor,
        g_y: torch.Tensor,
        radius: int,
        win_hw: tuple[int, int],
        out_stride: tuple[int, int],
    ) -> torch.Tensor:
        kh, kw = int(win_hw[0]), int(win_hw[1])
        ph, pw = kh // 2, kw // 2
        sh, sw = int(out_stride[0]), int(out_stride[1])
        g_x = F.avg_pool2d(g_y, kernel_size=(1, kw), stride=(1, sw), padding=(0, pw))
        h = g_x.shape[-2]
        pad = F.pad(g_x, (0, 0, radius, radius), mode="replicate")
        vols = []
        for m in range(2 * radius + 1):
            prod = ref_y_1d * pad[:, :, m : m + h, :]
            vols.append(F.avg_pool2d(prod, kernel_size=(kh, 1), stride=(sh, 1), padding=(ph, 0)))
        return torch.cat(vols, dim=1)

    def _encode_s2_and_ncc(
        self,
        g_in: torch.Tensor,
        k_in: torch.Tensor,
        grid4_s2: torch.Tensor,
        ref5_x2: torch.Tensor,
        ref5_y2: torch.Tensor,
        dark_s2: torch.Tensor,
        rdiv_s2: torch.Tensor,
        has_grid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zsc = InDecoderGridNCCWarp._spatial_zscore
        g2 = self.g_enc_s2(g_in)
        g4 = self.g_enc_s4(g2)
        g8 = self.g_enc_s8(g4)

        k2 = self.k_enc_s2(k_in)
        k8 = self.k_enc_s8(k2)

        gx2_all = zsc(torch.cat([grid4_s2, self.g_x2_head(g2).float()], dim=1))
        gy2_all = zsc(torch.cat([grid4_s2, self.g_y2_head(g2).float()], dim=1))
        cx2 = self._ncc_1d_x(
            zsc(ref5_x2.mean(dim=2, keepdim=True)), gx2_all, self.rx2, win_hw=(19, 21), out_stride=(4, 4)
        ) * has_grid
        cy2 = self._ncc_1d_y(
            zsc(ref5_y2.mean(dim=3, keepdim=True)), gy2_all, self.ry2, win_hw=(21, 27), out_stride=(4, 4)
        ) * has_grid
        kd2_all = torch.cat([dark_s2, self.k_div2_head(k2).float()], dim=1)
        cdiv2 = self._aperiodic_div_ncc_x(rdiv_s2, kd2_all, self.rx_div, win_hw=(17, 7), out_stride=4)
        return g8, k8, cx2, cy2, cdiv2

    def _run_s16_axial(self, f16: torch.Tensor) -> torch.Tensor:
        b, c16, h16, w16 = f16.shape
        px16 = self._interp_1d_pos(self.pos_x16, w16).to(f16.dtype)
        py16 = self._interp_1d_pos(self.pos_y16, h16).to(f16.dtype)
        th = self.h_tf16(f16.permute(0, 2, 3, 1).reshape(b * h16, w16, c16) + px16)
        f16 = th.reshape(b, h16, w16, c16).permute(0, 3, 1, 2).contiguous()
        tv = self.v_tf16(f16.permute(0, 3, 2, 1).reshape(b * w16, h16, c16) + py16)
        return tv.reshape(b, w16, h16, c16).permute(0, 3, 2, 1).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        *,
        px_per_mm_x: float | None = None,
        px_per_mm_y: float | None = None,
    ) -> dict[str, torch.Tensor]:
        b, _, h_in, w_in = x.shape
        px_x = float(px_per_mm_x) if px_per_mm_x is not None else self.px_per_mm
        px_y = float(px_per_mm_y) if px_per_mm_y is not None else self.px_per_mm
        rgb_01 = x[:, :3].float().clamp(0.0, 1.0)
        ref5_x = x[:, 3:4].float()
        ref5_y = x[:, 4:5].float()
        ref1_x = x[:, 5:6].float()
        ref1_y = x[:, 6:7].float()
        has_grid_map = x[:, 7:8].float()
        ref_div_x = x[:, 8:9].float()
        has_grid = (has_grid_map.amax(dim=(1, 2, 3), keepdim=True) > 0.5).float()

        tgt_hw = (h_in // 8, w_in // 8)
        zsc = InDecoderGridNCCWarp._spatial_zscore

        # 1) Parameter-free full-res ~8.0 px/mm ink-masked grid & exact-scale quadrature extraction (no_grad saves VRAM!)
        with torch.no_grad():
            grid4, dot_sig, w_paper, dark_ink = self._extract_fullres_ink_masked_grid(rgb_01)

            # Dual-scale exact 1-mm & 5-mm quadrature phase + Vernier unwrapped features at s8 (ZERO scale beat!)
            q_x1_s = self._quadrature_features_at_s8(dot_sig, w_paper, ref1_x, px_x, axis=1, win_hw_s8=(9, 3))
            q_x1_m = self._quadrature_features_at_s8(dot_sig, w_paper, ref1_x, px_x, axis=1, win_hw_s8=(17, 7))
            q_y1_s = self._quadrature_features_at_s8(dot_sig, w_paper, ref1_y, px_y, axis=0, win_hw_s8=(5, 9))
            q_y1_m = self._quadrature_features_at_s8(dot_sig, w_paper, ref1_y, px_y, axis=0, win_hw_s8=(11, 19))
            q_x5_m = self._quadrature_features_at_s8(dot_sig, w_paper, ref5_x, 5.0 * px_x, axis=1, win_hw_s8=(15, 15))
            q_y5_m = self._quadrature_features_at_s8(dot_sig, w_paper, ref5_y, 5.0 * px_y, axis=0, win_hw_s8=(15, 21))
            q_x5_w = self._quadrature_features_at_s8(dot_sig, w_paper, ref5_x, 5.0 * px_x, axis=1, win_hw_s8=(25, 25))
            q_y5_w = self._quadrature_features_at_s8(dot_sig, w_paper, ref5_y, 5.0 * px_y, axis=0, win_hw_s8=(25, 35))
            dx5_n, dxv_s = self._vernier_unwrap_norm(q_x5_w, q_x1_s)
            _, dxv_m = self._vernier_unwrap_norm(q_x5_w, q_x1_m)
            dy5_n, dyv_s = self._vernier_unwrap_norm(q_y5_w, q_y1_s)
            _, dyv_m = self._vernier_unwrap_norm(q_y5_w, q_y1_m)
            quad_s8 = (
                torch.cat(
                    [q_x1_s, q_x1_m, q_y1_s, q_y1_m, q_x5_m, q_y5_m, q_x5_w, q_y5_w, dx5_n, dxv_s, dxv_m, dy5_n, dyv_s, dyv_m],
                    dim=1,
                )
                * has_grid
            )

            # Explicit isotropic FULL 8.000 px/mm 1-mm Windowed-NCC in BOTH X and Y (`±0.50 mm` at `0.125 mm/bin`!)
            # Pool orthogonal axis only slightly (2x) AFTER extracting ink-masked signals to stay fast & sharp
            f1_pair = torch.cat([dot_sig, grid4[:, 0:1]], dim=1)  # (B, 2, H, W)
            f1_x_in = F.avg_pool2d(f1_pair, kernel_size=(2, 1), stride=(2, 1))
            r1x_in = F.avg_pool2d(ref1_x, kernel_size=(2, 1), stride=(2, 1))
            cx1 = self._ncc_1d_x(
                zsc(r1x_in.mean(dim=2, keepdim=True)), zsc(f1_x_in), self.rx1, win_hw=(13, 17), out_stride=(4, 8)
            )
            f1_y_in = F.avg_pool2d(f1_pair, kernel_size=(1, 2), stride=(1, 2))
            r1y_in = F.avg_pool2d(ref1_y, kernel_size=(1, 2), stride=(1, 2))
            cy1 = self._ncc_1d_y(
                zsc(r1y_in.mean(dim=3, keepdim=True)), zsc(f1_y_in), self.ry1, win_hw=(17, 15), out_stride=(8, 4)
            )
            if cx1.shape[-2:] != tgt_hw:
                cx1 = F.interpolate(cx1, size=tgt_hw, mode="bilinear", align_corners=False)
            if cy1.shape[-2:] != tgt_hw:
                cy1 = F.interpolate(cy1, size=tgt_hw, mode="bilinear", align_corners=False)
            cx1 = cx1 * has_grid
            cy1 = cy1 * has_grid

            grid4_s2 = F.avg_pool2d(grid4, kernel_size=2, stride=2)
            ref5_x2 = F.avg_pool2d(ref5_x, kernel_size=2, stride=2)
            ref5_y2 = F.avg_pool2d(ref5_y, kernel_size=2, stride=2)
            dark_s2 = F.avg_pool2d(dark_ink, kernel_size=2, stride=2)
            rdiv_s2 = F.avg_pool2d(ref_div_x, kernel_size=2, stride=2)

        # 2-3) Learned ink-blind grid & Black-K encoders + coarse s2 5-mm & divider NCC (checkpointed in train -> ~2.5 GB!)
        g_in = torch.cat([grid4, w_paper], dim=1).to(x.dtype)
        k_in = torch.cat([dark_ink, ref_div_x], dim=1).to(x.dtype)
        use_ckpt = self.training and torch.is_grad_enabled()
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint as _ckpt
            g8, k8, cx2, cy2, cdiv2 = _ckpt(
                self._encode_s2_and_ncc, g_in, k_in, grid4_s2, ref5_x2, ref5_y2, dark_s2, rdiv_s2, has_grid, use_reentrant=False
            )
        else:
            g8, k8, cx2, cy2, cdiv2 = self._encode_s2_and_ncc(
                g_in, k_in, grid4_s2, ref5_x2, ref5_y2, dark_s2, rdiv_s2, has_grid
            )

        if cx2.shape[-2:] != tgt_hw:
            cx2 = F.interpolate(cx2, size=tgt_hw, mode="bilinear", align_corners=False)
        if cy2.shape[-2:] != tgt_hw:
            cy2 = F.interpolate(cy2, size=tgt_hw, mode="bilinear", align_corners=False)
        if cdiv2.shape[-2:] != tgt_hw:
            cdiv2 = F.interpolate(cdiv2, size=tgt_hw, mode="bilinear", align_corners=False)

        # 4) Fuse all volumes + learned stems at s8 (1.0 mm/cell)
        dt = x.dtype
        q_feat = self.proj_quad(quad_s8.to(dt))
        px1 = self.proj_x1(cx1.to(dt))
        py1 = self.proj_y1(cy1.to(dt))
        px2 = self.proj_x2(cx2.to(dt))
        py2 = self.proj_y2(cy2.to(dt))
        pdiv = self.proj_div(cdiv2.to(dt))
        f8 = self.fuse_s8_pre(torch.cat([q_feat, px1, py1, px2, py2, pdiv, g8, k8], dim=1))

        # 5) Full-page global context: s16 Bounded 2D Axial Transformer + s32 3-layer 2D Axial Transformer
        use_ckpt = self.training and torch.is_grad_enabled()
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint as _ckpt
            f16 = _ckpt(self._run_s16_axial, self.down_s16(f8), use_reentrant=False)
        else:
            f16 = self._run_s16_axial(self.down_s16(f8))

        f32 = self.down_s32(f16)
        _, c32, h32, w32 = f32.shape
        px32 = self._interp_1d_pos(self.pos_x32, w32).to(f32.dtype)
        py32 = self._interp_1d_pos(self.pos_y32, h32).to(f32.dtype)
        for h_tf, v_tf in ((self.h_tf1, self.v_tf1), (self.h_tf2, self.v_tf2), (self.h_tf3, self.v_tf3)):
            th = h_tf(f32.permute(0, 2, 3, 1).reshape(b * h32, w32, c32) + px32)
            f32 = th.reshape(b, h32, w32, c32).permute(0, 3, 1, 2).contiguous()
            tv = v_tf(f32.permute(0, 3, 2, 1).reshape(b * w32, h32, c32) + py32)
            f32 = tv.reshape(b, w32, h32, c32).permute(0, 3, 2, 1).contiguous()

        # 6) Decode back to s8 (1.0 mm/cell) with direct quadrature skip highway!
        d16 = self.up_s16(torch.cat([F.interpolate(f32, size=f16.shape[-2:], mode="bilinear", align_corners=False), f16], dim=1))
        d8 = self.up_s8(torch.cat([F.interpolate(d16, size=f8.shape[-2:], mode="bilinear", align_corners=False), f8, q_feat], dim=1))

        # 7) Additive coarse-to-fine 2D (dx_mm, dy_mm) prediction (ZERO dead-gradient gating, exact has_grid zero-gating!)
        px2_sx = px_x * 0.5
        px1_sx = px_x
        px2_sy = px_y * 0.5
        px1_sy = px_y
        kx2 = torch.arange(-self.rx2, self.rx2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        kx1 = torch.arange(-self.rx1, self.rx1 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        ky2 = torch.arange(-self.ry2, self.ry2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        ky1 = torch.arange(-self.ry1, self.ry1 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)

        fx = self.dx_branch(torch.cat([d8, q_feat, px1, px2], dim=1))
        lx2 = self.dx_coarse_head(fx).float()
        lx1 = self.dx_fine_head(fx).float()
        dx_coarse = ((F.softmax(lx2, dim=1) * kx2).sum(dim=1, keepdim=True) / px2_sx) * has_grid
        dx_fine_delta = (F.softmax(lx1, dim=1) * kx1).sum(dim=1, keepdim=True) / px1_sx
        dx_s8 = (dx_coarse + 0.65 * dx_fine_delta + 0.12 * torch.tanh(self.dx_res_head(fx).float()))
        dx_s8 = dx_s8.clamp(-self.max_dx_mm, self.max_dx_mm) * has_grid

        fy = self.dy_branch(torch.cat([d8, q_feat, py1, py2], dim=1))
        ly2 = self.dy_coarse_head(fy).float()
        ly1 = self.dy_fine_head(fy).float()
        dy_coarse = ((F.softmax(ly2, dim=1) * ky2).sum(dim=1, keepdim=True) / px2_sy) * has_grid
        dy_fine_delta = (F.softmax(ly1, dim=1) * ky1).sum(dim=1, keepdim=True) / px1_sy
        dy_s8 = (dy_coarse + 0.65 * dy_fine_delta + 0.12 * torch.tanh(self.dy_res_head(fy).float()))
        dy_s8 = dy_s8.clamp(-self.max_dy_mm, self.max_dy_mm) * has_grid

        dx_full = F.interpolate(dx_s8, size=(h_in, w_in), mode="bicubic", align_corners=False) * has_grid
        dy_full = F.interpolate(dy_s8, size=(h_in, w_in), mode="bicubic", align_corners=False) * has_grid
        return {
            "dx_coarse_s8_mm": dx_coarse,
            "dy_coarse_s8_mm": dy_coarse,
            "dx_s8_mm": dx_s8,
            "dy_s8_mm": dy_s8,
            "dx_mm": dx_full,
            "dy_mm": dy_full,
        }


# ---------------------------------------------------------------------------
# Cycle 13: WaveParseDualCostVolAlignerV8 (512x1280 = 6.4x20.0 px/mm, 0 BN,
# Full-2D Diagonal-Cliff Direct-from-Original 1-mm-Luminance Zero-Deadzone dx)
# ---------------------------------------------------------------------------

ALIGN_V8_H: int = 512
ALIGN_V8_W: int = 1280
FLOW_V8_H: int = ALIGN_V8_H // 8  # 64  (1.25 mm/cell vertically)
FLOW_V8_W: int = ALIGN_V8_W // 8  # 160 (0.40 mm/cell horizontally)
ALIGN_V8_SPAN_X_MM: float = 64.0
ALIGN_V8_SPAN_Y_MM: float = 80.0
ALIGN_V8_PAD_X_MM: float = 0.75


def build_aligner_v8_input(
    rgb_hwc_u8: Any,
    phase_x_mm: float,
    phase_y_mm: float,
    has_grid: float,
    has_left_div: float,
    has_right_div: float,
    *,
    H: int = ALIGN_V8_H,
    W: int = ALIGN_V8_W,
    span_x_mm: float = ALIGN_V8_SPAN_X_MM,
    span_y_mm: float = ALIGN_V8_SPAN_Y_MM,
    pad_x_mm: float = ALIGN_V8_PAD_X_MM,
) -> Any:
    """Build exact flip-equivariant 9-ch `(9, 512, 1280)` input for `WaveParseDualCostVolAlignerV8`:
    `[R, G, B, ref5_x, ref5_y, ref1_x, ref1_y, has_grid, ref_div]`.

    Every channel is even-symmetric under horizontal flip (`torch.flip(..., dims=[-1])`),
    so 2x horizontal flip-TTA is mathematically exact with zero channel sign flipping.
    """
    import cv2
    import numpy as np

    rgb_rs = (
        cv2.resize(rgb_hwc_u8, (W, H), interpolation=cv2.INTER_AREA if rgb_hwc_u8.shape[1] > W else cv2.INTER_CUBIC)
        if (rgb_hwc_u8.shape[0] != H or rgb_hwc_u8.shape[1] != W)
        else rgb_hwc_u8
    )
    xs_mm = (np.arange(W, dtype=np.float32) + 0.5) * (float(span_x_mm) / float(W))
    ys_mm = (np.arange(H, dtype=np.float32) + 0.5) * (float(span_y_mm) / float(H))
    hg_val = 1.0 if float(has_grid) >= 0.5 else 0.0
    if hg_val > 0.5:
        d5x = ((xs_mm - float(phase_x_mm) + 2.5) % 5.0) - 2.5
        d1x = ((xs_mm - float(phase_x_mm) + 0.5) % 1.0) - 0.5
        d5y = ((ys_mm - float(phase_y_mm) + 2.5) % 5.0) - 2.5
        d1y = ((ys_mm - float(phase_y_mm) + 0.5) % 1.0) - 0.5
        r5x = np.broadcast_to(np.exp(-0.5 * (d5x / 0.16) ** 2)[None, :], (H, W)).astype(np.float32)
        r1x = np.broadcast_to(np.exp(-0.5 * (d1x / 0.12) ** 2)[None, :], (H, W)).astype(np.float32)
        r5y = np.broadcast_to(np.exp(-0.5 * (d5y / 0.18) ** 2)[:, None], (H, W)).astype(np.float32)
        r1y = np.broadcast_to(np.exp(-0.5 * (d1y / 0.14) ** 2)[:, None], (H, W)).astype(np.float32)
        hg = np.ones((H, W), dtype=np.float32)
    else:
        r5x = np.zeros((H, W), dtype=np.float32)
        r5y = np.zeros((H, W), dtype=np.float32)
        r1x = np.zeros((H, W), dtype=np.float32)
        r1y = np.zeros((H, W), dtype=np.float32)
        hg = np.zeros((H, W), dtype=np.float32)

    r_div = np.zeros((H, W), dtype=np.float32)
    if float(has_left_div) >= 0.5 or float(has_right_div) >= 0.5:
        y_env = np.exp(-0.5 * ((ys_mm - 0.5 * float(span_y_mm)) / (0.65 * 5.5)) ** 4).astype(np.float32)
        x_prof = np.zeros(W, dtype=np.float32)
        if float(has_left_div) >= 0.5:
            x_prof += np.exp(-0.5 * ((xs_mm - float(pad_x_mm)) / 0.16) ** 2)
        if float(has_right_div) >= 0.5:
            x_prof += np.exp(-0.5 * ((xs_mm - (float(span_x_mm) - float(pad_x_mm))) / 0.16) ** 2)
        r_div = (y_env[:, None] * np.clip(x_prof, 0.0, 1.0)[None, :]).astype(np.float32)

    return np.ascontiguousarray(
        np.concatenate(
            [
                rgb_rs.astype(np.float32).transpose(2, 0, 1) / 255.0,
                r5x[None],
                r5y[None],
                r1x[None],
                r1y[None],
                hg[None],
                r_div[None],
            ],
            axis=0,
        ),
        dtype=np.float32,
    )


class WaveParseDualCostVolAlignerV8(nn.Module):
    """100% MIT Zero-BatchNorm Full-2D High-Res Direct-from-Original Aligner (~5.3M params / ~10.6 MB fp16).

    Operates directly on untouched original-RGB `512 x 1280` (`6.4 px/mm` Y x `20.0 px/mm` X) crops:
      - Above Nyquist vertically (`6.4 px/mm`) for Emory's 1-mm non-ink-dark luminance dots, and exact
        `1.000 sample/px` (`20.0 px/mm`) horizontally (zero `RectV4` blur!).
      - Zero BatchNorm (`_LayerNorm2d(eps=0.02)` only -> zero `D0 -> Emory` BN shift; pure `Conv+SiLU`
        in sparse Black-K stem -> zero gradient spikes!).
      - Full 2D `(64 x 160)` (`1.25 mm Y x 0.40 mm X`) `dx(y, x)` output head with NO 1D `col_proj`
        Legendre bottleneck, resolving knife-edge `2-4`-sample diagonal sheet-fed roller steps cleanly.
      - Ultra-fine `20.0 px/mm` `1-mm` Vernier NCC (`0.05 mm/bin = 1.00 sample/bin`), narrow sub-box
        `5-mm` NCC (`2.6 mm` wide), multi-scale chrominance-aware dilated-ink `1-mm`/`5-mm` quadrature,
        and mirror-symmetric 2D Axial Transformer for exact 2x horizontal flip-TTA equivariance.
      - Additive coarse-to-fine head (zero gradient-starving multiplicative gate) + exact `has_grid`
        zero-gating (`0.000000 mm` on gridless paper).
    """

    def __init__(
        self,
        span_x_mm: float = ALIGN_V8_SPAN_X_MM,
        span_y_mm: float = ALIGN_V8_SPAN_Y_MM,
        rx1: int = 10,
        rx2: int = 10,
        rx_div: int = 10,
        ry2: int = 4,
        max_dx_mm: float = 2.4,
        max_dy_mm: float = 1.5,
    ) -> None:
        super().__init__()
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.rx1 = int(rx1)
        self.rx2 = int(rx2)
        self.rx_div = int(rx_div)
        self.ry2 = int(ry2)
        self.max_dx_mm = float(max_dx_mm)
        self.max_dy_mm = float(max_dy_mm)

        # Ink-blind grid stem: (512, 1280) -> (256, 320) -> (128, 320) [1.6 x 5.0 px/mm] -> (64, 160)
        self.g_s24 = nn.Sequential(
            _ConvLnSiLUAniso(5, 20, k=(3, 5), s=(2, 4), p=(1, 2)),
            _ConvLnSiLU(20, 36, k=3, s=(2, 1), p=1),
            _ResLnBlock2D(36, 36),
        )
        self.grid_x2_head = nn.Conv2d(36, 4, kernel_size=(5, 1), padding=(2, 0), bias=True)
        self.g_s8 = nn.Sequential(
            _ConvLnSiLU(36, 48, k=3, s=2, p=1),
            _ResLnBlock2D(48, 48),
        )

        # Sparse Black-K divider stem: pure Conv2d(bias=True) + SiLU (ZERO _LayerNorm2d on 95%-zero pixels!)
        self.k_s24 = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=(3, 5), stride=(2, 4), padding=(1, 2), bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 28, kernel_size=3, stride=(2, 1), padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(28, 28, kernel_size=3, stride=1, padding=1, bias=True),
            nn.SiLU(inplace=True),
        )
        self.div_x2_head = nn.Conv2d(28, 2, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.k_s8 = nn.Sequential(
            nn.Conv2d(28, 32, kernel_size=3, stride=2, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.SiLU(inplace=True),
        )

        nx1 = 2 * self.rx1 + 1
        nx2 = 2 * self.rx2 + 1
        nx_div = 2 * self.rx_div + 1
        ny2 = 2 * self.ry2 + 1

        # Feature & cost-volume projections at s8 = (64, 160)
        self.proj_quad_x = _ConvLnSiLU(30, 40, k=1, s=1, p=0)
        self.proj_quad_y = _ConvLnSiLU(14, 24, k=1, s=1, p=0)
        self.proj_x1 = _ConvLnSiLU(3 * nx1, 48, k=1, s=1, p=0)
        self.proj_x2 = _ConvLnSiLU(8 * nx2, 56, k=1, s=1, p=0)
        self.proj_div = _ConvLnSiLU(3 * nx_div, 32, k=1, s=1, p=0)
        self.proj_y2 = _ConvLnSiLU(4 * ny2, 24, k=1, s=1, p=0)

        in_s8 = 40 + 24 + 48 + 56 + 32 + 24 + 48 + 32  # 304
        self.fuse_s8_pre = nn.Sequential(
            _ConvLnSiLU(in_s8, 144, k=3, s=1, p=1),
            _ResLnBlock2D(144, 144),
        )

        # s16 (32 x 80 tokens = 2.5 mm Y x 0.80 mm X) 3-layer Pre-LN 2D Axial Transformer
        self.down_s16 = nn.Sequential(
            _ConvLnSiLU(144, 160, k=3, s=2, p=1),
            _ResLnBlock2D(160, 160),
        )
        # Strictly mirror-symmetric pos_x16 (0.5*(p + flip(p))) preserves exact horizontal flip-TTA equivariance!
        self.pos_x16 = nn.Parameter(torch.zeros(1, 80, 160))
        self.pos_y16 = nn.Parameter(torch.zeros(1, 32, 160))
        nn.init.trunc_normal_(self.pos_x16, std=0.02)
        nn.init.trunc_normal_(self.pos_y16, std=0.02)
        self.h_tf1 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.v_tf1 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.h_tf2 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.v_tf2 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.h_tf3 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)
        self.v_tf3 = _TransformerBlock1D(160, num_heads=4, mlp_ratio=2.0)

        self.has_grid_head = nn.Sequential(
            nn.Linear(160, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

        # Decode back to s8 (64 x 160) with direct X quadrature skip highway
        self.up_s8 = nn.Sequential(
            _ConvLnSiLU(160 + 144 + 40, 128, k=3, s=1, p=1),
            _ResLnBlock2D(128, 128),
        )

        # Dedicated FULL-2D (64 x 160) dx branch with direct [d8, q_x, px1, px2, pdiv] highway (304 ch)
        # NO 1D col_proj Legendre bottleneck -> preserves sharp 2D diagonal sheet-fed roller steps!
        self.dx_branch = nn.Sequential(
            _ConvLnSiLUAniso(128 + 40 + 48 + 56 + 32, 96, k=(5, 3), p=(2, 1)),
            _ResLnBlock2D(96, 96),
        )
        self.dx_coarse_head = nn.Conv2d(96, nx2, kernel_size=1)
        self.dx_fine_head = nn.Conv2d(96, nx1, kernel_size=1)
        self.dx_res_head = nn.Conv2d(96, 1, kernel_size=3, padding=1)

        # Dedicated lightweight FULL-2D (64 x 160) dy branch (supervised strictly by L_synth + L_equiv, never L_wfdb!)
        self.dy_branch = nn.Sequential(
            _ConvLnSiLUAniso(128 + 24 + 24, 64, k=(3, 5), p=(1, 2)),
            _ResLnBlock2D(64, 64),
        )
        self.dy_coarse_head = nn.Conv2d(64, ny2, kernel_size=1)
        self.dy_res_head = nn.Conv2d(64, 1, kernel_size=3, padding=1)

        # Balanced near-identity init (strong active gradients to both coarse & fine heads from Step 1!)
        for head, ctr in (
            (self.dx_coarse_head, self.rx2),
            (self.dx_fine_head, self.rx1),
            (self.dy_coarse_head, self.ry2),
        ):
            nn.init.normal_(head.weight, std=0.03)
            nn.init.zeros_(head.bias)
            head.bias.data[ctr] = 0.5
        for rhead in (self.dx_res_head, self.dy_res_head):
            nn.init.normal_(rhead.weight, std=0.005)
            nn.init.zeros_(rhead.bias)

    @staticmethod
    def _extract_fullres_ink_masked_grid(
        rgb_01: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract chrominance-aware dilated-ink-masked grid channels at FULL `512 x 1280` (`6.4 x 20.0 px/mm`)."""
        r = rgb_01[:, 0:1]
        g = rgb_01[:, 1:2]
        b = rgb_01[:, 2:3]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        # Separable isotropic ~1.6 mm physical background filter: (11,1) at 6.4 px/mm + (1,31) at 20.0 px/mm
        bg_l = F.avg_pool2d(F.avg_pool2d(lum, (11, 1), 1, (5, 0)), (1, 31), 1, (0, 15))
        dark = bg_l - lum

        chroma = rgb_01.amax(dim=1, keepdim=True) - rgb_01.amin(dim=1, keepdim=True)
        # Preserve medium/dark-gray monochrome 5-mm gridlines (rgb~125-185) while strictly masking dark black ECG traces!
        ink_thresh = torch.clamp(0.34 * bg_l, min=74.0 / 255.0)
        ink_raw = ((dark > ink_thresh) & (chroma < 0.14)).float()
        ink_dil = F.max_pool2d(ink_raw, kernel_size=(7, 11), stride=1, padding=(3, 5))
        not_border_pad = (rgb_01.amin(dim=1, keepdim=True) < 0.994).float()
        w_paper = (1.0 - ink_dil) * not_border_pad

        non_ink_dark = dark.clamp(-0.045, 0.22) * w_paper

        pink = r - 0.5 * (g + b)
        blue = b - 0.5 * (r + g)
        green = g - 0.5 * (r + b)
        bg_p = F.avg_pool2d(F.avg_pool2d(pink, (11, 1), 1, (5, 0)), (1, 31), 1, (0, 15))
        bg_b = F.avg_pool2d(F.avg_pool2d(blue, (11, 1), 1, (5, 0)), (1, 31), 1, (0, 15))
        bg_g = F.avg_pool2d(F.avg_pool2d(green, (11, 1), 1, (5, 0)), (1, 31), 1, (0, 15))
        pink_hp = (pink - bg_p).clamp(-0.06, 0.35) * w_paper
        blue_hp = (blue - bg_b).clamp(-0.06, 0.35) * w_paper
        green_hp = (green - bg_g).clamp(-0.06, 0.35) * w_paper

        grid4 = torch.cat(
            [non_ink_dark * 16.0, pink_hp * 8.0, blue_hp * 8.0, green_hp * 8.0],
            dim=1,
        )
        dot_sig = non_ink_dark * 16.0 + pink_hp * 8.0 + blue_hp * 6.0 + green_hp * 6.0
        dark_ink = (dark.clamp(0.0, 1.0) * (1.0 - (chroma * 3.0).clamp(0.0, 1.0))).clamp(0.0, 1.0)
        return grid4, dot_sig, w_paper, dark_ink

    @staticmethod
    def _quadrature_at_s8(
        sig: torch.Tensor,
        w_paper: torch.Tensor,
        ref_line: torch.Tensor,
        period_px: float,
        axis: int,
        win_hw_s8: tuple[int, int],
    ) -> torch.Tensor:
        """Exact full-res quadrature `(cos_norm, sin_norm, log_mag, phase_norm)` pooled to `(H/8, W/8)`.

        Recovers the reference carrier directly from `ref_line` so horizontal `torch.flip` is exact!
        """
        _, _, h, w = sig.shape
        device = sig.device
        if axis == 1:
            u = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, 1, w) + 0.5
            r1d = ref_line.mean(dim=2, keepdim=True)
            ang = (2.0 * math.pi / float(period_px)) * u
            c_base, s_base = torch.cos(ang), torch.sin(ang)
            c_r = (r1d * c_base).mean(dim=-1, keepdim=True)
            s_r = (r1d * s_base).mean(dim=-1, keepdim=True)
            n_r = torch.hypot(c_r, s_r).clamp_min(1e-6)
            c_r, s_r = c_r / n_r, s_r / n_r
            cos_ref = c_base * c_r + s_base * s_r
            sin_ref = s_base * c_r - c_base * s_r
        else:
            u = torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h, 1) + 0.5
            r1d = ref_line.mean(dim=3, keepdim=True)
            ang = (2.0 * math.pi / float(period_px)) * u
            c_base, s_base = torch.cos(ang), torch.sin(ang)
            c_r = (r1d * c_base).mean(dim=-2, keepdim=True)
            s_r = (r1d * s_base).mean(dim=-2, keepdim=True)
            n_r = torch.hypot(c_r, s_r).clamp_min(1e-6)
            c_r, s_r = c_r / n_r, s_r / n_r
            cos_ref = c_base * c_r + s_base * s_r
            sin_ref = s_base * c_r - c_base * s_r

        c_s8 = F.avg_pool2d(sig * cos_ref, kernel_size=8, stride=8)
        s_s8 = F.avg_pool2d(sig * sin_ref, kernel_size=8, stride=8)
        w_s8 = F.avg_pool2d(w_paper, kernel_size=8, stride=8)

        kh, kw = win_hw_s8
        ph, pw = kh // 2, kw // 2
        c_win = F.avg_pool2d(F.avg_pool2d(c_s8, (kh, 1), 1, (ph, 0)), (1, kw), 1, (0, pw))
        s_win = F.avg_pool2d(F.avg_pool2d(s_s8, (kh, 1), 1, (ph, 0)), (1, kw), 1, (0, pw))
        w_win = F.avg_pool2d(F.avg_pool2d(w_s8, (kh, 1), 1, (ph, 0)), (1, kw), 1, (0, pw)).clamp_min(0.05)

        c_n = c_win / w_win
        s_n = s_win / w_win
        mag = torch.hypot(c_n, s_n)
        # Period-scaled noise floor (identical physical scale invariance to Cycle 11!)
        base_px = 20.0 if axis == 1 else 6.4
        eps = 0.025 * (base_px / float(period_px))
        inv = 1.0 / (mag + eps)
        cos_norm = c_n * inv
        sin_norm = s_n * inv
        log_mag = torch.log1p(mag * (4.0 * float(period_px) / base_px)).clamp(0.0, 4.0) * 0.35
        phase_norm = torch.atan2(s_n, c_n + eps * 0.25) / math.pi
        return torch.cat([cos_norm, sin_norm, log_mag, phase_norm], dim=1)

    @staticmethod
    def _vernier_unwrap_safe(q1: torch.Tensor, q5: torch.Tensor) -> torch.Tensor:
        """Confidence-gated smooth 1-mm + 5-mm Vernier unwrap (never flips when 5-mm SNR is weak!)."""
        d1_mm = q1[:, 3:4] * 0.5
        d5_mm = q5[:, 3:4] * 2.5
        snr1 = q1[:, 2:3]
        snr5 = q5[:, 2:3]
        diff = d5_mm - d1_mm
        k_soft = diff - torch.sin(2.0 * math.pi * diff) / (2.0 * math.pi)
        v_mm = (d1_mm + k_soft).clamp(-2.5, 2.5) / 2.5
        c1 = ((snr1 - 0.15) / 0.55).clamp(0.0, 1.0)
        c5 = ((snr5 - 0.25) / 0.65).clamp(0.0, 1.0)
        conf = c1 * c5
        return torch.cat([v_mm * conf, conf], dim=1)

    def _encode_stems_and_ncc(
        self,
        g_in: torch.Tensor,
        k_in: torch.Tensor,
        grid4_s4: torch.Tensor,
        ref5_x_s4: torch.Tensor,
        ref5_y_s4: torch.Tensor,
        dark_s4: torch.Tensor,
        rdiv_s4: torch.Tensor,
        has_grid_s8: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g_s4 = self.g_s24(g_in)  # (B, 36, 128, 320)
        g8 = self.g_s8(g_s4)     # (B, 48, 64, 160)

        k_s4 = self.k_s24(k_in)  # (B, 28, 128, 320)
        k8 = self.k_s8(k_s4)     # (B, 32, 64, 160)

        zsc = WaveParseDualCostVolAlignerV7._spatial_zscore
        ncc_x = WaveParsePageGridRefinerV1._ncc_1d_x
        ncc_y = WaveParsePageGridRefinerV1._ncc_1d_y
        div_x = WaveParsePageGridRefinerV1._aperiodic_div_ncc_x

        # Vol B: narrow sub-box 5-mm X NCC at 5.0 px/mm (win = 3.1 mm Y x 2.6 mm X -> never smears bipolar pinches!)
        gx2 = zsc(torch.cat([grid4_s4, self.grid_x2_head(g_s4).float()], dim=1))
        cx2 = ncc_x(zsc(ref5_x_s4.mean(dim=2, keepdim=True)), gx2, self.rx2, win_hw=(5, 13), out_stride=(2, 2)) * has_grid_s8

        # Vol D: compact 5-mm Y NCC at 1.6 px/mm Y
        cy2 = ncc_y(zsc(ref5_y_s4.mean(dim=3, keepdim=True)), zsc(grid4_s4), self.ry2, win_hw=(9, 17), out_stride=(2, 2)) * has_grid_s8

        # Vol C: aperiodic Black-K divider X NCC at 5.0 px/mm
        kd2 = torch.cat([dark_s4, self.div_x2_head(k_s4).float()], dim=1)
        cdiv2 = div_x(rdiv_s4, kd2, self.rx_div, win_hw=(7, 7), out_stride=(2, 2))
        return g8, k8, cx2, cy2, cdiv2

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h_in, w_in = x.shape
        px_x = float(w_in) / self.span_x_mm  # 20.0 px/mm
        px_y = float(h_in) / self.span_y_mm  # 6.4 px/mm

        with torch.no_grad():
            rgb = x[:, :3].float()
            ref5_x = x[:, 3:4].float()
            ref5_y = x[:, 4:5].float()
            ref1_x = x[:, 5:6].float()
            ref1_y = x[:, 6:7].float()
            has_grid_in = x[:, 7:8].float()
            ref_div = x[:, 8:9].float()

            grid4, dot_sig, w_paper, dark_ink = self._extract_fullres_ink_masked_grid(rgb)
            has_grid_s8 = (F.avg_pool2d(has_grid_in, kernel_size=8, stride=8) > 0.5).float()
            tgt_hw = (h_in // 8, w_in // 8)

            # Multi-scale full-res 20.0 px/mm X & 6.4 px/mm Y quadrature pooled to s8 (64 x 160)
            q1x_sharp = self._quadrature_at_s8(dot_sig, w_paper, ref1_x, 1.0 * px_x, axis=1, win_hw_s8=(5, 5))
            q1x_lum = self._quadrature_at_s8(grid4[:, 0:1], w_paper, ref1_x, 1.0 * px_x, axis=1, win_hw_s8=(5, 5))
            q1x_pink = self._quadrature_at_s8(grid4[:, 1:2], w_paper, ref1_x, 1.0 * px_x, axis=1, win_hw_s8=(5, 5))
            q1x_med = self._quadrature_at_s8(dot_sig, w_paper, ref1_x, 1.0 * px_x, axis=1, win_hw_s8=(9, 9))
            q5x_narrow = self._quadrature_at_s8(dot_sig, w_paper, ref5_x, 5.0 * px_x, axis=1, win_hw_s8=(9, 13))
            q5x_wide = self._quadrature_at_s8(dot_sig, w_paper, ref5_x, 5.0 * px_x, axis=1, win_hw_s8=(15, 25))
            vn_x_sharp = self._vernier_unwrap_safe(q1x_sharp, q5x_wide)
            vn_x_med = self._vernier_unwrap_safe(q1x_med, q5x_wide)
            vn_x_lum = self._vernier_unwrap_safe(q1x_lum, q5x_wide)
            quad_x = torch.cat(
                [q1x_sharp, q1x_lum, q1x_pink, q1x_med, q5x_narrow, q5x_wide, vn_x_sharp, vn_x_med, vn_x_lum],
                dim=1,
            ) * has_grid_s8

            q1y_sharp = self._quadrature_at_s8(dot_sig, w_paper, ref1_y, 1.0 * px_y, axis=0, win_hw_s8=(5, 9))
            q5y_narrow = self._quadrature_at_s8(dot_sig, w_paper, ref5_y, 5.0 * px_y, axis=0, win_hw_s8=(9, 17))
            q5y_wide = self._quadrature_at_s8(dot_sig, w_paper, ref5_y, 5.0 * px_y, axis=0, win_hw_s8=(15, 31))
            vn_y = self._vernier_unwrap_safe(q1y_sharp, q5y_wide)
            quad_y = torch.cat([q1y_sharp, q5y_narrow, q5y_wide, vn_y], dim=1) * has_grid_s8

            # Vol A: Ultra-fine FULL 20.0 px/mm 1-mm X Windowed-NCC (0.05 mm/bin = 1.00 sample/bin!)
            zsc = WaveParseDualCostVolAlignerV7._spatial_zscore
            ncc_x = WaveParsePageGridRefinerV1._ncc_1d_x
            f1_tri = torch.cat([dot_sig, grid4[:, 0:1], grid4[:, 1:2]], dim=1)
            f1_in = F.avg_pool2d(f1_tri, kernel_size=(4, 1), stride=(4, 1))
            r1x_in = F.avg_pool2d(ref1_x, kernel_size=(4, 1), stride=(4, 1))
            cx1 = ncc_x(zsc(r1x_in.mean(dim=2, keepdim=True)), zsc(f1_in), self.rx1, win_hw=(5, 41), out_stride=(2, 8))
            if cx1.shape[-2:] != tgt_hw:
                cx1 = F.interpolate(cx1, size=tgt_hw, mode="bilinear", align_corners=False)
            cx1 = cx1 * has_grid_s8

            # Downsample clean targets to (128, 320) = (1.6 px/mm Y x 5.0 px/mm X) for Vol B/C/D
            grid4_s4 = F.avg_pool2d(grid4, kernel_size=(4, 4), stride=(4, 4))
            ref5_x_s4 = F.avg_pool2d(ref5_x, kernel_size=(4, 4), stride=(4, 4))
            ref5_y_s4 = F.avg_pool2d(ref5_y, kernel_size=(4, 4), stride=(4, 4))
            dark_s4 = F.avg_pool2d(dark_ink, kernel_size=(4, 4), stride=(4, 4))
            rdiv_s4 = F.avg_pool2d(ref_div, kernel_size=(4, 4), stride=(4, 4))

        g_in = torch.cat([grid4, w_paper], dim=1).to(x.dtype)
        k_in = torch.cat([dark_ink, ref_div], dim=1).to(x.dtype)
        use_ckpt = self.training and torch.is_grad_enabled()
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint as _ckpt
            g8, k8, cx2, cy2, cdiv2 = _ckpt(
                self._encode_stems_and_ncc,
                g_in, k_in, grid4_s4, ref5_x_s4, ref5_y_s4, dark_s4, rdiv_s4, has_grid_s8,
                use_reentrant=False,
            )
        else:
            g8, k8, cx2, cy2, cdiv2 = self._encode_stems_and_ncc(
                g_in, k_in, grid4_s4, ref5_x_s4, ref5_y_s4, dark_s4, rdiv_s4, has_grid_s8
            )

        dt = x.dtype
        q_x = self.proj_quad_x(quad_x.to(dt))
        q_y = self.proj_quad_y(quad_y.to(dt))
        px1 = self.proj_x1(cx1.to(dt))
        px2 = self.proj_x2(cx2.to(dt))
        pdiv = self.proj_div(cdiv2.to(dt))
        py2 = self.proj_y2(cy2.to(dt))

        f8 = self.fuse_s8_pre(torch.cat([q_x, q_y, px1, px2, pdiv, py2, g8, k8], dim=1))
        f16 = self.down_s16(f8)
        _, c16, h16, w16 = f16.shape
        px16_sym = 0.5 * (self.pos_x16 + torch.flip(self.pos_x16, dims=[1]))
        px16 = WaveParsePageGridRefinerV1._interp_1d_pos(px16_sym, w16).to(f16.dtype)
        py16 = WaveParsePageGridRefinerV1._interp_1d_pos(self.pos_y16, h16).to(f16.dtype)
        for h_tf, v_tf in ((self.h_tf1, self.v_tf1), (self.h_tf2, self.v_tf2), (self.h_tf3, self.v_tf3)):
            th = h_tf(f16.permute(0, 2, 3, 1).reshape(b * h16, w16, c16) + px16)
            f16 = th.reshape(b, h16, w16, c16).permute(0, 3, 1, 2).contiguous()
            tv = v_tf(f16.permute(0, 3, 2, 1).reshape(b * w16, h16, c16) + py16)
            f16 = tv.reshape(b, w16, h16, c16).permute(0, 3, 2, 1).contiguous()

        has_grid_logit = self.has_grid_head(f16.float().mean(dim=(2, 3))).squeeze(-1)

        d8 = self.up_s8(
            torch.cat([F.interpolate(f16, size=f8.shape[-2:], mode="bilinear", align_corners=False), f8, q_x], dim=1)
        )

        # Full-2D (64 x 160) additive coarse-to-fine dx head (NO 1D Legendre bottleneck!)
        kx2 = torch.arange(-self.rx2, self.rx2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        kx1 = torch.arange(-self.rx1, self.rx1 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)
        ky2 = torch.arange(-self.ry2, self.ry2 + 1, device=x.device, dtype=torch.float32).view(1, -1, 1, 1)

        # Allow Black-K dividers to refine x even on gridless sheets (identical to V7b divider safety!)
        has_div_any = (F.avg_pool2d(ref_div, kernel_size=8, stride=8).amax(dim=(2, 3), keepdim=True) > 0.05).float()
        active_x_gate = torch.maximum(has_grid_s8, has_div_any)

        fx = self.dx_branch(torch.cat([d8, q_x, px1, px2, pdiv], dim=1))
        dx_coarse = ((F.softmax(self.dx_coarse_head(fx).float(), dim=1) * kx2).sum(dim=1, keepdim=True) / (px_x * 0.25)) * active_x_gate
        dx_fine = (F.softmax(self.dx_fine_head(fx).float(), dim=1) * kx1).sum(dim=1, keepdim=True) / px_x
        dx_mm = (dx_coarse + 0.65 * dx_fine + 0.12 * torch.tanh(self.dx_res_head(fx).float())).clamp(-self.max_dx_mm, self.max_dx_mm) * active_x_gate

        fy = self.dy_branch(torch.cat([d8, q_y, py2], dim=1))
        dy_coarse = ((F.softmax(self.dy_coarse_head(fy).float(), dim=1) * ky2).sum(dim=1, keepdim=True) / (px_y * 0.25)) * has_grid_s8
        dy_mm = (dy_coarse + 0.25 * torch.tanh(self.dy_res_head(fy).float())).clamp(-self.max_dy_mm, self.max_dy_mm) * has_grid_s8

        flow_mm = torch.cat([dx_mm, dy_mm], dim=1)
        return {
            "flow_mm": flow_mm,
            "dx_coarse_mm": dx_coarse,
            "dy_coarse_mm": dy_coarse,
            "dx_mm": dx_mm,
            "dy_mm": dy_mm,
            "has_grid_logit": has_grid_logit,
        }


# ======================================================================================
# Cycle 16: WaveParseGridFormerV6 — 0%-D0 MIT-Safe 800x1600 (20.0 px/mm = 1.000 samp/px)
# Dual-Pass Coarse-Legendre+Black-K -> Unwrapped 1-mm Local Grid-Locked Decoder (0 BN)
# ======================================================================================

GRIDFORMER_V6_CROP_H = 800       # 80.0 mm @ 10.0 px/mm (10.0 uV/px, +-4.00 mV, exact 16 x 5-mm boxes!)
GRIDFORMER_V6_CROP_W = 1600      # 80.0 mm @ 20.0 px/mm (1250 px active = 62.5 mm + 17.5 mm snap margin, exact 16 x 5-mm boxes!)
GRIDFORMER_V6_ACTIVE_W = 1250    # 62.5 mm @ 20.0 px/mm (exact 1.000 sample/px at 500 Hz, 25 mm/s!)
GRIDFORMER_V6_SPAN_X_MM = 80.0
GRIDFORMER_V6_SPAN_Y_MM = 80.0
GRIDFORMER_V6_PX_PER_MM_X = 20.0
GRIDFORMER_V6_PX_PER_MM_Y = 10.0


def _odd_pool_k(k: int, max_dim: int) -> int:
    """Return `k` unchanged on full-res crops, clamping to largest odd `<= max_dim` only on tiny unit-test tensors."""
    if k <= max_dim:
        return int(k)
    m = max(1, int(max_dim))
    return m if (m % 2 == 1) else max(1, m - 1)


def _fixed_black_k_2ch(rgb: torch.Tensor) -> torch.Tensor:
    """2 deterministic achromatic Black-K channels: [black_od, vertical_bar_black_od] (100% flip-symmetric)."""
    r, g, b = rgb[:, 0:1].float(), rgb[:, 1:2].float(), rgb[:, 2:3].float()
    max_c = torch.maximum(torch.maximum(r, g), b)
    min_c = torch.minimum(torch.minimum(r, g), b)
    chroma = max_c - min_c
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    h, w = lum.shape[-2:]
    ky = _odd_pool_k(25, h)
    kx = _odd_pool_k(25, w)
    bg_l = F.avg_pool2d(
        F.avg_pool2d(lum, (ky, 1), stride=1, padding=(ky // 2, 0)),
        (1, kx),
        stride=1,
        padding=(0, kx // 2),
    )
    black_od = F.relu(bg_l - lum) * torch.exp(-5.0 * chroma)
    kv = _odd_pool_k(15, h)
    v_bar = F.avg_pool2d(black_od, kernel_size=(kv, 1), stride=1, padding=(kv // 2, 0))
    return torch.cat([black_od, v_bar], dim=1)


def _sym_box_ncc_1d_x(
    ref_x_1d: torch.Tensor,
    g_x: torch.Tensor,
    radius: int,
    pool_hw: tuple[int, int],
    smooth_hw: tuple[int, int],
) -> torch.Tensor:
    """Exact flip-symmetric separable 1D-X windowed correlation `ref_x(x) * g_x(y, x + d)`.

    Performs exact non-overlapping box integration (`kernel=stride=pool_hw`) BEFORE stride-1 odd smoothing
    so horizontal reflection maps lag `+d` to `-d` without stride-parity pixel shift.
    """
    ph_b, pw_b = pool_hw
    g_y = F.avg_pool2d(g_x, kernel_size=(ph_b, 1), stride=(ph_b, 1)) if ph_b > 1 else g_x
    w = g_y.shape[-1]
    pad = F.pad(g_y, (radius, radius, 0, 0), mode="replicate")
    vols = []
    for k in range(2 * radius + 1):
        prod = ref_x_1d * pad[:, :, :, k : k + w]
        if pw_b > 1:
            prod = F.avg_pool2d(prod, kernel_size=(1, pw_b), stride=(1, pw_b))
        vols.append(prod)
    out = torch.cat(vols, dim=1)
    sy, sx = _odd_pool_k(smooth_hw[0], out.shape[-2]), _odd_pool_k(smooth_hw[1], out.shape[-1])
    if sy > 1 or sx > 1:
        out = F.avg_pool2d(out, kernel_size=(sy, sx), stride=1, padding=(sy // 2, sx // 2))
    return out


def _sym_box_ncc_1d_y(
    ref_y_1d: torch.Tensor,
    g_y: torch.Tensor,
    radius: int,
    pool_hw: tuple[int, int],
    smooth_hw: tuple[int, int],
) -> torch.Tensor:
    """Exact flip-symmetric separable 1D-Y windowed correlation `ref_y(y) * g_y(y + d, x)`."""
    ph_b, pw_b = pool_hw
    g_x = F.avg_pool2d(g_y, kernel_size=(1, pw_b), stride=(1, pw_b)) if pw_b > 1 else g_y
    h = g_x.shape[-2]
    pad = F.pad(g_x, (0, 0, radius, radius), mode="replicate")
    vols = []
    for m in range(2 * radius + 1):
        prod = ref_y_1d * pad[:, :, m : m + h, :]
        if ph_b > 1:
            prod = F.avg_pool2d(prod, kernel_size=(ph_b, 1), stride=(ph_b, 1))
        vols.append(prod)
    out = torch.cat(vols, dim=1)
    sy, sx = _odd_pool_k(smooth_hw[0], out.shape[-2]), _odd_pool_k(smooth_hw[1], out.shape[-1])
    if sy > 1 or sx > 1:
        out = F.avg_pool2d(out, kernel_size=(sy, sx), stride=1, padding=(sy // 2, sx // 2))
    return out


def _sym_div_ncc_1d_x(
    ref_div: torch.Tensor,
    k_feat: torch.Tensor,
    radius: int,
    pool_hw: tuple[int, int],
    smooth_hw: tuple[int, int],
) -> torch.Tensor:
    """Exact flip-symmetric aperiodic Black-K column-divider correlation against canonical `ref_div`."""
    kf = k_feat.float()
    rms = torch.sqrt((kf * kf).mean(dim=(2, 3), keepdim=True).clamp_min(1e-5))
    kn = kf / rms
    y_env = ref_div.float().amax(dim=3, keepdim=True)
    x_prof = ref_div.float().amax(dim=2, keepdim=True)
    return _sym_box_ncc_1d_x(x_prof, kn * y_env, radius, pool_hw, smooth_hw)


def _extract_quad_v6_s4(
    rgb: torch.Tensor,
    has_grid: torch.Tensor,
    span_x_mm: float,
    span_y_mm: float,
    *,
    mode: str = "pass2",
) -> torch.Tensor:
    """High-bandwidth, flip-symmetric chrominance-aware non-ink-luminance quadrature at stride 4 (`0.20 mm/col` @ W=1600).

    Sign convention: dark gridline shifted to `x_can + dx_mm` yields `phase = +dx_mm / (P/2) in [-1, 1]`.
    `pass1`: 12-ch coarse/mid 1-mm + 5-mm quadrature before coarse warp.
    `pass2`: 15-ch ultra-sharp unwrapped 1-mm + 5-mm quadrature (`1.0 mm` ultra-narrow, `1.8 mm` sharp,
             `26.0 x 1.4 mm` tall-QRS-immune X + clean paper fraction `w_clean_s4`) computed on coarsely aligned RGB!
    """
    _, _, h, w = rgb.shape
    dev = rgb.device
    rgb_f = rgb.float()
    r, g, bl = rgb_f[:, 0:1], rgb_f[:, 1:2], rgb_f[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * bl
    chroma = torch.maximum(torch.maximum(r, g), bl) - torch.minimum(torch.minimum(r, g), bl)
    k_bg = _odd_pool_k(33, min(h, w))
    bg = F.avg_pool2d(lum, kernel_size=k_bg, stride=1, padding=k_bg // 2)
    dark = (bg - lum).clamp_min(0.0)
    # 0.34*bg threshold preserves dark-gray monochrome 5-mm grids while cleanly masking black ECG traces
    ink_raw = ((dark > torch.maximum(0.34 * bg, torch.full_like(bg, 46.0 / 255.0))) & (chroma < 0.14)).float()
    ky_d, kx_d = _odd_pool_k(7, h), _odd_pool_k(11, w)
    ink_dil = F.max_pool2d(ink_raw, kernel_size=(ky_d, kx_d), stride=1, padding=(ky_d // 2, kx_d // 2))
    w_clean = (1.0 - ink_dil).clamp(0.0, 1.0)
    # Luminance + pink/red chroma boost (handles both faint GE pink dots and monochrome thermal grids!)
    grid_sig = (dark + 0.85 * (r - 0.5 * (g + bl)).clamp_min(0.0)) * w_clean
    eps = 1e-4

    x_mm = ((torch.arange(w, device=dev, dtype=torch.float32) + 0.5) * (float(span_x_mm) / float(w))).view(1, 1, 1, w)
    y_mm = ((torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * (float(span_y_mm) / float(h))).view(1, 1, h, 1)
    w4 = F.avg_pool2d(w_clean, kernel_size=4, stride=4)
    s4 = F.avg_pool2d(grid_sig, kernel_size=4, stride=4)
    h4, w4_dim = w4.shape[-2:]

    def _axis_quad(coord: torch.Tensor, period_mm: float, win_s4: tuple[int, int], conf_half: float) -> tuple[torch.Tensor, torch.Tensor]:
        ky = _odd_pool_k(win_s4[0], h4)
        kx = _odd_pool_k(win_s4[1], w4_dim)
        py, px = ky // 2, kx // 2
        ang = (2.0 * math.pi / float(period_mm)) * coord
        c_ref = torch.cos(ang)
        s_ref = torch.sin(ang)
        sc4 = F.avg_pool2d(grid_sig * c_ref, kernel_size=4, stride=4)
        ss4 = F.avg_pool2d(grid_sig * s_ref, kernel_size=4, stride=4)
        wc4 = F.avg_pool2d(w_clean * c_ref, kernel_size=4, stride=4)
        ws4 = F.avg_pool2d(w_clean * s_ref, kernel_size=4, stride=4)
        w_sum = F.avg_pool2d(w4, kernel_size=(ky, kx), stride=1, padding=(py, px)).clamp_min(eps)
        s_mean = F.avg_pool2d(s4, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum
        re = F.avg_pool2d(sc4, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum - s_mean * (
            F.avg_pool2d(wc4, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum
        )
        im = F.avg_pool2d(ss4, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum - s_mean * (
            F.avg_pool2d(ws4, kernel_size=(ky, kx), stride=1, padding=(py, px)) / w_sum
        )
        mag = torch.sqrt((re * re + im * im).clamp_min(1e-10))
        conf = (mag / (mag + float(conf_half))).clamp(0.0, 1.0) * (w_sum / (w_sum + 0.08)).clamp(0.0, 1.0)
        phase = (torch.atan2(im, re + 1e-8) / math.pi) * conf
        return phase, conf

    if mode == "pass1":
        q5x_m, a5x_m = _axis_quad(x_mm, 5.0, (17, 25), conf_half=0.006)
        q5x_t, a5x_t = _axis_quad(x_mm, 5.0, (65, 25), conf_half=0.0025)
        q1x_t, a1x_t = _axis_quad(x_mm, 1.0, (65, 9), conf_half=0.0025)
        q5y_m, a5y_m = _axis_quad(y_mm, 5.0, (13, 25), conf_half=0.006)
        q5y_w, a5y_w = _axis_quad(y_mm, 5.0, (17, 41), conf_half=0.003)
        q1y_m, a1y_m = _axis_quad(y_mm, 1.0, (9, 25), conf_half=0.006)
        chans = [q5x_m, q5x_t, q1x_t, q5y_m, q5y_w, q1y_m, a5x_m, a5x_t, a1x_t, a5y_m, a5y_w, a1y_m]
    else:
        # Unwrapped Pass-2: razor-sharp horizontal X kernels (1.0 mm, 1.8 mm, and 26.0 x 1.4 mm tall-QRS-immune!)
        q1x_u, a1x_u = _axis_quad(x_mm, 1.0, (9, 5), conf_half=0.010)
        q1x_s, a1x_s = _axis_quad(x_mm, 1.0, (21, 9), conf_half=0.006)
        q1x_t, a1x_t = _axis_quad(x_mm, 1.0, (65, 7), conf_half=0.0025)
        q5x_t, a5x_t = _axis_quad(x_mm, 5.0, (65, 13), conf_half=0.0025)
        q1y_s, a1y_s = _axis_quad(y_mm, 1.0, (9, 15), conf_half=0.007)
        q1y_t, a1y_t = _axis_quad(y_mm, 1.0, (13, 31), conf_half=0.003)
        q5y_w, a5y_w = _axis_quad(y_mm, 5.0, (13, 31), conf_half=0.003)
        chans = [
            q1x_u, q1x_s, q1x_t, q5x_t, q1y_s, q1y_t, q5y_w,
            a1x_u, a1x_s, a1x_t, a5x_t, a1y_s, a1y_t, a5y_w,
            w4,
        ]
    out = torch.cat(chans, dim=1)
    return (out * has_grid.float()).to(rgb.dtype)


class GridShiftTokenizerV6(nn.Module):
    """High-bandwidth, flip-symmetric multi-scale Grid + Aperiodic Black-K Divider NCC tokenizer (zero dilation!).

    Fixes Cycle 15 `GridShiftTokenizer`'s two defects:
      1. Eliminates the dilated `k=5 (d=1,2,4)` (`±7.5 mm` RF) horizontal low-pass stack so sharp knees survive.
      2. Adds V7b-style aperiodic Black-K column-divider NCC (`±1.60 mm` @ `5 px/mm` & `±0.60 mm` @ `10 px/mm`)
         to kill `±5 mm` box ambiguity and sample-0 divider bleed.
    Strictly zero-gated when `has_grid == 0`.
    """

    def __init__(self, rx_c: int = 8, rx_m: int = 6, rx_f5: int = 6, rx_f1: int = 5, ry_c: int = 6) -> None:
        super().__init__()
        self.rx_c = int(rx_c)
        self.rx_m = int(rx_m)
        self.rx_f5 = int(rx_f5)
        self.rx_f1 = int(rx_f1)
        self.ry_c = int(ry_c)
        grid_ch = 4 * ((2 * self.rx_c + 1) + (2 * self.rx_m + 1) + (2 * self.rx_f5 + 1) + (2 * self.rx_f1 + 1) + (2 * self.ry_c + 1))
        div_ch = 2 * ((2 * self.rx_c + 1) + (2 * self.rx_m + 1))
        self.fuse = nn.Sequential(
            _ConvGnSiLU(grid_ch + div_ch, 96, k=1, s=1, p=0, groups=8),
            _ConvGnSiLU(96, 96, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(96, 96, k=3, s=1, p=1, groups=8),
        )
        self.div_proj = nn.Sequential(
            _ConvGnSiLU(div_ch, 24, k=1, s=1, p=0, groups=8),
            _ConvGnSiLU(24, 24, k=3, s=1, p=1, groups=8),
        )
        self.to_s16 = _ConvGnSiLU(96, 96, k=3, s=2, p=1, groups=8)
        self.to_s8 = nn.Conv2d(96, 64, kernel_size=1, bias=False)
        self.to_s4 = nn.Conv2d(96, 48, kernel_size=1, bias=False)

    @torch.no_grad()
    def compute_raw_ncc(
        self,
        rgb: torch.Tensor,
        ref5: torch.Tensor,
        ref1: torch.Tensor,
        ref_div: torch.Tensor,
        *,
        has_dividers: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute zero-parameter multi-scale Grid + Black-K divider NCC tensors `(raw, div_raw, has_grid)`."""
        b, _, h, w = rgb.shape
        has_grid = (ref5.abs().amax(dim=(1, 2, 3), keepdim=True) > 0.05).float()
        zsc = InDecoderGridNCCWarp._spatial_zscore

        # 1) Fine 20 px/mm X (H/2 x W -> s8 = H/8 x W/8)
        rgb_x1 = F.avg_pool2d(rgb, kernel_size=(2, 1), stride=(2, 1))
        r5_x1 = F.avg_pool2d(ref5.float(), kernel_size=(2, 1), stride=(2, 1))
        r1_x1 = F.avg_pool2d(ref1.float(), kernel_size=(2, 1), stride=(2, 1))
        g_x1 = InDecoderGridNCCWarp._fixed_grid_channels(rgb_x1)
        gx1_z = zsc(g_x1)
        cx5_f = _sym_box_ncc_1d_x(zsc(r5_x1.mean(dim=2, keepdim=True)), gx1_z, self.rx_f5, (4, 8), (5, 5))
        cx1_f = _sym_box_ncc_1d_x(zsc(r1_x1.mean(dim=2, keepdim=True)), gx1_z, self.rx_f1, (4, 8), (5, 3))
        tgt_hw = (h // 8, w // 8)

        # 2) Mid 10 px/mm X (H/4 x W/2 -> s8)
        g_x2 = F.avg_pool2d(g_x1, kernel_size=2, stride=2)
        r5_x2 = F.avg_pool2d(r5_x1, kernel_size=2, stride=2)
        cx5_m = _sym_box_ncc_1d_x(zsc(r5_x2.mean(dim=2, keepdim=True)), zsc(g_x2), self.rx_m, (2, 4), (5, 5))

        # 3) Coarse 5 px/mm X (H/8 x W/4 -> s8, +-1.60 mm capture!)
        g_x4 = F.avg_pool2d(g_x2, kernel_size=2, stride=2)
        r5_x4 = F.avg_pool2d(r5_x2, kernel_size=2, stride=2)
        cx5_c = _sym_box_ncc_1d_x(zsc(r5_x4.mean(dim=2, keepdim=True)), zsc(g_x4), self.rx_c, (1, 2), (5, 7))

        # 4) Ink-inpainted 5 px/mm Y (H/2 x W/4 -> s8, +-1.20 mm vertical bow!)
        rgb_y = F.avg_pool2d(rgb, kernel_size=(2, 4), stride=(2, 4))
        r5_y = F.avg_pool2d(ref5.float(), kernel_size=(2, 4), stride=(2, 4))
        gy_clean = InDecoderGridNCCWarp._ink_inpainted_grid_channels(rgb_y)
        cy5_c = _sym_box_ncc_1d_y(zsc(r5_y.mean(dim=3, keepdim=True)), zsc(gy_clean), self.ry_c, (4, 2), (7, 9))

        def _fit(t: torch.Tensor) -> torch.Tensor:
            return t if t.shape[-2:] == tgt_hw else F.interpolate(t, size=tgt_hw, mode="bilinear", align_corners=False)

        # 5) Aperiodic Black-K vertical column-divider NCC (bit-exact zeros when crop has no dividers)
        if has_dividers is False:
            div_ch = 2 * ((2 * self.rx_c + 1) + (2 * self.rx_m + 1))
            div_raw = torch.zeros((b, div_ch, tgt_hw[0], tgt_hw[1]), device=rgb.device, dtype=torch.float32)
        else:
            k_full = _fixed_black_k_2ch(rgb)
            k_x2 = F.avg_pool2d(k_full, kernel_size=(4, 2), stride=(4, 2))
            rd_x2 = F.avg_pool2d(ref_div.float(), kernel_size=(4, 2), stride=(4, 2))
            cdiv_m = _sym_div_ncc_1d_x(rd_x2, k_x2, self.rx_m, (2, 4), (5, 3))
            k_x4 = F.avg_pool2d(k_x2, kernel_size=2, stride=2)
            rd_x4 = F.avg_pool2d(rd_x2, kernel_size=2, stride=2)
            cdiv_c = _sym_div_ncc_1d_x(rd_x4, k_x4, self.rx_c, (1, 2), (5, 3))
            div_raw = torch.cat([_fit(cdiv_c), _fit(cdiv_m)], dim=1) * has_grid

        raw = torch.cat([_fit(cx5_c), _fit(cx5_m), _fit(cx5_f), _fit(cx1_f), _fit(cy5_c), div_raw], dim=1) * has_grid
        return raw, div_raw, has_grid

    def forward(
        self,
        rgb: torch.Tensor,
        ref5: torch.Tensor,
        ref1: torch.Tensor,
        ref_div: torch.Tensor,
        *,
        precomputed_ncc: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        has_dividers: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, h, w = rgb.shape
        if precomputed_ncc is not None:
            raw, div_raw, has_grid = precomputed_ncc
            raw = raw.to(device=rgb.device)
            div_raw = div_raw.to(device=rgb.device)
            has_grid = has_grid.to(device=rgb.device, dtype=torch.float32)
        else:
            raw, div_raw, has_grid = self.compute_raw_ncc(rgb, ref5, ref1, ref_div, has_dividers=has_dividers)

        hg_d = has_grid.to(rgb.dtype)
        gc = self.fuse(raw.to(rgb.dtype)) * hg_d
        div_s8 = self.div_proj(div_raw.to(rgb.dtype)) * hg_d

        gc_s16 = self.to_s16(gc)
        if gc_s16.shape[-2:] != (h // 16, w // 16):
            gc_s16 = F.interpolate(gc_s16, size=(h // 16, w // 16), mode="bilinear", align_corners=False)
        gc_s16 = gc_s16 * hg_d
        gc_s8 = self.to_s8(gc) * hg_d
        gc_s4 = self.to_s4(F.interpolate(gc, size=(h // 4, w // 4), mode="bilinear", align_corners=False)) * hg_d
        div_s4 = F.interpolate(div_s8, size=(h // 4, w // 4), mode="bilinear", align_corners=False) * hg_d
        return gc_s16, gc_s8, gc_s4, div_s4, has_grid


class DualPassGridShift2D(nn.Module):
    """2-Pass Coarse-Legendre+Divider -> Unwrapped Local 1-mm Residual Differentiable Transport (0 BN, 100% MIT).

    Pass 1 (Coarse):
      - Pools vertical context onto 3 orthogonal Legendre modes `[1, y_norm, 0.5*(3*y_norm^2 - 1)]`, propagates
        aperiodic Black-K divider anchors horizontally via a 1D column Transformer, and outputs smooth
        `dx_coarse_mm` (`±max_coarse_dx_mm`, default `±1.65 mm`) + 1D vertical bow `dy_coarse_mm` (`±1.00 mm`).
    Pass 2 (Unwrapped High-Bandwidth Local 1-mm):
      - Warps raw RGB by `(dx_coarse.detach(), dy_coarse.detach())` into the linear unwrapped `|res| < 0.50 mm`
        basin of the 1.0-mm dot lattice, extracts razor-sharp `1.0 mm`, `1.8 mm`, and `26.0 x 1.4 mm`
        tall-QRS-immune quadrature + fine `20 px/mm` divider NCC (`±0.20 mm`), and predicts crisp
        `dx_fine_mm` (`±0.45 mm`, strictly `k=3` zero-dilation!) + `dy_fine_mm` (`±0.25 mm`).
    Exact Pull-Back Group Composition:
      - `dx_total(x, y) = dx_fine(x, y) + dx_coarse(x + dx_fine, y + dy_fine)`
      - `dy_total(x)    = dy_fine(x)    + dy_coarse(x + mean_y(dx_fine))`
      - Warps `[f4_rgb, f2_fine, f1_fine]` ONCE (zero double-interpolation blur!).
    """

    def __init__(
        self,
        ctx_ch: int,
        span_x_mm: float = GRIDFORMER_V6_SPAN_X_MM,
        span_y_mm: float = GRIDFORMER_V6_SPAN_Y_MM,
        max_coarse_dx_mm: float = 1.65,
        max_fine_dx_mm: float = 0.45,
        max_dx_mm: float = 1.95,
        max_coarse_dy_mm: float = 1.00,
        max_fine_dy_mm: float = 0.25,
        max_dy_mm: float = 1.20,
        shift_init_std: float = 0.015,
        rx_div_fine: int = 4,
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

        # Pass 1: coarse Legendre + divider-anchor Transformer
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
        self.p1_col_tf = _TransformerBlock1D(p1_mid, num_heads=4, mlp_ratio=2.0)
        self.p1_col_out = nn.Sequential(
            nn.Conv1d(p1_mid, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 3, kernel_size=1),  # 3 vertical Legendre modes [c0, c1, c2]
        )
        nn.init.normal_(self.p1_col_out[-1].weight, std=float(shift_init_std))
        nn.init.zeros_(self.p1_col_out[-1].bias)

        self.p1_pred_y = nn.Sequential(
            nn.Conv1d(p1_mid, 48, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv1d(48, 32, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        nn.init.normal_(self.p1_pred_y[-1].weight, std=float(shift_init_std))
        nn.init.zeros_(self.p1_pred_y[-1].bias)

        # Pass 2: high-bandwidth unwrapped 1-mm local residual (strictly k=3 zero-dilation!)
        cdiv_f_ch = 2 * (2 * self.rx_div_fine + 1)
        p2_mid = 64
        self.p2_quad_proj = nn.Sequential(
            _ConvGnSiLU(15 + cdiv_f_ch, 48, k=1, s=1, p=0, groups=8),
            _ConvGnSiLU(48, p2_mid, k=3, s=1, p=1, groups=8),
            _ConvGnSiLU(p2_mid, p2_mid, k=3, s=1, p=1, groups=8),
        )
        self.p2_skip = nn.Conv2d(p1_mid, p2_mid, kernel_size=1, bias=False)
        self.p2_fuse = _ConvGnSiLU(p2_mid, p2_mid, k=3, s=1, p=1, groups=8)

        # Crisp k=3 column-pooled head (total RF +-0.4 mm — NO k=9 smearing!)
        self.p2_x_col = nn.Sequential(
            nn.Conv1d(p2_mid * 2, 48, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv1d(48, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        # Zero-mean 2D residual for diagonal sheet-fed roller cliffs & localized creases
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
        has_dividers: bool | None = None,
        precomputed_q1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
        b, _, h4, w4 = feat_s4.shape
        _, _, h_in, w_in = rgb.shape
        dev = feat_s4.device
        hg = has_grid.float()
        hg_d = has_grid.to(feat_s4.dtype)

        # ---- Pass 1: Coarse Legendre + Black-K divider anchor Transformer ----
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

        # Exact pixel-center symmetric orthogonal vertical Legendre basis on [-1, 1]
        yn = (((torch.arange(h4, device=dev, dtype=torch.float32) + 0.5) / float(h4)) * 2.0 - 1.0).view(1, 1, h4, 1)
        p0 = torch.ones_like(yn)
        p1 = yn
        p2 = 0.5 * (3.0 * yn * yn - 1.0)
        c1_f = c1.float()
        m0 = c1_f.mean(dim=2)
        m1 = (c1_f * p1).mean(dim=2) * 3.0
        m2 = (c1_f * p2).mean(dim=2) * 5.0
        col_feat = self.p1_col_in(torch.cat([m0, m1, m2], dim=1).to(c1.dtype))  # (B, 96, W4)
        col_ds = F.avg_pool1d(col_feat, kernel_size=2, stride=2) if (w4 >= 4 and w4 % 2 == 0) else col_feat
        pos_sym = 0.5 * (self.p1_pos_col + torch.flip(self.p1_pos_col, dims=[1]))
        pos_c = WaveParseGridFormerV3._interp_1d_pos(pos_sym, col_ds.shape[-1]).to(col_ds.dtype)
        col_tf = self.p1_col_tf(col_ds.transpose(1, 2) + pos_c).transpose(1, 2)
        if col_tf.shape[-1] != w4:
            col_tf = F.interpolate(col_tf, size=w4, mode="linear", align_corners=False)
        modes = self.p1_col_out(col_feat + col_tf).float()  # (B, 3, W4)
        dx_c_raw = (
            modes[:, 0:1].unsqueeze(2) * p0
            + modes[:, 1:2].unsqueeze(2) * p1
            + modes[:, 2:3].unsqueeze(2) * p2
        )
        dx_coarse_mm = (self.max_coarse_dx_mm * torch.tanh(dx_c_raw)) * hg
        dy_coarse_mm = (self.max_coarse_dy_mm * torch.tanh(self.p1_pred_y(m0.to(c1.dtype)).float())).unsqueeze(2) * hg

        # ---- Pass 2: Unwrapped sharp 1-mm non-ink quadrature + 20 px/mm residual divider NCC ----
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
        c1_al = GridGuidedShift2D._mps_bilinear_warp_2d(self.p2_skip(c1), dx_c_s4_px, dy_c_s4_px)
        c2 = self.p2_fuse(self.p2_quad_proj(p2_in.to(c1.dtype)) + c1_al) * hg_d

        c2_col = torch.cat([c2.mean(dim=2), c2.amax(dim=2)], dim=1)
        dx_f_col = self.p2_x_col(c2_col).float().unsqueeze(2)
        dx_f_res = self.p2_x_res(c2).float()
        dx_f_res = dx_f_res - dx_f_res.mean(dim=2, keepdim=True)
        dx_fine_mm = (self.max_fine_dx_mm * torch.tanh(dx_f_col + dx_f_res)) * hg
        dy_fine_mm = (self.max_fine_dy_mm * torch.tanh(self.p2_y(c2.mean(dim=2)).float())).unsqueeze(2) * hg

        # ---- Exact single-remap pull-back composition: dx_tot(x,y) = dx_f(x,y) + dx_c(x + dx_f, y + dy_f) ----
        dx_f_px = dx_fine_mm * (float(w4) / self.span_x_mm)
        dy_f_px = dy_fine_mm.expand(b, 1, h4, w4) * (float(h4) / self.span_y_mm)
        dx_c_at_f = GridGuidedShift2D._mps_bilinear_warp_2d(dx_coarse_mm, dx_f_px, dy_f_px)
        dx_f_1d_px = dx_f_px.mean(dim=2, keepdim=True)
        dy_c_at_f = GridGuidedShift2D._mps_bilinear_warp_2d(dy_coarse_mm, dx_f_1d_px, torch.zeros_like(dx_f_1d_px))
        dx_total_mm = (dx_fine_mm + dx_c_at_f).clamp(-self.max_dx_mm, self.max_dx_mm) * hg
        dy_total_mm = (dy_fine_mm + dy_c_at_f).clamp(-self.max_dy_mm, self.max_dy_mm) * hg

        # Single bilinear transport of pure-RGB s4 / s2 / s1 features (ZERO double-blur!)
        dx_s4_px = dx_total_mm * (float(w4) / self.span_x_mm)
        dy_s4_px = dy_total_mm.expand(b, 1, h4, w4) * (float(h4) / self.span_y_mm)
        warped_s4 = GridGuidedShift2D._mps_bilinear_warp_2d(feat_s4, dx_s4_px, dy_s4_px)
        out_s4 = hg_d * warped_s4 + (1.0 - hg_d) * feat_s4

        use_ckpt_mps = self.training and (feat_s4.device.type == "mps")
        warped_extras: list[torch.Tensor] = []
        if extra_feats is not None:
            for ef in extra_feats:
                _, _, he, we = ef.shape
                dx_e = F.interpolate(dx_total_mm, size=(he, we), mode="bilinear", align_corners=False) * (
                    float(we) / self.span_x_mm
                )
                dy_e = F.interpolate(dy_total_mm, size=(1, we), mode="bilinear", align_corners=False).expand(
                    b, 1, he, we
                ) * (float(he) / self.span_y_mm)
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


class WaveParseGridFormerV6(nn.Module):
    """Cycle 16 Flagship 0%-D0 MIT-Safe Universal Lead Decoder (`800x1600`, `20.0 px/mm = 1.000 samp/px`, 0 BN).

    Resolves all 4 verified Cycle 15 (`WaveParseGridFormerV5`) architectural bugs:
      1. Pure-RGB `stage4`, `fine_s1`, and `fine_s2` (100% unmodified ImageNet-1K 3-ch stem); unwarped canonical
         `[prior, y_coord, ref_div]` fused strictly AFTER `s4_shift` at `s4`, `s2`, and `s1` (+ `div_col` in 1D refiner)
         so `s4_shift` NEVER drags `ref_div` off the canonical panel boundary (`975_06 aVR +1,064 uV` bug!).
      2. Strictly zero-bypass pointwise `1x1` `aux_hm4_head([f4_aligned, canon_f4])` (NO `s8/s16` bypass!).
      3. High-bandwidth `GridShiftTokenizerV6` (zero `d=4` dilation + aperiodic Black-K column-divider NCC).
      4. `DualPassGridShift2D`: Pass-1 coarse 3-mode vertical Legendre + 1D divider-anchor Transformer (`±1.65 mm`)
         -> Pass-2 unwrapped sharp `1-mm` non-ink quadrature (`1.0 mm`, `1.8 mm`, `26.0 x 1.4 mm` tall-QRS-immune)
         + fine `20 px/mm` divider NCC (`±0.45 mm`, `k=3` zero-dilation) -> exact single-remap group composition!

    Input:  (B, 8, 800, 1600) -> [R, G, B, baseline_prior, y_coord_norm, ref_5mm, ref_1mm, ref_div]
    Output: dict(heatmap_logits, aux_hm4_logits, visibility_logits, y_exp, y_refined, [s4_dx/dy flows])
    """

    def __init__(
        self,
        pretrained: bool = True,
        use_refine_1d: bool = True,
        in_chans: int = 8,
        span_x_mm: float = GRIDFORMER_V6_SPAN_X_MM,
        span_y_mm: float = GRIDFORMER_V6_SPAN_Y_MM,
        max_coarse_dx_mm: float = 1.65,
        max_fine_dx_mm: float = 0.45,
        max_dx_mm: float = 1.95,
        max_coarse_dy_mm: float = 1.00,
        max_fine_dy_mm: float = 0.25,
        max_dy_mm: float = 1.20,
        shift_init_std: float = 0.015,
        backbone: str = "convnext_small",
        tf_depth: str = "deep",
        fine_ch: tuple[int, int] = (24, 32),
        use_grad_ckpt: bool = False,
    ) -> None:
        super().__init__()
        self.in_chans = int(in_chans)
        self.use_refine_1d = bool(use_refine_1d)
        self.span_x_mm = float(span_x_mm)
        self.span_y_mm = float(span_y_mm)
        self.max_coarse_dx_mm = float(max_coarse_dx_mm)
        self.max_fine_dx_mm = float(max_fine_dx_mm)
        self.max_dx_mm = float(max_dx_mm)
        self.max_coarse_dy_mm = float(max_coarse_dy_mm)
        self.max_fine_dy_mm = float(max_fine_dy_mm)
        self.max_dy_mm = float(max_dy_mm)
        self.shift_init_std = float(shift_init_std)
        self.backbone_name = str(backbone)
        self.tf_depth = str(tf_depth)
        self.fine_ch = (int(fine_ch[0]), int(fine_ch[1]))
        self.use_grad_ckpt = bool(use_grad_ckpt)

        # Unmodified 3-ch ImageNet-1K pretrained ConvNeXt backbone (BSD-3-Clause torchvision, 0 BatchNorm!)
        if self.backbone_name == "convnext_tiny":
            weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            cn = tvm.convnext_tiny(weights=weights)
        elif self.backbone_name == "convnext_small":
            weights = tvm.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
            cn = tvm.convnext_small(weights=weights)
        else:
            raise ValueError(f"Unsupported GridFormerV6 backbone={self.backbone_name!r}; expected 'convnext_tiny' or 'convnext_small'.")

        self.stage4 = nn.Sequential(cn.features[0], cn.features[1])   # s4:  (96, 200, 400) — PURE RGB!
        self.stage8 = nn.Sequential(cn.features[2], cn.features[3])   # s8:  (192, 100, 200)
        self.stage16 = nn.Sequential(cn.features[4], cn.features[5])  # s16: (384, 50, 100)
        self.stage32 = nn.Sequential(cn.features[6], cn.features[7])  # s32: (768, 25, 50)

        # Inject canonical [prior, y_coord, ref_div] ONLY into upper unwarped encoder (never into warped s4_rgb!)
        self.canon_enc_s4 = nn.Sequential(
            _ConvGnSiLU(3, 24, k=3, s=1, p=1, groups=8),
            nn.Conv2d(24, 96, kernel_size=1),
        )
        nn.init.zeros_(self.canon_enc_s4[-1].weight)
        nn.init.zeros_(self.canon_enc_s4[-1].bias)

        # Co-warped lean fine skips running STRICTLY on 3-ch RGB (never drags ref_div!)
        c1, c2 = self.fine_ch
        g1 = 8 if (c1 % 8 == 0 and c1 >= 24) else 4
        g2 = 8 if (c2 % 8 == 0) else 4
        self.fine_s1 = nn.Sequential(
            _ConvGnSiLU(3, c1, k=3, s=1, p=1, groups=g1),
            _ConvGnSiLU(c1, c1, k=3, s=1, p=1, groups=g1),
        )
        self.fine_s2 = nn.Sequential(
            _ConvGnSiLU(c1, c2, k=3, s=2, p=1, groups=g2),
            _ConvGnSiLU(c2, c2, k=3, s=1, p=1, groups=g2),
        )

        # High-bandwidth Grid + Aperiodic Black-K Divider NCC tokenizer (zero dilation)
        self.grid_tokenizer = GridShiftTokenizerV6(rx_c=8, rx_m=6, rx_f5=6, rx_f1=5, ry_c=6)
        self.fuse_s16 = _ConvGnSiLU(384 + 96, 384, k=1, s=1, p=0, groups=8)
        self.fuse_s8 = _ConvGnSiLU(192 + 64, 192, k=1, s=1, p=0, groups=8)

        # Pure-RGB s4 semantic refinement via CoaT-style linear Factorized 2D Attention (proven comp_loc10=99% in C10!)
        self.fa4 = FactorizedAttnBlock2D(96, num_heads=4, mlp_ratio=2.0)

        # Mirror-symmetric multi-scale 2D Transformer encoder (s32 global, s16 & s8 axial)
        self.proj32 = nn.Conv2d(768, 320, kernel_size=1, bias=False)
        self.pos32 = nn.Parameter(torch.zeros(1, 320, 25, 50))
        nn.init.trunc_normal_(self.pos32, std=0.02)
        if self.tf_depth == "deep":
            self.global_tf32 = nn.Sequential(
                _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
            )
            self.horiz_tf16 = nn.Sequential(
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
            )
            self.vert_tf16 = nn.Sequential(
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
            )
            self.horiz_tf8 = nn.Sequential(
                _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0),
                _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0),
            )
            self.vert_tf8 = nn.Sequential(
                _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0),
                _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0),
            )
        elif self.tf_depth == "base":
            self.global_tf32 = nn.Sequential(
                _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(320, num_heads=8, mlp_ratio=2.0),
            )
            self.horiz_tf16 = nn.Sequential(
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
                _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0),
            )
            self.vert_tf16 = _TransformerBlock1D(384, num_heads=8, mlp_ratio=2.0)
            self.horiz_tf8 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)
            self.vert_tf8 = _TransformerBlock1D(192, num_heads=6, mlp_ratio=2.0)
        else:
            raise ValueError(f"Unsupported tf_depth={self.tf_depth!r}; expected 'base' or 'deep'.")

        self.pos_x16 = nn.Parameter(torch.zeros(1, 100, 384))
        self.pos_y16 = nn.Parameter(torch.zeros(1, 50, 384))
        self.pos_x8 = nn.Parameter(torch.zeros(1, 200, 192))
        self.pos_y8 = nn.Parameter(torch.zeros(1, 100, 192))
        for p_emb in (self.pos_x16, self.pos_y16, self.pos_x8, self.pos_y8):
            nn.init.trunc_normal_(p_emb, std=0.02)

        # Decoder upper trunk
        self.up4 = _UpGnBlock(320, 384, 224, groups=8)  # s16
        self.up3 = _UpGnBlock(224, 192, 128, groups=8)  # s8

        # Dual-Pass Coarse-Legendre+Divider -> Unwrapped 1-mm Local Residual Shift @ s4 (200x400)
        self.s4_shift = DualPassGridShift2D(
            ctx_ch=128 + 96 + 48 + 24,
            span_x_mm=self.span_x_mm,
            span_y_mm=self.span_y_mm,
            max_coarse_dx_mm=self.max_coarse_dx_mm,
            max_fine_dx_mm=self.max_fine_dx_mm,
            max_dx_mm=self.max_dx_mm,
            max_coarse_dy_mm=self.max_coarse_dy_mm,
            max_fine_dy_mm=self.max_fine_dy_mm,
            max_dy_mm=self.max_dy_mm,
            shift_init_std=self.shift_init_std,
        )

        # Post-warp UNWARPED canonical [prior, y_coord, ref_div] projection (pointwise 1x1!)
        self.canon_post_s4 = _ConvGnSiLU(3, 16, k=1, s=1, p=0, groups=4)
        # Strictly zero-bypass 1x1 auxiliary heatmap head directly on [f4_aligned, canon_f4] (ZERO s8/s16 shortcut!)
        self.aux_hm4_head = nn.Sequential(
            _ConvGnSiLU(96 + 16, 64, k=1, s=1, p=0, groups=8),
            nn.Conv2d(64, 1, kernel_size=1),
        )

        self.up2 = _UpGnBlock(128, 96 + 16, 96, groups=8)  # s4 (200x400)
        self.up1 = _PixelShuffleGnUp(96, 48, groups=8)     # s2 (400x800)
        self.up0 = _PixelShuffleGnUp(48, 24, groups=8)     # s1 (800x1600)

        # Post-warp fine skip fusion with UNWARPED canonical [prior, y_coord, ref_div] (zero-init residuals!)
        self.fuse_fine_s2 = nn.Sequential(
            _ConvGnSiLU(48 + c2 + 3, 32, k=3, s=1, p=1, groups=8),
            nn.Conv2d(32, 48, kernel_size=1),
        )
        nn.init.zeros_(self.fuse_fine_s2[-1].weight)
        nn.init.zeros_(self.fuse_fine_s2[-1].bias)
        self.fuse_fine_s1 = nn.Sequential(
            _ConvGnSiLU(24 + c1 + 3, 24, k=3, s=1, p=1, groups=8),
            nn.Conv2d(24, 24, kernel_size=1),
        )
        nn.init.zeros_(self.fuse_fine_s1[-1].weight)
        nn.init.zeros_(self.fuse_fine_s1[-1].bias)

        self.heatmap_head = nn.Conv2d(24, 1, kernel_size=1)
        self.vis_head = nn.Sequential(
            nn.Conv1d(48, 32, kernel_size=7, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        if self.use_refine_1d:
            # 29 ch = [y_norm, std_norm, dy_prev, dy_next, ref_div_col, f_att(24)]
            self.refine_1d_in = nn.Sequential(
                nn.Conv1d(29, 64, kernel_size=5, padding=2, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(inplace=True),
            )
            self.refine_1d_blocks = nn.Sequential(
                _ResGnBlock1D(64, dilation=1, groups=8),
                _ResGnBlock1D(64, dilation=2, groups=8),
                _ResGnBlock1D(64, dilation=4, groups=8),
                _ResGnBlock1D(64, dilation=8, groups=8),
            )
            self.refine_1d_out = nn.Conv1d(64, 1, kernel_size=1)
            nn.init.normal_(self.refine_1d_out.weight, std=1e-3)
            nn.init.zeros_(self.refine_1d_out.bias)

    def refine_from_features(
        self,
        d0: torch.Tensor,
        heatmap_logits: torch.Tensor,
        ref_div_col: torch.Tensor,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, h, _ = heatmap_logits.shape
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
        y_var = (prob * ((y_grid - y_exp.unsqueeze(1)) ** 2)).sum(dim=1)
        y_std = torch.sqrt(y_var.clamp_min(1e-4))
        if not self.use_refine_1d:
            return y_exp, y_exp
        f_att = (d0.float() * prob.unsqueeze(1)).sum(dim=2)
        y_norm = (y_exp - (h / 2.0)) / (h / 2.0)
        std_norm = (y_std / 48.0).clamp(0.0, 4.0)
        dy_prev = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (1, 0)) / 24.0
        dy_next = F.pad(y_exp[:, 1:] - y_exp[:, :-1], (0, 1)) / 24.0
        feat_1d = torch.cat(
            [
                y_norm.unsqueeze(1),
                std_norm.unsqueeze(1),
                dy_prev.unsqueeze(1),
                dy_next.unsqueeze(1),
                ref_div_col.float(),
                f_att,
            ],
            dim=1,
        ).to(d0.dtype)
        delta_y = 18.0 * torch.tanh(self.refine_1d_out(self.refine_1d_blocks(self.refine_1d_in(feat_1d))).float().squeeze(1))
        y_ref = (y_exp + delta_y).clamp(0.0, float(h - 1))
        return y_exp, y_ref

    def forward(
        self,
        x: torch.Tensor,
        *,
        y_min_ok: int = 0,
        y_max_ok: int | None = None,
        hm_mask: torch.Tensor | None = None,
        return_s4_flow: bool = False,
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
        canon = torch.cat([prior, y_coord, ref_div], dim=1)  # UNWARPED canonical priors!

        gc_s16, gc_s8, gc_s4, div_s4, has_grid = self.grid_tokenizer(
            rgb, ref5, ref1, ref_div, precomputed_ncc=precomputed_ncc, has_dividers=has_dividers
        )

        # Pure-RGB fine encoder & pure-RGB ConvNeXt stem (ZERO ref_div contamination prior to warp!)
        if use_ckpt and (h_in * w_in >= 300_000):
            f1_fine = _grad_ckpt(self.fine_s1, rgb, use_reentrant=False)
            f2_fine = _grad_ckpt(self.fine_s2, f1_fine, use_reentrant=False)
            s4_rgb = _grad_ckpt(self.stage4, rgb, use_reentrant=False)
        else:
            f1_fine = self.fine_s1(rgb)
            f2_fine = self.fine_s2(f1_fine)
            s4_rgb = self.stage4(rgb)

        _, _, h4, w4 = s4_rgb.shape
        canon_s4 = F.avg_pool2d(canon, kernel_size=4, stride=4)
        if canon_s4.shape[-2:] != (h4, w4):
            canon_s4 = F.interpolate(canon_s4, size=(h4, w4), mode="bilinear", align_corners=False)

        s4_enc = s4_rgb + self.canon_enc_s4(canon_s4)
        if use_ckpt and (h_in * w_in >= 300_000):
            s8 = _grad_ckpt(self.stage8, s4_enc, use_reentrant=False)
            s16 = _grad_ckpt(self.stage16, s8, use_reentrant=False)
            s32 = _grad_ckpt(self.stage32, s16, use_reentrant=False)
        else:
            s8 = self.stage8(s4_enc)
            s16 = self.stage16(s8)
            s32 = self.stage32(s16)

        # Global 2D Transformer @ s32 (mirror-symmetric PE)
        _, _, h32, w32 = s32.shape
        g32 = self.proj32(s32)
        pos32_sym = 0.5 * (self.pos32 + torch.flip(self.pos32, dims=[-1]))
        if pos32_sym.shape[-2:] != (h32, w32):
            pos32_sym = F.interpolate(pos32_sym, size=(h32, w32), mode="bilinear", align_corners=False)
        t32 = self.global_tf32((g32 + pos32_sym.to(g32.dtype)).flatten(2).transpose(1, 2))
        g32 = t32.transpose(1, 2).reshape(b, 320, h32, w32)

        # Factorized 2D Axial Attention @ s16 (0.80 mm/tok, mirror-symmetric PE)
        _, _, h16, w16 = s16.shape
        if gc_s16.shape[-2:] != (h16, w16):
            gc_s16 = F.interpolate(gc_s16, size=(h16, w16), mode="bilinear", align_corners=False)
        f16 = self.fuse_s16(torch.cat([s16, gc_s16], dim=1))
        px16_sym = 0.5 * (self.pos_x16 + torch.flip(self.pos_x16, dims=[1]))
        px16 = WaveParseGridFormerV3._interp_1d_pos(px16_sym, w16).to(f16.dtype)
        t16 = self.horiz_tf16(f16.permute(0, 2, 3, 1).reshape(b * h16, w16, 384) + px16)
        g16 = t16.reshape(b, h16, w16, 384).permute(0, 3, 1, 2).contiguous()
        py16 = WaveParseGridFormerV3._interp_1d_pos(self.pos_y16, h16).to(g16.dtype)
        tv16 = self.vert_tf16(g16.permute(0, 3, 2, 1).reshape(b * w16, h16, 384) + py16)
        g16 = tv16.reshape(b, w16, h16, 384).permute(0, 3, 2, 1).contiguous()

        # Factorized 2D Axial Attention @ s8 (0.40 mm/tok, mirror-symmetric PE)
        _, _, h8, w8 = s8.shape
        if gc_s8.shape[-2:] != (h8, w8):
            gc_s8 = F.interpolate(gc_s8, size=(h8, w8), mode="bilinear", align_corners=False)
        f8 = self.fuse_s8(torch.cat([s8, gc_s8], dim=1))
        px8_sym = 0.5 * (self.pos_x8 + torch.flip(self.pos_x8, dims=[1]))
        px8 = WaveParseGridFormerV3._interp_1d_pos(px8_sym, w8).to(f8.dtype)
        t8 = self.horiz_tf8(f8.permute(0, 2, 3, 1).reshape(b * h8, w8, 192) + px8)
        g8 = t8.reshape(b, h8, w8, 192).permute(0, 3, 1, 2).contiguous()
        py8 = WaveParseGridFormerV3._interp_1d_pos(self.pos_y8, h8).to(g8.dtype)
        tv8 = self.vert_tf8(g8.permute(0, 3, 2, 1).reshape(b * w8, h8, 192) + py8)
        g8 = tv8.reshape(b, w8, h8, 192).permute(0, 3, 2, 1).contiguous()

        # Decoder upper trunk + CoaT-style linear Factorized 2D Attention on pure-RGB s4
        d = self.up4(g32, g16)
        d = self.up3(d, g8)
        f4_rgb = _grad_ckpt(self.fa4, s4_rgb, use_reentrant=False) if (use_ckpt and h4 * w4 >= 40_000) else self.fa4(s4_rgb)

        if gc_s4.shape[-2:] != (h4, w4):
            gc_s4 = F.interpolate(gc_s4, size=(h4, w4), mode="bilinear", align_corners=False)
        if div_s4.shape[-2:] != (h4, w4):
            div_s4 = F.interpolate(div_s4, size=(h4, w4), mode="bilinear", align_corners=False)
        d_s4_ctx = torch.cat(
            [F.interpolate(d, size=(h4, w4), mode="bilinear", align_corners=False), f4_rgb, gc_s4, div_s4],
            dim=1,
        )

        # Dual-Pass shift + SINGLE warp of pure-RGB [f4_rgb, f2_fine, f1_fine]
        f4_aligned, warped_extras, flows = self.s4_shift(
            d_s4_ctx,
            rgb,
            ref_div,
            f4_rgb,
            has_grid,
            extra_feats=[f2_fine, f1_fine],
            has_dividers=has_dividers,
            precomputed_q1=precomputed_q1,
        )
        f2_aligned, f1_aligned = warped_extras[0], warped_extras[1]

        # Post-warp fusion with UNWARPED canonical [prior, y_coord, ref_div]
        canon_f4 = self.canon_post_s4(canon_s4)
        f4_cat = torch.cat([f4_aligned, canon_f4], dim=1)
        # Strictly zero-bypass 1x1 auxiliary heatmap directly on f4_aligned + unwarped canonical priors!
        aux_hm4_logits = self.aux_hm4_head(f4_cat) if include_aux else None

        d4 = self.up2(d, f4_cat)
        d2 = _grad_ckpt(self.up1, d4, use_reentrant=False) if (use_ckpt and d4.shape[-2] * d4.shape[-1] >= 40_000) else self.up1(d4)
        if f2_aligned.shape[-2:] != d2.shape[-2:]:
            f2_aligned = F.interpolate(f2_aligned, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        canon_s2 = F.avg_pool2d(canon, kernel_size=2, stride=2)
        if canon_s2.shape[-2:] != d2.shape[-2:]:
            canon_s2 = F.interpolate(canon_s2, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        d2_cat = torch.cat([d2, f2_aligned, canon_s2], dim=1)
        d2 = d2 + (_grad_ckpt(self.fuse_fine_s2, d2_cat, use_reentrant=False) if (use_ckpt and d2.shape[-2] * d2.shape[-1] >= 150_000) else self.fuse_fine_s2(d2_cat))

        d0 = _grad_ckpt(self.up0, d2, use_reentrant=False) if (use_ckpt and d2.shape[-2] * d2.shape[-1] >= 150_000) else self.up0(d2)
        if d0.shape[-2:] != (h_in, w_in):
            d0 = F.interpolate(d0, size=(h_in, w_in), mode="bilinear", align_corners=False)
        if f1_aligned.shape[-2:] != d0.shape[-2:]:
            f1_aligned = F.interpolate(f1_aligned, size=d0.shape[-2:], mode="bilinear", align_corners=False)
        d0_cat = torch.cat([d0, f1_aligned, canon], dim=1)
        d0 = d0 + (_grad_ckpt(self.fuse_fine_s1, d0_cat, use_reentrant=False) if (use_ckpt and d0.shape[-2] * d0.shape[-1] >= 300_000) else self.fuse_fine_s1(d0_cat))

        heatmap_logits = self.heatmap_head(d0)
        col_feat = torch.cat([d0.mean(dim=2), d0.amax(dim=2)], dim=1)
        vis_logits = self.vis_head(col_feat)
        out: dict[str, torch.Tensor] = {
            "heatmap_logits": heatmap_logits,
            "visibility_logits": vis_logits,
        }
        if aux_hm4_logits is not None:
            out["aux_hm4_logits"] = aux_hm4_logits
        if return_s4_flow:
            out.update(flows)
        if self.use_refine_1d:
            ref_div_col = ref_div.amax(dim=2)  # (B, 1, W) exact unwarped divider indicator!
            y_exp, y_ref = self.refine_from_features(
                d0,
                heatmap_logits,
                ref_div_col,
                y_min_ok=y_min_ok,
                y_max_ok=y_max_ok,
                hm_mask=hm_mask,
            )
            out["y_exp"] = y_exp
            out["y_refined"] = y_ref
            if return_refine_features:
                out["d0"] = d0
                out["ref_div_col"] = ref_div_col
        return out


