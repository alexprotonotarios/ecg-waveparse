"""WaveParse v0.6.0 `0%-D0` MIT-Safe Stride-1 Global-Context Grid Rectifier (`WaveParseGridRectifierV5`).

100% pure clean-room MIT architecture backed by BSD-3-Clause `torchvision` ImageNet-1K
`ConvNeXt` (`convnext_small` default, optional `convnext_tiny` / `convnext_base`) with:
  - **Zero BatchNorm** anywhere in the encoder or decoder (LayerNorm encoder + GroupNorm decoder),
    eliminating running-statistics drift on dim handheld smartphone photos, tungsten/fluorescent
    casts, washed-out flash glare, dark wood/fabric desk surrounds, and faded monochrome prints.
  - **Dual stride-1 / stride-2 full-resolution RGB skips** (`fine_s1`, `fine_s2`) bypassing
    ConvNeXt's 4x4 patchify stem so 1-mm dots and sharp 5-mm grid intersections remain razor-sharp
    at both `896x1152` and native `1152x1440` inference with zero checkerboard aliasing.
  - **Multi-scale GroupNorm ASPP + 2-layer Factorized Axial Self-Attention at `s32`** with
    resolution-agnostic sinusoidal 1D positional encodings so grid orientation and 5-mm lattice
    phase propagate cleanly across large glare hotspots, harsh cast shadows, occluding fingers,
    and sharp `28°` developable tri-folds with minimal cycle slips.
  - **Exact `WaveParseGridRectifierV4` drop-in I/O contract**:
      Input:  `(B, 3, H, W)` float RGB in `[0, 1]` (buffer-registered ImageNet normalization inside).
      Output: dict:
        - `orientation_logits`: `(B, 4)` — `rot_k` such that `np.rot90(rgb, k=rot_k)` restores upright.
        - `maps`: `(B, 8, H, W)` at full stride-1 resolution:
            0: `paper_mask` logit
            1: `cos_x` pre-tanh (5-mm horizontal phase)
            2: `sin_x` pre-tanh (5-mm horizontal phase)
            3: `cos_y` pre-tanh (5-mm vertical phase)
            4: `sin_y` pre-tanh (5-mm vertical phase)
            5: `inter_hm` logit (sharp sigma=1.65 px 5-mm x 5-mm intersection heatmap)
            6: `grid_v` logit (5-mm vertical major gridline mask)
            7: `grid_h` logit (5-mm horizontal major gridline mask)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt
import torchvision.models as tvm

RECT_V5_STAGE1_HW: tuple[int, int] = (896, 1152)
RECT_V5_STAGE2_HW: tuple[int, int] = (1152, 1440)


def _gn_groups(ch: int, target: int = 8) -> int:
    for g in (target, 16, 8, 6, 4, 2, 1):
        if g <= ch and ch % g == 0:
            return g
    return 1


class _ConvGnSiLU(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, p: int = 1, d: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=p, dilation=d, bias=False),
            nn.GroupNorm(_gn_groups(c_out, 8 if c_out >= 32 else 6), c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UpGnBlock(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int) -> None:
        super().__init__()
        self.conv1 = _ConvGnSiLU(c_in + c_skip, c_out, k=3, p=1)
        self.conv2 = _ConvGnSiLU(c_out, c_out, k=3, p=1)
        self.res = nn.Conv2d(c_in + c_skip, c_out, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(cat)) + self.res(cat)


class _ASPPGn(nn.Module):
    def __init__(self, c_in: int, c_out: int, rates: tuple[int, int, int] = (2, 4, 8)) -> None:
        super().__init__()
        c_mid = max(64, c_out // 4)
        branches: list[nn.Module] = [_ConvGnSiLU(c_in, c_mid, k=1, p=0)]
        for r in rates:
            branches.append(_ConvGnSiLU(c_in, c_mid, k=3, p=r, d=r))
        self.branches = nn.ModuleList(branches)
        self.pool_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_in, c_mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
        )
        self.fuse = _ConvGnSiLU(c_mid * (len(branches) + 1), c_out, k=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feats = [b(x) for b in self.branches]
        gp = F.interpolate(self.pool_proj(x), size=(h, w), mode="bilinear", align_corners=False)
        feats.append(gp)
        return self.fuse(torch.cat(feats, dim=1))


def _sincos_1d(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Resolution-agnostic normalized [-1, 1] sinusoidal 1D positional encoding `(1, L, dim)`."""
    half = dim // 2
    pos = torch.linspace(-1.0, 1.0, steps=max(1, length), device=device, dtype=torch.float32) * math.pi
    freqs = torch.exp(
        torch.linspace(0.0, math.log(16.0), steps=max(1, half), device=device, dtype=torch.float32)
    )
    ang = pos[:, None] * freqs[None, :]
    pe = torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)
    if pe.shape[1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[1]))
    return pe[:length, :dim].unsqueeze(0).to(dtype=dtype)


class _AxialAttnLayer2D(nn.Module):
    """Pre-LN factorized row + column multi-head self-attention block with sinusoidal PE."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, drop: float = 0.0) -> None:
        super().__init__()
        self.norm_h = nn.LayerNorm(dim)
        self.attn_h = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm_v = nn.LayerNorm(dim)
        self.attn_v = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm_m = nn.LayerNorm(dim)
        hidden = int(round(dim * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        px = _sincos_1d(w, c, x.device, x.dtype)
        rh = x.permute(0, 2, 3, 1).reshape(b * h, w, c)
        qh = self.norm_h(rh) + px
        ah, _ = self.attn_h(qh, qh, self.norm_h(rh), need_weights=False)
        x = (rh + ah).reshape(b, h, w, c).permute(0, 3, 1, 2)

        py = _sincos_1d(h, c, x.device, x.dtype)
        rv = x.permute(0, 3, 2, 1).reshape(b * w, h, c)
        qv = self.norm_v(rv) + py
        av, _ = self.attn_v(qv, qv, self.norm_v(rv), need_weights=False)
        y = rv + av
        y = y + self.mlp(self.norm_m(y))
        return y.reshape(b, w, h, c).permute(0, 3, 2, 1).contiguous()


_BACKBONE_DIMS: dict[str, tuple[int, int, int, int]] = {
    "convnext_tiny": (96, 192, 384, 768),
    "convnext_small": (96, 192, 384, 768),
    "convnext_base": (128, 256, 512, 1024),
}


class WaveParseGridRectifierV5(nn.Module):
    """Zero-BatchNorm ConvNeXt + Axial Global Context + Stride-1 ECG 5-mm Grid Rectifier (100% MIT)."""

    def __init__(
        self,
        backbone: str = "convnext_small",
        *,
        pretrained: bool = True,
        ctx_dim: int = 384,
        axial_layers: int = 2,
        fine_ch: tuple[int, int] = (24, 48),
        use_grad_ckpt: bool = False,
        drop_path_rate: float = 0.08,
    ) -> None:
        super().__init__()
        self.backbone_name = str(backbone)
        if self.backbone_name not in _BACKBONE_DIMS:
            raise ValueError(
                f"Unsupported RectifierV5 backbone={self.backbone_name!r}; expected one of {sorted(_BACKBONE_DIMS)}."
            )
        c4, c8, c16, c32 = _BACKBONE_DIMS[self.backbone_name]
        self.ctx_dim = int(ctx_dim)
        self.axial_layers_count = int(axial_layers)
        self.fine_ch = (int(fine_ch[0]), int(fine_ch[1]))
        self.use_grad_ckpt = bool(use_grad_ckpt)

        if self.backbone_name == "convnext_tiny":
            w = tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            cn = tvm.convnext_tiny(weights=w, stochastic_depth_prob=drop_path_rate)
        elif self.backbone_name == "convnext_small":
            w = tvm.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
            cn = tvm.convnext_small(weights=w, stochastic_depth_prob=drop_path_rate)
        else:
            w = tvm.ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
            cn = tvm.convnext_base(weights=w, stochastic_depth_prob=drop_path_rate)

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        self.stage4 = nn.Sequential(cn.features[0], cn.features[1])
        self.stage8 = nn.Sequential(cn.features[2], cn.features[3])
        self.stage16 = nn.Sequential(cn.features[4], cn.features[5])
        self.stage32 = nn.Sequential(cn.features[6], cn.features[7])

        f1, f2 = self.fine_ch
        self.fine_s1 = nn.Sequential(
            _ConvGnSiLU(3, f1, k=3, s=1, p=1),
            _ConvGnSiLU(f1, f1, k=3, s=1, p=1),
        )
        self.fine_s2 = nn.Sequential(
            _ConvGnSiLU(f1, f2, k=3, s=2, p=1),
            _ConvGnSiLU(f2, f2, k=3, s=1, p=1),
        )

        self.aspp32 = _ASPPGn(c32, self.ctx_dim, rates=(2, 4, 8))
        n_heads = 8 if self.ctx_dim % 8 == 0 else 4
        self.axial32 = nn.ModuleList([_AxialAttnLayer2D(self.ctx_dim, num_heads=n_heads) for _ in range(self.axial_layers_count)])

        self.orient_head = nn.Sequential(
            nn.LayerNorm(self.ctx_dim * 2),
            nn.Linear(self.ctx_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 4),
        )

        self.up4 = _UpGnBlock(self.ctx_dim, c16, 256)
        self.up3 = _UpGnBlock(256, c8, 160)
        self.up2 = _UpGnBlock(160, c4, 96)
        self.up1 = _UpGnBlock(96, f2, 48)
        self.up0 = _UpGnBlock(48, f1, 32)

        self.head = nn.Sequential(
            _ConvGnSiLU(32, 32, k=3, p=1),
            nn.Conv2d(32, 8, kernel_size=1),
        )

    def config_dict(self) -> dict[str, object]:
        return {
            "arch": "WaveParseGridRectifierV5",
            "backbone": self.backbone_name,
            "ctx_dim": self.ctx_dim,
            "axial_layers": self.axial_layers_count,
            "fine_ch": list(self.fine_ch),
        }

    def _run_ckpt(self, fn: nn.Module, *args: torch.Tensor) -> torch.Tensor:
        if self.training and self.use_grad_ckpt and any(a.requires_grad for a in args):
            return _grad_ckpt(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x_in = x
        x_fine = (x_in - 0.5) * 2.0
        x_norm = (x_in - self.im_mean.to(device=x_in.device, dtype=x_in.dtype)) / self.im_std.to(
            device=x_in.device, dtype=x_in.dtype
        )

        s1 = self.fine_s1(x_fine)
        s2 = self.fine_s2(s1)

        s4 = self.stage4(x_norm)
        s8 = self._run_ckpt(self.stage8, s4)
        s16 = self._run_ckpt(self.stage16, s8)
        s32 = self._run_ckpt(self.stage32, s16)

        ctx = self.aspp32(s32)
        for blk in self.axial32:
            ctx = self._run_ckpt(blk, ctx)

        pooled = torch.cat([ctx.mean(dim=(2, 3)), ctx.amax(dim=(2, 3))], dim=1)
        orient = self.orient_head(pooled)

        d = self._run_ckpt(self.up4, ctx, s16)
        d = self._run_ckpt(self.up3, d, s8)
        d = self._run_ckpt(self.up2, d, s4)
        d = self._run_ckpt(self.up1, d, s2)
        d0 = self._run_ckpt(self.up0, d, s1)
        maps = self.head(d0)
        return {"orientation_logits": orient, "maps": maps}
