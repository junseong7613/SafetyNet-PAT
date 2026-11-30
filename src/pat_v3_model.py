"""
SafetyNet-PAT v3.0 Lightweight Micro-Cascade Modules (Stage 2 + Stage 3).

Strict Parameter Budget:
  - Stage 1 (SafetyNetUniversal v2.0):   ~2.13M params (kept intact for Lv.1 + Lv.2!)
  - Stage 2 (PATInstanceUNet):           ~0.98M params (Center-Distance + 5-class Semantic U-Net)
  - Stage 3 (CrossObjectPATTransformer): ~0.23M params (2-layer Self-Attention Object Deconfounder)
  -----------------------------------------------------
  Total Micro-Cascade Parameters:        ~3.34M params (strictly <= 4.5M budget!)
"""

from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import ConvBNAct, ResSEBlock, SEBlock
from src.model_universal import FiLMLayer


class MultiScaleContextBlock(nn.Module):
    """DeepLabv3+-style ASPP + Global Context pyramid for multi-scale cell & colony capture."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        b_ch = ch // 4
        self.b1 = ConvBNAct(ch, b_ch, kernel_size=3, dilation=1)
        self.b2 = ConvBNAct(ch, b_ch, kernel_size=3, dilation=2)
        self.b4 = ConvBNAct(ch, b_ch, kernel_size=3, dilation=4)
        self.b6 = ConvBNAct(ch, b_ch, kernel_size=3, dilation=6)
        self.gpool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, b_ch, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            ConvBNAct(5 * b_ch, ch, kernel_size=1),
            SEBlock(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gp = self.gpool(x).expand(-1, -1, x.shape[-2], x.shape[-1])
        out = torch.cat([self.b1(x), self.b2(x), self.b4(x), self.b6(x), gp], dim=1)
        return x + self.fuse(out)


class PATInstanceUNet(nn.Module):
    """
    Stage 2: Geodesic Flow Instance & Semantic U-Net (v3.11 Frozen Architecture).
    Matches safety_net_pat_v3.pt strictly within <= 4.5M total micro-cascade parameter budget.
    """

    def __init__(self, in_ch: int = 6, num_mags: int = 4) -> None:
        super().__init__()
        self.enc0 = nn.Sequential(
            ConvBNAct(in_ch, 32, kernel_size=3, stride=1),  # H
            ResSEBlock(32, 32, stride=1),
        )
        self.enc1 = ResSEBlock(32, 48, stride=2)            # H/2
        self.enc2 = nn.Sequential(
            ResSEBlock(48, 80, stride=2),                   # H/4
            ResSEBlock(80, 80, stride=1),
        )
        self.enc3 = nn.Sequential(
            ResSEBlock(80, 128, stride=2),                  # H/8
            ResSEBlock(128, 128, stride=1),
        )
        self.bottleneck = nn.Sequential(
            ResSEBlock(128, 160, stride=2),                 # H/16
            MultiScaleContextBlock(160),
        )

        # U-Net decoder (d3 -> d2 -> dec_feat -> d0)
        self.up3 = ConvBNAct(160 + 128, 108, kernel_size=3)
        self.up2 = nn.Sequential(
            ConvBNAct(108 + 80, 80, kernel_size=3),
            SEBlock(80),
        )
        self.up1 = nn.Sequential(
            ConvBNAct(80 + 48, 56, kernel_size=3),
            ConvBNAct(56, 32, kernel_size=3),  # H/2 -> dec_feat (32ch)
        )
        self.up0 = nn.Sequential(
            ConvBNAct(32 + 32, 40, kernel_size=3),
            SEBlock(40),
            ResSEBlock(40, 32, stride=1),
        )

        # Dense instance flow, boundary & semantic prediction heads at full input resolution (H, W)
        self.fg_head = nn.Conv2d(32, 1, kernel_size=1)
        self.flow_head = nn.Conv2d(32, 2, kernel_size=1)
        self.boundary_head = nn.Conv2d(32, 1, kernel_size=1)
        self.sem_head = nn.Conv2d(32, 5, kernel_size=1)

    def forward(self, x: torch.Tensor, mag_idx: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        e0 = self.enc0(x)        # H
        e1 = self.enc1(e0)       # H/2
        e2 = self.enc2(e1)       # H/4
        e3 = self.enc3(e2)       # H/8
        b = self.bottleneck(e3)  # H/16

        d3 = self.up3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.up2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        dec_feat = self.up1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        d0 = self.up0(torch.cat([F.interpolate(dec_feat, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], dim=1))

        return {
            "fg_logits": self.fg_head(d0),
            "flow_pred": torch.tanh(self.flow_head(d0)),
            "boundary_logits": self.boundary_head(d0),
            "sem_logits": self.sem_head(d0),
            "dec_feat": dec_feat,
        }


class ExplicitTransformerBlock(nn.Module):
    """
    Pre-Norm Multi-Head Self-Attention + FFN block using explicit torch.matmul attention.
    Avoids PyTorch 2.15 XPU fused-SDPA sequence-length (>128) corruption while running 100% on XPU.
    """

    def __init__(self, d_model: int = 96, nhead: int = 4, dim_feedforward: int = 192, dropout: float = 0.10) -> None:
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, m, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, m, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, nhead, M, head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, nhead, M, M)
        if pad_mask is not None:
            attn = attn.masked_fill(pad_mask[:, None, None, :], -1e4)
        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, m, c)
        x = x + self.proj_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class CrossObjectPATTransformer(nn.Module):
    """
    Stage 3: Cross-Object Self-Attention Deconfounding Classifier (~0.17M params).

    Allows every candidate object in a field of view to compare its Tri-Zone biophysics
    (core transmittance, membrane gradient, outer 1.5x halo_to_core_ratio, solidity, area)
    and deep ROI features against all other objects in the same FOV, resolving the
    Debris-vs-Dead bottleneck and subtracting non-cellular debris (3) & microbes (4).

    Input:
        tokens: (B, M, 58) per-object biophysical + confidence + semantic + ROI token vectors
        pad_mask: optional (B, M) bool mask where True = padded slot to ignore

    Output:
        obj_logits: (B, M, 5) logits over classes [0:bg/noise, 1:live, 2:dead, 3:debris, 4:microbe]
    """

    def __init__(
        self,
        in_dim: int = 60,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.blocks = nn.ModuleList(
            [ExplicitTransformerBlock(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.10) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, num_classes),  # [0:bg/noise, 1:live, 2:dead, 3:debris, 4:microbe]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.in_proj(tokens)
        for blk in self.blocks:
            h = blk(h, pad_mask=pad_mask)
        return self.head(h)


class SingleObjectPATMLP(nn.Module):
    """
    Canonical O(M) Single-Object MLP Deconfounder (~179K params, zero O(M^2) self-attention).
    Derived from Step 2 Causal Ablation: matches or exceeds CrossObjectPATTransformer
    on Base-59 position-independent physical + deep ROI tokens while eliminating
    coordinate dependence and quadratic attention overhead.
    """

    def __init__(
        self,
        in_dim: int = 59,
        hidden: int = 232,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.net(tokens)
