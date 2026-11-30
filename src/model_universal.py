"""
SafetyNetUniversal (v2.0): Brand/Cell/Magnification-Agnostic Hybrid Neural Architecture.

Combines:
  - Route A (Local-Transmittance Static Morphology) with S/2 detail + multi-dilation hyphae blocks
  - Route B (Sub-pixel Drift-Compensated Spatiotemporal Motion) with explicit 1-frame / N-frame gating
  - Route C (Polarity-Aware Multi-Scale Optical Scattering High-Pass)
  - Auto-Cell-Ruler + Neural Magnification Estimator ("auto" -> 4x/10x/20x/40x)
  - Multi-scale FiLM Magnification Conditioning across S/4, S/8, S/16 fusion stages
  - Top-down FPN Spatial Heatmap Head + Learnable MIL Spatial-to-Clip Residual Skip
  - 6-Class Semantic Head: [adherent_clean, suspension_clean, debris, bacteria, yeast, fungi]
"""

from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import (
    ConvBNAct,
    RouteAEncoder,
    RouteBEncoder,
    RouteCEncoder,
    ResSEBlock,
    SEBlock,
)


UNIVERSAL_CLASSES = [
    "adherent_clean",
    "suspension_clean",
    "debris",
    "bacteria",
    "yeast",
    "fungi",
]
MAG_CLASSES = ["4x", "10x", "20x", "40x"]


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation conditioned on magnification & motion context."""

    def __init__(self, cond_dim: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(cond_dim, channels * 2),
        )
        # Initialize near identity (gamma=0 -> scale=1, beta=0) for smooth convergence
        nn.init.zeros_(self.proj[0].weight)
        nn.init.zeros_(self.proj[0].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.proj(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + gamma) + beta


class FiLMCrossRouteFuse(nn.Module):
    """Cross-route fusion with explicit motion gating and FiLM magnification conditioning."""

    def __init__(self, ch_a: int, ch_b: int, ch_c: int, out_ch: int, cond_dim: int) -> None:
        super().__init__()
        self.proj = ConvBNAct(ch_a + ch_b + ch_c, out_ch, kernel_size=1)
        self.film = FiLMLayer(cond_dim, out_ch)
        self.se = SEBlock(out_ch)
        self.refine = ResSEBlock(out_ch, out_ch, stride=1)

    def forward(
        self,
        fa: torch.Tensor,
        fb: torch.Tensor,
        fc: torch.Tensor,
        has_motion: torch.Tensor,
        cond_emb: torch.Tensor,
    ) -> torch.Tensor:
        # Strictly zero Route B features for 1-frame static images (prevents BN bias leak)
        m_gate = has_motion.view(-1, 1, 1, 1).to(fb.dtype)
        fb_gated = fb * m_gate
        x = torch.cat([fa, fb_gated, fc], dim=1)
        x = self.proj(x)
        x = self.film(x, cond_emb)
        x = self.se(x)
        return self.refine(x)


class SafetyNetUniversal(nn.Module):
    """
    Universal Brand/Cell/Magnification-Agnostic Contamination Safety Net (v2.0).

    Inputs:
        route_a:    (B, 4, S, S) Local-Transmittance static morphology
        route_b:    (B, 8, S, S) Drift-compensated temporal motion (zeros if 1-frame)
        route_c:    (B, 4, S, S) Multi-scale polarity-aware optical scattering
        ruler_vec:  (B, 8)       Auto-Cell-Ruler native-pixel scale spectrum
        has_motion: (B,)         1.0 for multi-frame clip, 0.0 for static 1-frame image
        mag_idx:    (B,) long    0..3 for explicit 4x/10x/20x/40x, or -1 for "auto"
    """

    def __init__(self, num_classes: int = 6, num_mags: int = 4) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_mags = num_mags
        self.cond_dim = 48

        self.route_a = RouteAEncoder(in_ch=4)
        self.route_b = RouteBEncoder(in_ch=8)
        self.route_c = RouteCEncoder(in_ch=4)

        # Auto-Cell-Ruler + Route A Visual Magnification Estimator (128*2 + 8 = 264)
        self.mag_estimator = nn.Sequential(
            nn.Linear(128 * 2 + 8, 96),
            nn.LayerNorm(96),
            nn.SiLU(inplace=True),
            nn.Linear(96, num_mags),
        )

        # Conditioning embedding fusing [mag_probs(4), ruler_vec(8), has_motion(1)] = 13 -> 48
        self.cond_mlp = nn.Sequential(
            nn.Linear(num_mags + 8 + 1, self.cond_dim),
            nn.LayerNorm(self.cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.cond_dim, self.cond_dim),
            nn.SiLU(inplace=True),
        )

        # Multi-scale FiLM-conditioned cross-route fusion
        self.fuse1 = FiLMCrossRouteFuse(48, 40, 32, 64, self.cond_dim)   # S/4
        self.fuse2 = FiLMCrossRouteFuse(80, 64, 48, 96, self.cond_dim)   # S/8
        self.fuse3 = FiLMCrossRouteFuse(128, 96, 64, 144, self.cond_dim) # S/16

        # Top-down FPN spatial heatmap decoder
        self.lat3 = ConvBNAct(144, 64, kernel_size=1)
        self.lat2 = ConvBNAct(96, 64, kernel_size=1)
        self.lat1 = ConvBNAct(64, 64, kernel_size=1)

        self.dec2 = ConvBNAct(64, 64, kernel_size=3)
        self.dec1 = nn.Sequential(
            ConvBNAct(64, 48, kernel_size=3),
            ConvBNAct(48, 32, kernel_size=3),
        )
        self.heatmap_head = nn.Conv2d(32, 1, kernel_size=1)

        # Clip-level head: 144(avg) + 144(max) + 32(attn) + 4(hm_stats) + 48(cond_emb) = 372
        self.clip_mlp = nn.Sequential(
            nn.Linear(144 * 2 + 32 + 4 + self.cond_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(160, 80),
            nn.SiLU(inplace=True),
        )
        self.binary_head = nn.Linear(80, 1)
        self.class_head = nn.Linear(80, num_classes)

        # Learnable MIL spatial-to-clip residual skip
        self.mil_scale = nn.Parameter(torch.tensor(0.35))
        self.mil_bias = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        route_a: torch.Tensor,
        route_b: torch.Tensor,
        route_c: torch.Tensor,
        ruler_vec: torch.Tensor,
        has_motion: torch.Tensor,
        mag_idx: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = route_a.shape[0]
        a1, a2, a3 = self.route_a(route_a)
        b1, b2, b3 = self.route_b(route_b)
        c1, c2, c3 = self.route_c(route_c)

        # Estimate magnification from Auto-Cell-Ruler + Route A global morphology
        a_avg = F.adaptive_avg_pool2d(a3, 1).flatten(1)
        a_max = F.adaptive_max_pool2d(a3, 1).flatten(1)
        mag_logits = self.mag_estimator(torch.cat([a_avg, a_max, ruler_vec.to(a_avg.dtype)], dim=1))
        auto_mag_probs = torch.softmax(mag_logits.float(), dim=-1)

        if mag_idx is not None:
            # Explicit mag_idx in [0..3] uses exact one-hot; mag_idx < 0 uses auto_mag_probs
            is_explicit = (mag_idx >= 0) & (mag_idx < self.num_mags)
            safe_idx = torch.clamp(mag_idx, 0, self.num_mags - 1)
            one_hot = F.one_hot(safe_idx, num_classes=self.num_mags).float()
            mag_cond = torch.where(is_explicit.unsqueeze(-1), one_hot, auto_mag_probs)
        else:
            mag_cond = auto_mag_probs

        cond_in = torch.cat(
            [mag_cond, ruler_vec.float(), has_motion.float().unsqueeze(-1)], dim=1
        ).to(a_avg.dtype)
        cond_emb = self.cond_mlp(cond_in)

        # FiLM-conditioned cross-route fusion
        f1 = self.fuse1(a1, b1, c1, has_motion, cond_emb)
        f2 = self.fuse2(a2, b2, c2, has_motion, cond_emb)
        f3 = self.fuse3(a3, b3, c3, has_motion, cond_emb)

        # Top-down FPN spatial heatmap
        p3 = self.lat3(f3)
        p2 = self.dec2(
            self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.dec1(
            self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        )
        heatmap_logits = self.heatmap_head(p1)  # (B, 1, S/4, S/4)

        # Multi-instance spatial heatmap summary statistics
        flat_hm = heatmap_logits.view(bsz, -1)
        n_pix = flat_hm.shape[1]
        k_small = max(4, n_pix // 256)
        k_med = max(16, n_pix // 32)
        top_small = torch.topk(flat_hm, k=k_small, dim=1).values.mean(dim=1, keepdim=True)
        top_med = torch.topk(flat_hm, k=k_med, dim=1).values.mean(dim=1, keepdim=True)
        hm_max = flat_hm.max(dim=1, keepdim=True).values
        hm_mean = flat_hm.mean(dim=1, keepdim=True)
        hm_stats = torch.cat([hm_max, top_small, top_med, hm_mean], dim=1)

        # Attention-weighted spatial pooling + global bottleneck pooling
        attn_w = torch.softmax(flat_hm, dim=1).unsqueeze(1)
        p1_flat = p1.view(bsz, p1.shape[1], -1)
        attn_feat = torch.bmm(attn_w, p1_flat.transpose(1, 2)).squeeze(1)

        g_avg = F.adaptive_avg_pool2d(f3, 1).flatten(1)
        g_max = F.adaptive_max_pool2d(f3, 1).flatten(1)

        clip_feat = self.clip_mlp(
            torch.cat([g_avg, g_max, attn_feat, hm_stats, cond_emb], dim=1)
        )
        mil_peak = 0.70 * top_small.squeeze(-1) + 0.30 * hm_max.squeeze(-1)
        binary_logit = (
            self.binary_head(clip_feat).squeeze(-1)
            + F.softplus(self.mil_scale) * mil_peak
            + self.mil_bias
        )
        class_logits = self.class_head(clip_feat)

        return {
            "binary_logit": binary_logit,
            "class_logits": class_logits,
            "mag_logits": mag_logits,
            "heatmap_logits": heatmap_logits,
        }
