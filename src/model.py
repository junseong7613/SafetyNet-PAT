"""Hybrid 3-Route Neural Architecture: Route A (Static) + Route B (Motion) + Route C (Scattering)."""

from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = (kernel_size // 2) * dilation
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ResSEBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        dilation: int = 1,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(
            in_ch, out_ch, kernel_size=3, stride=stride, dilation=dilation
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                out_ch,
                out_ch,
                kernel_size=3,
                stride=1,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
        )
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        out = self.se(out)
        return self.act(out + self.shortcut(x))


class MultiScaleHyphaeBlock(nn.Module):
    """Multi-dilation context block capturing both compact budding yeast and elongated hyphae."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = channels // 2
        self.b1 = ConvBNAct(channels, mid, kernel_size=3, dilation=1)
        self.b2 = ConvBNAct(channels, mid, kernel_size=3, dilation=2)
        self.b3 = ConvBNAct(channels, mid, kernel_size=3, dilation=4)
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.se = SEBlock(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        out = self.se(self.fuse(cat))
        return self.act(x + out)


class RouteAEncoder(nn.Module):
    """Route A: Static Morphology spatial backbone (hyphae, budding yeast, cell context)."""

    def __init__(self, in_ch: int = 4) -> None:
        super().__init__()
        # Preserve fine budding-yeast necks and thin 1-2px hyphae before S/4 downsampling
        self.stem = nn.Sequential(
            ConvBNAct(in_ch, 24, kernel_size=3, stride=1),  # S
            ConvBNAct(24, 24, kernel_size=3, stride=2),  # S/2
            ResSEBlock(24, 28, stride=1),  # S/2 fine detail preservation
            ConvBNAct(28, 36, kernel_size=3, stride=2),  # S/4
        )
        self.stage1 = ResSEBlock(36, 48, stride=1)  # S/4
        self.stage2 = nn.Sequential(
            ResSEBlock(48, 80, stride=2),  # S/8
            MultiScaleHyphaeBlock(80),
        )
        self.stage3 = nn.Sequential(
            ResSEBlock(80, 128, stride=2),  # S/16
            MultiScaleHyphaeBlock(128),
        )

    def forward(self, x: torch.Tensor):
        f1 = self.stage1(self.stem(x))
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        return f1, f2, f3


class RouteBEncoder(nn.Module):
    """Route B: Spatiotemporal Motion encoder over drift-compensated 6-frame representations."""

    def __init__(self, in_ch: int = 8) -> None:
        super().__init__()
        # Separate temporal-diff stem (5 signed consecutive diffs) + motion stats (3 ch)
        self.diff_stem = nn.Sequential(
            ConvBNAct(5, 16, kernel_size=3, stride=1),
            ConvBNAct(16, 16, kernel_size=3, stride=2),  # S/2
        )
        self.stat_stem = nn.Sequential(
            ConvBNAct(in_ch - 5, 16, kernel_size=3, stride=2),  # S/2
        )
        self.mix = ConvBNAct(32, 32, kernel_size=3, stride=2)  # S/4
        self.stage1 = ResSEBlock(32, 40, stride=1)  # S/4
        self.stage2 = ResSEBlock(40, 64, stride=2)  # S/8
        self.stage3 = ResSEBlock(64, 96, stride=2)  # S/16

    def forward(self, x: torch.Tensor):
        diffs = x[:, :5]
        stats = x[:, 5:]
        d_feat = self.diff_stem(diffs)
        s_feat = self.stat_stem(stats)
        f0 = self.mix(torch.cat([d_feat, s_feat], dim=1))
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        return f1, f2, f3


class RouteCEncoder(nn.Module):
    """Route C: Multi-Scale Optical Scattering High-Pass encoder."""

    def __init__(self, in_ch: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(in_ch, 16, kernel_size=3, stride=1),  # S
            ConvBNAct(16, 20, kernel_size=3, stride=2),  # S/2
            ResSEBlock(20, 20, stride=1),  # S/2 fine scattering & ridge preservation
            ConvBNAct(20, 24, kernel_size=3, stride=2),  # S/4
        )
        self.stage1 = ResSEBlock(24, 32, stride=1)  # S/4
        self.stage2 = ResSEBlock(32, 48, stride=2)  # S/8
        self.stage3 = ResSEBlock(48, 64, stride=2)  # S/16

    def forward(self, x: torch.Tensor):
        f1 = self.stage1(self.stem(x))
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        return f1, f2, f3


class CrossRouteFuse(nn.Module):
    """Learnable cross-route fusion with channel attention gating."""

    def __init__(self, ch_a: int, ch_b: int, ch_c: int, out_ch: int) -> None:
        super().__init__()
        in_total = ch_a + ch_b + ch_c
        self.proj = ConvBNAct(in_total, out_ch, kernel_size=1)
        self.se = SEBlock(out_ch)
        self.refine = ResSEBlock(out_ch, out_ch, stride=1)

    def forward(
        self, fa: torch.Tensor, fb: torch.Tensor, fc: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat([fa, fb, fc], dim=1)
        x = self.se(self.proj(x))
        return self.refine(x)


class SafetyNetABC(nn.Module):
    """
    Hybrid Route A+B+C Contamination Safety Net.

    Outputs:
        - binary_logit: (B,) clip-level contamination logit
        - class_logits: (B, 5) [clean, debris, bacteria, yeast, fungi]
        - heatmap_logits: (B, 1, S/4, S/4) spatial contamination logit map
    """

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.route_a = RouteAEncoder(in_ch=4)
        self.route_b = RouteBEncoder(in_ch=8)
        self.route_c = RouteCEncoder(in_ch=4)

        # Multi-scale cross-route fusion
        self.fuse1 = CrossRouteFuse(48, 40, 32, 64)  # S/4
        self.fuse2 = CrossRouteFuse(80, 64, 48, 96)  # S/8
        self.fuse3 = CrossRouteFuse(128, 96, 64, 144)  # S/16

        # FPN top-down decoder for spatial heatmap
        self.lat3 = ConvBNAct(144, 64, kernel_size=1)
        self.lat2 = ConvBNAct(96, 64, kernel_size=1)
        self.lat1 = ConvBNAct(64, 64, kernel_size=1)

        self.dec2 = ConvBNAct(64, 64, kernel_size=3)
        self.dec1 = nn.Sequential(
            ConvBNAct(64, 48, kernel_size=3),
            ConvBNAct(48, 32, kernel_size=3),
        )
        self.heatmap_head = nn.Conv2d(32, 1, kernel_size=1)

        # Clip-level head fusing global avg/max + attention-pooled features + top-k spatial logits
        # 144 (avg) + 144 (max) + 32 (attn-pooled dec1) + 4 (spatial logit stats) = 324
        self.clip_mlp = nn.Sequential(
            nn.Linear(144 * 2 + 32 + 4, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
        )
        self.binary_head = nn.Linear(64, 1)
        self.class_head = nn.Linear(64, num_classes)
        # Learnable MIL residual coupling from localized spatial heatmap peaks to clip risk
        self.mil_scale = nn.Parameter(torch.tensor(0.35))
        self.mil_bias = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        route_a: torch.Tensor,
        route_b: torch.Tensor,
        route_c: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        a1, a2, a3 = self.route_a(route_a)
        b1, b2, b3 = self.route_b(route_b)
        c1, c2, c3 = self.route_c(route_c)

        f1 = self.fuse1(a1, b1, c1)  # (B, 64, S/4, S/4)
        f2 = self.fuse2(a2, b2, c2)  # (B, 96, S/8, S/8)
        f3 = self.fuse3(a3, b3, c3)  # (B, 144, S/16, S/16)

        # Top-down FPN
        p3 = self.lat3(f3)
        p2 = self.dec2(
            self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.dec1(
            self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        )

        heatmap_logits = self.heatmap_head(p1)  # (B, 1, S/4, S/4)

        # Spatial heatmap summary statistics (catch even tiny localized early colonies)
        b_sz = heatmap_logits.shape[0]
        flat_hm = heatmap_logits.view(b_sz, -1)  # (B, N)
        n_pix = flat_hm.shape[1]
        k_small = max(4, n_pix // 256)  # ~16 pixels at 64x64 (~0.4% FOV)
        k_med = max(16, n_pix // 32)  # ~128 pixels at 64x64 (~3% FOV)

        top_small = torch.topk(flat_hm, k=k_small, dim=1).values.mean(dim=1, keepdim=True)
        top_med = torch.topk(flat_hm, k=k_med, dim=1).values.mean(dim=1, keepdim=True)
        hm_max = flat_hm.max(dim=1, keepdim=True).values
        hm_mean = flat_hm.mean(dim=1, keepdim=True)
        hm_stats = torch.cat([hm_max, top_small, top_med, hm_mean], dim=1)  # (B, 4)

        # Attention-weighted pooling over p1 guided by heatmap_logits
        attn_w = torch.softmax(flat_hm, dim=1).unsqueeze(1)  # (B, 1, N)
        p1_flat = p1.view(b_sz, p1.shape[1], -1)  # (B, 32, N)
        attn_feat = torch.bmm(attn_w, p1_flat.transpose(1, 2)).squeeze(1)  # (B, 32)

        g_avg = F.adaptive_avg_pool2d(f3, 1).flatten(1)  # (B, 144)
        g_max = F.adaptive_max_pool2d(f3, 1).flatten(1)  # (B, 144)

        clip_feat = self.clip_mlp(torch.cat([g_avg, g_max, attn_feat, hm_stats], dim=1))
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
            "heatmap_logits": heatmap_logits,
        }
