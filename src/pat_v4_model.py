"""
SafetyNet-PAT v4.0 Architecture, Seamless Full-FOV Overlapping Flow Stitching,
6-State Phenotype Deconfounder & Continual Lab Adapter (src/pat_v4_model.py).

Strict Parameter Budget (<= 4.5M total across all 3 stages):
  - Stage 1 (SafetyNetUniversal v2.0, frozen):       2,127,040 params
  - Stage 2 (PATv4InstanceConfluencyUNet, 5-ch):     2,118,225 params
  - Stage 3 (PATv4Stage3MLP, 64-dim -> 6-state):       180,506 params
  ------------------------------------------------------------------
  Total SafetyNet-PAT v4.0 Parameters:               4,425,771 params (<= 4.5M!)
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features_universal import MAG_TO_IDX
from src.model import ConvBNAct, ResSEBlock, SEBlock
from src.pat_v3_model import MultiScaleContextBlock
from src.pat_v4_optics import (
    V4_CLASS_NAMES,
    V4_NUM_CLASSES,
    V4_TOKEN_DIM,
    detect_fine_particulate_debris,
    detect_hemocytometer_grid,
    erase_hemocytometer_grid_and_count,
    extract_pat_v4_5ch,
    extract_v4_object_features,
    preprocess_v4_frame,
)
from src.predictor import DEFAULT_UNIVERSAL_WEIGHTS, SafetyNetPredictor


WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_PAT_V4_WEIGHTS = WEIGHTS_DIR / "safety_net_pat_v4.pt"
DEFAULT_PAT_V4_ADAPTER_WEIGHTS = WEIGHTS_DIR / "safety_net_pat_v4_lab_adapter.pt"


# =============================================================================
# 1. Stage 2: 5-Channel Geodesic Flow + Boundary + True Confluency + 6-State U-Net
# =============================================================================
class PATv4InstanceConfluencyUNet(nn.Module):
    """
    Stage 2 v4.0 U-Net taking the 5-channel physical decomposition tensor (Ch0..Ch4)
    and predicting:
      - fg_logits        (1, H, W): foreground object occupancy
      - flow_pred        (2, H, W): geodesic unit flow [dy, dx] in [-1, 1]
      - boundary_logits  (1, H, W): intercellular cleft & membrane perimeter
      - confluency_logits(1, H, W): True Confluency Footprint (complete adherent sheet mask)
      - sem_logits       (6, H, W): 6-state phenotype logits
      - dec_feat        (32, H/2, W/2): deep ROI feature map for Stage 3
    """

    def __init__(self, in_ch: int = 5, num_classes: int = V4_NUM_CLASSES) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.num_classes = num_classes

        self.enc0 = nn.Sequential(
            ConvBNAct(in_ch, 32, kernel_size=3, stride=1),
            ResSEBlock(32, 32, stride=1),
        )
        self.enc1 = ResSEBlock(32, 48, stride=2)
        self.enc2 = nn.Sequential(
            ResSEBlock(48, 80, stride=2),
            ResSEBlock(80, 80, stride=1),
        )
        self.enc3 = nn.Sequential(
            ResSEBlock(80, 128, stride=2),
            ResSEBlock(128, 128, stride=1),
        )
        self.bottleneck = nn.Sequential(
            ResSEBlock(128, 160, stride=2),
            MultiScaleContextBlock(160),
        )

        self.up3 = ConvBNAct(160 + 128, 108, kernel_size=3)
        self.up2 = nn.Sequential(
            ConvBNAct(108 + 80, 80, kernel_size=3),
            SEBlock(80),
        )
        self.up1 = nn.Sequential(
            ConvBNAct(80 + 48, 56, kernel_size=3),
            ConvBNAct(56, 32, kernel_size=3),
        )
        self.up0 = nn.Sequential(
            ConvBNAct(32 + 32, 40, kernel_size=3),
            SEBlock(40),
            ResSEBlock(40, 32, stride=1),
        )

        self.fg_head = nn.Conv2d(32, 1, kernel_size=1)
        self.flow_head = nn.Conv2d(32, 2, kernel_size=1)
        self.boundary_head = nn.Conv2d(32, 1, kernel_size=1)
        self.confluency_head = nn.Conv2d(32, 1, kernel_size=1)
        self.sem_head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(e3)

        d3 = self.up3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.up2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        dec_feat = self.up1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        d0 = self.up0(torch.cat([F.interpolate(dec_feat, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], dim=1))

        return {
            "fg_logits": self.fg_head(d0),
            "flow_pred": torch.tanh(self.flow_head(d0)),
            "boundary_logits": self.boundary_head(d0),
            "confluency_logits": self.confluency_head(d0),
            "sem_logits": self.sem_head(d0),
            "dec_feat": dec_feat,
        }


# =============================================================================
# 2. Stage 3: 6-State Canonical O(M) MLP + Continual Lab Adapter
# =============================================================================
class PATv4Stage3MLP(nn.Module):
    """Canonical O(M) Single-Object 6-State Phenotype Deconfounder (~180K params)."""

    def __init__(self, in_dim: int = V4_TOKEN_DIM, hidden: int = 232, num_classes: int = V4_NUM_CLASSES) -> None:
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

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.net(tokens)


class PATv4LabAdapter(nn.Module):
    """
    Lightweight Continual Lab Adapter (Active Calibration, ~3.6K params).
    Zero-initialized residual logit correction added on top of frozen Stage 3 MLP
    so user click-corrections adapt to a novel cell line/microscope in <30s
    with Replay Regularization preventing catastrophic forgetting!
    """

    def __init__(self, in_dim: int = V4_TOKEN_DIM, bottleneck: int = 48, num_classes: int = V4_NUM_CLASSES) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, bottleneck)
        self.ln = nn.LayerNorm(bottleneck)
        self.fc2 = nn.Linear(bottleneck, num_classes)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.ln(self.fc1(tokens))))


# =============================================================================
# 3. Seamless Full-FOV Overlapping Flow Stitching + Float64 Geodesic Tracking
# =============================================================================
def _make_hann_blend_window(ph: int, pw: int, top_edge: bool, bot_edge: bool, left_edge: bool, right_edge: bool, overlap: int) -> np.ndarray:
    """2D separable cosine (Hann) ramp on interior tile overlaps; flat 1.0 on outer FOV edges."""
    ramp = max(12, overlap)
    wy = np.ones(ph, dtype=np.float32)
    wx = np.ones(pw, dtype=np.float32)
    t_r = 0.05 + 0.95 * 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, ramp, dtype=np.float32)))
    if not top_edge and ramp < ph:
        wy[:ramp] = t_r
    if not bot_edge and ramp < ph:
        wy[-ramp:] = t_r[::-1]
    if not left_edge and ramp < pw:
        wx[:ramp] = t_r
    if not right_edge and ramp < pw:
        wx[-ramp:] = t_r[::-1]
    return np.outer(wy, wx).astype(np.float32)


def _tile_starts(total: int, patch: int, overlap: int) -> List[int]:
    if total <= patch:
        return [0]
    stride = max(64, patch - overlap)
    starts = list(range(0, max(1, total - patch + 1), stride))
    if starts[-1] + patch < total:
        starts.append(total - patch)
    return sorted(set(starts))


@torch.no_grad()
def run_seamless_full_fov_stitching(
    stage2: PATv4InstanceConfluencyUNet,
    x_5ch: np.ndarray,
    device: str,
    patch_size: int = 512,
    overlap: int = 96,
    chunk_size: int = 4,
) -> Dict[str, np.ndarray]:
    """
    Seamless Full-FOV Overlapping Flow Stitching:
      Blends 512x512 overlapping patches' fg_prob, (dy, dx) flow, boundary_prob,
      confluency_prob, sem_probs, and dec_feat onto the full original resolution canvas
      using 2D Hann cosine windows BEFORE running float64 geodesic flow tracking ONCE!
    """
    _, h, w = x_5ch.shape

    # Fast single-pass path when image fits inside patch_size
    if h <= patch_size and w <= patch_size:
        pad_h = (16 - (h % 16)) % 16
        pad_w = (16 - (w % 16)) % 16
        if pad_h > 0 or pad_w > 0:
            x_pad = np.pad(x_5ch, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        else:
            x_pad = x_5ch
        xt = torch.from_numpy(x_pad).unsqueeze(0).to(device)
        if device == "xpu":
            with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                out = stage2(xt)
            torch.xpu.synchronize()
        else:
            out = stage2(xt)
        fg = torch.sigmoid(out["fg_logits"].float())[0, 0, :h, :w].cpu().numpy()
        fl = out["flow_pred"].float()[0, :, :h, :w].cpu().numpy()
        bp = torch.sigmoid(out["boundary_logits"].float())[0, 0, :h, :w].cpu().numpy()
        cf = torch.sigmoid(out["confluency_logits"].float())[0, 0, :h, :w].cpu().numpy()
        sm = torch.softmax(out["sem_logits"].float(), dim=1)[0, :, :h, :w].cpu().numpy()
        df = out["dec_feat"].float()[0, :, : max(1, h // 2), : max(1, w // 2)].cpu().numpy()
        del xt, out
        return {"fg_prob": fg, "flow_pred": fl, "boundary_prob": bp, "confluency_prob": cf, "sem_probs": sm, "dec_feat": df}

    # Ensure both dims are at least patch_size via reflection padding if one side < patch_size
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    x_work = np.pad(x_5ch, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect") if (pad_h > 0 or pad_w > 0) else x_5ch
    wh, ww = x_work.shape[1], x_work.shape[2]

    ys = _tile_starts(wh, patch_size, overlap)
    xs = _tile_starts(ww, patch_size, overlap)
    coords = [(y0, x0) for y0 in ys for x0 in xs]

    fg_acc = np.zeros((wh, ww), dtype=np.float32)
    fl_acc = np.zeros((2, wh, ww), dtype=np.float32)
    bp_acc = np.zeros((wh, ww), dtype=np.float32)
    cf_acc = np.zeros((wh, ww), dtype=np.float32)
    sm_acc = np.zeros((stage2.num_classes, wh, ww), dtype=np.float32)
    w_acc = np.zeros((wh, ww), dtype=np.float32)

    df_h, df_w = wh // 2, ww // 2
    df_acc = np.zeros((32, df_h, df_w), dtype=np.float32)
    df_w_acc = np.zeros((df_h, df_w), dtype=np.float32)

    cs = max(1, min(int(chunk_size), 4))  # Strictly <= 4 for 512x512 on 8GB Intel Arc XPU
    for start in range(0, len(coords), cs):
        batch_c = coords[start : start + cs]
        bsz = len(batch_c)
        xb = np.empty((bsz, stage2.in_ch, patch_size, patch_size), dtype=np.float32)
        for bi, (y0, x0) in enumerate(batch_c):
            xb[bi] = x_work[:, y0 : y0 + patch_size, x0 : x0 + patch_size]

        xt = torch.from_numpy(xb).to(device)
        if device == "xpu":
            with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                out = stage2(xt)
            torch.xpu.synchronize()
        else:
            out = stage2(xt)

        fg_b = torch.sigmoid(out["fg_logits"].float())[:, 0].cpu().numpy()
        fl_b = out["flow_pred"].float().cpu().numpy()
        bp_b = torch.sigmoid(out["boundary_logits"].float())[:, 0].cpu().numpy()
        cf_b = torch.sigmoid(out["confluency_logits"].float())[:, 0].cpu().numpy()
        sm_b = torch.softmax(out["sem_logits"].float(), dim=1).cpu().numpy()
        df_b = out["dec_feat"].float().cpu().numpy()
        del xt, out

        for bi, (y0, x0) in enumerate(batch_c):
            win = _make_hann_blend_window(
                patch_size, patch_size,
                top_edge=(y0 == 0), bot_edge=(y0 + patch_size >= wh),
                left_edge=(x0 == 0), right_edge=(x0 + patch_size >= ww),
                overlap=overlap,
            )
            y1, x1 = y0 + patch_size, x0 + patch_size
            fg_acc[y0:y1, x0:x1] += fg_b[bi] * win
            fl_acc[:, y0:y1, x0:x1] += fl_b[bi] * win[None, :, :]
            bp_acc[y0:y1, x0:x1] += bp_b[bi] * win
            cf_acc[y0:y1, x0:x1] += cf_b[bi] * win
            sm_acc[:, y0:y1, x0:x1] += sm_b[bi] * win[None, :, :]
            w_acc[y0:y1, x0:x1] += win

            dy0, dx0 = y0 // 2, x0 // 2
            dh_p, dw_p = df_b.shape[2], df_b.shape[3]
            win_d = cv2.resize(win, (dw_p, dh_p), interpolation=cv2.INTER_AREA)
            df_acc[:, dy0 : dy0 + dh_p, dx0 : dx0 + dw_p] += df_b[bi] * win_d[None, :, :]
            df_w_acc[dy0 : dy0 + dh_p, dx0 : dx0 + dw_p] += win_d

    w_safe = np.maximum(w_acc, 1e-6)
    fg = (fg_acc / w_safe)[:h, :w]
    fl = (fl_acc / w_safe[None, :, :])[:, :h, :w]
    bp = (bp_acc / w_safe)[:h, :w]
    cf = (cf_acc / w_safe)[:h, :w]
    sm = (sm_acc / w_safe[None, :, :])[:, :h, :w]
    df = (df_acc / np.maximum(df_w_acc, 1e-6)[None, :, :])[:, : max(1, h // 2), : max(1, w // 2)]
    return {"fg_prob": fg, "flow_pred": fl, "boundary_prob": bp, "confluency_prob": cf, "sem_probs": sm, "dec_feat": df}


def separate_instances_flow_v4_float64(
    fg_prob: np.ndarray,
    flow_pred: np.ndarray,
    boundary_prob: np.ndarray | None = None,
    sem_probs: np.ndarray | None = None,
    fg_thr: float = 0.56,
    sink_thr: int = 6,
    n_steps: int = 58,
    min_area: int = 22,
    sink_k: int = 5,
    soft_tau: float = 0.25,
    adaptive_sheet_merge: bool = True,
) -> np.ndarray:
    """
    Single-pass float64 geodesic unit-step flow tracking across the unified stitched full-FOV
    vector field with Morphology-Adaptive Sink Suppression/Merging (PAT v4.2):
      - Isolated small phase-bright spheres (connected area < 600*res_sc or Rounded-dominant)
        retain fine sink separation (sink_k=5, min_area=22).
      - Wide adherent cobblestone colony sheets (connected area >= 600*res_sc & Spread-dominant)
        widen minimum sink separation proportionally to resolution (sink_k_sheet=11 at 1024px)
        and absorb sub-cellular nucleolus/halo fragments into the parent soma.
    """
    h, w = fg_prob.shape
    fg_bin = fg_prob >= fg_thr
    fy, fx = np.nonzero(fg_bin)
    if len(fy) < min_area:
        return np.zeros((h, w), dtype=np.int32)

    dy = flow_pred[0].astype(np.float64, copy=False)
    dx = flow_pred[1].astype(np.float64, copy=False)
    mag = np.hypot(dy, dx)
    denom = np.maximum(mag, float(soft_tau))
    dy = dy / denom
    dx = dx / denom

    py = fy.astype(np.float64)
    px = fx.astype(np.float64)
    h_max = float(h - 1)
    w_max = float(w - 1)

    for _ in range(int(n_steps)):
        iy = np.clip(np.rint(py).astype(np.int32), 0, h - 1)
        ix = np.clip(np.rint(px).astype(np.int32), 0, w - 1)
        py = np.clip(py + dy[iy, ix], 0.0, h_max)
        px = np.clip(px + dx[iy, ix], 0.0, w_max)

    ey = np.clip(np.rint(py).astype(np.int32), 0, h - 1)
    ex = np.clip(np.rint(px).astype(np.int32), 0, w - 1)
    hist = np.zeros((h, w), dtype=np.int32)
    np.add.at(hist, (ey, ex), 1)

    # Identify multi-cell Adherent Colony Sheets vs Isolated Small Spheres
    res_sc = max(1.0, float(max(h, w)) / 512.0)
    sheet_mask = np.zeros((h, w), dtype=np.uint8)
    if adaptive_sheet_merge:
        min_sheet_area = int(round(600.0 * res_sc))
        n_fg_cc, fg_cc_lbl, fg_cc_st, _ = cv2.connectedComponentsWithStats(fg_bin.astype(np.uint8))
        for cid in range(1, n_fg_cc):
            c_area = int(fg_cc_st[cid, cv2.CC_STAT_AREA])
            if c_area < min_sheet_area:
                continue
            bx, by, bw, bh = int(fg_cc_st[cid, 0]), int(fg_cc_st[cid, 1]), int(fg_cc_st[cid, 2]), int(fg_cc_st[cid, 3])
            sub_c = fg_cc_lbl[by : by + bh, bx : bx + bw] == cid
            is_spread_sheet = True
            if sem_probs is not None:
                p_spr = float(np.mean(sem_probs[1, by : by + bh, bx : bx + bw][sub_c]))
                p_rnd = float(np.mean(sem_probs[2, by : by + bh, bx : bx + bw][sub_c]))
                # Preserve fine separation on clusters dominated by 10x rounded spheres
                if p_rnd > p_spr * 1.15 and c_area < int(round(3200.0 * res_sc)):
                    is_spread_sheet = False
            if is_spread_sheet:
                sheet_mask[by : by + bh, bx : bx + bw][sub_c] = 1

    sink_bin = (hist >= sink_thr).astype(np.uint8)
    kern_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sink_k, sink_k))
    sink_dil = cv2.dilate(sink_bin, kern_small)

    # Morphology-Adaptive Sink Merging strictly inside Adherent Colony Sheets (zero effect on isolated spheres!)
    if adaptive_sheet_merge and res_sc > 1.25 and np.any(sheet_mask):
        k_sheet = max(sink_k + 4, int(round(7.5 * res_sc)) | 1)  # 15x15 at 1024px (merges sub-15px nucleolus double-sinks!)
        kern_sheet = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sheet, k_sheet))
        sink_sheet_only = (sink_bin & sheet_mask).astype(np.uint8)
        sink_sheet_dil = cv2.dilate(sink_sheet_only, kern_sheet) & sheet_mask
        sink_dil = np.where(sheet_mask > 0, sink_sheet_dil, sink_dil).astype(np.uint8)

    _, sink_lbl = cv2.connectedComponents(sink_dil)

    pix_lbl = sink_lbl[ey, ex]
    max_u = int(pix_lbl.max())
    inst_map = np.zeros((h, w), dtype=np.int32)
    next_id = 1
    if max_u > 0:
        counts = np.bincount(pix_lbl, minlength=max_u + 1)
        keep = np.nonzero(counts[1:] >= min_area)[0] + 1
        if len(keep) > 0:
            lut = np.zeros(max_u + 1, dtype=np.int32)
            lut[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
            inst_map[fy, fx] = lut[pix_lbl]
            next_id = len(keep) + 1

    # Absorb sub-cellular nucleolus/halo fragments inside wide Adherent Colony Sheets into largest touching soma
    if adaptive_sheet_merge and res_sc > 1.25 and next_id > 2 and np.any(sheet_mask):
        min_sheet_cell_area = int(round(94.0 * res_sc * res_sc))  # ~376 px^2 (d~21.9px) at 1024px
        max_id_now = int(inst_map.max())
        id_counts = np.bincount(inst_map.ravel(), minlength=max_id_now + 1)
        # Process small sheet fragments from smallest to largest
        small_ids = [uid for uid in range(1, max_id_now + 1) if 0 < id_counts[uid] < min_sheet_cell_area]
        if small_ids:
            from scipy.ndimage import find_objects as _find_objs
            sl_list = _find_objs(inst_map)
            small_ids.sort(key=lambda u: int(id_counts[u]))
            for uid in small_ids:
                sl = sl_list[uid - 1] if uid - 1 < len(sl_list) else None
                if sl is None:
                    continue
                y1 = max(0, sl[0].start - 2)
                y2 = min(h, sl[0].stop + 2)
                x1 = max(0, sl[1].start - 2)
                x2 = min(w, sl[1].stop + 2)
                patch = inst_map[y1:y2, x1:x2]
                m_u = patch == uid
                if not np.any(m_u):
                    continue
                # Only absorb if strictly inside an adherent colony sheet
                if float(np.mean(sheet_mask[y1:y2, x1:x2][m_u])) < 0.65:
                    continue
                # Preserve genuine mitotic bright spheres or debris/microbes on top of sheet
                if sem_probs is not None:
                    p_rnd = float(np.mean(sem_probs[2, y1:y2, x1:x2][m_u]))
                    p_dm = float(np.mean(sem_probs[4, y1:y2, x1:x2][m_u] + sem_probs[5, y1:y2, x1:x2][m_u]))
                    if p_rnd >= 0.62 or p_dm >= 0.42:
                        continue
                # Find touching neighbor instances in the same sheet
                dil_u = cv2.dilate(m_u.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                nb_vals = patch[dil_u & (~m_u)]
                nb_vals = nb_vals[nb_vals > 0]
                if len(nb_vals) == 0:
                    continue
                # Merge into the neighbor sharing the longest boundary (ties broken by larger area)
                uniq_nb, cnt_nb = np.unique(nb_vals, return_counts=True)
                best_nb = int(uniq_nb[int(np.argmax(cnt_nb))])
                if best_nb != uid:
                    patch[m_u] = best_nb
                    id_counts[best_nb] += id_counts[uid]
                    id_counts[uid] = 0

    # Preserve isolated small debris/microbes that did not converge into a large cell sink
    unassigned = (fg_bin & (inst_map == 0)).astype(np.uint8)
    if int(unassigned.sum()) >= min_area:
        n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(unassigned)
        for cid in range(1, n_cc):
            area = int(cc_stats[cid, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            bx, by, bw, bh = int(cc_stats[cid, 0]), int(cc_stats[cid, 1]), int(cc_stats[cid, 2]), int(cc_stats[cid, 3])
            sub_m = cc_lbls[by : by + bh, bx : bx + bw] == cid
            if float(np.mean(fg_prob[by : by + bh, bx : bx + bw][sub_m])) < max(0.62, fg_thr + 0.10):
                continue
            y1p, y2p = max(0, by - 1), min(h, by + bh + 1)
            x1p, x2p = max(0, bx - 1), min(w, bx + bw + 1)
            touching = bool(np.any(inst_map[y1p:y2p, x1p:x2p] > 0))
            if touching and sem_probs is not None:
                # Classes 4 (coarse debris) + 5 (microbe)
                dm_p = float(np.mean(sem_probs[4, by : by + bh, bx : bx + bw][sub_m] + sem_probs[5, by : by + bh, bx : bx + bw][sub_m]))
                if dm_p < 0.35:
                    continue
            inst_map[by : by + bh, bx : bx + bw][sub_m] = next_id
            next_id += 1
    return inst_map


def consolidate_isolated_vacuolated_dead_islands(
    inst_map: np.ndarray,
    fg_prob: np.ndarray,
    aux_maps: Dict[str, Any],
    sem_probs: np.ndarray | None = None,
) -> Tuple[np.ndarray, set[int]]:
    """
    PAT v4.2 Defect-2 Fix: Island-level detection & consolidation of detached, porous /
    vacuolated degenerating dead cell bodies floating in empty media.

    Prevents a single giant vacuolated dead mass from bypassing Dead classification by being
    pre-fragmented into 2..6 small touching pieces around its internal dark crater/vacuole.
    Dual pure-physics pathways (topological hole + optical bright-rim/dark-crater vacuole) with
    strict flat-media moat guard (moat_g_std) and rounded-live/mitotic exclusion so healthy
    mitotic doublets, sphere clusters, and adherent mini-colonies are never falsely flagged.
    """
    h, w = inst_map.shape
    res_sc = max(1.0, float(max(h, w)) / 512.0)
    if res_sc < 1.3:
        return inst_map, set()
    min_isl_area = 550
    max_isl_area = 7500

    gray = aux_maps["gray"]
    ch2_soma = aux_maps["ch2_soma"]
    g_med = float(aux_maps.get("g_med", 0.5))
    lap_abs = np.abs(cv2.Laplacian(ch2_soma, cv2.CV_32F, ksize=3))

    # Gently close 7x7 so blebbing rim fragments around an internal vacuole form ONE island
    fg_raw = ((fg_prob >= 0.48) | (inst_map > 0)).astype(np.uint8)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_isl = cv2.morphologyEx(fg_raw, cv2.MORPH_CLOSE, k7)

    n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(fg_isl)
    out_inst = inst_map.copy()
    next_uid = int(out_inst.max()) + 1
    forced_dead_ids: set[int] = set()

    moat_r = max(8, int(round(5.0 * res_sc)))  # ~10px clean-media moat at 1024px
    k_moat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * moat_r + 1, 2 * moat_r + 1))
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    for cid in range(1, n_cc):
        raw_a = int(cc_st[cid, cv2.CC_STAT_AREA])
        if raw_a < min_isl_area or raw_a > max_isl_area:
            continue
        bx, by, bw, bh = int(cc_st[cid, 0]), int(cc_st[cid, 1]), int(cc_st[cid, 2]), int(cc_st[cid, 3])
        pad = moat_r + 6
        y1, y2 = max(0, by - pad), min(h, by + bh + pad)
        x1, x2 = max(0, bx - pad), min(w, bx + bw + pad)

        isl_local = (cc_lbl[y1:y2, x1:x2] == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(isl_local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        ext_cnt = max(cnts, key=cv2.contourArea)
        filled = np.zeros_like(isl_local)
        cv2.drawContours(filled, [ext_cnt], -1, 1, -1)
        filled_a = float(filled.sum())
        if filled_a < float(min_isl_area) or filled_a > float(max_isl_area):
            continue

        # 1. Strict isolation in optically flat empty media (rejects dense packed sphere fields!)
        dil_m = cv2.dilate(filled, k_moat)
        moat = (dil_m > 0) & (filled == 0)
        if int(moat.sum()) < 40:
            continue
        other_fg_moat = float(np.mean((fg_raw[y1:y2, x1:x2][moat] > 0) | (out_inst[y1:y2, x1:x2][moat] > 0)))
        if other_fg_moat > 0.16:
            continue
        g_patch = gray[y1:y2, x1:x2]
        moat_g_std = float(np.std(g_patch[moat]))
        if moat_g_std > 0.058:
            continue

        sub_uids = np.unique(out_inst[y1:y2, x1:x2][filled > 0])
        sub_uids = sub_uids[sub_uids > 0]
        if len(sub_uids) == 0 or len(sub_uids) > 6:
            continue

        # Exclude glowing rounded-live sphere clusters & healthy smooth mitotic doublets
        fg_in = (fg_raw[y1:y2, x1:x2] > 0) & (filled > 0)
        if int(fg_in.sum()) < 200:
            continue
        s2_rnd_fg = float(np.mean(sem_probs[2, y1:y2, x1:x2][fg_in])) if sem_probs is not None else 0.0
        s2_dead_fg = float(np.mean(sem_probs[3, y1:y2, x1:x2][fg_in])) if sem_probs is not None else 0.0
        if s2_rnd_fg >= 0.24:
            continue

        # Exclude elongated linear chains of cells (require compact-to-irregular swollen body)
        hull = cv2.convexHull(ext_cnt)
        hull_a = max(1.0, float(cv2.contourArea(hull)))
        hull_p = max(1.0, float(cv2.arcLength(hull, True)))
        perim = float(cv2.arcLength(ext_cnt, True))
        solidity = float(filled_a / hull_a)
        bleb_excess = float(max(0.0, perim / hull_p - 1.0))
        if solidity < 0.55:
            continue

        core_m = cv2.erode(filled, k_erode)
        if int(core_m.sum()) < 80:
            continue
        core_b = core_m > 0
        rim_m = (filled > 0) & (~core_b)

        s2_patch = ch2_soma[y1:y2, x1:x2]
        lp_patch = lap_abs[y1:y2, x1:x2]
        core_g = g_patch[core_b]
        rim_g = g_patch[rim_m] if np.any(rim_m) else core_g

        core_med_g = float(np.median(core_g))
        rim_p90_g = float(np.percentile(rim_g, 90))
        core_p10_g = float(np.percentile(core_g, 10))
        contrast_rim_core = float(rim_p90_g - core_p10_g)
        core_iqr_s2 = float(np.percentile(s2_patch[core_b], 85) - np.percentile(s2_patch[core_b], 15))
        core_lap_m = float(np.mean(lp_patch[core_b]))

        # Exclude uniform bright glowing live spheres / doublets
        if core_med_g >= g_med + 0.07:
            continue

        # 2. Measure BOTH topological aqueous vacuole hole AND optical sunken dark crater
        hole_m = (filled > 0) & (fg_prob[y1:y2, x1:x2] < 0.48)
        topo_hole_frac = float(np.sum(hole_m) / max(1.0, filled_a))

        aq_vac_pix = ((g_patch <= g_med + 0.025) | (g_patch <= rim_p90_g - 0.18)) & hole_m
        aq_vac_area = 0
        if np.any(aq_vac_pix):
            n_ac, _, ac_st, _ = cv2.connectedComponentsWithStats(aq_vac_pix.astype(np.uint8))
            if n_ac > 1:
                aq_vac_area = int(ac_st[1:, cv2.CC_STAT_AREA].max())

        dark_pix = ((g_patch <= g_med - 0.06) | (g_patch <= rim_p90_g - 0.22)) & core_b
        dark_vac_area = 0
        if np.any(dark_pix):
            n_dc, _, dc_st, _ = cv2.connectedComponentsWithStats(dark_pix.astype(np.uint8))
            if n_dc > 1:
                dark_vac_area = int(dc_st[1:, cv2.CC_STAT_AREA].max())

        # Path A: Genuine aqueous/dark topological vacuole pore punched inside an isolated compact body
        path_a = (
            topo_hole_frac >= 0.09
            and aq_vac_area >= 45
            and (core_iqr_s2 >= 0.22 or core_lap_m >= 0.09 or s2_dead_fg >= 0.15)
            and (filled_a >= 650.0 or topo_hole_frac >= 0.18)
        )
        # Path B: Swollen, blebbing detached vacuolated mass (blazing phase rim + deep sunken dark crater)
        path_b = (
            filled_a >= 850.0
            and contrast_rim_core >= 0.28
            and rim_p90_g >= g_med + 0.08
            and core_p10_g <= g_med - 0.06
            and dark_vac_area >= 65
            and core_iqr_s2 >= 0.35
            and (bleb_excess >= 0.08 or solidity <= 0.88 or len(sub_uids) >= 2 or s2_dead_fg >= 0.15)
        )

        if path_a or path_b:
            out_inst[y1:y2, x1:x2][filled > 0] = next_uid
            forced_dead_ids.add(next_uid)
            next_uid += 1

    return out_inst, forced_dead_ids


def compute_v4_microbe_evidence(
    s1_risk: float,
    sem_probs: np.ndarray,          # (6, H, W)
    probs_3: Optional[np.ndarray],  # (M, 6)
    obj_recs: List[Dict[str, Any]],
) -> np.ndarray:
    """6-scalar microbial evidence vector using Stage 1 + Stage 2 ch5 + Stage 3 cls5."""
    p5 = sem_probs[5]
    flat = p5.ravel()
    k = max(16, len(flat) // 400)
    s2_top = float(np.partition(flat, -k)[-k:].mean())
    s2_frac = float(np.tanh(float(np.mean(p5 > 0.45)) * 45.0))

    s3_max = s3_top2 = s3_area = 0.0
    if probs_3 is not None and len(probs_3) > 0:
        pm = probs_3[:, 5]
        s3_max = float(np.max(pm))
        s3_top2 = float(np.mean(np.partition(pm, -2)[-2:])) if len(pm) >= 2 else s3_max * 0.5
        preds = np.argmax(probs_3, axis=-1)
        for rec, pi in zip(obj_recs, preds):
            if int(pi) == 5:
                s3_area += float(rec["area"])
    return np.array([float(s1_risk), s2_top, s2_frac, s3_max, s3_top2, float(math.tanh(s3_area / 900.0))], dtype=np.float32)


# =============================================================================
# 4. Unified SafetyNet-PAT v4.0 Predictor (Seamless Full-FOV + 6-State + Adapter)
# =============================================================================
class PATv4Predictor:
    """
    SafetyNet-PAT v4.0 Unified Inference Engine (<= 4.5M total params):
      - Seamless Full-FOV Overlapping Flow Stitching (512x512 Hann-blended -> 1x float64 flow tracking)
      - True Confluency Footprint Head
      - 6-State Phenotype Classification (Spread Live / Rounded Live / Dead / Coarse Debris / Microbe / BG)
      - Rounding Stress Index (%) & Media Cleanliness Status (2..17px Fine Debris)
      - Optional Continual Lab Adapter (safety_net_pat_v4_lab_adapter.pt)
    """

    def __init__(
        self,
        v4_weights_path: str | Path | None = None,
        adapter_path: str | Path | None = None,
        stage1_predictor: SafetyNetPredictor | None = None,
    ) -> None:
        self.device = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
        # Reuse existing Stage 1 Universal predictor (frozen, never modified)
        self.s1 = stage1_predictor if stage1_predictor is not None else SafetyNetPredictor(weights_path=DEFAULT_UNIVERSAL_WEIGHTS)
        self.stage2 = PATv4InstanceConfluencyUNet(in_ch=5, num_classes=V4_NUM_CLASSES).to(self.device)
        self.stage3 = PATv4Stage3MLP(in_dim=V4_TOKEN_DIM, hidden=232, num_classes=V4_NUM_CLASSES).to(self.device)
        self.adapter: Optional[PATv4LabAdapter] = None

        self.flow_params: Dict[str, Any] = {
            "fg_thr": 0.56,
            "sink_thr": 6,
            "n_steps": 58,
            "min_area": 22,
            "sink_k": 5,
            "soft_tau": 0.25,
        }
        self.bg_logit_bias = 0.0
        self.conformal_coef = np.array([0.2, 3.0, 2.0, 2.0, 2.0, 1.5], dtype=np.float32)
        self.conformal_intercept = -5.5
        self.conformal_deadband = 0.42
        self.conformal_cal_scores = np.linspace(0.0, 0.05, 64, dtype=np.float32)
        self.conformal_cal_scores_lab: Optional[np.ndarray] = None
        self.version = "SafetyNet-PAT-v4.1-SeamlessFullFOV-GridAware-6State"

        w_p = Path(v4_weights_path) if v4_weights_path is not None else DEFAULT_PAT_V4_WEIGHTS
        if w_p.exists():
            ckpt = torch.load(w_p, map_location="cpu", weights_only=False)
            self.version = str(ckpt.get("version", self.version))
            self.stage2.load_state_dict(ckpt["stage2_state_dict"], strict=True)
            self.stage3.load_state_dict(ckpt["stage3_state_dict"], strict=True)
            if "flow_params" in ckpt:
                self.flow_params = dict(ckpt["flow_params"])
            self.bg_logit_bias = float(ckpt.get("bg_logit_bias", 0.0))
            if "conformal_coef" in ckpt:
                self.conformal_coef = np.asarray(ckpt["conformal_coef"], dtype=np.float32)
            self.conformal_intercept = float(ckpt.get("conformal_intercept", self.conformal_intercept))
            self.conformal_deadband = float(ckpt.get("conformal_deadband", self.conformal_deadband))
            if "conformal_cal_scores" in ckpt and len(ckpt["conformal_cal_scores"]) > 0:
                self.conformal_cal_scores = np.sort(np.asarray(ckpt["conformal_cal_scores"], dtype=np.float32))
            if "conformal_cal_scores_lab" in ckpt and len(ckpt["conformal_cal_scores_lab"]) > 0:
                self.conformal_cal_scores_lab = np.sort(np.asarray(ckpt["conformal_cal_scores_lab"], dtype=np.float32))

        self.stage2.eval()
        self.stage3.eval()
        self.reload_adapter(adapter_path if adapter_path is not None else DEFAULT_PAT_V4_ADAPTER_WEIGHTS)
        self._warmup()

    def reload_adapter(self, adapter_path: str | Path | None = None) -> bool:
        ap = Path(adapter_path) if adapter_path is not None else DEFAULT_PAT_V4_ADAPTER_WEIGHTS
        if ap.exists():
            ckpt = torch.load(ap, map_location="cpu", weights_only=False)
            adp = PATv4LabAdapter(in_dim=V4_TOKEN_DIM, bottleneck=int(ckpt.get("bottleneck", 48)), num_classes=V4_NUM_CLASSES).to(self.device)
            adp.load_state_dict(ckpt["adapter_state_dict"], strict=True)
            adp.eval()
            self.adapter = adp
            return True
        self.adapter = None
        return False

    def total_parameters(self) -> int:
        p1 = sum(p.numel() for p in self.s1.model.parameters())
        p2 = sum(p.numel() for p in self.stage2.parameters())
        p3 = sum(p.numel() for p in self.stage3.parameters())
        return int(p1 + p2 + p3)

    @torch.no_grad()
    def _warmup(self) -> None:
        x = torch.zeros((1, 5, 384, 384), dtype=torch.float32, device=self.device)
        t = torch.zeros((1, 4, V4_TOKEN_DIM), dtype=torch.float32, device=self.device)
        if self.device == "xpu":
            with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                _ = self.stage2(x)
            _ = self.stage3(t)
            torch.xpu.synchronize()
        else:
            _ = self.stage2(x)
            _ = self.stage3(t)

    def _conformal_p(self, nonconf: float) -> float:
        def _single_p(cal: np.ndarray) -> float:
            n = len(cal)
            if n == 0:
                return float(np.clip(1.0 - nonconf, 0.0, 1.0))
            idx = int(np.searchsorted(cal, nonconf, side="left"))
            return float(np.clip((1.0 + (n - idx)) / (n + 1.0), 0.0, 1.0))

        p_pub = _single_p(self.conformal_cal_scores)
        if self.conformal_cal_scores_lab is not None and len(self.conformal_cal_scores_lab) >= 10:
            # Group-Conditional / Max-Domain Split Conformal guarantee:
            # P(FP | Clean Public) <= alpha AND P(FP | Clean Wet-Lab) <= alpha simultaneously!
            p_lab = _single_p(self.conformal_cal_scores_lab)
            return float(max(p_pub, p_lab))
        return p_pub

    @torch.no_grad()
    def analyze_v4(
        self,
        frames: List[np.ndarray],
        magnification: str = "auto",
        alpha: float = 0.05,
        enable_vignette_crop: bool = True,
        enable_hud_mask: bool = False,
        seamless_stitch: bool = True,
        max_stitch_dim: int = 1280,
        return_tokens: bool = False,
        allow_grid_mode: bool = True,
        adaptive_sheet_merge: bool = True,
        enable_vacuole_island_fix: bool = True,
    ) -> Dict[str, Any]:
        """
        Full SafetyNet-PAT v4.0 analysis with Seamless Full-FOV Overlapping Flow Stitching,
        True Confluency Footprint, 6-State Phenotyping, Rounding Stress Index, & Media Cleanliness.
        """
        t0 = time.perf_counter()
        if not frames:
            raise ValueError("Empty frames")

        proc_frames = []
        pre_meta: Dict[str, Any] = {}
        mid_i = len(frames) // 2
        for fi, fr in enumerate(frames):
            cur, pm = preprocess_v4_frame(fr, enable_vignette_crop=enable_vignette_crop, enable_hud_mask=enable_hud_mask)
            proc_frames.append(cur)
            if fi == mid_i:
                pre_meta = pm

        ref = proc_frames[mid_i]
        orig_h, orig_w = ref.shape[:2]

        # Blank-frame fast guard (prevents blank DualView.tif from entering model)
        if float(np.std(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))) < 2.0:
            return {
                "version": self.version,
                "imaging_mode": "BLANK_FRAME",
                "grid_info": {"is_hemocytometer_grid": False},
                "qc_status": "REJECT_OUT_OF_FOCUS",
                "is_blank_frame": True,
                "adapter_active": self.adapter is not None,
                "device": self.device,
                "seamless_stitched": False,
                "orig_width": orig_w, "orig_height": orig_h,
                "cell_count_total": 0, "cell_count_live": 0, "spread_live_count": 0, "rounded_live_count": 0,
                "cell_count_dead": 0, "debris_count": 0, "coarse_debris_count": 0, "fine_debris_count": 0,
                "fine_debris_density_per_mpix": 0.0,
                "microbe_count": 0, "naive_unfiltered_count": 0,
                "viability": 0.0, "viability_pct": 0.0, "closed_world_viability_pct": 0.0,
                "rounding_stress_index_pct": 0.0, "true_confluency_pct": 0.0, "confluency_pct": 0.0,
                "debris_index": 0.0, "media_cleanliness_status": "CLEAN",
                "delta_count_bias_pct": 0.0, "delta_viability_bias_pp": 0.0,
                "is_contaminated": False, "risk_score": 0.0, "conformal_p_value": 1.0,
                "objects": [], "fine_debris_points": [], "confluency_polygons": [],
                "estimated_magnification": "10x",
                "class_map": np.zeros((orig_h, orig_w), dtype=np.uint8),
                "confluency_mask": np.zeros((orig_h, orig_w), dtype=np.uint8),
                "heatmap": np.zeros((orig_h, orig_w), dtype=np.float32),
                "preprocessed_bgr": ref,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                **pre_meta,
            }

        # Step 1 (v4.1): Automatic Neubauer Hemocytometer Glass Grid Detection & Dedicated Mode
        grid_info = detect_hemocytometer_grid(ref) if allow_grid_mode else {"is_hemocytometer_grid": False}
        if grid_info.get("is_hemocytometer_grid", False):
            g_res = erase_hemocytometer_grid_and_count(ref, grid_info)
            est_m = "10x" if magnification == "auto" else magnification
            return {
                "version": self.version,
                "adapter_active": self.adapter is not None,
                "device": self.device,
                "seamless_stitched": False,
                "orig_width": orig_w,
                "orig_height": orig_h,
                "estimated_magnification": est_m,
                "preprocessed_bgr": ref,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                **pre_meta,
                **g_res,
            }

        # Stage 1: Orthogonal SafetyNetUniversal prior + magnification estimation
        s1_res = self.s1.predict_clip(proc_frames, magnification=magnification)
        s1_risk = float(s1_res["risk_score"])
        s1_hm = s1_res["heatmap"]
        est_mag = str(s1_res["estimated_magnification"])

        # Working canvas for seamless full-FOV flow stitching:
        # Keeps 1024x768 & 1100x827 at 100% NATIVE resolution (zero downscale blur!),
        # only gently caps >1280px extreme camera captures to max_stitch_dim to stay <350ms on 8GB XPU.
        if seamless_stitch and max(orig_h, orig_w) > max_stitch_dim:
            sc_w = float(max_stitch_dim) / float(max(orig_h, orig_w))
            work_hw = (max(64, int(round(orig_h * sc_w))), max(64, int(round(orig_w * sc_w))))
        elif not seamless_stitch:
            work_hw = (384, 384)
        else:
            work_hw = (orig_h, orig_w)

        x_5ch, aux_maps = extract_pat_v4_5ch(ref, target_hw=work_hw)
        stitched = run_seamless_full_fov_stitching(
            self.stage2, x_5ch, self.device, patch_size=512, overlap=96, chunk_size=4
        )
        fg_p = stitched["fg_prob"]
        fl_p = stitched["flow_pred"]
        bp_p = stitched["boundary_prob"]
        cf_p = stitched["confluency_prob"]
        sem_p = stitched["sem_probs"]
        dec_f = stitched["dec_feat"]

        inst_w = separate_instances_flow_v4_float64(
            fg_p, fl_p, boundary_prob=bp_p, sem_probs=sem_p,
            adaptive_sheet_merge=adaptive_sheet_merge, **self.flow_params
        )
        forced_dead_ids: set[int] = set()
        if enable_vacuole_island_fix:
            inst_w, forced_dead_ids = consolidate_isolated_vacuolated_dead_islands(
                inst_w, fg_p, aux_maps, sem_probs=sem_p
            )
        obj_recs, tokens = extract_v4_object_features(
            inst_w, aux_maps, sem_p, dec_f, fg_p, fl_p, bp_p, cf_p, s1_heatmap=s1_hm
        )

        wh, ww = work_hw
        sx = orig_w / float(ww)
        sy = orig_h / float(wh)

        probs_3: Optional[np.ndarray] = None
        objects_out: List[Dict[str, Any]] = []
        class_map_v4 = np.zeros((wh, ww), dtype=np.uint8)
        class_map_v3 = np.zeros((wh, ww), dtype=np.uint8)
        cw_live = cw_tot = 0

        if len(obj_recs) > 0:
            tok_t = torch.from_numpy(tokens).unsqueeze(0).to(self.device)
            lg = self.stage3(tok_t)[0].float()
            if self.adapter is not None:
                lg = lg + self.adapter(tok_t)[0].float()
            if self.bg_logit_bias != 0.0:
                lg = lg.clone()
                lg[:, 0] = lg[:, 0] + self.bg_logit_bias
            if self.device == "xpu":
                torch.xpu.synchronize()
            lg_np = lg.cpu().numpy()
            probs_3 = torch.softmax(lg, dim=-1).cpu().numpy()
            del tok_t, lg

            max_uid = int(inst_w.max())
            lut_v4 = np.zeros(max_uid + 1, dtype=np.uint8)
            lut_v3 = np.zeros(max_uid + 1, dtype=np.uint8)
            for idx_o, (rec_o, pr_row, lg_row) in enumerate(zip(obj_recs, probs_3, lg_np)):
                uid = int(rec_o["inst_id"])
                is_vac_dead = uid in forced_dead_ids
                raw_cls = 3 if is_vac_dead else int(np.argmax(pr_row))
                if raw_cls == 0:
                    continue
                if 0 < uid <= max_uid:
                    lut_v4[uid] = raw_cls
                    # Backward-compatible v3 4-class map: {1,2}->1(Live), 3->2(Dead), 4->3(Debris), 5->4(Microbe)
                    lut_v3[uid] = 1 if raw_cls in (1, 2) else (raw_cls - 1)

                cw_tot += 1
                live_lg = max(float(lg_row[1]), float(lg_row[2]))
                if (not is_vac_dead) and live_lg >= float(lg_row[3]):
                    cw_live += 1

                # Compact contour polygon in original image coordinates
                x1, y1, x2, y2 = rec_o["bbox"]
                sub_m = (inst_w[y1 : y2 + 1, x1 : x2 + 1] == uid).astype(np.uint8)
                cnts, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                poly = []
                if cnts:
                    big = max(cnts, key=cv2.contourArea)
                    approx = cv2.approxPolyDP(big, epsilon=0.9, closed=True)
                    pts = approx.reshape(-1, 2)
                    poly = [[round((float(px) + x1) * sx, 1), round((float(py) + y1) * sy, 1)] for px, py in pts]

                cy_w, cx_w = rec_o["centroid"]
                conf_val = max(0.85, float(pr_row[3])) if is_vac_dead else float(pr_row[raw_cls])
                objects_out.append(
                    {
                        "obj_idx": idx_o,
                        "cls_v4": raw_cls,
                        "cls_name": V4_CLASS_NAMES[raw_cls],
                        "pred_class": 1 if raw_cls in (1, 2) else (raw_cls - 1),  # v3 compat
                        "cls": raw_cls,
                        "cx": round(float(cx_w * sx), 1),
                        "cy": round(float(cy_w * sy), 1),
                        "centroid": [float(cy_w * sy), float(cx_w * sx)],
                        "bbox": [int(round(x1 * sx)), int(round(y1 * sy)), int(round(x2 * sx)), int(round(y2 * sy))],
                        "r": round(float(rec_o["rad"] * math.sqrt(sx * sy)), 1),
                        "area_px": round(float(rec_o["area"] * sx * sy), 1),
                        "confidence": round(conf_val, 3),
                        "conf": round(conf_val, 3),
                        "halo_to_core_ratio": round(float(rec_o["halo_to_core_ratio"]), 3),
                        "circularity": round(float(rec_o["circularity"]), 3),
                        "vacuole_index": rec_o["vacuole_index"],
                        "blebbing_index": rec_o["blebbing_index"],
                        "is_vacuolated_dead_island": is_vac_dead,
                        "contour": poly,
                    }
                )
            class_map_v4 = lut_v4[inst_w]
            class_map_v3 = lut_v3[inst_w]

        # True Confluency Footprint Restoration (PAT v4.2):
        # Restores continuous shade-off colony interiors (cf_p >= 0.34 or fg_p >= 0.48) and
        # bridges 2..5px intercellular clefts STRICTLY inside multi-cell adherent colony sheets
        # (>= 600*res_sc px^2), without inflating sparse single spheres!
        res_sc = max(1.0, float(max(wh, ww)) / 512.0)
        cf_thr = 0.34 if adaptive_sheet_merge else 0.50
        raw_cell_cov = (
            (cf_p >= cf_thr)
            | (class_map_v4 == 1)
            | (class_map_v4 == 2)
            | (class_map_v4 == 3)
        ).astype(np.uint8)
        if adaptive_sheet_merge:
            # Close intercellular clefts & interior shade-off pinholes ONLY on wide adherent sheets!
            confl_mask_w = raw_cell_cov.copy()
            k_sh = max(7, int(round(6.5 * res_sc)) | 1)  # 13x13 at 1024px, 7x7 at 512px
            k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sh, k_sh))
            n_cf, cf_lbl, cf_st, _ = cv2.connectedComponentsWithStats(raw_cell_cov)
            min_sh_a = int(round(600.0 * res_sc))
            for cid in range(1, n_cf):
                if int(cf_st[cid, cv2.CC_STAT_AREA]) < min_sh_a:
                    continue
                bx, by, bw, bh = int(cf_st[cid, 0]), int(cf_st[cid, 1]), int(cf_st[cid, 2]), int(cf_st[cid, 3])
                pad_c = k_sh
                y1c, y2c = max(0, by - pad_c), min(wh, by + bh + pad_c)
                x1c, x2c = max(0, bx - pad_c), min(ww, bx + bw + pad_c)
                sub_s = (cf_lbl[y1c:y2c, x1c:x2c] == cid).astype(np.uint8)
                closed_s = cv2.morphologyEx(sub_s, cv2.MORPH_CLOSE, k_cl)
                # Fill small interior shade-off pinholes (<= 650*res_sc px^2) inside dense colony sheets
                inv_s = (1 - closed_s).astype(np.uint8)
                n_h, h_lbl, h_st, _ = cv2.connectedComponentsWithStats(inv_s)
                max_hole = int(round(650.0 * res_sc))
                for hid in range(1, n_h):
                    if int(h_st[hid, cv2.CC_STAT_AREA]) <= max_hole:
                        # Only fill strictly enclosed interior holes (not touching patch border)
                        hx, hy, hw_h, hh_h = int(h_st[hid, 0]), int(h_st[hid, 1]), int(h_st[hid, 2]), int(h_st[hid, 3])
                        if hx > 0 and hy > 0 and (hx + hw_h) < (x2c - x1c) and (hy + hh_h) < (y2c - y1c):
                            closed_s[h_lbl == hid] = 1
                confl_mask_w[y1c:y2c, x1c:x2c] = np.maximum(confl_mask_w[y1c:y2c, x1c:x2c], closed_s)
        else:
            confl_mask_w = raw_cell_cov
        true_confluency_pct = float(np.clip(100.0 * float(confl_mask_w.sum()) / float(max(1, wh * ww)), 0.0, 100.0))

        # 6-State Counts
        n_spread = sum(1 for o in objects_out if o["cls_v4"] == 1)
        n_rounded = sum(1 for o in objects_out if o["cls_v4"] == 2)
        n_dead = sum(1 for o in objects_out if o["cls_v4"] == 3)
        n_coarse_deb = sum(1 for o in objects_out if o["cls_v4"] == 4)
        n_mic = sum(1 for o in objects_out if o["cls_v4"] == 5)

        n_live = n_spread + n_rounded
        n_tot = n_live + n_dead
        n_naive = n_tot + n_coarse_deb + n_mic

        viab = float(n_live / n_tot) if n_tot > 0 else 0.0
        cw_viab = float(cw_live / cw_tot) if cw_tot > 0 else viab
        rounding_stress_pct = float(100.0 * n_rounded / max(1, n_live)) if n_live > 0 else 0.0
        coarse_debris_idx = float(np.clip(n_coarse_deb / float(max(1, n_tot + n_coarse_deb)), 0.0, 1.0))

        # Fine Particulate Debris (2..17px) strictly in cell-free media + Media Cleanliness Status
        fine_info = detect_fine_particulate_debris(aux_maps, confl_mask_w, coarse_debris_index=coarse_debris_idx)
        # Scale fine debris points to original image coordinates
        fine_pts_orig = [
            {"cx": round(pt["cx"] * sx, 1), "cy": round(pt["cy"] * sy, 1), "r": round(pt["r"] * math.sqrt(sx * sy), 1), "area": pt["area"]}
            for pt in fine_info["fine_debris_points"]
        ]

        # Split Conformal Contamination Risk (strictly hardened against bright lamellipodia!)
        ev_feat = compute_v4_microbe_evidence(s1_risk, sem_p, probs_3, obj_recs)
        conf_logit = float(np.dot(ev_feat, self.conformal_coef) + self.conformal_intercept)
        conf_risk = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, conf_logit)))))
        nonconf = max(0.0, conf_risk - self.conformal_deadband)
        conf_p = self._conformal_p(nonconf)
        is_contam = bool(conf_p <= float(alpha))

        # Resize masks & heatmap to original resolution
        mic_hm = cv2.resize(sem_p[5], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        combined_hm = np.clip(0.15 * s1_hm + 0.85 * mic_hm, 0.0, 1.0).astype(np.float32)
        cm_v3_orig = cv2.resize(class_map_v3, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) if (wh, ww) != (orig_h, orig_w) else class_map_v3
        confl_orig = cv2.resize(confl_mask_w, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) if (wh, ww) != (orig_h, orig_w) else confl_mask_w

        # Confluency outline polygons for UI overlay
        c_cnts, _ = cv2.findContours(confl_orig, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        confl_polys = []
        for cc in c_cnts:
            if cv2.contourArea(cc) < 80:
                continue
            ap = cv2.approxPolyDP(cc, epsilon=2.2, closed=True).reshape(-1, 2)
            if len(ap) >= 3:
                confl_polys.append([[int(p[0]), int(p[1])] for p in ap])

        d_cnt_bias = (n_naive - n_tot) / float(max(1, n_tot)) * 100.0
        d_viab_bias = (viab - cw_viab) * 100.0
        lat_ms = (time.perf_counter() - t0) * 1000.0

        out: Dict[str, Any] = {
            "version": self.version,
            "imaging_mode": "CULTURE_PLATE",
            "grid_info": grid_info,
            "adapter_active": self.adapter is not None,
            "device": self.device,
            "seamless_stitched": bool(seamless_stitch),
            "orig_width": orig_w,
            "orig_height": orig_h,
            "estimated_magnification": est_mag if magnification == "auto" else magnification,
            "cell_count_total": n_tot,
            "cell_count_live": n_live,
            "spread_live_count": n_spread,
            "rounded_live_count": n_rounded,
            "cell_count_dead": n_dead,
            "debris_count": n_coarse_deb,
            "coarse_debris_count": n_coarse_deb,
            "fine_debris_count": int(fine_info["fine_debris_count"]),
            "fine_debris_density_per_mpix": float(fine_info["fine_debris_density_per_mpix"]),
            "media_cleanliness_status": str(fine_info["media_cleanliness_status"]),
            "microbe_count": n_mic,
            "naive_unfiltered_count": n_naive,
            "viability": viab,
            "viability_pct": round(viab * 100.0, 2),
            "closed_world_viability_pct": round(cw_viab * 100.0, 2),
            "rounding_stress_index_pct": round(rounding_stress_pct, 2),
            "true_confluency_pct": round(true_confluency_pct, 2),
            "confluency_pct": round(true_confluency_pct, 2),
            "debris_index": round(coarse_debris_idx, 4),
            "delta_count_bias_pct": round(d_cnt_bias, 2),
            "delta_viability_bias_pp": round(d_viab_bias, 2),
            "is_contaminated": is_contam,
            "risk_score": round(conf_risk, 4),
            "conformal_p_value": round(conf_p, 4),
            "objects": objects_out,
            "fine_debris_points": fine_pts_orig,
            "confluency_polygons": confl_polys[:120],
            "class_map": cm_v3_orig,
            "confluency_mask": confl_orig,
            "heatmap": combined_hm,
            "preprocessed_bgr": ref,
            "latency_ms": round(lat_ms, 2),
            **pre_meta,
        }
        if return_tokens:
            out["_tokens"] = tokens
            out["_obj_recs"] = obj_recs
        return out
