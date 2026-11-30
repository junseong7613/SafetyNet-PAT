"""
SafetyNet-PAT v7.0 End-to-End XPU Training Pipeline (src/train_pat_v7.py):
  - Phase A: Style-Modulated Panoptic Flow ResU-Net + Continuous Scale Regressor (~3.74M params)
             trained from scratch on multi-domain (LIVECell Train+Val + NeurIPS Training-labeled +
             public_train_v3) with Exact Batched XPU Topological Heat-Diffusion Flow targets,
             100% XPU Polarity-Invariant 4-Ch inputs, Dual-Scale Canonical+Wide Zoom, Polarity
             Inversion, Blur, and Shot-Noise Augmentations.
  - Phase B: Compact High-Res Stage-1 Microbe/Contamination Branch (~0.30M params) trained on
             public_train_v3 (clean vs bacteria/yeast/fungi + heavy debris hard negatives) +
             LIVECell/NeurIPS clean FOV hard negatives.
  - Phase C: Internal-Val Flow Parameter Calibration + Stage-3 6-State+Bg Deconfounder MLP (~0.18M)
             + Mondrian Split Conformal Calibrator -> frozen `src/weights/safety_net_pat_v7.pt`.

Strict Guardrails Enforced:
  - 0.00% Leakage: Reads ONLY `data/pat_v7_corpus/v7_manifest.json` (verified 0 SHA-256 overlap
    with LIVECell Test, NeurIPS Tuning, test_vault_pat_v3, HCT116_Locked_Test, Tier-3).
  - Preserves ALL frozen checkpoints (v3.11, Canonical, v4.2, v5.0, v6.0) 100% untouched.
  - Total parameters strictly <= 4.50M (actual: ~4.22M).
  - Intel Arc 130V XPU safe: autocast('xpu', float16), AdamW(foreach=False),
    clip_grad_norm_(..., foreach=False), torch.xpu.synchronize(), batch_size <= 8, num_workers=0.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["PYTHONUNBUFFERED"] = "1"
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
from scipy.ndimage import find_objects
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from cellpose.metrics import average_precision as cp_average_precision

from src.eval_academic_standards import read_image_bgr, relabel_compact
from src.pat_v7_model import (
    DEFAULT_PAT_V7_WEIGHTS,
    PATv7MicrobeBranch,
    PATv7Stage3MLP,
    PanopticFlowResUNet,
    compute_v7_microbe_evidence,
    decode_euler_flows_xpu,
    run_v7_seamless_tiling,
)
from src.pat_v7_optics import (
    V7_NUM_STAGE3_CLASSES,
    V7_TOKEN_DIM,
    compute_heat_diffusion_flows_batch_torch,
    compute_v7_focus_telemetry,
    extract_polarity_invariant_4ch_torch,
    extract_v7_object_features,
    get_polarity_4ch_module,
)


CORPUS_MANIFEST = ROOT_DIR / "data" / "pat_v7_corpus" / "v7_manifest.json"
EXP_V7_DIR = ROOT_DIR / "experiments" / "pat_v7"
STAGE2_CKPT = EXP_V7_DIR / "v7_stage2_best.pt"
STAGE1_CKPT = EXP_V7_DIR / "v7_stage1_mic_best.pt"

FROZEN_LEGACY_WEIGHTS = {
    "v3_11": ROOT_DIR / "src" / "weights" / "safety_net_pat_v3.pt",
    "canonical": ROOT_DIR / "src" / "weights" / "safety_net_pat_canonical.pt",
    "v4_2": ROOT_DIR / "src" / "weights" / "safety_net_pat_v4_2.pt",
    "v5_0": ROOT_DIR / "src" / "weights" / "safety_net_pat_v5.pt",
    "v6_0": ROOT_DIR / "src" / "weights" / "safety_net_pat_v6.pt",
}


def get_device() -> str:
    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_legacy_hashes() -> Dict[str, str]:
    return {k: sha256_file(p) for k, p in FROZEN_LEGACY_WEIGHTS.items() if p.exists()}


def verify_legacy_hashes(before: Dict[str, str]) -> None:
    after = snapshot_legacy_hashes()
    assert before == after, f"LEGACY FROZEN WEIGHTS MODIFIED! before={before}, after={after}"


def _load_sample_arrays(rec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    img = read_image_bgr(ROOT_DIR / rec["image_path"])
    mp = ROOT_DIR / rec["mask_path"]
    if mp.suffix == ".npz":
        inst = np.load(str(mp))["inst"].astype(np.int32)
    else:
        inst = np.load(str(mp)).astype(np.int32)
    cls_m = None
    if rec.get("cls_path"):
        cp = ROOT_DIR / rec["cls_path"]
        if cp.exists():
            cls_m = np.load(str(cp)).astype(np.uint8)
    return img, inst, cls_m


def _map_cls4_to_sem4(inst: np.ndarray, cls_m: Optional[np.ndarray]) -> np.ndarray:
    """
    Map pixel ground truth to Stage-2 4-class semantic target:
      0: Background
      1: Live Cell
      2: Dead Cell
      3: Debris / Microbe
    """
    if cls_m is None:
        return (inst > 0).astype(np.int64)
    sem = np.zeros(inst.shape, dtype=np.int64)
    sem[cls_m == 1] = 1
    sem[cls_m == 2] = 2
    sem[(cls_m == 3) | (cls_m == 4)] = 3
    # Ensure every labeled instance pixel has a valid foreground semantic class
    unlabeled_fg = (inst > 0) & (sem == 0)
    if np.any(unlabeled_fg):
        sem[unlabeled_fg] = 1
    return sem


def _map_public_inst_to_6state(inst_gt: np.ndarray, cls_gt: np.ndarray, cohort: str) -> List[Dict[str, Any]]:
    """
    Extract GT objects with 6-state phenotype labels from public_train_v3:
      1: Spread Live     (adherent / elongated / lower circularity live)
      2: Rounded Live    (suspension / mitotic / round live)
      3: Dead Cell       (cls == 2)
      4: Coarse Debris   (cls == 3, area >= 65 px^2)
      5: Fine Debris     (cls == 3, area <  65 px^2)
      6: Microbe         (cls == 4)
    """
    is_susp = "suspension" in cohort.lower()
    objs: List[Dict[str, Any]] = []
    slices = find_objects(inst_gt)
    for uid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub = inst_gt[sl] == uid
        area = int(sub.sum())
        if area < 6:
            continue
        vals = cls_gt[sl][sub]
        vals = vals[vals > 0]
        if len(vals) == 0:
            continue
        c4 = int(np.bincount(vals).argmax())
        ys, xs = np.nonzero(sub)
        cy = float(sl[0].start + ys.mean())
        cx = float(sl[1].start + xs.mean())
        r = math.sqrt(area / math.pi)

        if c4 == 1:
            # Spread Live vs Rounded Live
            cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            circ = 0.85
            if cnts:
                per = max(1.0, float(cv2.arcLength(max(cnts, key=cv2.contourArea), True)))
                circ = float(4.0 * math.pi * area / (per * per))
            cls7 = 2 if (is_susp or (circ >= 0.80 and area <= 420)) else 1
        elif c4 == 2:
            cls7 = 3
        elif c4 == 3:
            cls7 = 4 if area >= 65 else 5
        elif c4 == 4:
            cls7 = 6
        else:
            continue

        objs.append({"cy": cy, "cx": cx, "r": r, "area": area, "cls7": cls7, "cls4": c4})

    # Capture any unsegmented microbe connected components in cls_gt == 4
    unseg = ((cls_gt == 4) & (inst_gt == 0)).astype(np.uint8)
    if int(unseg.sum()) >= 6:
        n_cc, cc_l, cc_s, _ = cv2.connectedComponentsWithStats(unseg)
        for cid in range(1, n_cc):
            a = int(cc_s[cid, cv2.CC_STAT_AREA])
            if a >= 6:
                bx, by, bw, bh = int(cc_s[cid, 0]), int(cc_s[cid, 1]), int(cc_s[cid, 2]), int(cc_s[cid, 3])
                ys, xs = np.nonzero(cc_l[by : by + bh, bx : bx + bw] == cid)
                objs.append({
                    "cy": float(by + ys.mean()),
                    "cx": float(bx + xs.mean()),
                    "r": math.sqrt(a / math.pi),
                    "area": a,
                    "cls7": 6,
                    "cls4": 4,
                })
    return objs


# =============================================================================
# 1. Multi-Domain Augmented 256x256 Crop Dataset for Stage-2 Panoptic Flow ResU-Net
# =============================================================================
class PATv7Stage2Dataset(Dataset):
    """
    256x256 multi-domain crop dataset with Dual-Scale Canonical+Wide Zoom, Polarity Inversion,
    Random Blur (up to sigma=2.2px for Track 3 robustness), Shot Noise, and Rotation/Flips.
    Returns raw BGR float32 crop + compact int32 instance mask + 4-ch semantic mask + true log_diam!
    (4-ch polarity preprocessing & batched heat-diffusion flows run directly on XPU!)
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        crop_size: int = 256,
        augment: bool = True,
        seed: int = 7070,
    ) -> None:
        self.records = records
        self.crop_size = int(crop_size)
        self.augment = bool(augment)
        self.base_seed = int(seed)
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        rng = np.random.default_rng(self.base_seed + self.epoch * 100003 + idx * 97)

        img, inst, cls_m = _load_sample_arrays(rec)
        h, w = img.shape[:2]
        med_d = float(rec.get("median_diam_px", 24.0))
        if med_d < 5.0:
            med_d = 24.0

        # Dual-Scale Strategy:
        #   - 70% Canonical scale normalization toward 27.0 px (+/- jitter) -> sharp AP_75 boundaries!
        #   - 30% Wide scale sampling -> accurate continuous log_diam regression across [8..100] px!
        if self.augment:
            if rng.random() < 0.72:
                base_sc = 27.0 / max(med_d, 6.0)
                jitter = math.exp(float(rng.uniform(math.log(0.62), math.log(1.55))))
                scale = float(np.clip(base_sc * jitter, 0.35, 2.20))
            else:
                scale = float(math.exp(rng.uniform(math.log(0.65), math.log(1.45))))
        else:
            scale = 1.0

        if abs(scale - 1.0) > 0.03:
            nh = max(self.crop_size, int(round(h * scale)))
            nw = max(self.crop_size, int(round(w * scale)))
            # Cap extreme upscale memory for huge tiles
            if max(nh, nw) > 2048:
                f_cap = 2048.0 / float(max(nh, nw))
                scale *= f_cap
                nh = max(self.crop_size, int(round(h * scale)))
                nw = max(self.crop_size, int(round(w * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            img = cv2.resize(img, (nw, nh), interpolation=interp)
            inst = cv2.resize(inst.astype(np.int32), (nw, nh), interpolation=cv2.INTER_NEAREST)
            if cls_m is not None:
                cls_m = cv2.resize(cls_m, (nw, nh), interpolation=cv2.INTER_NEAREST)
            h, w = nh, nw

        # Pad if smaller than crop_size
        cs = self.crop_size
        if h < cs or w < cs:
            ph = max(0, cs - h)
            pw = max(0, cs - w)
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            inst = cv2.copyMakeBorder(inst, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            if cls_m is not None:
                cls_m = cv2.copyMakeBorder(cls_m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            h, w = img.shape[:2]

        # Foreground-biased random crop (85% centered near an object, 15% uniform random)
        if self.augment:
            if rng.random() < 0.85 and np.any(inst > 0):
                fg_ys, fg_xs = np.nonzero(inst > 0)
                pick = int(rng.integers(0, len(fg_ys)))
                cy, cx = int(fg_ys[pick]), int(fg_xs[pick])
                y0 = int(np.clip(cy - cs // 2 + int(rng.integers(-cs // 4, cs // 4 + 1)), 0, h - cs))
                x0 = int(np.clip(cx - cs // 2 + int(rng.integers(-cs // 4, cs // 4 + 1)), 0, w - cs))
            else:
                y0 = int(rng.integers(0, h - cs + 1))
                x0 = int(rng.integers(0, w - cs + 1))
        else:
            y0 = (h - cs) // 2
            x0 = (w - cs) // 2

        img_c = img[y0 : y0 + cs, x0 : x0 + cs].copy()
        inst_c = inst[y0 : y0 + cs, x0 : x0 + cs].copy()
        cls_c = cls_m[y0 : y0 + cs, x0 : x0 + cs].copy() if cls_m is not None else None

        # Geometric augmentations (flips + 90 deg rotations)
        if self.augment:
            if rng.random() < 0.5:
                img_c = np.ascontiguousarray(img_c[:, ::-1])
                inst_c = np.ascontiguousarray(inst_c[:, ::-1])
                if cls_c is not None:
                    cls_c = np.ascontiguousarray(cls_c[:, ::-1])
            if rng.random() < 0.5:
                img_c = np.ascontiguousarray(img_c[::-1, :])
                inst_c = np.ascontiguousarray(inst_c[::-1, :])
                if cls_c is not None:
                    cls_c = np.ascontiguousarray(cls_c[::-1, :])
            k_rot = int(rng.integers(0, 4))
            if k_rot > 0:
                img_c = np.ascontiguousarray(np.rot90(img_c, k_rot))
                inst_c = np.ascontiguousarray(np.rot90(inst_c, k_rot))
                if cls_c is not None:
                    cls_c = np.ascontiguousarray(np.rot90(cls_c, k_rot))

            # Photometric & Polarity-Invariance Augmentations
            im_f = img_c.astype(np.float32) * (1.0 / 255.0)
            # 1) Polarity inversion (25% prob -> unifies dark PhC / bright BF / DIC / fluorescence!)
            #    Note: skip polarity inversion on public_train_v3 Dead/Debris half the time to keep halo sign cue!
            inv_p = 0.12 if rec["has_full_sem"] else 0.28
            if rng.random() < inv_p:
                im_f = 1.0 - im_f
            # 2) Gamma & linear contrast/brightness
            if rng.random() < 0.75:
                gam = float(rng.uniform(0.68, 1.48))
                im_f = np.power(np.clip(im_f, 1e-5, 1.0), gam)
            if rng.random() < 0.70:
                alpha_c = float(rng.uniform(0.70, 1.35))
                beta_c = float(rng.uniform(-0.12, 0.12))
                im_f = np.clip((im_f - 0.5) * alpha_c + 0.5 + beta_c, 0.0, 1.0)
            # 3) Mild-to-moderate optical defocus blur (22% prob -> dramatically lowers Track 3 raw AURC!)
            if rng.random() < 0.22:
                sig_b = float(rng.uniform(0.5, 2.1))
                im_f = cv2.GaussianBlur(im_f, (0, 0), sig_b)
            # 4) Camera 1px shot noise (25% prob)
            if rng.random() < 0.25:
                sig_n = float(rng.uniform(0.008, 0.055))
                im_f = np.clip(im_f + rng.normal(0.0, sig_n, size=im_f.shape).astype(np.float32), 0.0, 1.0)
            # 5) Subtle illumination shading ramp (20% prob)
            if rng.random() < 0.20:
                yy = np.linspace(-1.0, 1.0, cs, dtype=np.float32)[:, None]
                xx = np.linspace(-1.0, 1.0, cs, dtype=np.float32)[None, :]
                ramp = 1.0 + float(rng.uniform(-0.22, 0.22)) * xx + float(rng.uniform(-0.22, 0.22)) * yy
                im_f = np.clip(im_f * ramp[:, :, None], 0.0, 1.0)
            img_t = im_f.transpose(2, 0, 1).astype(np.float32)
        else:
            img_t = (img_c.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)

        inst_c = relabel_compact(inst_c)
        sem_c = _map_cls4_to_sem4(inst_c, cls_c)
        fg_c = (inst_c > 0).astype(np.float32)

        # Compute exact post-scale median diameter in this crop for continuous log_diam regression
        max_id = int(inst_c.max())
        if max_id >= 2:
            cnts = np.bincount(inst_c.ravel(), minlength=max_id + 1)[1:]
            v_cnts = cnts[cnts >= 8]
            if len(v_cnts) >= 2:
                crop_diam = float(np.median(2.0 * np.sqrt(v_cnts.astype(np.float64) / math.pi)))
                has_diam = 1.0
            else:
                crop_diam = float(np.clip(med_d * scale, 6.0, 120.0))
                has_diam = 0.5
        else:
            crop_diam = float(np.clip(med_d * scale, 6.0, 120.0))
            has_diam = 0.25 if max_id == 1 else 0.0

        return {
            "img": torch.from_numpy(np.ascontiguousarray(img_t)),
            "inst": torch.from_numpy(np.ascontiguousarray(inst_c.astype(np.int32))),
            "fg": torch.from_numpy(np.ascontiguousarray(fg_c)),
            "sem": torch.from_numpy(np.ascontiguousarray(sem_c)),
            "has_full_sem": torch.tensor(1.0 if rec["has_full_sem"] else 0.0, dtype=torch.float32),
            "log_diam": torch.tensor(math.log(max(5.0, min(140.0, crop_diam))), dtype=torch.float32),
            "has_diam": torch.tensor(has_diam, dtype=torch.float32),
        }


# =============================================================================
# 2. Multi-Task Panoptic Flow + Foreground + Semantic + Log-Diam Loss
# =============================================================================
def compute_v7_stage2_loss(
    out: Dict[str, torch.Tensor],
    fg_t: torch.Tensor,
    flow_t: torch.Tensor,
    sem_t: torch.Tensor,
    has_full_sem: torch.Tensor,
    log_diam_t: torch.Tensor,
    has_diam: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Combined loss for Style-Modulated Panoptic Flow ResU-Net:
      - L_flow: Foreground-focused L2 MSE + background zero-flow anchor against exact unit heat-diffusion flows
      - L_fg:   BCEWithLogits + Soft Dice on all-object Panoptic foreground
      - L_sem:  4-ch Cross-Entropy (weight 1.0 on full-semantic public_train_v3; weight 0.20 binary live/bg on LC/NeurIPS)
      - L_diam: Smooth-L1 loss on continuous log_diam_px regression
    """
    fg_lg = out["fg_logits"].float()[:, 0]      # (B, H, W)
    fl_pr = out["flow_pred"].float()            # (B, 2, H, W)
    sm_lg = out["sem_logits"].float()           # (B, 4, H, W)
    ld_pr = out["log_diam_pred"].float()[:, 0]  # (B,)

    # 1) Flow L2 Loss (exact Cellpose-style strong foreground flow supervision)
    sq_err = (fl_pr - flow_t) ** 2
    fg_m = (fg_t > 0.5).float().unsqueeze(1)  # (B, 1, H, W)
    bg_m = 1.0 - fg_m
    loss_fl_fg = (sq_err * fg_m).sum() / torch.clamp(fg_m.sum() * 2.0, min=1.0)
    loss_fl_bg = (sq_err * bg_m).sum() / torch.clamp(bg_m.sum() * 2.0, min=1.0)
    loss_flow = 2.6 * loss_fl_fg + 0.22 * loss_fl_bg

    # 2) Foreground BCE + Soft Dice Loss
    loss_bce = F.binary_cross_entropy_with_logits(fg_lg, fg_t)
    fg_pr = torch.sigmoid(fg_lg)
    inter = (fg_pr * fg_t).sum(dim=(1, 2))
    denom = fg_pr.sum(dim=(1, 2)) + fg_t.sum(dim=(1, 2)) + 1.0
    loss_dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()
    loss_fg = 0.65 * loss_bce + 0.55 * loss_dice

    # 3) Panoptic 4-Channel Semantic Prior Loss (respecting domain label completeness!)
    cls_w = torch.tensor([0.65, 1.00, 1.85, 1.85], device=sm_lg.device, dtype=torch.float32)
    ce_pix = F.cross_entropy(sm_lg, sem_t, weight=cls_w, reduction="none")  # (B, H, W)
    per_img_w = torch.where(has_full_sem > 0.5, torch.ones_like(has_full_sem), torch.full_like(has_full_sem, 0.20))
    loss_sem = (ce_pix.mean(dim=(1, 2)) * per_img_w).mean()

    # 4) Continuous Log-Diameter Smooth-L1 Loss
    d_err = F.smooth_l1_loss(ld_pr, log_diam_t, beta=0.15, reduction="none")
    loss_diam = (d_err * has_diam).sum() / torch.clamp(has_diam.sum(), min=1.0)

    total = loss_flow + loss_fg + 0.45 * loss_sem + 0.30 * loss_diam
    return total, {
        "tot": float(total.detach().item()),
        "fl": float(loss_flow.detach().item()),
        "fg": float(loss_fg.detach().item()),
        "sem": float(loss_sem.detach().item()),
        "diam": float(loss_diam.detach().item()),
    }


# =============================================================================
# 3. Domain-Balanced Sampler Weights (40% LIVECell / 30% NeurIPS / 30% public_train_v3)
# =============================================================================
def build_domain_balanced_weights(train_recs: List[Dict[str, Any]]) -> List[float]:
    """
    Domain & sub-cohort balanced weights:
      - 40% LIVECell Train+Val (balanced equally across all 8 cell lines!)
      - 30% NeurIPS Training-labeled (70% label-free transmitted, 30% stained/fluorescence)
      - 30% public_train_v3 (balanced equally across all 4 cohorts!)
    """
    sub_counts: Counter = Counter()
    sub_keys: List[str] = []
    for r in train_recs:
        sk = f"{r['domain']}::{r['cell_line']}"
        sub_keys.append(sk)
        sub_counts[sk] += 1

    lc_keys = sorted(k for k in sub_counts if k.startswith("livecell_trainval::"))
    nr_keys = sorted(k for k in sub_counts if k.startswith("neurips_train::"))
    p3_keys = sorted(k for k in sub_counts if k.startswith("public_train_v3::"))

    target_mass: Dict[str, float] = {}
    for k in lc_keys:
        target_mass[k] = 0.40 / max(1, len(lc_keys))
    for k in nr_keys:
        if "label_free" in k:
            target_mass[k] = 0.21
        else:
            target_mass[k] = 0.09
    for k in p3_keys:
        target_mass[k] = 0.30 / max(1, len(p3_keys))

    weights = [target_mass.get(sk, 0.01) / float(sub_counts[sk]) for sk in sub_keys]
    return weights


# =============================================================================
# 4. Internal-Val Segmentation F1@0.50 & AP_75 Probe (Strictly Zero Test Leakage!)
# =============================================================================
@torch.no_grad()
def evaluate_internal_val_seg(
    stage2: PanopticFlowResUNet,
    stage1_mic: PATv7MicrobeBranch,
    val_probe_recs: List[Dict[str, Any]],
    device: str,
    fg_thr: float = 0.50,
    flow_mse_thr: float = 0.65,
) -> Dict[str, float]:
    stage2.eval()
    stage1_mic.eval()
    by_dom_f1: Dict[str, List[float]] = defaultdict(list)
    by_dom_ap75: Dict[str, List[float]] = defaultdict(list)

    for r in val_probe_recs:
        img, gt_inst, _ = _load_sample_arrays(r)
        gt_inst = relabel_compact(gt_inst)
        if int(gt_inst.max()) == 0:
            continue
        x4 = extract_polarity_invariant_4ch_torch(img, device=device, is_bgr=True)
        st = run_v7_seamless_tiling(stage2, stage1_mic, x4, device=device, patch_size=512, overlap=96, chunk_size=4)
        pr_inst, _, _ = decode_euler_flows_xpu(
            st["fg_prob"], st["flow_pred"], device=device,
            fg_thr=fg_thr, n_steps=200, min_area=12, flow_mse_thr=flow_mse_thr,
        )
        ap, tp, fp, fn = cp_average_precision(gt_inst, relabel_compact(pr_inst), threshold=[0.50, 0.75])
        tp50, fp50, fn50 = float(tp[0]), float(fp[0]), float(fn[0])
        f1 = (2.0 * tp50 / (2.0 * tp50 + fp50 + fn50)) if (2.0 * tp50 + fp50 + fn50) > 0 else 1.0
        ap75 = float(np.nan_to_num(ap[1], nan=0.0))
        by_dom_f1[r["domain"]].append(f1)
        by_dom_ap75[r["domain"]].append(ap75)

    out: Dict[str, float] = {}
    all_f1, all_ap75 = [], []
    for d in sorted(by_dom_f1.keys()):
        out[f"{d}_f1_50"] = round(float(np.mean(by_dom_f1[d])), 4)
        out[f"{d}_ap_75"] = round(float(np.mean(by_dom_ap75[d])), 4)
        all_f1.extend(by_dom_f1[d])
        all_ap75.extend(by_dom_ap75[d])
    out["mean_f1_50"] = round(float(np.mean(all_f1)) if all_f1 else 0.0, 4)
    out["mean_ap_75"] = round(float(np.mean(all_ap75)) if all_ap75 else 0.0, 4)
    return out


# =============================================================================
# 5. Phase B: Compact Stage-1 Microbe & Contamination Branch Trainer (~0.30M params)
# =============================================================================
class MicrobeBranchDataset(Dataset):
    def __init__(self, recs: List[Dict[str, Any]], work_size: int = 384, augment: bool = True, seed: int = 8080) -> None:
        self.recs = recs
        self.work_size = work_size
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.recs[idx]
        rng = np.random.default_rng(self.seed + self.epoch * 99991 + idx * 53)
        img, _, cls_m = _load_sample_arrays(rec)
        ws = self.work_size
        h, w = img.shape[:2]

        if cls_m is not None:
            mic_m = (cls_m == 4).astype(np.float32)
            y_fov = 1.0 if int((cls_m == 4).sum()) >= 8 else 0.0
        else:
            mic_m = np.zeros((h, w), dtype=np.float32)
            y_fov = 0.0

        # Resize or random crop to work_size
        if h != ws or w != ws:
            if h >= ws and w >= ws and y_fov == 0.0 and self.augment:
                y0 = int(rng.integers(0, h - ws + 1))
                x0 = int(rng.integers(0, w - ws + 1))
                img = img[y0 : y0 + ws, x0 : x0 + ws]
                mic_m = mic_m[y0 : y0 + ws, x0 : x0 + ws]
            else:
                img = cv2.resize(img, (ws, ws), interpolation=cv2.INTER_AREA)
                mic_m = cv2.resize(mic_m, (ws, ws), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if rng.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                mic_m = np.ascontiguousarray(mic_m[:, ::-1])
            if rng.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
                mic_m = np.ascontiguousarray(mic_m[::-1, :])
            k = int(rng.integers(0, 4))
            if k > 0:
                img = np.ascontiguousarray(np.rot90(img, k))
                mic_m = np.ascontiguousarray(np.rot90(mic_m, k))
            im_f = img.astype(np.float32) * (1.0 / 255.0)
            if rng.random() < 0.65:
                im_f = np.clip((im_f - 0.5) * float(rng.uniform(0.75, 1.30)) + 0.5 + float(rng.uniform(-0.10, 0.10)), 0.0, 1.0)
            if rng.random() < 0.25:
                im_f = np.clip(im_f + rng.normal(0.0, float(rng.uniform(0.005, 0.035)), im_f.shape).astype(np.float32), 0.0, 1.0)
            img_t = im_f.transpose(2, 0, 1)
        else:
            img_t = (img.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)

        return {
            "img": torch.from_numpy(np.ascontiguousarray(img_t)),
            "mic": torch.from_numpy(np.ascontiguousarray(mic_m)),
            "y_fov": torch.tensor(y_fov, dtype=torch.float32),
        }


def train_stage1_microbe_branch(
    train_recs: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    device: str,
    epochs: int = 16,
    batch_size: int = 8,
    seed: int = 8080,
) -> PATv7MicrobeBranch:
    print(f"\n=== Phase B: Training Compact Stage-1 Microbe Branch ({epochs} epochs, device={device}) ===", flush=True)
    model = PATv7MicrobeBranch(in_ch=4).to(device)
    print(f"  Stage-1 Microbe Branch params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    if STAGE1_CKPT.exists():
        ck = torch.load(STAGE1_CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"  [Resume] Loaded Stage-1 Microbe Branch from {STAGE1_CKPT} (val_f1={ck.get('val_f1', 0):.4f})", flush=True)
        return model

    # Use all public_train_v3 train + 200 clean LIVECell + 150 clean NeurIPS hard negatives
    p3_tr = [r for r in train_recs if r["domain"] == "public_train_v3"]
    lc_tr = [r for r in train_recs if r["domain"] == "livecell_trainval"][::15][:220]
    nr_tr = [r for r in train_recs if r["domain"] == "neurips_train"][::5][:160]
    tr_pool = p3_tr + lc_tr + nr_tr

    p3_va = [r for r in val_recs if r["domain"] == "public_train_v3"]
    lc_va = [r for r in val_recs if r["domain"] == "livecell_trainval"][::10][:35]
    va_pool = p3_va + lc_va

    # Balance contaminated (40%) vs clean hard-debris (30%) vs clean cells (30%)
    n_pos = sum(1 for r in tr_pool if r.get("is_contaminated", False))
    n_deb_neg = sum(1 for r in tr_pool if (not r.get("is_contaminated", False)) and r.get("official_split", "") in ("debris_vs_dead_real", "deconfound_pat_stress"))
    n_other_neg = len(tr_pool) - n_pos - n_deb_neg
    w_list = []
    for r in tr_pool:
        if r.get("is_contaminated", False):
            w_list.append(0.40 / max(1, n_pos))
        elif r.get("official_split", "") in ("debris_vs_dead_real", "deconfound_pat_stress"):
            w_list.append(0.32 / max(1, n_deb_neg))
        else:
            w_list.append(0.28 / max(1, n_other_neg))
    print(f"  Microbe train pool: total={len(tr_pool)} (pos={n_pos}, hard_deb_neg={n_deb_neg}, other_neg={n_other_neg}) | val={len(va_pool)}", flush=True)

    preproc = get_polarity_4ch_module(device)
    tr_ds = MicrobeBranchDataset(tr_pool, work_size=384, augment=True, seed=seed)
    va_ds = MicrobeBranchDataset(va_pool, work_size=384, augment=False, seed=seed + 1)
    sampler = WeightedRandomSampler(w_list, num_samples=1200, replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=8e-4, eps=1e-6, foreach=False)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
    pos_w_pix = torch.tensor([10.0], device=device, dtype=torch.float32)

    best_score = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        tr_ds.set_epoch(ep)
        model.train()
        tr_loss = 0.0
        n_b = 0
        for batch in tr_loader:
            img_b = batch["img"].to(device)
            mic_b = batch["mic"].to(device)
            yf_b = batch["y_fov"].to(device)
            x4 = preproc(img_b, is_bgr=True)

            opt.zero_grad(set_to_none=True)
            if device == "xpu":
                with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                    out = model(x4)
            else:
                out = model(x4)

            m_lg = out["microbe_logits"].float()[:, 0]
            f_lg = out["fov_contam_logit"].float()[:, 0]
            l_pix = F.binary_cross_entropy_with_logits(m_lg, mic_b, pos_weight=pos_w_pix)
            # Soft dice on positive contaminated samples
            mp = torch.sigmoid(m_lg)
            inter = (mp * mic_b).sum(dim=(1, 2))
            den = mp.sum(dim=(1, 2)) + mic_b.sum(dim=(1, 2)) + 1.0
            l_dice = ((1.0 - (2.0 * inter + 1.0) / den) * yf_b).sum() / torch.clamp(yf_b.sum(), min=1.0)
            l_fov = F.binary_cross_entropy_with_logits(f_lg, yf_b, pos_weight=torch.tensor([1.6], device=device))
            loss = l_pix + 0.55 * l_dice + 1.10 * l_fov

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue

            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5, foreach=False)
            if torch.isfinite(gn):
                opt.step()
            if device == "xpu":
                torch.xpu.synchronize()
            tr_loss += float(loss.detach().item())
            n_b += 1
        sch.step()

        # Evaluate on Internal Val
        model.eval()
        tp = fp = fn = tn = 0
        with torch.no_grad():
            for batch in va_loader:
                x4 = preproc(batch["img"].to(device), is_bgr=True)
                if device == "xpu":
                    with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                        out = model(x4)
                    torch.xpu.synchronize()
                else:
                    out = model(x4)
                pr = (torch.sigmoid(out["fov_contam_logit"].float()[:, 0]) >= 0.50).cpu().numpy()
                gt = (batch["y_fov"].numpy() > 0.5)
                tp += int(np.sum(pr & gt))
                fp += int(np.sum(pr & (~gt)))
                fn += int(np.sum((~pr) & gt))
                tn += int(np.sum((~pr) & (~gt)))

        sens = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        f1_c = 2 * tp / max(1, 2 * tp + fp + fn)
        print(
            f"  [Stage-1 Microbe Ep {ep:02d}/{epochs}] loss={tr_loss/max(1,n_b):.4f} | "
            f"Val Sens={sens*100:.1f}% Spec={spec*100:.1f}% F1={f1_c:.4f} (TP={tp} FP={fp} FN={fn} TN={tn}) | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        sc = 0.55 * f1_c + 0.45 * min(sens, spec)
        if sc >= best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    torch.save({"state_dict": best_state, "val_f1": best_score}, STAGE1_CKPT)
    print(f"  [Stage-1 Microbe Saved] -> {STAGE1_CKPT} (best_score={best_score:.4f})", flush=True)
    return model


# =============================================================================
# 6. Phase C: Stage-3 6-State+Bg MLP Training & Mondrian Split Conformal Calibration
# =============================================================================
@torch.no_grad()
def _extract_stage3_bags(
    stage2: PanopticFlowResUNet,
    stage1_mic: PATv7MicrobeBranch,
    recs: List[Dict[str, Any]],
    flow_params: Dict[str, Any],
    device: str,
) -> List[Dict[str, Any]]:
    stage2.eval()
    stage1_mic.eval()
    items: List[Dict[str, Any]] = []

    for idx, r in enumerate(recs, start=1):
        img, inst_gt, cls_gt = _load_sample_arrays(r)
        h, w = img.shape[:2]
        x4_t = extract_polarity_invariant_4ch_torch(img, device=device, is_bgr=True)
        st = run_v7_seamless_tiling(stage2, stage1_mic, x4_t, device=device, patch_size=512, overlap=96, chunk_size=4)
        inst_p, fmse_p, _ = decode_euler_flows_xpu(
            st["fg_prob"], st["flow_pred"], device=device,
            fg_thr=float(flow_params["fg_thr"]),
            n_steps=int(flow_params["n_steps"]),
            min_area=int(flow_params["min_area"]),
            flow_mse_thr=float(flow_params["flow_mse_thr"]),
            sink_min_votes=int(flow_params["sink_min_votes"]),
        )

        fg_np = st["fg_prob"].cpu().numpy()
        sem_np = st["sem_probs"].cpu().numpy()
        dec_np = st["dec_feat"].cpu().numpy()
        s1_hm = st["s1_hm"].cpu().numpy()
        x4_np = x4_t[0].cpu().numpy()
        gray_f = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
        ftel = compute_v7_focus_telemetry(img)

        obj_recs, toks = extract_v7_object_features(
            inst_map=inst_p, x4_np=x4_np, sem_probs=sem_np, fg_prob=fg_np,
            flow_mse_map=fmse_p, dec_feat=dec_np, s1_heatmap=s1_hm,
            gray_f32=gray_f, band_info=ftel["band_info"],
        )

        if cls_gt is not None:
            gt_objs = _map_public_inst_to_6state(inst_gt, cls_gt, r.get("official_split", ""))
            is_contam = bool(r.get("is_contaminated", False))
        else:
            # Clean LIVECell/NeurIPS hard negatives for Conformal calibration (all cells = live, zero microbes)
            gt_objs = []
            is_contam = False

        # Match predicted objects to GT objects by IoU / centroid proximity
        lbls = np.zeros(len(obj_recs), dtype=np.int64)
        if cls_gt is not None and obj_recs and gt_objs:
            pairs = []
            for gi, g in enumerate(gt_objs):
                tol = max(12.0, 1.35 * g["r"])
                for pi, pr in enumerate(obj_recs):
                    d = math.hypot(g["cy"] - pr["centroid"][0], g["cx"] - pr["centroid"][1])
                    if d <= tol:
                        pairs.append((d, gi, pi))
            pairs.sort(key=lambda x: x[0])
            mg, mp = set(), set()
            for _, gi, pi in pairs:
                if gi in mg or pi in mp:
                    continue
                mg.add(gi)
                mp.add(pi)
                lbls[pi] = gt_objs[gi]["cls7"]
        elif cls_gt is None and len(obj_recs) > 0:
            lbls[:] = 1  # Clean mammalian cells

        gt_live = sum(1 for g in gt_objs if g["cls7"] in (1, 2))
        gt_dead = sum(1 for g in gt_objs if g["cls7"] == 3)

        items.append({
            "domain": r["domain"],
            "cohort": r.get("official_split", r["domain"]),
            "has_full_sem": bool(r["has_full_sem"]),
            "is_contaminated": is_contam,
            "s1_fov_prob": float(st["s1_fov_prob"]),
            "s1_hm": s1_hm,
            "sem_probs": sem_np,
            "obj_recs": obj_recs,
            "toks": toks.astype(np.float32),
            "lbls": lbls,
            "gt_live": gt_live,
            "gt_dead": gt_dead,
        })
        if idx % 150 == 0 or idx == len(recs):
            print(f"    [Stage-3 Bag Extraction] {idx}/{len(recs)} images processed...", flush=True)
    return items


def train_stage3_and_conformal(
    stage2: PanopticFlowResUNet,
    stage1_mic: PATv7MicrobeBranch,
    train_recs: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    flow_params: Dict[str, Any],
    device: str,
    epochs: int = 44,
    seed: int = 7070,
) -> Dict[str, Any]:
    print(f"\n=== Phase C: Stage-3 6-State+Bg MLP & Mondrian Conformal Calibration ===", flush=True)
    p3_tr = [r for r in train_recs if r["domain"] == "public_train_v3"]
    p3_va = [r for r in val_recs if r["domain"] == "public_train_v3"]

    # Balanced subset of public_train_v3 train (up to 240/cohort = ~960 images) + ALL public_train_v3 val
    by_coh: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in p3_tr:
        by_coh[r["official_split"]].append(r)
    s3_tr_recs: List[Dict[str, Any]] = []
    for cl in by_coh.values():
        step = max(1, len(cl) // 240)
        s3_tr_recs.extend(cl[::step][:240])

    # Clean LIVECell & NeurIPS Val hard-negatives strictly for Conformal zero-FP calibration
    lc_va_clean = [r for r in val_recs if r["domain"] == "livecell_trainval"][::12][:30]
    nr_va_clean = [r for r in val_recs if r["domain"] == "neurips_train"][::5][:20]

    print(
        f"  Extracting Stage-3 bags: tr_p3={len(s3_tr_recs)}, val_p3={len(p3_va)}, "
        f"val_clean_hardneg={len(lc_va_clean)+len(nr_va_clean)}...",
        flush=True,
    )
    tr_items = _extract_stage3_bags(stage2, stage1_mic, s3_tr_recs, flow_params, device)
    val_items = _extract_stage3_bags(stage2, stage1_mic, p3_va, flow_params, device)
    clean_hn_items = _extract_stage3_bags(stage2, stage1_mic, lc_va_clean + nr_va_clean, flow_params, device)

    # Split internal Val 50/50 -> va_s3_select (Stage-3 model selection) & va_conformal_cal (strict conformal calibration!)
    va_s3_sel = val_items[::2]
    va_conf_cal = val_items[1::2] + clean_hn_items

    stage3 = PATv7Stage3MLP(in_dim=V7_TOKEN_DIM, hidden=232, num_classes=V7_NUM_STAGE3_CLASSES).to(device)
    print(f"  Stage-3 6-State+Bg MLP params: {sum(p.numel() for p in stage3.parameters()):,}", flush=True)

    bags = [
        (it["toks"], it["lbls"], it["gt_live"], it["gt_dead"])
        for it in tr_items
        if len(it["toks"]) >= 1
    ]

    opt = torch.optim.AdamW(stage3.parameters(), lr=1.4e-3, weight_decay=8e-4, foreach=False)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-5)
    # Classes: 0:Bg, 1:SpreadLive, 2:RoundedLive, 3:Dead, 4:CoarseDeb, 5:FineDeb, 6:Microbe
    cls_w = torch.tensor([1.15, 1.00, 1.10, 1.60, 1.65, 1.75, 2.50], device=device, dtype=torch.float32)

    rng = np.random.default_rng(seed + 17)
    best_sc = -1e9
    best_s3_state = None
    bsz3 = 24

    for ep in range(1, epochs + 1):
        stage3.train()
        order = rng.permutation(len(bags))
        for start in range(0, len(order), bsz3):
            b_list = [bags[int(i)] for i in order[start : start + bsz3]]
            bsz = len(b_list)
            max_m = max(len(b[0]) for b in b_list)
            tb = np.zeros((bsz, max_m, V7_TOKEN_DIM), dtype=np.float32)
            lb = np.full((bsz, max_m), -100, dtype=np.int64)
            vm = np.zeros((bsz, max_m), dtype=np.float32)
            for bi, (t_np, l_np, _, _) in enumerate(b_list):
                m = len(t_np)
                tb[bi, :m] = t_np + rng.normal(0.0, 0.025, size=t_np.shape).astype(np.float32)
                lb[bi, :m] = l_np
                vm[bi, :m] = 1.0

            tt = torch.from_numpy(tb).to(device)
            lt = torch.from_numpy(lb).to(device)
            vt = torch.from_numpy(vm).to(device)

            opt.zero_grad(set_to_none=True)
            lg = stage3(tt)
            loss = F.cross_entropy(lg.reshape(-1, V7_NUM_STAGE3_CLASSES), lt.reshape(-1), weight=cls_w, ignore_index=-100)

            # Soft Count-MAPE + Viability-MAE global regularizer
            pr = torch.softmax(lg, dim=-1)
            s_live = ((pr[:, :, 1] + pr[:, :, 2]) * vt).sum(dim=1)
            s_dead = (pr[:, :, 3] * vt).sum(dim=1)
            s_tot = s_live + s_dead
            aux_l = []
            for bi, (_, _, gl, gd) in enumerate(b_list):
                if (gl + gd) >= 4:
                    gf = float(gl + gd)
                    aux_l.append(0.8 * torch.abs(s_tot[bi] - gf) / gf + 0.35 * torch.abs(s_live[bi] / (s_tot[bi] + 1e-4) - float(gl) / gf))
            if aux_l:
                loss = loss + torch.stack(aux_l).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(stage3.parameters(), max_norm=2.0, foreach=False)
            opt.step()
            if device == "xpu":
                torch.xpu.synchronize()
        sch.step()

        if ep % 4 == 0 or ep == epochs:
            stage3.eval()
            tp = np.zeros(4, dtype=np.int64)  # Panoptic 4 classes: 1:Live, 2:Dead, 3:Debris, 4:Microbe
            fp = np.zeros(4, dtype=np.int64)
            fn = np.zeros(4, dtype=np.int64)
            with torch.no_grad():
                for it in va_s3_sel:
                    if len(it["toks"]) == 0:
                        continue
                    pr7 = stage3(torch.from_numpy(it["toks"]).to(device)).argmax(dim=-1).cpu().numpy()
                    gt7 = it["lbls"]
                    # Map 7-state -> 4-class Panoptic (1:Live, 2:Dead, 3:Debris, 4:Microbe)
                    lut4 = np.array([0, 1, 1, 2, 3, 3, 4], dtype=np.int64)
                    p4 = lut4[pr7]
                    g4 = lut4[gt7]
                    for c_i, c_v in enumerate((1, 2, 3, 4)):
                        tp[c_i] += int(np.sum((p4 == c_v) & (g4 == c_v)))
                        fp[c_i] += int(np.sum((p4 == c_v) & (g4 != c_v)))
                        fn[c_i] += int(np.sum((p4 != c_v) & (g4 == c_v)))
            f1s = [float(2 * tp[i] / max(1, 2 * tp[i] + fp[i] + fn[i])) for i in range(4)]
            sc = float(np.mean(f1s))
            if ep % 8 == 0 or ep == epochs:
                print(
                    f"  [Stage-3 Ep {ep:02d}/{epochs}] Val F1(Live/Dead/Debris/Microbe)="
                    f"{f1s[0]:.3f}/{f1s[1]:.3f}/{f1s[2]:.3f}/{f1s[3]:.3f} (macro={sc:.4f})",
                    flush=True,
                )
            if sc > best_sc:
                best_sc = sc
                best_s3_state = {k: v.detach().cpu().clone() for k, v in stage3.state_dict().items()}

    assert best_s3_state is not None
    stage3.load_state_dict(best_s3_state)
    stage3.eval()

    # Mondrian Split Conformal Calibration strictly on Internal Train (fit) + Internal Val (calibrate)
    def _build_ev(items_l: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        xs, ys, strata = [], [], []
        with torch.no_grad():
            for it in items_l:
                p3 = None
                n_deb_pred = 0
                if len(it["toks"]) > 0:
                    lg = stage3(torch.from_numpy(it["toks"]).to(device)).float()
                    p3 = torch.softmax(lg, dim=-1).cpu().numpy()
                    pr7 = np.argmax(p3, axis=-1)
                    n_deb_pred = int(np.sum((pr7 == 4) | (pr7 == 5)))
                ev = compute_v7_microbe_evidence(
                    s1_fov_prob=it["s1_fov_prob"],
                    s1_hm=it["s1_hm"],
                    sem_probs=it["sem_probs"],
                    stage3_probs=p3,
                    obj_recs=it["obj_recs"],
                )
                xs.append(ev)
                ys.append(1 if it["is_contaminated"] else 0)
                strata.append("high_debris" if n_deb_pred >= 6 else "standard")
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64), strata

    X_fit, y_fit, _ = _build_ev(tr_items + va_s3_sel)
    X_cal, y_cal, st_cal = _build_ev(va_conf_cal)

    clf = LogisticRegression(C=1.5, class_weight="balanced", max_iter=500).fit(X_fit, y_fit)
    coef = np.maximum(clf.coef_[0].astype(np.float32), 0.0)
    intercept = float(clf.intercept_[0])

    fit_s = 1.0 / (1.0 + np.exp(-np.clip(X_fit @ coef + intercept, -20.0, 20.0)))
    c98 = float(np.quantile(fit_s[y_fit == 0], 0.985))
    p05 = float(np.quantile(fit_s[y_fit == 1], 0.05)) if np.any(y_fit == 1) else 0.80
    deadband = float(np.clip(c98 + 0.30 * max(0.0, p05 - c98), 0.10, 0.45))

    cal_s = 1.0 / (1.0 + np.exp(-np.clip(X_cal @ coef + intercept, -20.0, 20.0)))
    cal_nonconf = np.maximum(0.0, cal_s - deadband).astype(np.float32)

    clean_mask = (y_cal == 0)
    global_cal = np.sort(cal_nonconf[clean_mask])
    mondrian_cal: Dict[str, List[float]] = {}
    for st_name in ("standard", "high_debris"):
        st_m = clean_mask & np.array([s == st_name for s in st_cal])
        if int(np.sum(st_m)) >= 12:
            mondrian_cal[st_name] = np.sort(cal_nonconf[st_m]).tolist()

    # Check internal Val calibration sensitivity & specificity at alpha=0.05
    tp_c = fp_c = fn_c = tn_c = 0
    for nc, yc, stn in zip(cal_nonconf, y_cal, st_cal):
        cal_arr = np.asarray(mondrian_cal.get(stn, global_cal.tolist()), dtype=np.float32)
        pv = float((np.sum(cal_arr >= nc - 1e-8) + 1.0) / (len(cal_arr) + 1.0))
        pred_c = pv <= 0.05
        if yc == 1 and pred_c:
            tp_c += 1
        elif yc == 0 and pred_c:
            fp_c += 1
        elif yc == 1 and not pred_c:
            fn_c += 1
        else:
            tn_c += 1
    print(
        f"  [Mondrian Conformal Internal-Val Check @ alpha=0.05] "
        f"Sens={100.0*tp_c/max(1,tp_c+fn_c):.1f}% ({tp_c}/{tp_c+fn_c}) | "
        f"Spec={100.0*tn_c/max(1,tn_c+fp_c):.1f}% ({tn_c}/{tn_c+fp_c}) | deadband={deadband:.3f}",
        flush=True,
    )

    return {
        "stage3_state_dict": best_s3_state,
        "val_stage3_macro_f1": best_sc,
        "conformal_coef": coef.tolist(),
        "conformal_intercept": intercept,
        "conformal_deadband": deadband,
        "conformal_cal_scores": global_cal.tolist(),
        "mondrian_cal_scores": mondrian_cal,
    }


# =============================================================================
# 7. Main End-to-End XPU Training Entrypoint
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="SafetyNet-PAT v7.0 XPU End-to-End Trainer")
    parser.add_argument("--stage2-epochs", type=int, default=32)
    parser.add_argument("--samples-per-epoch", type=int, default=2400)
    parser.add_argument("--stage1-epochs", type=int, default=16)
    parser.add_argument("--stage3-epochs", type=int, default=44)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=7070)
    parser.add_argument("--resume-stage2", action="store_true", help="Resume/skip Stage-2 if best checkpoint exists")
    args = parser.parse_args()

    assert 1 <= args.batch_size <= 8, "Intel Arc 130V guardrail: batch_size must be <= 8!"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    EXP_V7_DIR.mkdir(parents=True, exist_ok=True)

    # Verify frozen legacy weights before training
    legacy_hashes_before = snapshot_legacy_hashes()
    print(f"[Guardrail] Snapshotted {len(legacy_hashes_before)} frozen legacy checkpoints (v3.11..v6.0).", flush=True)

    # Load Zero-Leakage verified corpus manifest
    assert CORPUS_MANIFEST.exists(), f"Run src/prepare_v7_data.py first! Missing {CORPUS_MANIFEST}"
    manifest = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    assert manifest.get("zero_leakage_verified") is True and float(manifest.get("leakage_pct", 1.0)) == 0.0
    all_recs = manifest["samples"]
    train_recs = [r for r in all_recs if r["internal_split"] == "train"]
    val_recs = [r for r in all_recs if r["internal_split"] == "val"]

    print(
        f"[PAT v7.0 Train] Device={device} | Train={len(train_recs)} | Internal Val={len(val_recs)} | "
        f"Stage2={args.stage2_epochs}ep x {args.samples_per_epoch} crops (bs={args.batch_size}, accum={args.grad_accum})",
        flush=True,
    )

    channels = (32, 64, 96, 144, 192)
    stage2 = PanopticFlowResUNet(in_ch=4, channels=channels).to(device)
    s2_params = sum(p.numel() for p in stage2.parameters())
    print(f"[PAT v7.0] Stage-2 PanopticFlowResUNet params: {s2_params:,}", flush=True)

    # Fixed representative Internal-Val probe (16 LIVECell + 12 NeurIPS label-free + 12 public_train_v3 = 40 images)
    val_probe: List[Dict[str, Any]] = []
    lc_va_by_ln: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_recs:
        if r["domain"] == "livecell_trainval":
            lc_va_by_ln[r["cell_line"]].append(r)
    for ln in sorted(lc_va_by_ln.keys()):
        val_probe.extend(lc_va_by_ln[ln][:2])
    nr_va_lf = [r for r in val_recs if r["domain"] == "neurips_train" and "label_free" in r["cell_line"] and r["n_instances"] >= 5]
    val_probe.extend(nr_va_lf[:: max(1, len(nr_va_lf) // 12)][:12])
    p3_va_all = [r for r in val_recs if r["domain"] == "public_train_v3"]
    val_probe.extend(p3_va_all[:: max(1, len(p3_va_all) // 12)][:12])

    # =========================================================================
    # PHASE A: Train Stage-2 Style-Modulated Panoptic Flow ResU-Net on XPU
    # =========================================================================
    preproc = get_polarity_4ch_module(device)
    dummy_s1 = PATv7MicrobeBranch(in_ch=4).to(device).eval()

    if args.resume_stage2 and STAGE2_CKPT.exists():
        ck2 = torch.load(STAGE2_CKPT, map_location="cpu", weights_only=False)
        stage2.load_state_dict(ck2["stage2_state_dict"])
        best_s2_state = ck2["stage2_state_dict"]
        best_val_loss = float(ck2.get("best_val_loss", 0.0))
        print(f"[Phase A] Resumed Stage-2 from {STAGE2_CKPT} (best_val_loss={best_val_loss:.4f})", flush=True)
    else:
        print(f"\n=== Phase A: Training Stage-2 Panoptic Flow ResU-Net ({args.stage2_epochs} epochs) ===", flush=True)
        tr_ds = PATv7Stage2Dataset(train_recs, crop_size=256, augment=True, seed=args.seed)
        # Fixed 240-crop balanced Internal Val set for fast deterministic epoch validation
        va_sub = (
            [r for r in val_recs if r["domain"] == "livecell_trainval"][:96]
            + [r for r in val_recs if r["domain"] == "neurips_train"][:72]
            + [r for r in val_recs if r["domain"] == "public_train_v3"][:72]
        )
        va_ds = PATv7Stage2Dataset(va_sub, crop_size=256, augment=False, seed=args.seed + 5)
        va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        w_tr = build_domain_balanced_weights(train_recs)
        sampler = WeightedRandomSampler(w_tr, num_samples=args.samples_per_epoch, replacement=True)
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=True)

        opt = torch.optim.AdamW(stage2.parameters(), lr=args.lr, weight_decay=5e-4, eps=1e-6, foreach=False)
        scaler2 = torch.amp.GradScaler("xpu", init_scale=512.0, growth_factor=1.5, growth_interval=400, enabled=(device == "xpu"))
        warmup_ep = 2
        def _lr_lambda(ep_idx: int) -> float:
            if ep_idx < warmup_ep:
                return float(ep_idx + 1) / float(warmup_ep + 1)
            prog = float(ep_idx - warmup_ep) / float(max(1, args.stage2_epochs - warmup_ep))
            return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

        ema_state = {k: v.detach().cpu().float().clone() for k, v in stage2.state_dict().items()}
        ema_decay = 0.992
        best_val_loss = 1e9
        best_val_f1 = -1.0
        best_s2_state = None
        history: List[Dict[str, Any]] = []

        @torch.no_grad()
        def _eval_val_loss() -> Dict[str, float]:
            stage2.eval()
            acc = defaultdict(float)
            nb = 0
            for batch in va_loader:
                img_b = batch["img"].to(device)
                fg_b = batch["fg"].to(device)
                sem_b = batch["sem"].to(device)
                hfs_b = batch["has_full_sem"].to(device)
                ld_b = batch["log_diam"].to(device)
                hd_b = batch["has_diam"].to(device)
                inst_np = batch["inst"].numpy()

                x4 = preproc(img_b, is_bgr=True)
                fl_t = compute_heat_diffusion_flows_batch_torch(inst_np, device=device, n_iter=96)
                if device == "xpu":
                    with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                        out = stage2(x4)
                    torch.xpu.synchronize()
                else:
                    out = stage2(x4)
                _, d_l = compute_v7_stage2_loss(out, fg_b, fl_t, sem_b, hfs_b, ld_b, hd_b)
                for k, v in d_l.items():
                    acc[k] += v
                nb += 1
                del img_b, fg_b, sem_b, x4, fl_t, out
            return {k: v / max(1, nb) for k, v in acc.items()}

        for ep in range(1, args.stage2_epochs + 1):
            t0 = time.perf_counter()
            tr_ds.set_epoch(ep)
            stage2.train()
            tr_acc = defaultdict(float)
            n_st = 0
            opt.zero_grad(set_to_none=True)

            for st_i, batch in enumerate(tr_loader, start=1):
                img_b = batch["img"].to(device)
                fg_b = batch["fg"].to(device)
                sem_b = batch["sem"].to(device)
                hfs_b = batch["has_full_sem"].to(device)
                ld_b = batch["log_diam"].to(device)
                hd_b = batch["has_diam"].to(device)
                inst_np = batch["inst"].numpy()

                x4 = preproc(img_b, is_bgr=True)
                fl_t = compute_heat_diffusion_flows_batch_torch(inst_np, device=device, n_iter=96)

                if device == "xpu":
                    with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                        out = stage2(x4)
                    loss, d_l = compute_v7_stage2_loss(out, fg_b, fl_t, sem_b, hfs_b, ld_b, hd_b)
                else:
                    out = stage2(x4)
                    loss, d_l = compute_v7_stage2_loss(out, fg_b, fl_t, sem_b, hfs_b, ld_b, hd_b)

                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    del img_b, fg_b, sem_b, x4, fl_t, out, loss
                    continue

                scaler2.scale(loss / float(args.grad_accum)).backward()
                for k, v in d_l.items():
                    tr_acc[k] += v
                n_st += 1

                if st_i % args.grad_accum == 0 or st_i == len(tr_loader):
                    scaler2.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(stage2.parameters(), max_norm=2.0, foreach=False)
                    scaler2.step(opt)
                    scaler2.update()
                    opt.zero_grad(set_to_none=True)
                    if device == "xpu":
                        torch.xpu.synchronize()
                        if st_i % 60 == 0:
                            torch.xpu.empty_cache()
                    with torch.no_grad():
                        for k, v in stage2.state_dict().items():
                            vc = v.detach().cpu()
                            if vc.is_floating_point():
                                ema_state[k].mul_(ema_decay).add_(vc.float(), alpha=1.0 - ema_decay)
                            else:
                                ema_state[k] = vc.clone()

                if st_i % 100 == 0:
                    print(
                        f"    [Stage-2 Ep {ep:02d} | {st_i}/{len(tr_loader)}] "
                        f"tot={tr_acc['tot']/n_st:.4f} (fl={tr_acc['fl']/n_st:.4f}, fg={tr_acc['fg']/n_st:.4f}, "
                        f"sem={tr_acc['sem']/n_st:.4f}, d={tr_acc['diam']/n_st:.4f})",
                        flush=True,
                    )
                del img_b, fg_b, sem_b, x4, fl_t, out, loss

            sch.step()
            va_d = _eval_val_loss()
            raw_st = {k: v.detach().cpu().clone() for k, v in stage2.state_dict().items()}

            # Evaluate EMA on Val every 4 epochs or final epoch
            ema_va_tot = 1e9
            seg_probe: Dict[str, float] = {}
            if ep >= 8 and (ep % 4 == 0 or ep == args.stage2_epochs):
                stage2.load_state_dict({k: v.to(raw_st[k].dtype) for k, v in ema_state.items()})
                ema_d = _eval_val_loss()
                ema_va_tot = ema_d["tot"]
                if ep % 8 == 0 or ep == args.stage2_epochs:
                    seg_probe = evaluate_internal_val_seg(stage2, dummy_s1, val_probe, device=device)
                stage2.load_state_dict(raw_st)

            dt_ep = time.perf_counter() - t0
            lr_now = opt.param_groups[0]["lr"]
            probe_str = (
                f" | ValProbe F1@50={seg_probe['mean_f1_50']:.4f} AP75={seg_probe['mean_ap_75']:.4f} "
                f"(LC={seg_probe.get('livecell_trainval_f1_50',0):.3f}, NR={seg_probe.get('neurips_train_f1_50',0):.3f}, P3={seg_probe.get('public_train_v3_f1_50',0):.3f})"
                if seg_probe else ""
            )
            print(
                f"[Stage-2 Ep {ep:02d}/{args.stage2_epochs}] lr={lr_now:.5f} | "
                f"tr={tr_acc['tot']/max(1,n_st):.4f} (fl={tr_acc['fl']/max(1,n_st):.4f}) | "
                f"val={va_d['tot']:.4f} | ema={ema_va_tot:.4f}{probe_str} | {dt_ep:.1f}s",
                flush=True,
            )

            history.append({
                "epoch": ep,
                "tr_loss": round(tr_acc["tot"] / max(1, n_st), 5),
                "val_loss": round(va_d["tot"], 5),
                "ema_val_loss": round(ema_va_tot, 5) if ema_va_tot < 1e8 else None,
                "seg_probe": seg_probe,
                "sec": round(dt_ep, 1),
            })

            cand_loss = min(va_d["tot"], ema_va_tot)
            cand_state = (
                {k: v.to(raw_st[k].dtype).clone() for k, v in ema_state.items()}
                if ema_va_tot <= va_d["tot"]
                else raw_st
            )
            if cand_loss < best_val_loss:
                best_val_loss = cand_loss
                best_s2_state = cand_state
                torch.save(
                    {
                        "channels": list(channels),
                        "stage2_state_dict": best_s2_state,
                        "best_val_loss": best_val_loss,
                        "epoch": ep,
                        "history": history,
                    },
                    STAGE2_CKPT,
                )
            if seg_probe and seg_probe["mean_f1_50"] > best_val_f1:
                best_val_f1 = seg_probe["mean_f1_50"]
                # Prefer best segmentation F1 state on late epochs when loss is close
                if ep >= args.stage2_epochs // 2 and cand_loss <= best_val_loss * 1.06:
                    best_s2_state = cand_state
                    torch.save(
                        {
                            "channels": list(channels),
                            "stage2_state_dict": best_s2_state,
                            "best_val_loss": best_val_loss,
                            "best_val_f1": best_val_f1,
                            "epoch": ep,
                            "history": history,
                        },
                        STAGE2_CKPT,
                    )

            gc.collect()
            if device == "xpu":
                torch.xpu.empty_cache()

        assert best_s2_state is not None
        stage2.load_state_dict(best_s2_state)
        stage2.eval()
        (EXP_V7_DIR / "stage2_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[Phase A Done] Best Stage-2 saved -> {STAGE2_CKPT} (val_loss={best_val_loss:.4f}, val_f1={best_val_f1:.4f})", flush=True)

    # =========================================================================
    # Calibrate flow_params strictly on Internal Val Probe (0.00% Test Leakage!)
    # =========================================================================
    print("\n[Calibration] Sweeping (fg_thr, flow_mse_thr) strictly on Internal Val Probe (n=40)...", flush=True)
    best_fp = {"fg_thr": 0.50, "n_steps": 200, "min_area": 10, "flow_mse_thr": 0.70, "sink_min_votes": 3}
    best_cal_sc = -1.0
    for fg_t in (0.45, 0.50, 0.55):
        for mse_t in (0.55, 0.70, 0.85):
            res_p = evaluate_internal_val_seg(stage2, dummy_s1, val_probe, device=device, fg_thr=fg_t, flow_mse_thr=mse_t)
            sc = 0.60 * res_p["mean_f1_50"] + 0.40 * res_p["mean_ap_75"]
            print(f"  fg_thr={fg_t:.2f}, mse_thr={mse_t:.2f} -> F1@50={res_p['mean_f1_50']:.4f}, AP75={res_p['mean_ap_75']:.4f} (sc={sc:.4f})", flush=True)
            if sc > best_cal_sc:
                best_cal_sc = sc
                best_fp["fg_thr"] = fg_t
                best_fp["flow_mse_thr"] = mse_t
    print(f"  Selected Internal-Val flow_params: {best_fp}", flush=True)

    # =========================================================================
    # PHASE B: Stage-1 Microbe Branch
    # =========================================================================
    stage1_mic = train_stage1_microbe_branch(
        train_recs, val_recs, device=device, epochs=args.stage1_epochs, batch_size=args.batch_size, seed=args.seed + 100
    )

    # =========================================================================
    # PHASE C: Stage-3 6-State+Bg MLP + Mondrian Split Conformal
    # =========================================================================
    s3_res = train_stage3_and_conformal(
        stage2, stage1_mic, train_recs, val_recs, best_fp, device=device, epochs=args.stage3_epochs, seed=args.seed + 200
    )

    # Verify total parameter budget <= 4.50M strictly!
    total_params = (
        sum(p.numel() for p in stage2.parameters())
        + sum(p.numel() for p in stage1_mic.parameters())
        + sum(p.numel() for p in PATv7Stage3MLP().parameters())
    )
    assert total_params <= 4_500_000, f"TOTAL PARAMS EXCEED 4.5M BUDGET: {total_params:,}"

    # Save Final Frozen SafetyNet-PAT v7.0 Checkpoint
    ckpt_v7 = {
        "version": "SafetyNet-PAT-v7.0-StylePanopticFlow-HeatDiff-MondrianConformal",
        "channels": list(channels),
        "in_ch": 4,
        "in_dim": V7_TOKEN_DIM,
        "num_stage3_classes": V7_NUM_STAGE3_CLASSES,
        "total_parameters": int(total_params),
        "flow_params": best_fp,
        "bg_logit_bias": 0.0,
        "stage2_state_dict": best_s2_state,
        "stage1_mic_state_dict": {k: v.detach().cpu().clone() for k, v in stage1_mic.state_dict().items()},
        "stage3_state_dict": s3_res["stage3_state_dict"],
        "conformal_coef": s3_res["conformal_coef"],
        "conformal_intercept": s3_res["conformal_intercept"],
        "conformal_deadband": s3_res["conformal_deadband"],
        "conformal_cal_scores": s3_res["conformal_cal_scores"],
        "mondrian_cal_scores": s3_res["mondrian_cal_scores"],
        "val_stage2_loss": best_val_loss,
        "val_stage3_macro_f1": s3_res["val_stage3_macro_f1"],
    }
    DEFAULT_PAT_V7_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt_v7, DEFAULT_PAT_V7_WEIGHTS)
    v7_sha = sha256_file(DEFAULT_PAT_V7_WEIGHTS)

    # Verify ALL legacy frozen weights remained 100% untouched!
    verify_legacy_hashes(legacy_hashes_before)
    print(
        f"\n=== SafetyNet-PAT v7.0 FROZEN & SAVED ===\n"
        f"  Path:       {DEFAULT_PAT_V7_WEIGHTS}\n"
        f"  SHA-256:    {v7_sha}\n"
        f"  Parameters: {total_params:,} (<= 4,500,000 VERIFIED)\n"
        f"  Legacy v3.11..v6.0 SHA-256 integrity: 100% UNCHANGED",
        flush=True,
    )


if __name__ == "__main__":
    main()
