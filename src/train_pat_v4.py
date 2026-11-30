"""
SafetyNet-PAT v4.0 Domain-Bridging & Seamless Full-FOV Training Pipeline (src/train_pat_v4.py).

Strictly respects 3-Tier Data Isolation & Hardware Guardrails:
  - Trains ONLY on:
      1) data/public_train_v3/samples/ (well-disjoint split; NEVER touches data/test_vault_pat_v3/)
      2) HCT116_Dev (60% split from experiments/pat_v4/HCT116_SPLIT_MANIFEST.json;
         NEVER opens HCT116_Locked_Test or any Tier-3 blind HDF/P13 folders!)
  - Preserves existing v3 frozen checkpoints (safety_net_pat_v3.pt, safety_net_pat_canonical.pt) intact!
  - Hardware Guardrails: Intel Arc 130V XPU, autocast("xpu", float16), AdamW(foreach=False),
    clip_grad_norm_(..., foreach=False), torch.xpu.synchronize(), batch_size=4 <= 8, num_workers=0.
  - Saves -> src/weights/safety_net_pat_v4.pt + experiments/pat_v4/v4_replay_buffer.pt
"""

from __future__ import annotations

import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import find_objects
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.pat_v4_model import (
    DEFAULT_PAT_V4_WEIGHTS,
    PATv4InstanceConfluencyUNet,
    PATv4Stage3MLP,
    compute_v4_microbe_evidence,
    run_seamless_full_fov_stitching,
    separate_instances_flow_v4_float64,
)
from src.pat_v4_optics import (
    V4_NUM_CLASSES,
    V4_TOKEN_DIM,
    extract_pat_v4_5ch,
    extract_v4_object_features,
    preprocess_v4_frame,
)
from src.predictor import DEFAULT_PAT_V3_WEIGHTS, DEFAULT_UNIVERSAL_WEIGHTS, SafetyNetPredictor
from src.train_pat_v3 import build_flow_and_boundary_targets, precompute_exact_flow_cache, precompute_stage1_priors


ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_V3_SAMPLES = ROOT_DIR / "data" / "public_train_v3" / "samples"
PAT_V4_DIR = ROOT_DIR / "experiments" / "pat_v4"
SPLIT_MANIFEST = PAT_V4_DIR / "HCT116_SPLIT_MANIFEST.json"
REPLAY_BUFFER_PATH = PAT_V4_DIR / "v4_replay_buffer.pt"

WORK_SIZE = 384


def get_device() -> str:
    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"


# =============================================================================
# 1. Public Corpus 4-Class -> 6-State Phenotype Target Conversion
# =============================================================================
def map_public_to_v4_6state(
    inst_w: np.ndarray,
    cls_w: np.ndarray,
    cohort: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert public_train_v3 (1:Live, 2:Dead, 3:Debris, 4:Microbe) into v4 6-State masks:
      0: Background
      1: Spread / Cobblestone Live
      2: Rounded Live (Suspension round cells OR high-circularity mitotic/stressed adherent)
      3: Dead Cell
      4: Coarse Debris
      5: Microbe
    Also returns:
      - confluency_target: (H, W) float32 True Confluency Footprint (morphologically closed cell sheet)
      - interior_weight:   (H, W) float32 weight map with 2.5x emphasis on dense colony interiors
    """
    h, w = cls_w.shape
    sem6 = np.zeros((h, w), dtype=np.int64)
    sem6[cls_w == 2] = 3  # Dead
    sem6[cls_w == 3] = 4  # Coarse Debris
    sem6[cls_w == 4] = 5  # Microbe

    is_susp_coh = ("suspension" in cohort) or ("debris_vs_dead" in cohort)
    slices = find_objects(inst_w)
    n_live_cells = 0
    for idx0, sl in enumerate(slices):
        if sl is None:
            continue
        uid = idx0 + 1
        sy_sl, sx_sl = sl
        sub = inst_w[sy_sl, sx_sl] == uid
        vals = cls_w[sy_sl, sx_sl][sub]
        if len(vals) == 0:
            continue
        c_maj = int(np.bincount(vals).argmax())
        if c_maj != 1:
            continue
        n_live_cells += 1
        area = float(sub.sum())
        # Distinguish Rounded Live (2) vs Spread/Cobblestone Live (1)
        m_u8 = sub.astype(np.uint8)
        cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        is_round = False
        if is_susp_coh and area <= 1400.0:
            is_round = True
        elif cnts:
            cnt = max(cnts, key=cv2.contourArea)
            perim = float(cv2.arcLength(cnt, True))
            hull = cv2.convexHull(cnt)
            hull_a = max(1.0, float(cv2.contourArea(hull)))
            circ = 4.0 * math.pi * area / max(1.0, perim * perim)
            sol = area / hull_a
            if circ >= 0.80 and sol >= 0.90 and area <= 650.0:
                is_round = True
        sem6[sy_sl, sx_sl][sub] = 2 if is_round else 1

    # True Confluency Footprint: cells (1, 2, 3) with gentle 9x9 closing bridging 1-3px intercellular clefts
    cell_bin = ((sem6 == 1) | (sem6 == 2) | (sem6 == 3)).astype(np.uint8)
    confl_closed = cv2.morphologyEx(cell_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    confluency_target = np.maximum(cell_bin, confl_closed).astype(np.float32)

    # Colony-Interior Weighting (2.5x inside multi-cell adherent colonies!)
    interior_w = np.ones((h, w), dtype=np.float32)
    if n_live_cells >= 20:
        col_close = cv2.morphologyEx(cell_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
        col_int = cv2.erode(col_close, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        interior_w[col_int & (cell_bin > 0)] = 2.5

    return sem6, confluency_target, interior_w


# =============================================================================
# 2. Domain-Bridging & Future Cell-Line Generalization Augmentations
# =============================================================================
def augment_v4_domain_bridge(
    img_bgr: np.ndarray,
    inst_w: np.ndarray,
    cls_w: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Physics-grounded wet-lab domain bridging applied on-the-fly during training:
      A) HCT116_Dev optical transplant: color-temperature cast (blue-purple / green / sepia),
         exposure shift (0.38..1.25), white phase-halo saturation (I->255), colony-interior
         55..75% shade-off contrast attenuation, and plastic-well meniscus gradient.
      B) Ultra-Thin Transparent Cell Augmentation (generalization to blind HDF fibroblasts):
         suppresses soma contrast to 15..30% while keeping oblique phase relief edges.
      C) Ultra-Low-Density Empty-Media Augmentation (1..8 cells): prevents noise hallucination.
    """
    im = img_bgr.astype(np.float32)
    h, w = im.shape[:2]
    cell_bin = ((cls_w == 1) | (cls_w == 2)).astype(np.uint8)

    # A) HCT116_Dev Empirical Optical Transplant (p=0.50)
    if rng.random() < 0.50:
        # 1. Color temperature / channel tint (blue-purple B-R up to +48, or dark green/sepia)
        tint_mode = int(rng.integers(0, 3))
        if tint_mode == 0:  # Blue-purple HCT116 DualView phase tint
            gains = np.array([rng.uniform(1.08, 1.32), rng.uniform(0.96, 1.08), rng.uniform(0.80, 0.96)], dtype=np.float32)
        elif tint_mode == 1:  # Dark green underexposed brightfield (like p4 DualView)
            gains = np.array([rng.uniform(0.70, 0.92), rng.uniform(0.98, 1.15), rng.uniform(0.88, 1.02)], dtype=np.float32)
        else:  # Warm sepia/amber lamp cast (like 11.07)
            gains = np.array([rng.uniform(0.78, 0.94), rng.uniform(0.96, 1.08), rng.uniform(1.05, 1.24)], dtype=np.float32)
        exp_sc = float(rng.uniform(0.38, 1.22))
        im = im * gains[None, None, :] * exp_sc

        # 2. Colony-interior Shade-off (attenuates contrast inside dense colony centers by 55..75%)
        #    + peripheral white phase-halo saturation (I -> 255)
        if int(cell_bin.sum()) > 400 and rng.random() < 0.70:
            col_m = cv2.morphologyEx(cell_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
            int_m = cv2.erode(col_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            rim_m = cv2.subtract(cv2.dilate(col_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), int_m)
            int_soft = cv2.GaussianBlur(int_m.astype(np.float32), (11, 11), 3.0)[..., None]
            rim_soft = cv2.GaussianBlur(rim_m.astype(np.float32), (7, 7), 1.8)[..., None]

            med_col = np.median(im.reshape(-1, 3), axis=0)[None, None, :]
            atten = float(rng.uniform(0.28, 0.55))  # retains 28..55% contrast -> 45..72% shade-off!
            im = im * (1.0 - int_soft * (1.0 - atten)) + med_col * (int_soft * (1.0 - atten))

            if rng.random() < 0.55:
                halo_boost = float(rng.uniform(25.0, 95.0))
                im = im + rim_soft * halo_boost

        # 3. Plastic-well meniscus / diagonal lamp illumination gradient
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        gx_c = float(rng.uniform(-0.26, 0.26))
        gy_c = float(rng.uniform(-0.26, 0.26))
        quad_c = float(rng.uniform(-0.18, 0.12))
        grad_2d = np.clip(1.0 + gx_c * xx + gy_c * yy + quad_c * (xx * xx + yy * yy), 0.52, 1.48)
        im = im * grad_2d[..., None]

    # B) Ultra-Thin Transparent Cell Augmentation (generalization to blind HDF fibroblasts, p=0.22)
    elif rng.random() < 0.44:
        med_col = np.median(im.reshape(-1, 3), axis=0)[None, None, :]
        # Flatten soma interior contrast while preserving oblique relief edge gradient!
        gray_tmp = cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        relief = cv2.Sobel(gray_tmp, cv2.CV_32F, 1, 1, ksize=3) * float(rng.uniform(0.18, 0.45))
        keep_c = float(rng.uniform(0.18, 0.36))
        im = med_col + (im - med_col) * keep_c + relief[..., None]

    # C) Ultra-Low-Density Empty-Media Masking (leaves 1..8 cells or sparse media, p=0.10)
    if rng.random() < 0.10 and int(cls_w.max()) > 0 and not np.any(cls_w == 4):
        uids = [int(u) for u in np.unique(inst_w) if u > 0]
        if len(uids) > 8:
            k_keep = int(rng.integers(1, 7))
            keep_set = set(rng.choice(uids, size=k_keep, replace=False).tolist())
            keep_m = np.isin(inst_w, list(keep_set))
            erase_m = (~keep_m) & (inst_w > 0)
            erase_dil = cv2.dilate(erase_m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            bg_est = cv2.GaussianBlur(im, (0, 0), 19.0)
            w_er = cv2.GaussianBlur(erase_dil.astype(np.float32), (9, 9), 2.5)[..., None]
            im = im * (1.0 - w_er) + bg_est * w_er
            inst_w = np.where(keep_m, inst_w, 0).astype(np.int32)
            cls_w = np.where(keep_m, cls_w, 0).astype(np.uint8)

    # Mild sensor shot noise
    if rng.random() < 0.60:
        im = im + rng.normal(0.0, float(rng.uniform(1.2, 5.5)), size=im.shape).astype(np.float32)

    return np.clip(im, 0.0, 255.0).astype(np.uint8), inst_w, cls_w


# =============================================================================
# 3. Datasets (Public Domain-Bridged + HCT116_Dev EMA Pseudo-Label Crops)
# =============================================================================
FLOW_CACHE_DISK = PAT_V4_DIR / "flow_cache_384.pt"
STAGE2_CKPT_DISK = PAT_V4_DIR / "v4_stage2_best.pt"


def _load_or_build_target_caches(
    sample_dirs: List[Path],
    cohorts: Dict[str, str],
    work_size: int = WORK_SIZE,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """
    Build/load exact float64 geodesic flow cache (int8, /127.0 on read) AND compact bit-packed
    6-state + boundary + confluency + interior-weight targets so Stage 2 epochs run at full XPU speed!
    """
    if FLOW_CACHE_DISK.exists():
        t0 = time.perf_counter()
        flow_cache = torch.load(FLOW_CACHE_DISK, map_location="cpu", weights_only=False)
        missing = [d for d in sample_dirs if d.name not in flow_cache]
        if missing:
            flow_cache.update(precompute_exact_flow_cache(missing, work_size=work_size, n_iter=180))
            torch.save(flow_cache, FLOW_CACHE_DISK)
        print(f"[PAT v4] Loaded exact geodesic flow cache ({len(flow_cache)} samples) in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        flow_cache = precompute_exact_flow_cache(sample_dirs, work_size=work_size, n_iter=180)
        torch.save(flow_cache, FLOW_CACHE_DISK)

    # Compact per-sample static target cache (2 uint8 arrays of 384x384 = ~0.29 MB/sample -> ~720 MB total):
    #   sem6_u8: {0..5}
    #   flags_u8: bit0=fg, bit1=touch, bit2=bnd, bit3=confl, bit4=is_colony_interior (2.5x weight)
    t1 = time.perf_counter()
    tgt_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for sd in sample_dirs:
        inst = np.load(str(sd / "inst_mask.npy"))
        cls_m = np.load(str(sd / "cls_mask.npy"))
        if inst.shape[:2] != (work_size, work_size):
            inst = cv2.resize(inst.astype(np.int32), (work_size, work_size), interpolation=cv2.INTER_NEAREST)
            cls_m = cv2.resize(cls_m.astype(np.uint8), (work_size, work_size), interpolation=cv2.INTER_NEAREST)
        fl_f = flow_cache[sd.name].astype(np.float32) * (1.0 / 127.0)
        fg, _, touch, bnd, _ = build_flow_and_boundary_targets(
            inst, cls_m, work_size=work_size, precomputed_flow=fl_f
        )
        sem6, confl, int_w = map_public_to_v4_6state(inst, cls_m, cohorts.get(sd.name, ""))
        flags = (
            (fg > 0.5).astype(np.uint8)
            | ((touch > 0.5).astype(np.uint8) << 1)
            | ((bnd > 0.5).astype(np.uint8) << 2)
            | ((confl > 0.5).astype(np.uint8) << 3)
            | ((int_w > 1.5).astype(np.uint8) << 4)
        )
        tgt_cache[sd.name] = (sem6.astype(np.uint8), flags)
    print(f"[PAT v4] Cached compact 6-state + confluency + 2.5x interior maps for {len(tgt_cache)} samples in {time.perf_counter()-t1:.1f}s", flush=True)
    return flow_cache, tgt_cache


class PATv4Stage2Dataset(Dataset):
    def __init__(
        self,
        sample_dirs: List[Path],
        flow_cache: Dict[str, np.ndarray],
        tgt_cache: Dict[str, Tuple[np.ndarray, np.ndarray]],
        cohorts: Dict[str, str],
        augment: bool = True,
        work_size: int = WORK_SIZE,
        hct_pseudo_items: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.sample_dirs = sample_dirs
        self.flow_cache = flow_cache
        self.tgt_cache = tgt_cache
        self.cohorts = cohorts
        self.augment = augment
        self.work_size = work_size
        self.hct_items = hct_pseudo_items or []
        self.epoch = 1

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return len(self.sample_dirs) + len(self.hct_items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.epoch * 100003 + idx * 7919)

        if idx >= len(self.sample_dirs):
            it = self.hct_items[idx - len(self.sample_dirs)]
            img = it["img"].copy()
            fg = it["fg"].copy()
            flow = it["flow"].copy()
            bnd = it["bnd"].copy()
            confl = it["confl"].copy()
            sem6 = it["sem6"].copy()
            int_w = it["int_w"].copy()
            touch = it["touch"].copy()
            is_hct = True
        else:
            sd = self.sample_dirs[idx]
            img = cv2.imread(str(sd / "image.png"), cv2.IMREAD_COLOR)
            s = self.work_size
            if img.shape[:2] != (s, s):
                img = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)

            sem6_u8, flags = self.tgt_cache[sd.name]
            sem6 = sem6_u8.astype(np.int64)
            fg = (flags & 1).astype(np.float32)
            touch = ((flags >> 1) & 1).astype(np.float32)
            bnd = ((flags >> 2) & 1).astype(np.float32)
            confl = ((flags >> 3) & 1).astype(np.float32)
            int_w = np.where((flags >> 4) & 1, 2.5, 1.0).astype(np.float32)
            # CRITICAL: dequantize int8 [-127..127] -> float32 [-1.0..1.0]!
            flow = self.flow_cache[sd.name].astype(np.float32) * (1.0 / 127.0)
            flow[:, sem6 == 0] = 0.0

            if self.augment:
                # Use fast mask-preserving domain bridge; only load inst_mask if empty-media erasing triggers (10%)
                cls_for_aug = np.where((sem6 == 1) | (sem6 == 2), 1, np.where(sem6 == 3, 2, np.where(sem6 == 4, 3, np.where(sem6 == 5, 4, 0)))).astype(np.uint8)
                inst_dummy = None
                if rng.random() < 0.10 and int(cls_for_aug.max()) > 0 and not np.any(cls_for_aug == 4):
                    inst_raw = np.load(str(sd / "inst_mask.npy"))
                    if inst_raw.shape[:2] != (s, s):
                        inst_raw = cv2.resize(inst_raw.astype(np.int32), (s, s), interpolation=cv2.INTER_NEAREST)
                    inst_dummy = inst_raw
                    img, inst_a, _ = augment_v4_domain_bridge(img, inst_dummy, cls_for_aug, rng)
                    keep_m = (inst_a > 0)
                    # Mask targets cleanly — internal geodesic flow of kept instances is 100% invariant!
                    fg = fg * keep_m.astype(np.float32)
                    touch = touch * keep_m.astype(np.float32)
                    bnd = bnd * keep_m.astype(np.float32)
                    confl = confl * keep_m.astype(np.float32)
                    sem6 = np.where(keep_m, sem6, 0)
                    int_w = np.where(keep_m, int_w, 1.0).astype(np.float32)
                    flow[:, ~keep_m] = 0.0
                else:
                    # Pure optical transplant / ultra-thin transparent augmentation (preserves all instances!)
                    zero_inst = np.zeros((s, s), dtype=np.int32)
                    img, _, _ = augment_v4_domain_bridge(img, zero_inst, cls_for_aug, rng)
            is_hct = False

        # Geometric Dihedral augmentation (flips + 90-deg rotations) with exact flow vector rotation!
        if self.augment:
            if rng.random() < 0.5:
                img = img[:, ::-1].copy()
                fg = fg[:, ::-1].copy()
                touch = touch[:, ::-1].copy()
                bnd = bnd[:, ::-1].copy()
                confl = confl[:, ::-1].copy()
                sem6 = sem6[:, ::-1].copy()
                int_w = int_w[:, ::-1].copy()
                flow = flow[:, :, ::-1].copy()
                flow[1] = -flow[1]
            if rng.random() < 0.5:
                img = img[::-1, :].copy()
                fg = fg[::-1, :].copy()
                touch = touch[::-1, :].copy()
                bnd = bnd[::-1, :].copy()
                confl = confl[::-1, :].copy()
                sem6 = sem6[::-1, :].copy()
                int_w = int_w[::-1, :].copy()
                flow = flow[:, ::-1, :].copy()
                flow[0] = -flow[0]

        x_5ch, _ = extract_pat_v4_5ch(img, target_hw=(self.work_size, self.work_size))
        return {
            "x": torch.from_numpy(x_5ch),
            "fg": torch.from_numpy(fg),
            "flow": torch.from_numpy(flow),
            "touch": torch.from_numpy(touch),
            "bnd": torch.from_numpy(bnd),
            "confl": torch.from_numpy(confl),
            "sem": torch.from_numpy(sem6),
            "int_w": torch.from_numpy(int_w),
            "is_hct": torch.tensor(1.0 if is_hct else 0.0, dtype=torch.float32),
        }


# =============================================================================
# 4. Stage 2 Multi-Task Loss (with 2.5x Colony-Interior Weighting + Confluency Head)
# =============================================================================
def compute_v4_stage2_loss(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    fg_t = batch["fg"].float()
    flow_t = batch["flow"].float()
    touch_t = batch["touch"].float()
    bnd_t = batch["bnd"].float()
    confl_t = batch["confl"].float()
    sem_t = batch["sem"].long()
    int_w = batch["int_w"].float()  # 2.5x inside multi-cell epithelial colony interiors!

    # 1. Foreground BCE + Dice (weighted by 2.5x colony interior)
    fg_lg = out["fg_logits"][:, 0].float()
    fg_bce = F.binary_cross_entropy_with_logits(fg_lg, fg_t, reduction="none")
    fg_loss = (fg_bce * int_w).mean()
    fg_p = torch.sigmoid(fg_lg)
    fg_dice = 1.0 - (2.0 * (fg_p * fg_t).sum(dim=(1, 2)) + 1.0) / (fg_p.sum(dim=(1, 2)) + fg_t.sum(dim=(1, 2)) + 1.0)
    fg_loss = fg_loss + 0.55 * fg_dice.mean()

    # 2. Geodesic Flow Smooth-L1 + Cosine Alignment (weighted 2.5x in colony interiors & 2.5x on touching seams!)
    fl_p = out["flow_pred"].float()
    fl_w = (fg_t * int_w * (1.0 + 1.8 * touch_t)).unsqueeze(1)
    fl_err = F.smooth_l1_loss(fl_p, flow_t, beta=0.15, reduction="none")
    fl_loss = (fl_err * fl_w).sum() / fl_w.sum().clamp(min=1.0)

    # 3. Intercellular Cleft & Membrane Boundary BCE
    bnd_lg = out["boundary_logits"][:, 0].float()
    pos_bw = torch.tensor(3.0, device=bnd_lg.device)
    bnd_bce = F.binary_cross_entropy_with_logits(bnd_lg, bnd_t, pos_weight=pos_bw, reduction="none")
    bnd_loss = (bnd_bce * int_w).mean()

    # 4. True Confluency Footprint Head BCE + Dice
    cf_lg = out["confluency_logits"][:, 0].float()
    cf_bce = F.binary_cross_entropy_with_logits(cf_lg, confl_t)
    cf_p = torch.sigmoid(cf_lg)
    cf_dice = 1.0 - (2.0 * (cf_p * confl_t).sum(dim=(1, 2)) + 1.0) / (cf_p.sum(dim=(1, 2)) + confl_t.sum(dim=(1, 2)) + 1.0)
    cf_loss = cf_bce + 0.50 * cf_dice.mean()

    # 5. 6-State Semantic CE (strictly penalizes Microbe class 5 false positives on clean HCT116 lamellipodia!)
    sem_lg = out["sem_logits"].float()
    cls_w = torch.tensor([0.55, 1.00, 1.25, 1.85, 2.00, 2.60], device=sem_lg.device)
    sem_ce = F.cross_entropy(sem_lg, sem_t, weight=cls_w, reduction="none")
    sem_loss = (sem_ce * int_w).mean()

    return 1.15 * fg_loss + 2.80 * fl_loss + 0.85 * bnd_loss + 0.85 * cf_loss + 1.05 * sem_loss


# =============================================================================
# 5. HCT116_Dev (60%) EMA Teacher + Multi-Scale Ridge Pseudo-Label Refinement
# =============================================================================
@torch.no_grad()
def build_hct116_dev_pseudo_crops(
    stage2: PATv4InstanceConfluencyUNet,
    device: str,
    max_crops: int = 160,
    work_size: int = WORK_SIZE,
) -> List[Dict[str, Any]]:
    """
    Generate high-confidence self-training crops STRICTLY from HCT116_Dev (60%) ONLY!
    Refines teacher predictions using Ch1 intercellular cleft ridges, enforces colony-interior
    2.5x weighting, and explicitly forces class 5 (Microbe) = 0 on bright lamellipodia /
    colony rims as clean mammalian Hard-Negatives!
    """
    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    dev_recs = [r for r in manifest["samples"] if r["split"] == "dev"]
    # Explicit zero-leakage assertion
    assert all(r["split"] == "dev" and "locked_test" not in r["local_cache_path"] for r in dev_recs)

    stage2.eval()
    rng = np.random.default_rng(4040)
    pseudo_items: List[Dict[str, Any]] = []

    for rec in dev_recs:
        img = cv2.imread(str(ROOT_DIR / rec["local_cache_path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img, _ = preprocess_v4_frame(img, enable_vignette_crop=True, enable_hud_mask=False)
        if float(np.std(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))) < 2.5:
            continue
        h, w = img.shape[:2]

        # Extract 1..2 native-resolution crops (384x384 or 512->384) per dev image
        n_c = 2 if len(pseudo_items) < max_crops - 20 else 1
        for _ in range(n_c):
            if len(pseudo_items) >= max_crops:
                break
            cs = min(h, w, int(rng.choice([384, 448, 512])))
            y0 = int(rng.integers(0, max(1, h - cs + 1)))
            x0 = int(rng.integers(0, max(1, w - cs + 1)))
            crop = img[y0 : y0 + cs, x0 : x0 + cs]
            if cs != work_size:
                crop = cv2.resize(crop, (work_size, work_size), interpolation=cv2.INTER_AREA)

            x5, aux = extract_pat_v4_5ch(crop, target_hw=(work_size, work_size))
            st = run_seamless_full_fov_stitching(stage2, x5, device, patch_size=512, overlap=64, chunk_size=1)
            fg_p, fl_p, bp_p, cf_p, sem_p = st["fg_prob"], st["flow_pred"], st["boundary_prob"], st["confluency_prob"], st["sem_probs"]

            # Refine flow separation with Ch1 ridge cleft assistance (prevents merged interior blobs!)
            ridge = aux["ch1_ridge"]
            fg_refined = np.clip(fg_p - 0.14 * np.maximum(0.0, ridge - 0.55) * (1.0 - np.hypot(fl_p[0], fl_p[1])), 0.0, 1.0)
            inst_p = separate_instances_flow_v4_float64(
                fg_refined, fl_p, boundary_prob=bp_p, sem_probs=sem_p,
                fg_thr=0.52, sink_thr=5, n_steps=56, min_area=18,
            )
            if int(inst_p.max()) < 3:
                continue

            # Build clean mammalian 6-state pseudo-mask (STRICTLY zeroing Microbe class 5 -> Hard-Negative!)
            sem_nomic = sem_p[:5]  # classes 0..4 only (zero microbe false positives on clean HCT116!)
            sem6 = np.zeros((work_size, work_size), dtype=np.int64)
            slices = find_objects(inst_p)
            for idx0, sl in enumerate(slices):
                if sl is None:
                    continue
                uid = idx0 + 1
                sy_sl, sx_sl = sl
                sub = inst_p[sy_sl, sx_sl] == uid
                if int(sub.sum()) < 16:
                    continue
                # Confidence check: keep high-confidence instances (fg_prob >= 0.62)
                if float(np.mean(fg_p[sy_sl, sx_sl][sub])) < 0.60:
                    inst_p[sy_sl, sx_sl][sub] = 0
                    continue
                # Assign class among {1:Spread, 2:Rounded, 3:Dead, 4:Debris}
                p_sub = sem_nomic[1:5, sy_sl, sx_sl][:, sub].mean(axis=1)
                c_pred = 1 + int(np.argmax(p_sub))
                sem6[sy_sl, sx_sl][sub] = c_pred

            if int((sem6 > 0).sum()) < 200:
                continue

            fg_t, fl_t, touch_t, bnd_t, _ = build_flow_and_boundary_targets(
                inst_p, (sem6 > 0).astype(np.uint8), work_size=work_size, n_iter=120
            )
            cell_m = ((sem6 == 1) | (sem6 == 2) | (sem6 == 3)).astype(np.uint8)
            confl_t = np.maximum(
                cv2.morphologyEx(cell_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))),
                (cf_p >= 0.60).astype(np.uint8),
            ).astype(np.float32)

            # 2.5x Colony-Interior Weighting on multi-cell HCT116 islands
            col_c = cv2.morphologyEx(cell_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
            col_int = cv2.erode(col_c, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
            int_w = np.ones((work_size, work_size), dtype=np.float32)
            int_w[col_int & (cell_m > 0)] = 2.5

            pseudo_items.append(
                {
                    "img": crop,
                    "fg": fg_t,
                    "flow": fl_t,
                    "touch": touch_t,
                    "bnd": bnd_t,
                    "confl": confl_t,
                    "sem6": sem6,
                    "int_w": int_w,
                }
            )

    print(f"  [HCT116_Dev EMA Teacher] Built {len(pseudo_items)} refined pseudo-GT crops (microbe hard-negative enforced)", flush=True)
    return pseudo_items


# =============================================================================
# 6. Well-Disjoint Split + Warm-Start + Full Stage 2 & Stage 3 Training
# =============================================================================
def _split_public_well_disjoint() -> Tuple[List[Path], List[Path], List[Path], Dict[str, str]]:
    all_dirs = sorted([d for d in TRAIN_V3_SAMPLES.iterdir() if d.is_dir()])
    heldout_wells = {
        "BT474_C3", "A172_D7", "BV2_B4", "Huh7_A11",
        "MCF7_F4", "SHSY5Y_B10", "SKOV3_H4", "SkBr3_E3",
    }
    tr_dirs, unseen_pool = [], []
    cohorts: Dict[str, str] = {}
    non_lc_idx = 0
    for d in all_dirs:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        cohorts[d.name] = str(meta.get("cohort", ""))
        src = str(meta.get("source", ""))
        mt = re.search(r"(A172|BT474|BV2|Huh7|MCF7|SHSY5Y|SkBr3|SKOV3)_Phase_([A-Z]\d+)", src)
        if mt:
            if f"{mt.group(1)}_{mt.group(2)}" in heldout_wells:
                unseen_pool.append(d)
            else:
                tr_dirs.append(d)
        else:
            if non_lc_idx % 4 == 0:
                unseen_pool.append(d)
            else:
                tr_dirs.append(d)
            non_lc_idx += 1
    va_oof = [d for j, d in enumerate(unseen_pool) if j % 2 == 0]
    val_cal = [d for j, d in enumerate(unseen_pool) if j % 2 == 1]
    return tr_dirs, va_oof, val_cal, cohorts


def _warmstart_stage2_from_v3(stage2: PATv4InstanceConfluencyUNet) -> None:
    """Copy compatible encoder/decoder/flow/fg/boundary weights from frozen v3.11 (read-only!)."""
    if not DEFAULT_PAT_V3_WEIGHTS.exists():
        return
    v3_sd = torch.load(DEFAULT_PAT_V3_WEIGHTS, map_location="cpu", weights_only=False)["stage2_state_dict"]
    cur_sd = stage2.state_dict()
    matched = 0
    for k, v in v3_sd.items():
        if k in cur_sd:
            if cur_sd[k].shape == v.shape:
                cur_sd[k] = v.clone()
                matched += 1
            elif k == "enc0.0.conv.weight" and v.shape[1] == 6 and cur_sd[k].shape[1] == 5:
                # Copy first 5 physical channels cleanly!
                cur_sd[k] = v[:, :5, :, :].clone()
                matched += 1
    stage2.load_state_dict(cur_sd)
    print(f"[PAT v4] Warm-started {matched} Stage 2 tensors from frozen v3.11 (read-only)", flush=True)


def _extract_v4_stage3_bags(
    stage2: PATv4InstanceConfluencyUNet,
    dirs: List[Path],
    priors: Dict[str, Dict[str, Any]],
    cohorts: Dict[str, str],
    flow_params: Dict[str, Any],
    device: str,
) -> List[Dict[str, Any]]:
    """Extract Stage 3 64-dim 6-state bags on predicted instances from frozen Stage 2 v4."""
    stage2.eval()
    items = []
    with torch.no_grad():
        for sd in dirs:
            img = cv2.imread(str(sd / "image.png"), cv2.IMREAD_COLOR)
            inst_gt = np.load(str(sd / "inst_mask.npy"))
            cls_gt = np.load(str(sd / "cls_mask.npy"))
            if img.shape[:2] != (WORK_SIZE, WORK_SIZE):
                img = cv2.resize(img, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_AREA)
                inst_gt = cv2.resize(inst_gt.astype(np.int32), (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_NEAREST)
                cls_gt = cv2.resize(cls_gt.astype(np.uint8), (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_NEAREST)

            coh = cohorts.get(sd.name, "")
            sem6_gt, _, _ = map_public_to_v4_6state(inst_gt, cls_gt, coh)

            # Build GT object centroids for exact 6-state instance label matching
            gt_objs = []
            for idx0, sl in enumerate(find_objects(inst_gt)):
                if sl is None:
                    continue
                uid = idx0 + 1
                sub = inst_gt[sl] == uid
                area = int(sub.sum())
                if area < 6:
                    continue
                vals = sem6_gt[sl][sub]
                vals = vals[vals > 0]
                if len(vals) == 0:
                    continue
                c = int(np.bincount(vals).argmax())
                ys, xs = np.nonzero(sub)
                gt_objs.append({"cy": float(sl[0].start + ys.mean()), "cx": float(sl[1].start + xs.mean()), "r": math.sqrt(area / math.pi), "cls": c})

            gt_live = sum(1 for g in gt_objs if g["cls"] in (1, 2))
            gt_dead = sum(1 for g in gt_objs if g["cls"] == 3)
            is_contam = bool(int((sem6_gt == 5).sum()) >= 8 or any(g["cls"] == 5 for g in gt_objs))

            pr_info = priors[sd.name]
            x5, aux = extract_pat_v4_5ch(img, target_hw=(WORK_SIZE, WORK_SIZE))
            st = run_seamless_full_fov_stitching(stage2, x5, device, patch_size=512, overlap=64, chunk_size=1)
            inst_p = separate_instances_flow_v4_float64(
                st["fg_prob"], st["flow_pred"], boundary_prob=st["boundary_prob"], sem_probs=st["sem_probs"], **flow_params
            )
            recs, toks = extract_v4_object_features(
                inst_p, aux, st["sem_probs"], st["dec_feat"],
                st["fg_prob"], st["flow_pred"], st["boundary_prob"], st["confluency_prob"],
                s1_heatmap=pr_info["heatmap"],
            )

            # Match predicted instances -> GT 6-state labels (unmatched -> 0 BG)
            lbls = np.zeros(len(recs), dtype=np.int64)
            if recs and gt_objs:
                pairs = []
                for gi, g in enumerate(gt_objs):
                    tol = max(14.0, 1.35 * g["r"])
                    for pi, r in enumerate(recs):
                        d = math.hypot(g["cy"] - r["centroid"][0], g["cx"] - r["centroid"][1])
                        if d <= tol:
                            pairs.append((d, gi, pi))
                pairs.sort(key=lambda x: x[0])
                mg, mp = set(), set()
                for _, gi, pi in pairs:
                    if gi in mg or pi in mp:
                        continue
                    mg.add(gi)
                    mp.add(pi)
                    lbls[pi] = gt_objs[gi]["cls"]

            p5 = st["sem_probs"][5]
            flat = p5.ravel()
            k = max(16, len(flat) // 400)
            items.append(
                {
                    "cohort": coh,
                    "s1_risk": float(pr_info["risk"]),
                    "s2_top": float(np.partition(flat, -k)[-k:].mean()),
                    "s2_frac": float(math.tanh(float(np.mean(p5 > 0.45)) * 45.0)),
                    "is_contaminated": is_contam,
                    "gt_live": gt_live,
                    "gt_dead": gt_dead,
                    "toks": toks.astype(np.float32),
                    "lbls": lbls,
                    "areas": np.array([r["area"] for r in recs], dtype=np.float32),
                }
            )
    return items


@torch.no_grad()
def _extract_hct116_dev_clean_conformal_items(
    stage2: PATv4InstanceConfluencyUNet,
    s1_pred: SafetyNetPredictor,
    flow_params: Dict[str, Any],
    device: str,
    max_samples: int = 40,
) -> List[Dict[str, Any]]:
    """
    Extract clean mammalian HCT116_Dev (60%) evidence bags (including bright white phase halos &
    lamellipodia) strictly as clean (y=0) hard-negatives for Split Conformal calibration!
    """
    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    dev_recs = [r for r in manifest["samples"] if r["split"] == "dev"]
    step = max(1, len(dev_recs) // max_samples)
    chosen = dev_recs[::step][:max_samples]

    out_items = []
    for rec in chosen:
        img = cv2.imread(str(ROOT_DIR / rec["local_cache_path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img, _ = preprocess_v4_frame(img, enable_vignette_crop=True, enable_hud_mask=False)
        if float(np.std(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))) < 2.5:
            continue
        s1_r = s1_pred.predict_clip([img], magnification="auto")
        x5, aux = extract_pat_v4_5ch(img, target_hw=(min(img.shape[0], 768), min(img.shape[1], 1024)))
        st = run_seamless_full_fov_stitching(stage2, x5, device, patch_size=512, overlap=96, chunk_size=4)
        inst_p = separate_instances_flow_v4_float64(
            st["fg_prob"], st["flow_pred"], boundary_prob=st["boundary_prob"], sem_probs=st["sem_probs"], **flow_params
        )
        recs, toks = extract_v4_object_features(
            inst_p, aux, st["sem_probs"], st["dec_feat"],
            st["fg_prob"], st["flow_pred"], st["boundary_prob"], st["confluency_prob"],
            s1_heatmap=s1_r["heatmap"],
        )
        p5 = st["sem_probs"][5]
        flat = p5.ravel()
        k = max(16, len(flat) // 400)
        out_items.append(
            {
                "cohort": "hct116_dev_clean",
                "s1_risk": float(s1_r["risk_score"]),
                "s2_top": float(np.partition(flat, -k)[-k:].mean()),
                "s2_frac": float(math.tanh(float(np.mean(p5 > 0.45)) * 45.0)),
                "is_contaminated": False,
                "gt_live": 0,
                "gt_dead": 0,
                "toks": toks.astype(np.float32),
                "lbls": np.zeros(len(recs), dtype=np.int64),
                "areas": np.array([r["area"] for r in recs], dtype=np.float32),
            }
        )
    print(f"  [HCT116_Dev Clean Hard-Negatives] Extracted {len(out_items)} clean mammalian fields for Conformal calibration", flush=True)
    return out_items


def train_pat_v4(
    stage2_phase1_epochs: int = 7,
    stage2_phase2_epochs: int = 4,
    stage3_epochs: int = 44,
    batch_size: int = 6,
    grad_accum: int = 2,
    lr_stage2: float = 9.0e-4,
    seed: int = 4040,
) -> Path:
    assert 4 <= batch_size <= 8
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    PAT_V4_DIR.mkdir(parents=True, exist_ok=True)

    tr_dirs, va_oof_dirs, val_dirs, cohorts = _split_public_well_disjoint()
    print(
        f"[PAT v4.0 Train] Device={device} | public_tr={len(tr_dirs)}, unseen_oof={len(va_oof_dirs)}, val_cal={len(val_dirs)} | "
        f"Phase1={stage2_phase1_epochs}ep, Phase2(+HCT116_Dev)={stage2_phase2_epochs}ep, Stage3={stage3_epochs}ep",
        flush=True,
    )

    stage2 = PATv4InstanceConfluencyUNet(in_ch=5, num_classes=V4_NUM_CLASSES).to(device)
    print(f"[PAT v4.0] Stage 2 params: {sum(p.numel() for p in stage2.parameters()):,}", flush=True)

    if STAGE2_CKPT_DISK.exists():
        ck2 = torch.load(STAGE2_CKPT_DISK, map_location="cpu", weights_only=False)
        best_s2_state = ck2["stage2_state_dict"]
        best_s2_loss = float(ck2["val_stage2_loss"])
        stage2.load_state_dict(best_s2_state)
        stage2.eval()
        print(f"[PAT v4.0] Resumed Stage 2 from {STAGE2_CKPT_DISK} (val_loss={best_s2_loss:.4f})", flush=True)
    else:
        flow_cache, tgt_cache = _load_or_build_target_caches(tr_dirs + val_dirs, cohorts, work_size=WORK_SIZE)
        _warmstart_stage2_from_v3(stage2)

        va_ds = PATv4Stage2Dataset(val_dirs, flow_cache, tgt_cache, cohorts, augment=False, work_size=WORK_SIZE)
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        def _make_balanced_loader(hct_pseudo: List[Dict[str, Any]] | None = None, n_samples_ep: int = 900) -> Tuple[PATv4Stage2Dataset, DataLoader]:
            ds = PATv4Stage2Dataset(tr_dirs, flow_cache, tgt_cache, cohorts, augment=True, work_size=WORK_SIZE, hct_pseudo_items=hct_pseudo)
            coh_cnt: Dict[str, int] = {}
            for d in tr_dirs:
                c = cohorts[d.name]
                coh_cnt[c] = coh_cnt.get(c, 0) + 1
            weights = [1.0 / float(coh_cnt[cohorts[d.name]]) for d in tr_dirs]
            if hct_pseudo:
                pub_sum = sum(weights)
                w_hct = (0.33 * pub_sum) / float(len(hct_pseudo))
                weights.extend([w_hct] * len(hct_pseudo))
            sampler = WeightedRandomSampler(weights, num_samples=n_samples_ep, replacement=True)
            return ds, DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=True)

        def _eval_s2() -> float:
            stage2.eval()
            vl, nv = 0.0, 0
            with torch.no_grad():
                for batch in va_loader:
                    b_dev = {k: v.to(device) for k, v in batch.items()}
                    if device == "xpu":
                        with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                            out = stage2(b_dev["x"])
                        torch.xpu.synchronize()
                    else:
                        out = stage2(b_dev["x"])
                    vl += float(compute_v4_stage2_loss(out, b_dev).item())
                    nv += 1
                    del b_dev, out
            return vl / max(1, nv)

        opt2 = torch.optim.AdamW(stage2.parameters(), lr=lr_stage2, weight_decay=8e-4, foreach=False)
        total_s2_ep = stage2_phase1_epochs + stage2_phase2_epochs
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=total_s2_ep, eta_min=lr_stage2 * 0.06)
        ema_state = {k: v.detach().cpu().float().clone() for k, v in stage2.state_dict().items()}
        ema_decay = 0.990

        best_s2_loss = 1e9
        best_s2_state = None
        tr_ds, tr_loader = _make_balanced_loader(hct_pseudo=None, n_samples_ep=900)

        for ep in range(1, total_s2_ep + 1):
            if ep == stage2_phase1_epochs + 1:
                assert best_s2_state is not None
                stage2.load_state_dict(best_s2_state)
                hct_pseudo = build_hct116_dev_pseudo_crops(stage2, device, max_crops=150, work_size=WORK_SIZE)
                tr_ds, tr_loader = _make_balanced_loader(hct_pseudo=hct_pseudo, n_samples_ep=1050)

            t0 = time.perf_counter()
            tr_ds.set_epoch(ep)
            stage2.train()
            tr_l, n_st = 0.0, 0
            opt2.zero_grad(set_to_none=True)

            for st_i, batch in enumerate(tr_loader, start=1):
                b_dev = {k: v.to(device) for k, v in batch.items()}
                if device == "xpu":
                    with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                        out = stage2(b_dev["x"])
                    loss = compute_v4_stage2_loss(out, b_dev)
                else:
                    out = stage2(b_dev["x"])
                    loss = compute_v4_stage2_loss(out, b_dev)

                (loss / float(grad_accum)).backward()
                tr_l += float(loss.detach().item())
                n_st += 1

                if st_i % grad_accum == 0 or st_i == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(stage2.parameters(), max_norm=2.0, foreach=False)
                    opt2.step()
                    opt2.zero_grad(set_to_none=True)
                    if device == "xpu":
                        torch.xpu.synchronize()
                        if st_i % 40 == 0:
                            torch.xpu.empty_cache()
                    with torch.no_grad():
                        for k, v in stage2.state_dict().items():
                            vc = v.detach().cpu()
                            if vc.is_floating_point():
                                ema_state[k].mul_(ema_decay).add_(vc.float(), alpha=1.0 - ema_decay)
                            else:
                                ema_state[k] = vc.clone()
                del b_dev, out, loss
            sch2.step()

            va_l = _eval_s2()
            raw_st = {k: v.detach().cpu().clone() for k, v in stage2.state_dict().items()}
            ema_va = 1e9
            if ep in (stage2_phase1_epochs, stage2_phase1_epochs + 2, total_s2_ep):
                stage2.load_state_dict({k: v.to(raw_st[k].dtype) for k, v in ema_state.items()})
                ema_va = _eval_s2()
                stage2.load_state_dict(raw_st)

            tag = "P1-Pub" if ep <= stage2_phase1_epochs else "P2+HCT"
            print(
                f"[v4 Stage2 {tag} Ep {ep:02d}/{total_s2_ep}] tr={tr_l/max(1,n_st):.4f} | val={va_l:.4f} | ema={ema_va:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if va_l < best_s2_loss:
                best_s2_loss = va_l
                best_s2_state = raw_st
            if ema_va < best_s2_loss:
                best_s2_loss = ema_va
                best_s2_state = {k: v.to(raw_st[k].dtype).clone() for k, v in ema_state.items()}
            if ep == total_s2_ep:
                final_p2_state = {k: v.to(raw_st[k].dtype).clone() for k, v in ema_state.items()} if ema_va <= va_l else raw_st
                if min(va_l, ema_va) <= best_s2_loss * 1.05:
                    best_s2_state = final_p2_state

            gc.collect()
            if device == "xpu":
                torch.xpu.empty_cache()

        del flow_cache, tgt_cache
        gc.collect()
        assert best_s2_state is not None
        torch.save({"stage2_state_dict": best_s2_state, "val_stage2_loss": best_s2_loss}, STAGE2_CKPT_DISK)
        stage2.load_state_dict(best_s2_state)
        stage2.eval()
        print(f"[PAT v4.0] Stage 2 finished & checkpointed -> {STAGE2_CKPT_DISK} (best val_loss={best_s2_loss:.4f})", flush=True)

    # =========================================================================
    # PHASE B: Stage 3 6-State Canonical MLP Training + Replay Buffer + Conformal
    # =========================================================================
    flow_params = {"fg_thr": 0.56, "sink_thr": 6, "n_steps": 58, "min_area": 22, "sink_k": 5, "soft_tau": 0.25}

    tr_by_c: Dict[str, List[Path]] = {}
    for d in tr_dirs:
        tr_by_c.setdefault(cohorts[d.name], []).append(d)
    tr_s3_dirs: List[Path] = []
    for cl in tr_by_c.values():
        step = max(1, len(cl) // 200)
        tr_s3_dirs.extend(cl[::step][:200])

    all_s3 = tr_s3_dirs + va_oof_dirs + val_dirs
    priors = precompute_stage1_priors(all_s3, device)

    print(f"[PAT v4.0] Extracting 64-dim 6-State Stage 3 bags (tr={len(tr_s3_dirs)}, oof={len(va_oof_dirs)}, val={len(val_dirs)})...", flush=True)
    tr_items = _extract_v4_stage3_bags(stage2, tr_s3_dirs, priors, cohorts, flow_params, device)
    oof_items = _extract_v4_stage3_bags(stage2, va_oof_dirs, priors, cohorts, flow_params, device)
    val_items = _extract_v4_stage3_bags(stage2, val_dirs, priors, cohorts, flow_params, device)

    s1_pred = SafetyNetPredictor(weights_path=DEFAULT_UNIVERSAL_WEIGHTS)
    hct_clean_items = _extract_hct116_dev_clean_conformal_items(stage2, s1_pred, flow_params, device, max_samples=42)

    bags = []
    for it in tr_items:
        if len(it["toks"]) >= 2:
            bags.append((it["toks"], it["lbls"], it["gt_live"], it["gt_dead"], True))
    for _ in range(4):
        for it in oof_items:
            if len(it["toks"]) >= 2:
                bags.append((it["toks"], it["lbls"], it["gt_live"], it["gt_dead"], True))

    # Save Replay Buffer (~2,400 representative balanced tokens) for Step 4 Continual Lab Adapter!
    rep_toks, rep_lbls = [], []
    for it in (tr_items + oof_items):
        if len(it["toks"]) > 0:
            rep_toks.append(it["toks"])
            rep_lbls.append(it["lbls"])
    all_rt = np.concatenate(rep_toks, axis=0)
    all_rl = np.concatenate(rep_lbls, axis=0)
    rng_rep = np.random.default_rng(4040)
    keep_rep = []
    for c in range(V4_NUM_CLASSES):
        ci = np.nonzero(all_rl == c)[0]
        if len(ci) > 0:
            k_c = min(len(ci), 400)
            keep_rep.append(rng_rep.choice(ci, size=k_c, replace=False))
    rep_idx = np.concatenate(keep_rep)
    torch.save({"tokens": all_rt[rep_idx].astype(np.float32), "labels": all_rl[rep_idx].astype(np.int64)}, REPLAY_BUFFER_PATH)
    print(f"[PAT v4.0] Saved Continual Replay Buffer ({len(rep_idx)} balanced tokens) -> {REPLAY_BUFFER_PATH}", flush=True)

    stage3 = PATv4Stage3MLP(in_dim=V4_TOKEN_DIM, hidden=232, num_classes=V4_NUM_CLASSES).to(device)
    print(f"[PAT v4.0] Stage 3 6-State MLP params: {sum(p.numel() for p in stage3.parameters()):,}", flush=True)

    opt3 = torch.optim.AdamW(stage3.parameters(), lr=1.4e-3, weight_decay=8e-4, foreach=False)
    sch3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=stage3_epochs, eta_min=7e-5)
    cls_w3 = torch.tensor([1.20, 1.00, 1.15, 1.65, 1.85, 2.70], device=device, dtype=torch.float32)

    rng3 = np.random.default_rng(seed + 99)
    best_s3_sc = -1e9
    best_s3_state = None
    bsz3 = 24

    for ep in range(1, stage3_epochs + 1):
        stage3.train()
        order = rng3.permutation(len(bags))
        for start in range(0, len(order), bsz3):
            b_list = [bags[int(i)] for i in order[start : start + bsz3]]
            bsz = len(b_list)
            max_m = max(len(b[0]) for b in b_list)
            tb = np.zeros((bsz, max_m, V4_TOKEN_DIM), dtype=np.float32)
            lb = np.full((bsz, max_m), -100, dtype=np.int64)
            vm = np.zeros((bsz, max_m), dtype=np.float32)
            for bi, (t_np, l_np, _, _, _) in enumerate(b_list):
                m = len(t_np)
                tb[bi, :m] = t_np + rng3.normal(0.0, 0.03, size=t_np.shape).astype(np.float32)
                lb[bi, :m] = l_np
                vm[bi, :m] = 1.0
            tt = torch.from_numpy(tb).to(device)
            lt = torch.from_numpy(lb).to(device)
            vt = torch.from_numpy(vm).to(device)

            opt3.zero_grad(set_to_none=True)
            lg = stage3(tt)
            loss = F.cross_entropy(lg.reshape(-1, V4_NUM_CLASSES), lt.reshape(-1), weight=cls_w3, ignore_index=-100)

            # Differentiable Soft Count-MAPE + Viability-MAE global loss (Live = cls 1 + cls 2, Dead = cls 3)
            pr = torch.softmax(lg, dim=-1)
            s_live = ((pr[:, :, 1] + pr[:, :, 2]) * vt).sum(dim=1)
            s_dead = (pr[:, :, 3] * vt).sum(dim=1)
            s_tot = s_live + s_dead
            aux_l = []
            for bi, (_, _, gl, gd, _) in enumerate(b_list):
                if (gl + gd) >= 5:
                    gf = float(gl + gd)
                    aux_l.append(1.0 * torch.abs(s_tot[bi] - gf) / gf + 0.35 * torch.abs(s_live[bi] / (s_tot[bi] + 1e-4) - float(gl) / gf))
            if aux_l:
                loss = loss + torch.stack(aux_l).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(stage3.parameters(), max_norm=2.0, foreach=False)
            opt3.step()
            if device == "xpu":
                torch.xpu.synchronize()
        sch3.step()

        if ep % 4 == 0 or ep == stage3_epochs:
            stage3.eval()
            tp = np.zeros(V4_NUM_CLASSES, dtype=np.int64)
            fp = np.zeros(V4_NUM_CLASSES, dtype=np.int64)
            fn = np.zeros(V4_NUM_CLASSES, dtype=np.int64)
            coh_m: Dict[str, List[float]] = {}
            with torch.no_grad():
                for it in val_items:
                    if len(it["toks"]) > 0:
                        pr_i = stage3(torch.from_numpy(it["toks"]).unsqueeze(0).to(device))[0].argmax(dim=-1).cpu().numpy()
                    else:
                        pr_i = np.zeros(0, dtype=np.int64)
                    for c in range(V4_NUM_CLASSES):
                        tp[c] += int(np.sum((pr_i == c) & (it["lbls"] == c)))
                        fp[c] += int(np.sum((pr_i == c) & (it["lbls"] != c)))
                        fn[c] += int(np.sum((pr_i != c) & (it["lbls"] == c)))
                    gt_t = it["gt_live"] + it["gt_dead"]
                    if gt_t >= 5:
                        p_t = int(np.sum((pr_i == 1) | (pr_i == 2) | (pr_i == 3)))
                        coh_m.setdefault(it["cohort"], []).append(abs(p_t - gt_t) / float(gt_t))
            f1s = [float(2 * tp[c] / max(1, 2 * tp[c] + fp[c] + fn[c])) for c in range(V4_NUM_CLASSES)]
            vmape = float(np.mean([np.mean(v) for v in coh_m.values()])) if coh_m else 1.0
            comp = float(np.mean(f1s[1:5])) - 0.60 * vmape
            if ep % 8 == 0 or ep == stage3_epochs:
                print(
                    f"  [v4 Stage3 Ep {ep:02d}/{stage3_epochs}] F1(Spr/Rnd/Dead/Deb/Mic)="
                    f"{f1s[1]:.3f}/{f1s[2]:.3f}/{f1s[3]:.3f}/{f1s[4]:.3f}/{f1s[5]:.3f} | val_MAPE={vmape*100:.2f}%",
                    flush=True,
                )
            if comp > best_s3_sc:
                best_s3_sc = comp
                best_s3_state = {k: v.detach().cpu().clone() for k, v in stage3.state_dict().items()}

    assert best_s3_state is not None
    stage3.load_state_dict(best_s3_state)
    stage3.eval()

    # Calibrate Split Conformal on Well-Disjoint OOF + HCT116_Dev clean lamellipodia hard-negatives!
    def _ev_mat(items_list: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        with torch.no_grad():
            for it in items_list:
                p3 = None
                if len(it["toks"]) > 0:
                    lg = stage3(torch.from_numpy(it["toks"]).unsqueeze(0).to(device))[0].float()
                    p3 = torch.softmax(lg, dim=-1).cpu().numpy()
                s3_max = s3_top2 = s3_area = 0.0
                if p3 is not None and len(p3) > 0:
                    pm = p3[:, 5]
                    s3_max = float(np.max(pm))
                    s3_top2 = float(np.mean(np.partition(pm, -2)[-2:])) if len(pm) >= 2 else s3_max * 0.5
                    pr_c = np.argmax(p3, axis=-1)
                    s3_area = float(np.sum(it["areas"][pr_c == 5]))
                xs.append(np.array([it["s1_risk"], it["s2_top"], it["s2_frac"], s3_max, s3_top2, math.tanh(s3_area / 900.0)], dtype=np.float32))
                ys.append(1 if it["is_contaminated"] else 0)
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

    # Half of HCT116_Dev clean items go into logistic fit (hard negatives), half into conformal calibration!
    hct_fit = hct_clean_items[::2]
    hct_cal = hct_clean_items[1::2]
    X_tr_e, y_tr_e = _ev_mat(tr_items + oof_items + hct_fit)
    X_va_e, y_va_e = _ev_mat(val_items + hct_cal)

    clf = LogisticRegression(C=1.5, class_weight="balanced", max_iter=500).fit(X_tr_e, y_tr_e)
    coef = np.maximum(clf.coef_[0].astype(np.float32), 0.0)
    intercept = float(clf.intercept_[0])

    tr_s = 1.0 / (1.0 + np.exp(-np.clip(X_tr_e @ coef + intercept, -20.0, 20.0)))
    tr_c99 = float(np.quantile(tr_s[y_tr_e == 0], 0.995))
    tr_p05 = float(np.quantile(tr_s[y_tr_e == 1], 0.05))
    deadband = float(np.clip(tr_c99 + 0.35 * max(0.0, tr_p05 - tr_c99), 0.18, 0.58))

    va_s = 1.0 / (1.0 + np.exp(-np.clip(X_va_e @ coef + intercept, -20.0, 20.0)))
    cal_scores = np.sort(np.maximum(0.0, va_s[y_va_e == 0] - deadband).astype(np.float32))

    # Save safety_net_pat_v4.pt
    ckpt_v4 = {
        "version": "SafetyNet-PAT-v4.0-SeamlessFullFOV-5Ch-6State",
        "in_ch": 5,
        "in_dim": V4_TOKEN_DIM,
        "num_classes": V4_NUM_CLASSES,
        "flow_params": flow_params,
        "bg_logit_bias": 0.0,
        "stage2_state_dict": best_s2_state,
        "stage3_state_dict": best_s3_state,
        "conformal_coef": coef.tolist(),
        "conformal_intercept": intercept,
        "conformal_deadband": deadband,
        "conformal_cal_scores": cal_scores.tolist(),
        "val_stage2_loss": best_s2_loss,
        "val_stage3_score": best_s3_sc,
    }
    DEFAULT_PAT_V4_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt_v4, DEFAULT_PAT_V4_WEIGHTS)
    print(f"[PAT v4.0] Saved weights -> {DEFAULT_PAT_V4_WEIGHTS} (deadband={deadband:.3f}, n_cal={len(cal_scores)})", flush=True)
    return DEFAULT_PAT_V4_WEIGHTS


if __name__ == "__main__":
    train_pat_v4()
