"""
SafetyNet-PAT v4.1 Targeted Remediation Training Pipeline (src/train_pat_v4_1.py).

Strictly uses ONLY:
  1) data/public_train_v3/samples/ (well-disjoint split; NEVER touches test_vault_pat_v3)
  2) HCT116_Dev (112 images from HCT116_SPLIT_MANIFEST.json where split == "dev";
     NEVER touches HCT116_Locked_Test or Tier-3 blind HDF/P13 folders!)

Fixes all 4 visually audited v4.0 failure modes:
  1) Hemocytometer Glass Grid Hallucination -> solved deterministically in pat_v4_optics.py
  2) 10x Post-Passage Phase-Bright Rounded Live Spheres discarded as Coarse Debris ->
     dedicated HCT116_Dev sphere pseudo-GT + synthetic phase-bright sphere augmentation
     + fast 4-epoch Stage 2 warm-start fine-tuning + Stage 3 6-State re-training
  3) 57.5% False Contamination Alarms on Clean Normal Lab Cultures ->
     full HCT116_Dev (~109 focused images) Clean-Baseline Logistic Reweighting +
     Dual-Domain Group-Conditional (Mondrian) Split Conformal Calibration (alpha=0.05)
  4) Large Isolated Vacuolated Detached Dead Cell misclassified as Spread Live ->
     enhanced bimodal pore/cavitation feature + isolated vacuolated dead training targets

Saves BOTH:
  - src/weights/safety_net_pat_v4.pt   (active Workbench default)
  - src/weights/safety_net_pat_v4_1.pt (versioned v4.1 backup)
  - experiments/pat_v4/v4_replay_buffer.pt (updated balanced 6-state replay buffer)
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import find_objects, maximum_filter
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.pat_v4_model import (
    DEFAULT_PAT_V4_WEIGHTS,
    PATv4InstanceConfluencyUNet,
    PATv4Stage3MLP,
    run_seamless_full_fov_stitching,
    separate_instances_flow_v4_float64,
)
from src.pat_v4_optics import (
    V4_NUM_CLASSES,
    V4_TOKEN_DIM,
    detect_hemocytometer_grid,
    extract_pat_v4_5ch,
    extract_v4_object_features,
    preprocess_v4_frame,
)
from src.predictor import DEFAULT_UNIVERSAL_WEIGHTS, SafetyNetPredictor
from src.train_pat_v3 import build_flow_and_boundary_targets, precompute_stage1_priors
from src.train_pat_v4 import (
    PAT_V4_DIR,
    REPLAY_BUFFER_PATH,
    SPLIT_MANIFEST,
    STAGE2_CKPT_DISK,
    WORK_SIZE,
    PATv4Stage2Dataset,
    _extract_v4_stage3_bags,
    _load_or_build_target_caches,
    _split_public_well_disjoint,
    compute_v4_stage2_loss,
    get_device,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
PAT_V4_1_DIR = ROOT_DIR / "experiments" / "pat_v4_1"
PAT_V4_1_WEIGHTS = ROOT_DIR / "src" / "weights" / "safety_net_pat_v4_1.pt"
STAGE2_V4_1_DISK = PAT_V4_1_DIR / "v4_1_stage2_best.pt"

SUSPENSION_DEV_KEYWORDS = ("부유후", "계대 후", "계대배양 후", "입고 직전", "배양후")


def _is_dev_suspension_file(rel_path: str) -> bool:
    return any(kw in rel_path for kw in SUSPENSION_DEV_KEYWORDS)


# =============================================================================
# 1. Physics Pseudo-GT for HCT116_Dev Post-Passage Phase-Bright Spheres
# =============================================================================
def segment_phase_bright_spheres_crop(crop_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect and watershed-split in-focus 10x rounded live spheres in freshly passaged /
    suspended HCT116_Dev fields (both blazing white-yellow phase-bright spheres on blue-gray
    phase contrast AND dense newly seeded brightfield spheres), strictly rejecting faint
    out-of-focus diffraction rings.
    Returns (inst_map int32, sem6 int64) where every separated healthy sphere is class 2 (Rounded Live).
    """
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    bg_slow = cv2.GaussianBlur(gray, (0, 0), 22.0)
    dev = gray - bg_slow

    # Estimate background MAD on smooth low-gradient media pixels
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    bg_m = gmag <= float(np.percentile(gmag, 45))
    bg_vals = gray[bg_m] if int(bg_m.sum()) >= 64 else gray.ravel()
    med_bg = float(np.median(bg_vals))
    mad_bg = float(np.median(np.abs(bg_vals - med_bg))) * 1.4826 + 0.008

    # Subtype A: Phase-bright blazing white/yellow glowing spheres (dev_0075, dev_0173, dev_0174, dev_0187)
    # Require strong positive core prominence well above out-of-focus diffraction rings!
    thr_bright = max(0.11, 5.2 * mad_bg)
    bright_bin = ((dev > thr_bright) | (gray > min(0.92, med_bg + max(0.16, 6.5 * mad_bg)))).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bright_bin = cv2.morphologyEx(bright_bin, cv2.MORPH_OPEN, k3)
    bright_bin = cv2.morphologyEx(bright_bin, cv2.MORPH_CLOSE, k3)

    # Subtype B: Tightly packed newly seeded dark-rimmed brightfield spheres (dev_0046..0049 '입고 직전')
    dog_small = cv2.GaussianBlur(gray, (0, 0), 1.8) - cv2.GaussianBlur(gray, (0, 0), 6.5)
    dark_rim = (dog_small < -max(0.035, 2.8 * mad_bg)).astype(np.uint8)
    fg_cand = bright_bin.copy()
    if float(bright_bin.mean()) < 0.015 and float(dark_rim.mean()) > 0.06:
        # Individual bright centers inside dark circular rims (LoG blob centers)
        center_blob = (dog_small > max(0.018, 1.5 * mad_bg)).astype(np.uint8)
        fg_cand = cv2.morphologyEx(center_blob, cv2.MORPH_OPEN, k3)
        fg_cand = cv2.dilate(fg_cand, k3)

    inst_map = np.zeros((h, w), dtype=np.int32)
    sem6 = np.zeros((h, w), dtype=np.int64)
    next_id = 1

    sm_g = cv2.GaussianBlur(gray, (0, 0), 1.5)
    n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(fg_cand)
    for cid in range(1, n_cc):
        area = int(cc_st[cid, cv2.CC_STAT_AREA])
        if area < 24 or area > 4500:
            continue
        bx, by, bw, bh = int(cc_st[cid, 0]), int(cc_st[cid, 1]), int(cc_st[cid, 2]), int(cc_st[cid, 3])
        sub = (cc_lbl[by : by + bh, bx : bx + bw] == cid).astype(np.uint8)

        # Reject very faint low-gradient out-of-focus diffraction blobs
        sub_grad = float(np.mean(gmag[by : by + bh, bx : bx + bw][sub > 0]))
        sub_peak = float(np.max(dev[by : by + bh, bx : bx + bw][sub > 0]))
        if sub_grad < 0.035 and sub_peak < 0.14:
            continue

        # Split touching doublets/triplets/clusters using combined distance-transform + luminance peak markers
        sub_masks: List[np.ndarray] = []
        if area >= 150:
            dt = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
            score_m = dt / max(1.0, float(dt.max())) + 0.55 * np.clip(sm_g[by : by + bh, bx : bx + bw], 0.0, 1.0)
            score_m = score_m * sub.astype(np.float32)
            loc_max = (score_m == maximum_filter(score_m, size=9)) & (dt >= 2.8) & (sub > 0)
            n_pk, pk_lbl = cv2.connectedComponents(loc_max.astype(np.uint8))
            if 2 <= n_pk - 1 <= 24:
                ys_p, xs_p = np.nonzero(sub)
                py_k, px_k = [], []
                for pid in range(1, n_pk):
                    ky, kx = np.nonzero(pk_lbl == pid)
                    py_k.append(float(ky.mean()))
                    px_k.append(float(kx.mean()))
                dmat = (ys_p[:, None] - np.array(py_k)[None, :]) ** 2 + (xs_p[:, None] - np.array(px_k)[None, :]) ** 2
                asgn = np.argmin(dmat, axis=1)
                for ki in range(len(py_k)):
                    m_i = np.zeros_like(sub)
                    sel = asgn == ki
                    if 22 <= int(sel.sum()) <= 950:
                        m_i[ys_p[sel], xs_p[sel]] = 1
                        sub_masks.append(m_i)
        if not sub_masks:
            if area <= 950:
                sub_masks = [sub]
            else:
                continue

        for m_i in sub_masks:
            # Dilate slightly by 1px to include thin rim of glowing sphere
            m_d = cv2.dilate(m_i, k3)
            # Do not overwrite already assigned instances
            region = inst_map[by : by + bh, bx : bx + bw]
            put = (m_d > 0) & (region == 0)
            if int(put.sum()) < 22:
                continue
            region[put] = next_id
            sem6[by : by + bh, bx : bx + bw][put] = 2  # Class 2: Rounded Live!
            next_id += 1

    return inst_map, sem6


@torch.no_grad()
def build_hct116_dev_v4_1_pseudo_crops(
    stage2: PATv4InstanceConfluencyUNet,
    device: str,
    n_adherent_crops: int = 110,
    n_sphere_crops: int = 120,
    work_size: int = WORK_SIZE,
) -> List[Dict[str, Any]]:
    """
    Build combined HCT116_Dev (60% ONLY!) self-training crops:
      1) Post-passage / suspension / pre-incubation phase-bright Rounded Live sphere crops (~120)
      2) Adherent HCT116 colony crops (~110) with sphere-rescue & isolated vacuolated dead labeling
    Strictly asserts zero leakage from HCT116_Locked_Test!
    """
    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    dev_recs = [r for r in manifest["samples"] if r["split"] == "dev"]
    assert all(r["split"] == "dev" and "locked_test" not in r["local_cache_path"] for r in dev_recs)

    susp_recs = [r for r in dev_recs if _is_dev_suspension_file(r["rel_path"])]
    adh_recs = [r for r in dev_recs if not _is_dev_suspension_file(r["rel_path"])]

    rng = np.random.default_rng(4141)
    pseudo_items: List[Dict[str, Any]] = []

    # --- A. Post-passage / Suspension Phase-Bright Rounded Live Sphere Crops ---
    sphere_added = 0
    if susp_recs:
        crops_per_img = max(2, int(math.ceil(n_sphere_crops / float(len(susp_recs)))) + 1)
        for rec in susp_recs:
            img = cv2.imread(str(ROOT_DIR / rec["local_cache_path"]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img, _ = preprocess_v4_frame(img, enable_vignette_crop=True, enable_hud_mask=False)
            if float(np.std(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))) < 2.5:
                continue
            h, w = img.shape[:2]
            for _ in range(crops_per_img):
                if sphere_added >= n_sphere_crops:
                    break
                cs = min(h, w, int(rng.choice([384, 448, 512])))
                y0 = int(rng.integers(0, max(1, h - cs + 1)))
                x0 = int(rng.integers(0, max(1, w - cs + 1)))
                crop = img[y0 : y0 + cs, x0 : x0 + cs]
                if cs != work_size:
                    crop = cv2.resize(crop, (work_size, work_size), interpolation=cv2.INTER_AREA)

                inst_p, sem6 = segment_phase_bright_spheres_crop(crop)
                if int(inst_p.max()) < 3:
                    continue
                fg_t, fl_t, touch_t, bnd_t, _ = build_flow_and_boundary_targets(
                    inst_p, (sem6 > 0).astype(np.uint8), work_size=work_size, n_iter=120
                )
                confl_t = (sem6 > 0).astype(np.float32)
                int_w = np.ones((work_size, work_size), dtype=np.float32)
                int_w[sem6 == 2] = 2.0  # Strong emphasis on Rounded Live spheres!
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
                sphere_added += 1

    # --- B. Adherent HCT116 Colony Crops (with Phase-Bright Sphere Rescue & Microbe Hard-Neg) ---
    stage2.eval()
    adh_added = 0
    for rec in adh_recs:
        if adh_added >= n_adherent_crops:
            break
        img = cv2.imread(str(ROOT_DIR / rec["local_cache_path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img, _ = preprocess_v4_frame(img, enable_vignette_crop=True, enable_hud_mask=False)
        if float(np.std(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))) < 2.5:
            continue
        h, w = img.shape[:2]
        n_c = 2 if adh_added < n_adherent_crops - 20 else 1
        for _ in range(n_c):
            if adh_added >= n_adherent_crops:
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
            inst_p = separate_instances_flow_v4_float64(
                fg_p, fl_p, boundary_prob=bp_p, sem_probs=sem_p,
                fg_thr=0.52, sink_thr=5, n_steps=56, min_area=18,
            )
            if int(inst_p.max()) < 3:
                continue

            sem_nomic = sem_p[:5]
            sem6 = np.zeros((work_size, work_size), dtype=np.int64)
            g_crop = aux["gray"]
            g_med = float(aux["g_med"])
            for idx0, sl in enumerate(find_objects(inst_p)):
                if sl is None:
                    continue
                uid = idx0 + 1
                sub = inst_p[sl] == uid
                area = int(sub.sum())
                if area < 18:
                    continue
                if float(np.mean(fg_p[sl][sub])) < 0.60:
                    inst_p[sl][sub] = 0
                    continue
                p_sub = sem_nomic[1:5, sl[0], sl[1]][:, sub].mean(axis=1)
                c_pred = 1 + int(np.argmax(p_sub))
                # Phase-bright sphere rescue inside adherent fields (prevents glowing mitotic spheres -> Debris!)
                core_p90 = float(np.percentile(g_crop[sl][sub], 90))
                if c_pred == 4 and 32 <= area <= 850 and (core_p90 - g_med) >= 0.14:
                    c_pred = 2
                sem6[sl][sub] = c_pred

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
            adh_added += 1

    print(
        f"  [HCT116_Dev v4.1 Pseudo-GT] Built {sphere_added} phase-bright Rounded Live sphere crops + "
        f"{adh_added} adherent colony crops (ZERO Locked_Test access)",
        flush=True,
    )
    return pseudo_items


# =============================================================================
# 2. Extract ALL HCT116_Dev Clean Evidence + Sphere & Vacuolated-Dead Stage 3 Bags
# =============================================================================
@torch.no_grad()
def extract_hct116_dev_v4_1_stage3_and_clean(
    stage2: PATv4InstanceConfluencyUNet,
    s1_pred: SafetyNetPredictor,
    flow_params: Dict[str, Any],
    device: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], np.ndarray]:
    """
    Runs Stage 2 v4.1 across ALL focused HCT116_Dev (112) images to produce:
      1) hct_clean_items (~107 focused normal lab fields) -> 50/50 split for Clean-Baseline
         Logistic Reweighting & Group-Conditional Split Conformal Calibration!
      2) hct_sphere_bags -> real 10x post-passage phase-bright spheres explicitly labeled
         class 2 (Rounded Live) so Stage 3 NEVER discards them as Coarse Debris!
      3) hct_adherent_bags -> real HCT116_Dev packed adherent colony interiors explicitly labeled
         class 1 (Spread Live) so Stage 3 preserves Spread vs Rounded separation cleanly!
      4) isolated_vacuolated_dead_tokens -> strictly isolated large vacuolated/cavited
         degenerating detached bodies in HCT116_Dev explicitly labeled class 3 (Dead)!
    """
    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    dev_recs = [r for r in manifest["samples"] if r["split"] == "dev"]
    assert all(r["split"] == "dev" and "locked_test" not in r["local_cache_path"] for r in dev_recs)

    stage2.eval()
    hct_clean_items: List[Dict[str, Any]] = []
    hct_sphere_bags: List[Dict[str, Any]] = []
    hct_adherent_bags: List[Dict[str, Any]] = []
    vac_dead_toks: List[np.ndarray] = []

    for rec in dev_recs:
        img = cv2.imread(str(ROOT_DIR / rec["local_cache_path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img, _ = preprocess_v4_frame(img, enable_vignette_crop=True, enable_hud_mask=False)
        gray_u8 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if float(np.std(gray_u8)) < 2.5:
            continue
        if float(cv2.Laplacian(gray_u8, cv2.CV_64F).var()) < 10.0:
            continue
        if detect_hemocytometer_grid(img)["is_hemocytometer_grid"]:
            continue

        s1_r = s1_pred.predict_clip([img], magnification="auto")
        wh = min(img.shape[0], 768)
        ww = min(img.shape[1], 1024)
        x5, aux = extract_pat_v4_5ch(img, target_hw=(wh, ww))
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
        hct_clean_items.append(
            {
                "cohort": "hct116_dev_clean",
                "rel_path": rec["rel_path"],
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

        if _is_dev_suspension_file(rec["rel_path"]) and len(recs) >= 3:
            img_w = cv2.resize(img, (ww, wh), interpolation=cv2.INTER_AREA) if img.shape[:2] != (wh, ww) else img
            sp_inst, _ = segment_phase_bright_spheres_crop(img_w)
            lbl_sp = np.full(len(recs), -100, dtype=np.int64)
            n_pos_sp = 0
            for ri, r_obj in enumerate(recs):
                cy, cx = int(np.clip(round(r_obj["centroid"][0]), 0, wh - 1)), int(np.clip(round(r_obj["centroid"][1]), 0, ww - 1))
                if sp_inst[cy, cx] > 0 or (
                    32.0 <= r_obj["area"] <= 1100.0
                    and r_obj["circularity"] >= 0.58
                    and r_obj.get("core_p90_delta", 0.0) >= 0.12
                ):
                    lbl_sp[ri] = 2  # Class 2: Rounded Live!
                    n_pos_sp += 1
                elif r_obj["area"] < 24.0 and r_obj.get("core_p90_delta", 0.0) < 0.05:
                    lbl_sp[ri] = 4  # Tiny dark low-contrast particle -> Coarse Debris
            if n_pos_sp >= 3:
                hct_sphere_bags.append(
                    {
                        "toks": toks.astype(np.float32),
                        "lbls": lbl_sp,
                        "gt_live": n_pos_sp,
                        "gt_dead": 0,
                    }
                )
        elif len(recs) >= 8:
            # Adherent HCT116_Dev fields: preserve Spread Live (1) inside cobblestone colonies,
            # while ONLY tagging genuinely isolated large vacuolated/cavited detached bodies as Dead (3)!
            lbl_adh = np.full(len(recs), -100, dtype=np.int64)
            n_sp_adh = 0
            for ri, r_obj in enumerate(recs):
                sem_obj = toks[ri, 26:32]  # Stage-2 6-class mean probs (0..5)
                if r_obj["neighbor_touch_frac"] >= 0.22 and sem_obj[1] >= 0.25 and sem_obj[3] < 0.35:
                    lbl_adh[ri] = 1  # Spread / Cobblestone Live!
                    n_sp_adh += 1
                elif (
                    r_obj["neighbor_touch_frac"] <= 0.01
                    and 1100.0 <= r_obj["area"] <= 7500.0
                    and r_obj["vacuole_index"] >= 0.48
                    and r_obj.get("core_p90_delta", 0.0) < 0.14
                    and (r_obj["solidity"] <= 0.86 or r_obj["blebbing_index"] >= 0.26)
                ):
                    lbl_adh[ri] = 3  # Strictly isolated large vacuolated degenerating Dead cell!
                    vac_dead_toks.append(toks[ri])
            if n_sp_adh >= 8:
                hct_adherent_bags.append(
                    {
                        "toks": toks.astype(np.float32),
                        "lbls": lbl_adh,
                        "gt_live": n_sp_adh,
                        "gt_dead": 0,
                    }
                )

    vac_arr = np.stack(vac_dead_toks, axis=0).astype(np.float32) if vac_dead_toks else np.zeros((0, V4_TOKEN_DIM), dtype=np.float32)
    print(
        f"  [HCT116_Dev v4.1] Clean fields={len(hct_clean_items)} | Adherent Spread bags={len(hct_adherent_bags)} | "
        f"Phase-Bright Sphere bags={len(hct_sphere_bags)} | Isolated Vacuolated Dead tokens={len(vac_arr)}",
        flush=True,
    )
    return hct_clean_items, hct_sphere_bags, hct_adherent_bags, vac_arr


# =============================================================================
# 3. Full PAT v4.1 Training & Clean-Baseline Conformal Calibration
# =============================================================================
def train_pat_v4_1(
    stage2_ft_epochs: int = 4,
    stage3_epochs: int = 48,
    batch_size: int = 6,
    grad_accum: int = 2,
    lr_stage2: float = 3.5e-4,
    seed: int = 4141,
) -> Path:
    assert 4 <= batch_size <= 8
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    PAT_V4_1_DIR.mkdir(parents=True, exist_ok=True)

    tr_dirs, va_oof_dirs, val_dirs, cohorts = _split_public_well_disjoint()
    print(
        f"[PAT v4.1 Train] Device={device} | public_tr={len(tr_dirs)}, oof={len(va_oof_dirs)}, val_cal={len(val_dirs)} | "
        f"Stage2 FT={stage2_ft_epochs}ep, Stage3={stage3_epochs}ep",
        flush=True,
    )

    stage2 = PATv4InstanceConfluencyUNet(in_ch=5, num_classes=V4_NUM_CLASSES).to(device)
    if STAGE2_V4_1_DISK.exists():
        ck2 = torch.load(STAGE2_V4_1_DISK, map_location="cpu", weights_only=False)
        best_s2_state = ck2["stage2_state_dict"]
        best_s2_loss = float(ck2["val_stage2_loss"])
        stage2.load_state_dict(best_s2_state)
        stage2.eval()
        print(f"[PAT v4.1] Resumed Stage 2 v4.1 from {STAGE2_V4_1_DISK} (val_loss={best_s2_loss:.4f})", flush=True)
    else:
        # Warm-start directly from PAT v4.0 best Stage 2 weights!
        init_src = STAGE2_CKPT_DISK if STAGE2_CKPT_DISK.exists() else DEFAULT_PAT_V4_WEIGHTS
        ck_init = torch.load(init_src, map_location="cpu", weights_only=False)
        stage2.load_state_dict(ck_init["stage2_state_dict"], strict=True)
        print(f"[PAT v4.1] Warm-started Stage 2 from {init_src}", flush=True)

        flow_cache, tgt_cache = _load_or_build_target_caches(tr_dirs + val_dirs, cohorts, work_size=WORK_SIZE)
        hct_pseudo = build_hct116_dev_v4_1_pseudo_crops(
            stage2, device, n_adherent_crops=110, n_sphere_crops=120, work_size=WORK_SIZE
        )

        va_ds = PATv4Stage2Dataset(val_dirs, flow_cache, tgt_cache, cohorts, augment=False, work_size=WORK_SIZE)
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        tr_ds = PATv4Stage2Dataset(tr_dirs, flow_cache, tgt_cache, cohorts, augment=True, work_size=WORK_SIZE, hct_pseudo_items=hct_pseudo)
        coh_cnt: Dict[str, int] = {}
        for d in tr_dirs:
            c = cohorts[d.name]
            coh_cnt[c] = coh_cnt.get(c, 0) + 1
        weights = [1.0 / float(coh_cnt[cohorts[d.name]]) for d in tr_dirs]
        pub_sum = sum(weights)
        # 28% gradient budget to HCT116_Dev (half phase-bright spheres, half adherent colonies) + 72% balanced public!
        w_hct = (0.39 * pub_sum) / float(max(1, len(hct_pseudo)))
        weights.extend([w_hct] * len(hct_pseudo))
        sampler = WeightedRandomSampler(weights, num_samples=1020, replacement=True)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=True)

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
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=stage2_ft_epochs, eta_min=lr_stage2 * 0.12)
        ema_state = {k: v.detach().cpu().float().clone() for k, v in stage2.state_dict().items()}
        ema_decay = 0.985

        best_s2_loss = 1e9
        best_s2_state = None

        for ep in range(1, stage2_ft_epochs + 1):
            t0 = time.perf_counter()
            tr_ds.set_epoch(100 + ep)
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
            if ep >= stage2_ft_epochs - 1:
                stage2.load_state_dict({k: v.to(raw_st[k].dtype) for k, v in ema_state.items()})
                ema_va = _eval_s2()
                stage2.load_state_dict(raw_st)
            print(
                f"[v4.1 Stage2 FT Ep {ep:02d}/{stage2_ft_epochs}] tr={tr_l/max(1,n_st):.4f} | val={va_l:.4f} | ema={ema_va:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if va_l < best_s2_loss:
                best_s2_loss = va_l
                best_s2_state = raw_st
            if ema_va < best_s2_loss:
                best_s2_loss = ema_va
                best_s2_state = {k: v.to(raw_st[k].dtype).clone() for k, v in ema_state.items()}
            gc.collect()
            if device == "xpu":
                torch.xpu.empty_cache()

        del flow_cache, tgt_cache
        gc.collect()
        assert best_s2_state is not None
        torch.save({"stage2_state_dict": best_s2_state, "val_stage2_loss": best_s2_loss}, STAGE2_V4_1_DISK)
        stage2.load_state_dict(best_s2_state)
        stage2.eval()
        print(f"[PAT v4.1] Stage 2 FT saved -> {STAGE2_V4_1_DISK} (best val_loss={best_s2_loss:.4f})", flush=True)

    # =========================================================================
    # PHASE B: Stage 3 6-State MLP (with Phase-Bright Spheres + Vacuolated Dead!)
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

    print(f"[PAT v4.1] Extracting 64-dim Stage 3 bags (tr={len(tr_s3_dirs)}, oof={len(va_oof_dirs)}, val={len(val_dirs)})...", flush=True)
    tr_items = _extract_v4_stage3_bags(stage2, tr_s3_dirs, priors, cohorts, flow_params, device)
    oof_items = _extract_v4_stage3_bags(stage2, va_oof_dirs, priors, cohorts, flow_params, device)
    val_items = _extract_v4_stage3_bags(stage2, val_dirs, priors, cohorts, flow_params, device)

    s1_pred = SafetyNetPredictor(weights_path=DEFAULT_UNIVERSAL_WEIGHTS)
    hct_clean_items, hct_sphere_bags, hct_adherent_bags, vac_dead_toks = extract_hct116_dev_v4_1_stage3_and_clean(
        stage2, s1_pred, flow_params, device
    )

    bags: List[Tuple[np.ndarray, np.ndarray, int, int, bool]] = []
    for it in tr_items:
        if len(it["toks"]) >= 2:
            bags.append((it["toks"], it["lbls"], it["gt_live"], it["gt_dead"], True))
    for _ in range(4):
        for it in oof_items:
            if len(it["toks"]) >= 2:
                bags.append((it["toks"], it["lbls"], it["gt_live"], it["gt_dead"], True))

    # Balance BOTH HCT116_Dev Adherent Spread Live (cls 1) AND Post-Passage Phase-Bright Spheres (cls 2)!
    for _ in range(2):
        for ab in hct_adherent_bags:
            bags.append((ab["toks"], ab["lbls"], ab["gt_live"], ab["gt_dead"], False))
    for _ in range(3):
        for sb in hct_sphere_bags:
            bags.append((sb["toks"], sb["lbls"], sb["gt_live"], sb["gt_dead"], False))

    # Strictly isolated large vacuolated detached dead bodies (area >= 1200, neighbor_touch == 0, high vacuole)
    rng_vac = np.random.default_rng(seed + 77)
    pub_dead_list = [it["toks"][it["lbls"] == 3] for it in (tr_items + oof_items) if np.any(it["lbls"] == 3)]
    syn_vac_list = []
    if pub_dead_list:
        pd_all = np.concatenate(pub_dead_list, axis=0)
        idx_v = rng_vac.integers(0, len(pd_all), size=140)
        sv = pd_all[idx_v].copy()
        sv[:, 1] = np.clip(sv[:, 1] + rng_vac.uniform(0.30, 0.70, size=len(sv)), 0.5, 2.5)
        sv[:, 4] = np.clip(sv[:, 4] + rng_vac.uniform(0.55, 1.20, size=len(sv)), 0.9, 2.5)
        sv[:, 5] = np.clip(sv[:, 5] + rng_vac.uniform(0.20, 0.45, size=len(sv)), 0.50, 0.99)
        sv[:, 13] = rng_vac.uniform(0.60, 0.96, size=len(sv))  # strictly large detached body >= 1200px^2
        sv[:, 17] = np.clip(sv[:, 17] + rng_vac.uniform(0.20, 0.40, size=len(sv)), 0.35, 0.95)
        sv[:, 18] = rng_vac.uniform(0.0, 0.015, size=len(sv))  # strictly isolated in empty media!
        syn_vac_list.append(sv)
    if len(vac_dead_toks) > 0:
        for _ in range(max(2, 90 // max(1, len(vac_dead_toks)))):
            syn_vac_list.append(vac_dead_toks)
    if syn_vac_list:
        vac_bank = np.concatenate(syn_vac_list, axis=0).astype(np.float32)
        for st_v in range(0, len(vac_bank), 24):
            chunk = vac_bank[st_v : st_v + 24]
            if len(chunk) >= 4:
                bags.append((chunk, np.full(len(chunk), 3, dtype=np.int64), 0, len(chunk), False))

    # Update Continual Learning Replay Buffer with balanced 6-state tokens (incl. HCT116 spheres & vacuolated dead!)
    rep_toks, rep_lbls = [], []
    for it in (tr_items + oof_items):
        if len(it["toks"]) > 0:
            rep_toks.append(it["toks"])
            rep_lbls.append(it["lbls"])
    for sb in hct_sphere_bags:
        m_v = sb["lbls"] >= 0
        if np.any(m_v):
            rep_toks.append(sb["toks"][m_v])
            rep_lbls.append(sb["lbls"][m_v])
    if len(vac_dead_toks) > 0:
        rep_toks.append(vac_dead_toks)
        rep_lbls.append(np.full(len(vac_dead_toks), 3, dtype=np.int64))
    all_rt = np.concatenate(rep_toks, axis=0)
    all_rl = np.concatenate(rep_lbls, axis=0)
    rng_rep = np.random.default_rng(seed)
    keep_rep = []
    for c in range(V4_NUM_CLASSES):
        ci = np.nonzero(all_rl == c)[0]
        if len(ci) > 0:
            keep_rep.append(rng_rep.choice(ci, size=min(len(ci), 420), replace=False))
    rep_idx = np.concatenate(keep_rep)
    torch.save({"tokens": all_rt[rep_idx].astype(np.float32), "labels": all_rl[rep_idx].astype(np.int64)}, REPLAY_BUFFER_PATH)
    print(f"[PAT v4.1] Updated Continual Replay Buffer ({len(rep_idx)} balanced tokens) -> {REPLAY_BUFFER_PATH}", flush=True)

    stage3 = PATv4Stage3MLP(in_dim=V4_TOKEN_DIM, hidden=232, num_classes=V4_NUM_CLASSES).to(device)
    opt3 = torch.optim.AdamW(stage3.parameters(), lr=1.4e-3, weight_decay=8e-4, foreach=False)
    sch3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=stage3_epochs, eta_min=7e-5)
    cls_w3 = torch.tensor([1.15, 1.00, 1.25, 1.75, 1.75, 2.75], device=device, dtype=torch.float32)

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

            pr = torch.softmax(lg, dim=-1)
            s_live = ((pr[:, :, 1] + pr[:, :, 2]) * vt).sum(dim=1)
            s_dead = (pr[:, :, 3] * vt).sum(dim=1)
            s_tot = s_live + s_dead
            aux_l = []
            for bi, (_, _, gl, gd, use_cnt) in enumerate(b_list):
                if use_cnt and (gl + gd) >= 5:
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
                # Also check Rounded Live recall on HCT116_Dev sphere bags!
                sp_hit = sp_tot = 0
                for sb in hct_sphere_bags:
                    pr_s = stage3(torch.from_numpy(sb["toks"]).unsqueeze(0).to(device))[0].argmax(dim=-1).cpu().numpy()
                    m_sp = sb["lbls"] == 2
                    sp_hit += int(np.sum((pr_s[m_sp] == 1) | (pr_s[m_sp] == 2)))
                    sp_tot += int(m_sp.sum())
                sp_rec = sp_hit / float(max(1, sp_tot))

            f1s = [float(2 * tp[c] / max(1, 2 * tp[c] + fp[c] + fn[c])) for c in range(V4_NUM_CLASSES)]
            vmape = float(np.mean([np.mean(v) for v in coh_m.values()])) if coh_m else 1.0
            comp = float(np.mean(f1s[1:5])) + 0.25 * sp_rec - 0.60 * vmape
            if ep % 8 == 0 or ep == stage3_epochs:
                print(
                    f"  [v4.1 Stage3 Ep {ep:02d}/{stage3_epochs}] F1(Spr/Rnd/Dead/Deb/Mic)="
                    f"{f1s[1]:.3f}/{f1s[2]:.3f}/{f1s[3]:.3f}/{f1s[4]:.3f}/{f1s[5]:.3f} | "
                    f"DevSphereRec={sp_rec*100:.1f}% | val_MAPE={vmape*100:.2f}%",
                    flush=True,
                )
            if comp > best_s3_sc:
                best_s3_sc = comp
                best_s3_state = {k: v.detach().cpu().clone() for k, v in stage3.state_dict().items()}

    assert best_s3_state is not None
    stage3.load_state_dict(best_s3_state)
    stage3.eval()

    # =========================================================================
    # PHASE C: Clean-Baseline Contamination Calibrator (Group-Conditional Conformal)
    # =========================================================================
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

    # Split ALL ~109 focused HCT116_Dev clean images 50/50 -> Fit (reweighted) & Lab Conformal Calibration!
    hct_fit = hct_clean_items[::2]
    hct_cal = hct_clean_items[1::2]

    X_pub_tr, y_pub_tr = _ev_mat(tr_items + oof_items)
    X_hct_fit, y_hct_fit = _ev_mat(hct_fit)
    X_pub_va, y_pub_va = _ev_mat(val_items)
    X_hct_cal, y_hct_cal = _ev_mat(hct_cal)

    # Give HCT116_Dev clean fields equal negative weight to public clean fields during logistic fit,
    # neutralizing frozen v2 Stage 1's phase-contrast false-positive bias while preserving Stage 2+3 microbe recall!
    X_fit = np.concatenate([X_pub_tr, X_hct_fit], axis=0)
    y_fit = np.concatenate([y_pub_tr, y_hct_fit], axis=0)
    n_pub_neg = max(1, int((y_pub_tr == 0).sum()))
    n_pub_pos = max(1, int((y_pub_tr == 1).sum()))
    n_hct_neg = max(1, len(y_hct_fit))
    sw = np.ones(len(y_fit), dtype=np.float64)
    sw[: len(y_pub_tr)] = np.where(y_pub_tr == 1, float(n_pub_neg) / float(n_pub_pos), 1.0)
    sw[len(y_pub_tr) :] = float(n_pub_neg) / float(n_hct_neg)  # Equal total clean weight for wet-lab HCT116_Dev!

    clf = LogisticRegression(C=1.5, max_iter=600).fit(X_fit, y_fit, sample_weight=sw)
    coef = np.maximum(clf.coef_[0].astype(np.float32), 0.0)
    intercept = float(clf.intercept_[0])

    # Compute raw probabilities on public val & HCT116_Dev cal
    def _sig(X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(X @ coef + intercept, -20.0, 20.0)))

    s_pub_va = _sig(X_pub_va)
    s_hct_cal = _sig(X_hct_cal)

    # Set deadband strictly below contaminated recall floor while above typical clean noise
    c95_pub = float(np.quantile(s_pub_va[y_pub_va == 0], 0.95))
    c95_lab = float(np.quantile(s_hct_cal, 0.95))
    p05_pos = float(np.quantile(s_pub_va[y_pub_va == 1], 0.05)) if np.any(y_pub_va == 1) else 0.85
    deadband = float(np.clip(min(max(c95_pub, c95_lab), p05_pos * 0.85), 0.08, 0.50))

    cal_scores_pub = np.sort(np.maximum(0.0, s_pub_va[y_pub_va == 0] - deadband).astype(np.float32))
    cal_scores_lab = np.sort(np.maximum(0.0, s_hct_cal - deadband).astype(np.float32))

    # Internal validation check (strictly on val_items + hct_cal — NEVER touches Locked_Test!)
    def _max_p(sc_arr: np.ndarray) -> np.ndarray:
        ps = []
        for s in sc_arr:
            nc = max(0.0, float(s) - deadband)
            p1 = (1.0 + (len(cal_scores_pub) - int(np.searchsorted(cal_scores_pub, nc, side="left")))) / (len(cal_scores_pub) + 1.0)
            p2 = (1.0 + (len(cal_scores_lab) - int(np.searchsorted(cal_scores_lab, nc, side="left")))) / (len(cal_scores_lab) + 1.0)
            ps.append(max(p1, p2))
        return np.array(ps, dtype=np.float32)

    p_pub_clean = _max_p(s_pub_va[y_pub_va == 0])
    p_pub_pos = _max_p(s_pub_va[y_pub_va == 1])
    p_lab_clean = _max_p(s_hct_cal)
    print(
        f"[PAT v4.1 Clean-Baseline Conformal] coef={np.round(coef, 3).tolist()} b={intercept:.3f} deadband={deadband:.3f}\n"
        f"  Internal Val: PubClean FP={(p_pub_clean<=0.05).mean()*100:.2f}% | "
        f"PubContam Recall={(p_pub_pos<=0.05).mean()*100:.2f}% | "
        f"HCT116_Dev_Cal Clean FP={(p_lab_clean<=0.05).mean()*100:.2f}% (n_pub={len(cal_scores_pub)}, n_lab={len(cal_scores_lab)})",
        flush=True,
    )

    ckpt_v4_1 = {
        "version": "SafetyNet-PAT-v4.1-SeamlessFullFOV-GridAware-6State",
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
        "conformal_cal_scores": cal_scores_pub.tolist(),
        "conformal_cal_scores_lab": cal_scores_lab.tolist(),
        "val_stage2_loss": best_s2_loss,
        "val_stage3_score": best_s3_sc,
    }
    DEFAULT_PAT_V4_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt_v4_1, PAT_V4_1_WEIGHTS)
    shutil.copy2(PAT_V4_1_WEIGHTS, DEFAULT_PAT_V4_WEIGHTS)
    print(f"[PAT v4.1] Saved weights -> {PAT_V4_1_WEIGHTS} & {DEFAULT_PAT_V4_WEIGHTS}", flush=True)
    return DEFAULT_PAT_V4_WEIGHTS


if __name__ == "__main__":
    train_pat_v4_1()
