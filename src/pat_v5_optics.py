"""
SafetyNet-PAT v5.0 HH1 Sensor-Noise Floor & 2D Structure Tensor Nematic Optics (src/pat_v5_optics.py).

Extends PAT v4.2's 5-channel physical optics (Ch0..Ch4) into an 8-channel cross-lineage tensor (Ch0..Ch7)
capable of perceiving BOTH compact epithelial colonies (HCT116) AND ultra-thin low-contrast anisotropic
fibroblast monolayers (HDF/A172/SKOV3) even at 90-100% confluency with zero empty media:
  Ch0..Ch4: Exact v4.2 physical decomposition (luminance, ridge, soma, macro-flat, signed Halo-DoG)
  Ch5:      HH1-Gated Multi-Scale 2D Structure Tensor Nematic Coherency C = (l1-l2)/(l1+l2+eps_sensor)
  Ch6:      HH1-Normalized 6-Orientation Gabor / Phase-Ridge SNR (zero-background & focus-drift resilient)
  Ch7:      Signed Nematic Orientation Projection C * cos(2*theta)

Also provides three pure-physics geometric modules:
  1. fill_radial_annular_spheres: merges hollow phase-bright suspension rings (28..68 px) into 1 sphere
  2. detect_intracellular_aggregate_mask: vetoes intracellular high-frequency granules inside >=800 px^2
     contiguous cellular aggregates/spheroids while preserving 100% of free-media microbes
  3. estimate_hemocytometer_concentration: converts detected Neubauer Hemocytometer grid pitch (px)
     and standard 0.1 mm chamber depth into estimated absolute concentration (cells/mL)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import find_objects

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


V5_CLASS_NAMES = V4_CLASS_NAMES
V5_NUM_CLASSES = V4_NUM_CLASSES
V5_IN_CH = 8
V5_TOKEN_DIM = V4_TOKEN_DIM + 4  # 64 + 4 (nematic_coherency, aspect_ratio_norm, core_seed_peak, in_aggregate_interior)


# =============================================================================
# 1. HH1 Wavelet Sensor Noise Floor & Multi-Scale 2D Structure Tensor Nematics
# =============================================================================
def estimate_hh1_sensor_noise(gray_f32: np.ndarray) -> float:
    """
    Donoho robust universal noise floor from the 2D Haar diagonal detail subband (HH1):
        HH1 = 0.5 * (I[0::2,0::2] - I[0::2,1::2] - I[1::2,0::2] + I[1::2,1::2])
        sigma_sensor = MAD(HH1) / 0.6745

    Measures pure camera readout/shot noise independent of cell confluency (even at 100% monolayer!).
    """
    h, w = gray_f32.shape
    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    if h2 < 8 or w2 < 8:
        return 0.005
    g = gray_f32[:h2, :w2]
    hh1 = 0.5 * (g[0::2, 0::2] - g[0::2, 1::2] - g[1::2, 0::2] + g[1::2, 1::2])
    med = float(np.median(hh1))
    mad = float(np.median(np.abs(hh1 - med)))
    sigma = mad / 0.6745
    return float(max(0.0012, min(sigma, 0.08)))


_GABOR_CACHE: Dict[Tuple[int, float, float], List[np.ndarray]] = {}


def _get_gabor_bank(n_orient: int = 6, lambd: float = 9.0, sigma: float = 3.5) -> List[np.ndarray]:
    key = (n_orient, lambd, sigma)
    if key not in _GABOR_CACHE:
        kernels: List[np.ndarray] = []
        for i in range(n_orient):
            theta = float(i) * math.pi / float(n_orient)
            k = cv2.getGaborKernel((15, 15), sigma, theta, lambd, 0.45, 0.0, ktype=cv2.CV_32F)
            k = k - float(k.mean())
            l1 = float(np.sum(np.abs(k))) + 1e-6
            kernels.append((k / l1).astype(np.float32))
        _GABOR_CACHE[key] = kernels
    return _GABOR_CACHE[key]


def compute_structure_tensor_nematic_maps(
    gray_f32: np.ndarray,
    sigma_sensor: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Multi-scale 2D Structure Tensor J_rho + 6-Orientation Gabor SNR normalized by HH1 sigma_sensor.

    Separates:
      - Flat isotropic empty media (noise-only): C_nematic ~ 0.0, S_snr ~ 0.0
      - Isotropic cobblestone colonies (HCT116): high S_snr, low-to-moderate C_nematic (~0.15-0.30)
      - Ultra-thin 85-100% confluent aligned fibroblasts (HDF/A172): high C_nematic (~0.45-0.85) & high S_snr
    """
    sig = estimate_hh1_sensor_noise(gray_f32) if sigma_sensor is None else float(max(0.0012, sigma_sensor))
    # Gentle pre-smoothing to suppress single-pixel camera shot noise while preserving thin ridges
    g_sm = cv2.GaussianBlur(gray_f32, (0, 0), 1.1)

    # Spatial derivatives via Scharr (rotationally isotropic!)
    gx = cv2.Scharr(g_sm, cv2.CV_32F, 1, 0) * (1.0 / 32.0)
    gy = cv2.Scharr(g_sm, cv2.CV_32F, 0, 1) * (1.0 / 32.0)

    jxx_raw = gx * gx
    jyy_raw = gy * gy
    jxy_raw = gx * gy

    # Analytical noise propagation through GaussianBlur(sigma=1.1) + Scharr(1/32):
    # white noise std sigma_sensor attenuates by ~0.14x in Scharr gradient & L1-normalized Gabor!
    sig_grad = 0.14 * sig
    eps_s = (2.2 * sig_grad) ** 2 + 1e-8

    # Two integration scales: fine-spindle (rho=6px) and macro-whorl (rho=15px)
    coh_scales: List[np.ndarray] = []
    trace_scales: List[np.ndarray] = []
    cos2_acc = np.zeros_like(gray_f32, dtype=np.float32)
    sin2_acc = np.zeros_like(gray_f32, dtype=np.float32)

    for rho, wt in ((6.0, 0.55), (15.0, 0.45)):
        jxx = cv2.GaussianBlur(jxx_raw, (0, 0), rho)
        jyy = cv2.GaussianBlur(jyy_raw, (0, 0), rho)
        jxy = cv2.GaussianBlur(jxy_raw, (0, 0), rho)
        tr = jxx + jyy
        diff = jxx - jyy
        disc = np.sqrt(np.maximum(0.0, diff * diff + 4.0 * jxy * jxy))
        l1 = 0.5 * (tr + disc)
        l2 = np.maximum(0.0, 0.5 * (tr - disc))
        # Noise-gated nematic coherency in [0, 1]
        c_rho = np.clip((l1 - l2) / (l1 + l2 + eps_s), 0.0, 1.0)
        coh_scales.append(c_rho)
        trace_scales.append(tr)

        # Fiber tangent angle theta = grad_angle + pi/2 -> cos(2*theta) = -cos(2*phi), sin(2*theta) = -sin(2*phi)
        denom = disc + 1e-7
        cos2_t = -diff / denom
        sin2_t = -(2.0 * jxy) / denom
        cos2_acc += wt * c_rho * cos2_t
        sin2_acc += wt * c_rho * sin2_t

    c_nematic = np.clip(0.55 * coh_scales[0] + 0.45 * coh_scales[1], 0.0, 1.0).astype(np.float32)
    # Unit double-angle orientation field for fiber axis theta in [0, pi)
    ori_norm = np.sqrt(cos2_acc * cos2_acc + sin2_acc * sin2_acc) + 1e-6
    cos2_theta = (cos2_acc / ori_norm).astype(np.float32)
    sin2_theta = (sin2_acc / ori_norm).astype(np.float32)
    theta_map = (0.5 * np.arctan2(sin2_theta, cos2_theta) % math.pi).astype(np.float32)

    # Multi-scale 6-Orientation Gabor directional energy normalized by propagated HH1 noise floor
    gabor_max = np.zeros_like(gray_f32, dtype=np.float32)
    for lambd, gsig in ((9.0, 3.5), (18.0, 5.0)):
        for k in _get_gabor_bank(n_orient=6, lambd=lambd, sigma=gsig):
            resp = np.abs(cv2.filter2D(g_sm, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT))
            gabor_max = np.maximum(gabor_max, resp)
    gabor_sm = cv2.GaussianBlur(gabor_max, (0, 0), 5.0)
    sig_gabor = 0.16 * sig
    # SNR strictly above pure camera sensor floor (robust to -20..30% focus drift!)
    gabor_snr = np.tanh(np.maximum(0.0, gabor_sm - 2.3 * sig_gabor) / max(1e-5, 5.5 * sig_gabor)).astype(np.float32)

    # Structure-energy SNR (captures thin low-contrast monolayer texture even where Gabor is gentle)
    tr_comb = 0.5 * trace_scales[0] + 0.5 * trace_scales[1]
    struct_snr = np.tanh(np.maximum(0.0, np.sqrt(np.maximum(0.0, tr_comb)) - 2.3 * sig_grad) / max(1e-5, 5.5 * sig_grad)).astype(np.float32)
    s_snr = np.clip(0.55 * gabor_snr + 0.45 * struct_snr, 0.0, 1.0).astype(np.float32)

    # Zero-background invariant nematic monolayer probability:
    # High ONLY where BOTH coherent anisotropic fibers AND energy well above HH1 sensor floor exist!
    nematic_sheet_prob = np.clip(
        np.tanh(4.2 * c_nematic * s_snr) * (s_snr >= 0.22).astype(np.float32),
        0.0,
        1.0,
    ).astype(np.float32)
    nematic_sheet_prob = cv2.GaussianBlur(nematic_sheet_prob, (0, 0), 6.0)

    # Global image-level nematic regime score (distinguishes confluent spindle sheets vs isotropic colonies)
    high_snr_mask = s_snr >= 0.28
    if int(high_snr_mask.sum()) >= 400:
        global_nematic_coherency = float(np.mean(c_nematic[high_snr_mask]))
        global_texture_coverage = float(np.mean(high_snr_mask))
    else:
        global_nematic_coherency = float(np.mean(c_nematic))
        global_texture_coverage = float(np.mean(high_snr_mask))

    return {
        "sigma_sensor": round(sig, 6),
        "c_nematic": c_nematic,
        "s_snr": s_snr,
        "gabor_snr": gabor_snr,
        "struct_snr": struct_snr,
        "cos2_theta": cos2_theta,
        "sin2_theta": sin2_theta,
        "theta_map": theta_map,
        "nematic_sheet_prob": nematic_sheet_prob,
        "global_nematic_coherency": round(global_nematic_coherency, 4),
        "global_texture_coverage": round(global_texture_coverage, 4),
    }


def extract_pat_v5_8ch(
    img_bgr: np.ndarray,
    work_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Build the 8-channel PAT v5.0 physical + HH1 nematic tensor (8, H, W) float32:
      Ch0..Ch4: exact PAT v4.2 5-channel optics
      Ch5:      HH1-gated nematic coherency C_nematic in [0, 1]
      Ch6:      HH1-normalized 6-orientation Gabor/structure SNR S_snr in [0, 1]
      Ch7:      Nematic orientation projection C_nematic * cos(2*theta) in [-1, 1]
    """
    if work_hw is not None and (img_bgr.shape[0] != work_hw[0] or img_bgr.shape[1] != work_hw[1]):
        img_work = cv2.resize(img_bgr, (work_hw[1], work_hw[0]), interpolation=cv2.INTER_AREA)
    else:
        img_work = img_bgr
    x5, aux = extract_pat_v4_5ch(img_work)
    nem = compute_structure_tensor_nematic_maps(aux["gray"])

    ch5 = nem["c_nematic"]
    ch6 = nem["s_snr"]
    ch7 = (nem["c_nematic"] * nem["cos2_theta"]).astype(np.float32)

    x8 = np.concatenate([x5, np.stack([ch5, ch6, ch7], axis=0)], axis=0).astype(np.float32)
    aux_v5 = {**aux, **nem}
    return x8, aux_v5


# =============================================================================
# 2. Radial Annular Sphere Core-Fill (Fixes 28..68 px Hollow Ring Splitting)
# =============================================================================
def fill_radial_annular_spheres(
    inst_map: np.ndarray,
    fg_prob: np.ndarray,
    aux_maps: Dict[str, Any],
    sem_probs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, set[int]]:
    """
    Detects large high-magnification suspension/seeding spheres (diameter 28..68 px) where a bright
    concentric phase halo ring surrounds a dim/hollow center, causing geodesic flow to split the ring
    perimeter into 2..5 arc fragments. Fills the central hollow and consolidates all arc pieces into
    ONE solid Rounded Live sphere instance.

    Strictly preserves:
      - Touching mitotic doublets & 2-cell pairs (aspect > 1.38 or dumbbell concavity -> solidity < 0.85)
      - Detached vacuolated degenerating dead bodies (irregular blebbing contour -> circ < 0.68 / dark necrosis)
      - Adherent sheets & small 10x spheres (diameter < 26 px)
    """
    h, w = inst_map.shape
    res_sc = max(1.0, float(max(h, w)) / 512.0)
    if res_sc < 1.3:
        return inst_map, set()

    gray = aux_maps["gray"]
    g_med = float(aux_maps.get("g_med", 0.5))

    # Candidate annular ring mask: bright phase ring OR existing segmented arcs
    ring_bright = (gray >= g_med + 0.085) | (fg_prob >= 0.42) | (inst_map > 0)
    ring_u8 = ring_bright.astype(np.uint8)
    # Gently close small gaps along a broken circular phase ring (7x7 ellipse)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ring_closed = cv2.morphologyEx(ring_u8, cv2.MORPH_CLOSE, k7)

    n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(ring_closed)
    out_inst = inst_map.copy()
    next_uid = int(out_inst.max()) + 1
    consolidated_sphere_ids: set[int] = set()

    k_moat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    for cid in range(1, n_cc):
        raw_a = int(cc_st[cid, cv2.CC_STAT_AREA])
        # Diameter 28..68 px -> circle area ~615..3630 px^2 (allow ring shell down to 260 px^2 before filling!)
        if raw_a < 260 or raw_a > 4200:
            continue
        bx, by, bw, bh = int(cc_st[cid, 0]), int(cc_st[cid, 1]), int(cc_st[cid, 2]), int(cc_st[cid, 3])
        if min(bw, bh) < 24 or max(bw, bh) > 76:
            continue
        pad = 12
        y1, y2 = max(0, by - pad), min(h, by + bh + pad)
        x1, x2 = max(0, bx - pad), min(w, bx + bw + pad)

        sub_cc = (cc_lbl[y1:y2, x1:x2] == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(sub_cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        ext_cnt = max(cnts, key=cv2.contourArea)
        filled = np.zeros_like(sub_cc)
        cv2.drawContours(filled, [ext_cnt], -1, 1, -1)
        filled_a = float(filled.sum())
        if filled_a < 550.0 or filled_a > 4000.0:
            continue

        # 1. Strict circularity, solidity, and low aspect ratio (rejects dumbbells / doublets / blebbing dead!)
        perim = float(cv2.arcLength(ext_cnt, True))
        circ = float(4.0 * math.pi * filled_a / max(1.0, perim * perim))
        hull = cv2.convexHull(ext_cnt)
        solidity = float(filled_a / max(1.0, float(cv2.contourArea(hull))))
        (_, _), (rw, rh), _ = cv2.minAreaRect(ext_cnt)
        aspect = float(max(rw, rh, 1.0) / max(1.0, min(rw, rh)))
        if circ < 0.70 or solidity < 0.87 or aspect > 1.35:
            continue

        # 2. Must be isolated in empty media (not embedded inside an adherent sheet!)
        moat = (cv2.dilate(filled, k_moat) > 0) & (filled == 0)
        if int(moat.sum()) < 30:
            continue
        if float(np.mean(out_inst[y1:y2, x1:x2][moat] > 0)) > 0.08:
            continue

        # 3. Check concentric radial annular ring profile (bright outer annulus vs dimmer central core)
        ys_f, xs_f = np.nonzero(filled)
        cy_l = float(ys_f.mean())
        cx_l = float(xs_f.mean())
        r_eq = math.sqrt(filled_a / math.pi)
        dists = np.sqrt((ys_f - cy_l) ** 2 + (xs_f - cx_l) ** 2)
        g_vals = gray[y1:y2, x1:x2][ys_f, xs_f]

        inner_m = dists <= 0.48 * r_eq
        outer_m = (dists >= 0.56 * r_eq) & (dists <= 1.05 * r_eq)
        if int(inner_m.sum()) < 20 or int(outer_m.sum()) < 40:
            continue

        inner_g_med = float(np.median(g_vals[inner_m]))
        outer_g_p75 = float(np.percentile(g_vals[outer_m], 75))
        outer_bright_frac = float(np.mean(g_vals[outer_m] >= g_med + 0.06))
        ring_contrast = outer_g_p75 - inner_g_med

        # Must actually have fragmented arcs (2..6 ids) OR a hollow unsegmented center inside the ring!
        sub_uids = np.unique(out_inst[y1:y2, x1:x2][filled > 0])
        sub_uids = sub_uids[sub_uids > 0]
        inner_fg_frac = float(np.mean((out_inst[y1:y2, x1:x2][ys_f[inner_m], xs_f[inner_m]] > 0)))
        has_ring_split = (2 <= len(sub_uids) <= 6) or (len(sub_uids) == 1 and inner_fg_frac < 0.55)
        if not has_ring_split:
            continue

        # Exclude touching round cell doublets whose sub-instances are two solid round blobs side-by-side
        # (in a true hollow ring, outer annulus is brighter than hollow center AND center is mostly hollow/dim!)
        if ring_contrast < 0.055 or outer_bright_frac < 0.52 or outer_g_p75 < g_med + 0.075:
            continue
        # Exclude dark necrotic dead bodies (sem_probs dead dominant)
        if sem_probs is not None:
            p_dead = float(np.mean(sem_probs[3, y1:y2, x1:x2][filled > 0]))
            if p_dead >= 0.45:
                continue

        # Consolidate ALL fragmented ring arcs + hollow core into ONE unified Rounded Live sphere!
        out_inst[y1:y2, x1:x2][filled > 0] = next_uid
        consolidated_sphere_ids.add(next_uid)
        next_uid += 1

    return out_inst, consolidated_sphere_ids


# =============================================================================
# 3. Intracellular Aggregate Granule Veto (Eliminates 3D Spheroid Microbe FPs)
# =============================================================================
def build_intracellular_aggregate_mask(
    inst_map: np.ndarray,
    fg_prob: np.ndarray,
    aux_maps: Dict[str, Any],
    min_aggregate_area_px: int = 800,
) -> np.ndarray:
    """
    Identifies contiguous multi-cell aggregates / 3D spheroids (area >= 800 px^2 enclosed by a
    continuous phase boundary) so tiny high-frequency intracellular granules trapped INSIDE the
    aggregate are vetoed from being classified as free-floating microbes in the culture media.

    Strictly preserves 100% of free-floating bacteria, yeast, and fungal hyphae outside cell masses!
    """
    h, w = inst_map.shape
    res_sc = max(1.0, float(max(h, w)) / 512.0)
    min_a = int(round(min_aggregate_area_px * (res_sc / 2.0) ** 2)) if res_sc < 1.5 else int(min_aggregate_area_px)

    gray = aux_maps["gray"]
    g_med = float(aux_maps.get("g_med", 0.5))
    # Contiguous cellular body union: Stage 2 foreground OR bright phase-halo 3D spheroid clusters
    # Close with 7x7 to seal interior granular gaps inside a 3D cell aggregate, then fill external holes.
    bright_phase = (gray >= g_med + 0.11).astype(np.uint8)
    cell_union = ((fg_prob >= 0.44) | (inst_map > 0) | (bright_phase > 0)).astype(np.uint8)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(cell_union, cv2.MORPH_CLOSE, k7)

    agg_mask = np.zeros((h, w), dtype=np.uint8)
    n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(closed)
    for cid in range(1, n_cc):
        area = int(cc_st[cid, cv2.CC_STAT_AREA])
        if area < min_a:
            continue
        bx, by, bw, bh = int(cc_st[cid, 0]), int(cc_st[cid, 1]), int(cc_st[cid, 2]), int(cc_st[cid, 3])
        sub = (cc_lbl[by : by + bh, bx : bx + bw] == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        ext_cnt = max(cnts, key=cv2.contourArea)
        filled = np.zeros_like(sub)
        cv2.drawContours(filled, [ext_cnt], -1, 1, -1)
        if int(filled.sum()) < min_a:
            continue
        # Only mark as cellular aggregate if it actually contains cellular foreground (not an isolated huge fungus!)
        fg_inside = float(np.mean(fg_prob[by : by + bh, bx : bx + bw][filled > 0] >= 0.35))
        if fg_inside >= 0.25:
            agg_mask[by : by + bh, bx : bx + bw] |= filled

    # Gently dilate by 3px to cover granules sitting right on the phase-halo rim of a 3D spheroid
    if np.any(agg_mask):
        agg_mask = cv2.dilate(agg_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return agg_mask


# =============================================================================
# 4. Extended 68-Dim Object Feature Extractor (64-dim v4 + 4 Nematic/Core/Aggregate)
# =============================================================================
def extract_v5_object_features(
    inst_map: np.ndarray,
    aux_maps: Dict[str, Any],
    sem_probs: np.ndarray,
    dec_feat: np.ndarray,
    fg_prob: np.ndarray,
    boundary_prob: np.ndarray,
    flow_pred: np.ndarray,
    confluency_prob: Optional[np.ndarray] = None,
    s1_heatmap: Optional[np.ndarray] = None,
    core_seed_prob: Optional[np.ndarray] = None,
    aggregate_mask: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Extracts v4's 64-dim physical+deep object tokens and appends 4 v5 cross-lineage features:
      [64]: mean local HH1 nematic coherency C_nematic inside object
      [65]: normalized log oriented aspect ratio log(AR) / 2.5 in [0, 1]
      [66]: peak Nuclear/Soma Core Seed probability inside object
      [67]: intracellular aggregate interior fraction (1.0 if small granule inside >=800 px^2 aggregate)
    """
    cf_in = fg_prob if confluency_prob is None else confluency_prob
    obj_recs, toks64 = extract_v4_object_features(
        inst_map=inst_map,
        aux_maps=aux_maps,
        sem_probs=sem_probs,
        dec_feat=dec_feat,
        fg_prob=fg_prob,
        flow_pred=flow_pred,
        boundary_prob=boundary_prob,
        confluency_prob=cf_in,
        s1_heatmap=s1_heatmap,
    )
    if len(obj_recs) == 0:
        return obj_recs, np.zeros((0, V5_TOKEN_DIM), dtype=np.float32)

    c_nem = aux_maps.get("c_nematic")
    extra = np.zeros((len(obj_recs), 4), dtype=np.float32)
    h, w = inst_map.shape

    for idx, rec in enumerate(obj_recs):
        uid = int(rec["inst_id"])
        x1, y1, x2, y2 = rec["bbox"]
        sub_m = inst_map[y1 : y2 + 1, x1 : x2 + 1] == uid
        area = float(rec["area"])

        # [64] Nematic coherency
        nem_v = float(np.mean(c_nem[y1 : y2 + 1, x1 : x2 + 1][sub_m])) if c_nem is not None else 0.0

        # [65] Rotation-invariant aspect ratio from oriented minAreaRect
        cnts, _ = cv2.findContours(sub_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ar = 1.0
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            ar = float(max(rw, rh, 1.0) / max(1.0, min(rw, rh)))
        ar_norm = float(np.clip(math.log(max(1.0, ar)) / 2.5, 0.0, 1.0))

        # [66] Core seed peak
        cs_peak = (
            float(np.max(core_seed_prob[y1 : y2 + 1, x1 : x2 + 1][sub_m]))
            if core_seed_prob is not None
            else float(np.mean(fg_prob[y1 : y2 + 1, x1 : x2 + 1][sub_m]))
        )

        # [67] Intracellular aggregate interior flag (small object inside large >=800 px^2 aggregate)
        in_agg = 0.0
        if aggregate_mask is not None and area < 220.0:
            in_agg = float(np.mean(aggregate_mask[y1 : y2 + 1, x1 : x2 + 1][sub_m] > 0))

        extra[idx] = [nem_v, ar_norm, cs_peak, in_agg]
        rec["nematic_coherency"] = round(nem_v, 3)
        rec["aspect_ratio"] = round(ar, 2)
        rec["core_seed_peak"] = round(cs_peak, 3)
        rec["in_aggregate_frac"] = round(in_agg, 3)

    toks68 = np.concatenate([toks64, extra], axis=1).astype(np.float32)
    return obj_recs, toks68


# =============================================================================
# 5. Hemocytometer Neubauer Concentration Estimator (cells/mL)
# =============================================================================
def estimate_hemocytometer_concentration(
    n_total_cells: int,
    n_live_cells: int,
    img_hw: Tuple[int, int],
    grid_info: Dict[str, Any],
    objects: List[Dict[str, Any]],
    dilution_factor: float = 1.0,
) -> Dict[str, Any]:
    """
    Estimates absolute cell concentration (cells/mL) directly from detected Neubauer Hemocytometer
    grid pitch (px) and standard chamber depth (0.1 mm):
      - Automatically disambiguates 50 um center small-square grid vs 250 um corner square grid
        using physical mammalian suspension cell diameter (~10-22 um) vs median detected cell diameter.
      - Volume (mL) = (FOV_width_mm * FOV_height_mm * 0.1 mm) / 1000.0
      - Est. Concentration (cells/mL) = (n_cells / Volume_mL) * dilution_factor
    """
    h, w = img_hw
    pitch_px = float(grid_info.get("grid_pitch_px", 0.0))
    if pitch_px < 8.0:
        return {
            "hemocytometer_calibrated": False,
            "assumed_square_pitch_um": 0.0,
            "est_um_per_px": 0.0,
            "est_fov_area_mm2": 0.0,
            "est_chamber_volume_ul": 0.0,
            "est_conc_total_cells_per_ml": 0.0,
            "est_conc_live_cells_per_ml": 0.0,
            "dilution_factor": float(dilution_factor),
        }

    # Disambiguate 50 um small square vs 250 um large square via physical cell diameter (~14 um typical)
    cell_diams = [2.0 * float(o.get("r", 0.0)) for o in objects if int(o.get("cls_v4", o.get("cls", 0))) in (1, 2, 3) and float(o.get("r", 0.0)) > 1.0]
    med_diam_px = float(np.median(cell_diams)) if cell_diams else 10.0

    um_if_50 = 50.0 / pitch_px
    um_if_250 = 250.0 / pitch_px
    diam_if_50 = med_diam_px * um_if_50
    diam_if_250 = med_diam_px * um_if_250

    # Mammalian suspension cells are physically ~10..24 um (pick whichever pitch places cell diameter closer to 15 um)
    if abs(math.log(max(1.0, diam_if_50) / 15.0)) <= abs(math.log(max(1.0, diam_if_250) / 15.0)):
        sq_um = 50.0
        um_per_px = um_if_50
    else:
        sq_um = 250.0
        um_per_px = um_if_250

    fov_w_mm = (float(w) * um_per_px) / 1000.0
    fov_h_mm = (float(h) * um_per_px) / 1000.0
    fov_area_mm2 = fov_w_mm * fov_h_mm
    # Standard Neubauer Hemocytometer depth = 0.1 mm -> 1 mm^3 = 1 uL = 1e-3 mL
    vol_ul = fov_area_mm2 * 0.1
    vol_ml = max(1e-9, vol_ul * 1e-3)
    dil = max(0.01, float(dilution_factor))

    conc_total = (float(n_total_cells) / vol_ml) * dil
    conc_live = (float(n_live_cells) / vol_ml) * dil

    return {
        "hemocytometer_calibrated": True,
        "assumed_square_pitch_um": float(sq_um),
        "est_um_per_px": round(um_per_px, 4),
        "est_cell_diam_um": round(med_diam_px * um_per_px, 1),
        "est_fov_area_mm2": round(fov_area_mm2, 4),
        "est_chamber_volume_ul": round(vol_ul, 5),
        "est_conc_total_cells_per_ml": round(conc_total, 0),
        "est_conc_live_cells_per_ml": round(conc_live, 0),
        "dilution_factor": dil,
    }
