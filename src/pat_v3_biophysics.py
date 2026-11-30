"""
Stage 0 & Stage 2 Optical Restoration, Marker-Controlled Watershed Instance Separation,
and Halo-Preserving Tri-Zone Biophysical Feature Extraction for SafetyNet-PAT v3.0.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from scipy.ndimage import find_objects
import torch

from src.features_universal import MAG_TO_IDX, compute_local_transmittance


PAT_WORK_SIZE = 384


@torch.no_grad()
def run_stage2_tta2(
    stage2: torch.nn.Module,
    x_6ch: np.ndarray,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    2-view equivariant Dihedral TTA ([orig, rot180]) in ONE parallel XPU batch (B=2 <= 8).
    Cuts geodesic flow direction variance & sharpens cell-cell membrane separation cleanly.
    """
    x0 = x_6ch
    x1 = np.ascontiguousarray(x_6ch[:, ::-1, ::-1])
    xb = torch.from_numpy(np.stack([x0, x1], axis=0)).to(device)
    if device == "xpu":
        with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
            out = stage2(xb)
        torch.xpu.synchronize()
    else:
        out = stage2(xb)

    fg_b = torch.sigmoid(out["fg_logits"].float())[:, 0].cpu().numpy()       # (2, H, W)
    fl_b = out["flow_pred"].float().cpu().numpy()                            # (2, 2, H, W)
    bp_b = torch.sigmoid(out["boundary_logits"].float())[:, 0].cpu().numpy() # (2, H, W)
    sem_b = torch.softmax(out["sem_logits"].float(), dim=1).cpu().numpy()    # (2, 5, H, W)
    df_b = out["dec_feat"].float().cpu().numpy()                             # (2, 32, H/2, W/2)
    del xb, out

    fg = 0.5 * (fg_b[0] + fg_b[1, ::-1, ::-1])
    bp = 0.5 * (bp_b[0] + bp_b[1, ::-1, ::-1])
    sem = 0.5 * (sem_b[0] + sem_b[1, :, ::-1, ::-1])
    df = 0.5 * (df_b[0] + df_b[1, :, ::-1, ::-1])
    fl1 = -fl_b[1, :, ::-1, ::-1]  # 180-deg rotation negates both dy and dx!
    fl = 0.5 * (fl_b[0] + fl1)
    return fg, fl, bp, sem, df


@torch.no_grad()
def run_stage2_tta4(
    stage2: torch.nn.Module,
    x_6ch: np.ndarray,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    4-view equivariant Dihedral TTA ([orig, hflip, vflip, rot180]) in ONE parallel XPU batch (B=4 <= 8).
    Cuts geodesic flow variance by 2x and sharpens cell-cell borders across unseen microscope wells.
    """
    x0 = x_6ch
    x1 = np.ascontiguousarray(x_6ch[:, :, ::-1])
    x2 = np.ascontiguousarray(x_6ch[:, ::-1, :])
    x3 = np.ascontiguousarray(x_6ch[:, ::-1, ::-1])
    xb = torch.from_numpy(np.stack([x0, x1, x2, x3], axis=0)).to(device)
    if device == "xpu":
        with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
            out = stage2(xb)
        torch.xpu.synchronize()
    else:
        out = stage2(xb)

    fg_b = torch.sigmoid(out["fg_logits"].float())[:, 0].cpu().numpy()       # (4, H, W)
    fl_b = out["flow_pred"].float().cpu().numpy()                            # (4, 2, H, W)
    bp_b = torch.sigmoid(out["boundary_logits"].float())[:, 0].cpu().numpy() # (4, H, W)
    sem_b = torch.softmax(out["sem_logits"].float(), dim=1).cpu().numpy()    # (4, 5, H, W)
    df_b = out["dec_feat"].float().cpu().numpy()                             # (4, 32, H/2, W/2)
    del xb, out

    fg = 0.25 * (fg_b[0] + fg_b[1, :, ::-1] + fg_b[2, ::-1, :] + fg_b[3, ::-1, ::-1])
    bp = 0.25 * (bp_b[0] + bp_b[1, :, ::-1] + bp_b[2, ::-1, :] + bp_b[3, ::-1, ::-1])
    sem = 0.25 * (sem_b[0] + sem_b[1, :, :, ::-1] + sem_b[2, :, ::-1, :] + sem_b[3, :, ::-1, ::-1])
    df = 0.25 * (df_b[0] + df_b[1, :, :, ::-1] + df_b[2, :, ::-1, :] + df_b[3, :, ::-1, ::-1])

    f0 = fl_b[0]
    f1 = fl_b[1, :, :, ::-1].copy(); f1[1] = -f1[1]
    f2 = fl_b[2, :, ::-1, :].copy(); f2[0] = -f2[0]
    f3 = -fl_b[3, :, ::-1, ::-1]
    fl = 0.25 * (f0 + f1 + f2 + f3)
    return fg, fl, bp, sem, df


def extract_pat_stage2_input(
    img_bgr: np.ndarray,
    stage1_heatmap: np.ndarray,
    work_size: int = PAT_WORK_SIZE,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Build Stage 0 restored 6-channel optical input tensor for PATInstanceUNet:
      Ch 0: med_gray       (raw luminance [0, 1])
      Ch 1: ltn_ratio      (true local optical transmittance [0, 1])
      Ch 2: ltn_z          (contrast-standardized transmittance [0, 1])
      Ch 3: grad_mag       (normalized Sobel membrane gradient [0, 1])
      Ch 4: halo_dog       (signed DoG highlighting bright live halos vs dark dead cores [-1, 1])
      Ch 5: stage1_heatmap (non-aborting contamination prior from Stage 1 [0, 1])

    Returns:
      x_6ch: (6, work_size, work_size) float32
      aux_maps: dict of working-resolution physical maps for Tri-Zone biophysics extraction
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    h, w = img_bgr.shape[:2]
    if h != work_size or w != work_size:
        interp = cv2.INTER_AREA if max(h, w) > work_size else cv2.INTER_LINEAR
        img_w = cv2.resize(img_bgr, (work_size, work_size), interpolation=interp)
    else:
        img_w = img_bgr

    gray = cv2.cvtColor(img_w, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    # Image-global robust contrast-standardized luminance (Ch 0):
    # Preserves dense colony interiors (unlike 31x31 local LTN which erases interior-vs-media contrast!)
    # and stretches low-contrast phase-contrast lines (BT474 std=0.04, A172 std=0.03) to full dynamic range!
    g_med = float(np.median(gray))
    g_std = float(np.std(gray))
    gray_global_z = (0.5 + 0.5 * np.tanh((gray - g_med) / (g_std + 0.025) * 0.55)).astype(np.float32)

    ltn_ratio, ltn_z = compute_local_transmittance(gray)

    gx = cv2.Sobel(ltn_z, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ltn_z, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.tanh(np.sqrt(gx * gx + gy * gy) * 2.2).astype(np.float32)

    g1 = cv2.GaussianBlur(ltn_ratio, (0, 0), 1.4)
    g2 = cv2.GaussianBlur(ltn_ratio, (0, 0), 4.8)
    halo_dog = np.tanh((g1 - g2) * 9.0).astype(np.float32)

    if stage1_heatmap.shape[:2] != (work_size, work_size):
        hm_w = cv2.resize(stage1_heatmap.astype(np.float32), (work_size, work_size), interpolation=cv2.INTER_LINEAR)
    else:
        hm_w = stage1_heatmap.astype(np.float32, copy=False)
    hm_w = np.clip(hm_w, 0.0, 1.0)

    x_6ch = np.stack([gray_global_z, ltn_ratio, ltn_z, grad_mag, halo_dog, hm_w], axis=0).astype(np.float32)
    aux_maps = {
        "gray": gray,
        "ltn_ratio": ltn_ratio,
        "ltn_z": ltn_z,
        "grad_mag": grad_mag,
        "halo_dog": halo_dog,
        "stage1_heatmap": hm_w,
    }
    return x_6ch, aux_maps


def separate_instances_watershed(
    fg_prob: np.ndarray,
    center_prob: np.ndarray,
    dist_pred: np.ndarray,
    fg_thr: float = 0.42,
    peak_thr: float = 0.24,
    min_peak_dist: int = 5,
    min_area: int = 10,
    boundary_prob: np.ndarray | None = None,
) -> np.ndarray:
    """
    Fast marker-controlled watershed instance separation (~2ms in C++ OpenCV)
    splitting dense touching adherent & suspension cells without heavy SAM.
    Uses optional explicit cell-membrane boundary_prob to suppress peaks on touching
    borders and deepen watershed ridges cleanly between packed epithelial cells.
    Returns int32 inst_map of shape (H, W) with IDs 1..M.
    """
    h, w = fg_prob.shape
    fg_bin = (fg_prob >= fg_thr).astype(np.uint8)
    if int(fg_bin.sum()) < min_area:
        return np.zeros((h, w), dtype=np.int32)

    # 1. Detect local center peaks on sharp combined center-distance surface (suppressed at cell membranes!)
    score_surf = (0.74 * center_prob + 0.26 * dist_pred) * fg_bin.astype(np.float32)
    if boundary_prob is not None:
        score_surf = score_surf * (1.0 - 0.35 * np.clip(boundary_prob, 0.0, 1.0))
    score_smooth = cv2.GaussianBlur(score_surf, (3, 3), 0.7)
    k_sz = max(3, (2 * min_peak_dist + 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    local_max = (score_smooth == cv2.dilate(score_smooth, kernel)) & (score_smooth >= peak_thr)

    n_peaks, peak_lbls = cv2.connectedComponents(local_max.astype(np.uint8))

    # Build marker image for OpenCV watershed:
    #   0 = unknown (to be flooded), 1 = sure background, 2..N = object seeds
    sure_bg = (fg_prob < min(0.28, fg_thr * 0.65)).astype(np.uint8)
    markers = np.zeros((h, w), dtype=np.int32)
    markers[sure_bg > 0] = 1

    next_lbl = 2
    if n_peaks > 1:
        # Dilate each seed slightly (3x3) for clean watershed basin anchoring (uint16 supported by OpenCV)
        seed_dil = cv2.dilate(peak_lbls.astype(np.uint16), np.ones((3, 3), np.uint8)).astype(np.int32)
        seed_mask = (seed_dil > 0) & (fg_bin > 0)
        if np.any(seed_mask):
            markers[seed_mask] = seed_dil[seed_mask] + 1
            next_lbl = int(markers.max()) + 1

    # Also seed any foreground connected component that has no peak (e.g., irregular debris or thin hyphae)
    n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(fg_bin)
    for cid in range(1, n_cc):
        area = int(cc_stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
        by = int(cc_stats[cid, cv2.CC_STAT_TOP])
        bw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
        cm_sub = cc_lbls[by : by + bh, bx : bx + bw] == cid
        mk_sub = markers[by : by + bh, bx : bx + bw]
        if not np.any(mk_sub[cm_sub] >= 2):
            # Pick max distance/fg pixel inside this component as seed
            sc_sub = np.where(
                cm_sub,
                score_smooth[by : by + bh, bx : bx + bw] + 0.25 * fg_prob[by : by + bh, bx : bx + bw],
                -1.0,
            )
            ly, lx = np.unravel_index(int(np.argmax(sc_sub)), (bh, bw))
            my, mx = by + ly, bx + lx
            markers[max(0, my - 1) : min(h, my + 2), max(0, mx - 1) : min(w, mx + 2)] = next_lbl
            next_lbl += 1

    if next_lbl <= 2:
        return np.zeros((h, w), dtype=np.int32)

    # Topography for cv2.watershed: inverse distance + membrane boundary ridge!
    inv_dist = 1.0 - np.clip(dist_pred, 0.0, 1.0)
    if boundary_prob is not None:
        inv_dist = np.clip(0.70 * inv_dist + 0.30 * np.clip(boundary_prob, 0.0, 1.0), 0.0, 1.0)
    topo = np.clip(inv_dist * 255.0, 0, 255).astype(np.uint8)
    topo_bgr = cv2.cvtColor(topo, cv2.COLOR_GRAY2BGR)
    ws = cv2.watershed(topo_bgr, markers.copy())

    # Assign watershed boundary pixels (-1) inside fg_bin to nearest neighbor via simple dilation
    valid_ws = np.where((ws >= 2) & (fg_bin > 0), ws, 0)
    if np.any((ws == -1) & (fg_bin > 0)):
        dil_ws = cv2.dilate(valid_ws.astype(np.uint16), np.ones((3, 3), np.uint8)).astype(np.int32)
        valid_ws = np.where((ws == -1) & (fg_bin > 0), dil_ws, valid_ws)

    # Vectorized contiguous relabeling 1..M via bincount + LUT (<1ms!)
    max_u = int(valid_ws.max())
    if max_u < 2:
        return np.zeros((h, w), dtype=np.int32)
    counts = np.bincount(valid_ws.ravel(), minlength=max_u + 1)
    keep_ids = np.nonzero(counts[2:] >= min_area)[0] + 2
    if len(keep_ids) == 0:
        return np.zeros((h, w), dtype=np.int32)
    lut = np.zeros(max_u + 1, dtype=np.int32)
    lut[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)
    return lut[valid_ws]


def separate_instances_flow(
    fg_prob: np.ndarray,
    flow_pred: np.ndarray,  # (2, H, W) [dy, dx] in [-1, 1]
    fg_thr: float = 0.54,
    sink_thr: int = 5,
    n_steps: int = 34,
    step_size: float = 1.0,
    min_area: int = 20,
    boundary_prob: np.ndarray | None = None,
    sem_probs: np.ndarray | None = None,
    unit_step: bool = True,
    sink_k: int = 5,
    soft_tau: float = 0.0,
) -> np.ndarray:
    """
    Fast vectorized Cellpose-style geodesic unit-step flow tracking (~14ms in pure NumPy/OpenCV).
    Splits dense epithelial colonies (BT474/MCF7) cleanly along 180-deg flow reversals,
    merges intra-cell noisy twin-sinks cleanly via elliptical sink clustering, and prevents
    leftover outer cytoplasm rings from spawning spurious duplicate cell instances.
    """
    h, w = fg_prob.shape
    fg_bin = fg_prob >= fg_thr
    fy, fx = np.nonzero(fg_bin)
    if len(fy) < min_area:
        return np.zeros((h, w), dtype=np.int32)

    dy = flow_pred[0]
    dx = flow_pred[1]
    if unit_step:
        mag = np.hypot(dy, dx)
        if soft_tau > 0.0:
            denom = np.maximum(mag, float(soft_tau))
            dy = dy / denom
            dx = dx / denom
        else:
            valid_m = mag >= 0.20
            dy = np.where(valid_m, dy / np.maximum(mag, 1e-6), 0.0)
            dx = np.where(valid_m, dx / np.maximum(mag, 1e-6), 0.0)

    py = fy.astype(np.float32)
    px = fx.astype(np.float32)
    h_max = float(h - 1)
    w_max = float(w - 1)

    for _ in range(n_steps):
        iy = np.clip(np.rint(py).astype(np.int32), 0, h - 1)
        ix = np.clip(np.rint(px).astype(np.int32), 0, w - 1)
        py = np.clip(py + step_size * dy[iy, ix], 0.0, h_max)
        px = np.clip(px + step_size * dx[iy, ix], 0.0, w_max)

    ey = np.clip(np.rint(py).astype(np.int32), 0, h - 1)
    ex = np.clip(np.rint(px).astype(np.int32), 0, w - 1)
    hist = np.zeros((h, w), dtype=np.int32)
    np.add.at(hist, (ey, ex), 1)

    sink_bin = (hist >= sink_thr).astype(np.uint8)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sink_k, sink_k))
    sink_dil = cv2.dilate(sink_bin, kern)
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

    # Preserve ONLY genuinely isolated objects or irregular debris/hyphae (NOT leftover cytoplasm rings!)
    unassigned = (fg_bin & (inst_map == 0)).astype(np.uint8)
    if int(unassigned.sum()) >= min_area:
        n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(unassigned)
        for cid in range(1, n_cc):
            area = int(cc_stats[cid, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            bx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
            by = int(cc_stats[cid, cv2.CC_STAT_TOP])
            bw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
            sub_m = cc_lbls[by : by + bh, bx : bx + bw] == cid
            if float(np.mean(fg_prob[by : by + bh, bx : bx + bw][sub_m])) < max(0.62, fg_thr + 0.14):
                continue
            # Do not spawn a duplicate cell if this fragment touches an existing cell unless it is debris/microbe
            y1p, y2p = max(0, by - 1), min(h, by + bh + 1)
            x1p, x2p = max(0, bx - 1), min(w, bx + bw + 1)
            touching_inst = bool(np.any(inst_map[y1p:y2p, x1p:x2p] > 0))
            if touching_inst and sem_probs is not None:
                deb_mic_p = float(
                    np.mean(sem_probs[3, by : by + bh, bx : bx + bw][sub_m] + sem_probs[4, by : by + bh, bx : bx + bw][sub_m])
                )
                if deb_mic_p < 0.35:
                    continue
            inst_map[by : by + bh, bx : bx + bw][sub_m] = next_id
            next_id += 1

    return inst_map


def extract_trizone_biophysics(
    inst_map: np.ndarray,
    aux_maps: Dict[str, np.ndarray],
    sem_probs: np.ndarray,  # (5, H, W)
    dec_feat: np.ndarray,   # (32, Hf, Wf)
    mag_str: str = "10x",
    max_objects: int = 320,
    fg_prob: np.ndarray | None = None,
    center_prob: np.ndarray | None = None,
    dist_pred: np.ndarray | None = None,
    boundary_prob: np.ndarray | None = None,
    flow_pred: np.ndarray | None = None,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Extract Halo-Preserving Tri-Zone Biophysical + Stage-2 Confidence + Deep ROI features.

    Returns:
      obj_records: list of per-object geometry & physical summary dicts
      token_feats: (M, 60) float32 array for Stage 3 Cross-Object Self-Attention Transformer
    """
    h, w = inst_map.shape
    _, hf, wf = dec_feat.shape
    sx = wf / float(w)
    sy = hf / float(h)

    gray = aux_maps["gray"]
    ltn_r = aux_maps["ltn_ratio"]
    ltn_z = aux_maps["ltn_z"]
    grad = aux_maps["grad_mag"]
    s1_hm = aux_maps["stage1_heatmap"]

    # Magnification pixel-area scale factor (normalizes object area across 4x/10x/20x/40x)
    mag_scale = {"4x": 0.45, "10x": 1.0, "20x": 1.85, "40x": 2.90}.get(mag_str, 1.0)

    # Single C-level pass to get exact bounding-box slices for ALL objects (<1 ms!)
    slices = find_objects(inst_map)
    valid_items: List[Tuple[int, int, slice, slice]] = []
    for idx0, sl in enumerate(slices):
        if sl is None:
            continue
        uid = idx0 + 1
        sy_sl, sx_sl = sl
        sub = inst_map[sy_sl, sx_sl] == uid
        area = int(sub.sum())
        if area >= 6:
            valid_items.append((area, uid, sy_sl, sx_sl))

    if len(valid_items) > max_objects:
        valid_items.sort(key=lambda t: t[0], reverse=True)
        valid_items = valid_items[:max_objects]

    if not valid_items:
        return [], np.zeros((0, 68), dtype=np.float32)

    obj_records: List[Dict[str, Any]] = []
    raw_phys: List[np.ndarray] = []
    raw_sem: List[np.ndarray] = []
    raw_roi: List[np.ndarray] = []

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for area_i, uid, sy_sl, sx_sl in valid_items:
        area = float(area_i)
        y1, y2 = sy_sl.start, sy_sl.stop - 1
        x1, x2 = sx_sl.start, sx_sl.stop - 1
        sub_ys, sub_xs = np.nonzero(inst_map[sy_sl, sx_sl] == uid)
        cy = float(y1 + sub_ys.mean())
        cx = float(x1 + sub_xs.mean())
        rad = float(np.sqrt(area / np.pi))

        # Local ROI padded by 0.6*rad (minimum 4px, maximum 18px) for Zone 3 (1.5x Halo Ring!)
        halo_pad = int(np.clip(round(rad * 0.55), 3, 16))
        ry1, ry2 = max(0, y1 - halo_pad), min(h, y2 + halo_pad + 1)
        rx1, rx2 = max(0, x1 - halo_pad), min(w, x2 + halo_pad + 1)

        m_local = (inst_map[ry1:ry2, rx1:rx2] == uid).astype(np.uint8)
        g_loc = gray[ry1:ry2, rx1:rx2]
        lr_loc = ltn_r[ry1:ry2, rx1:rx2]
        lz_loc = ltn_z[ry1:ry2, rx1:rx2]
        gr_loc = grad[ry1:ry2, rx1:rx2]
        hm_loc = s1_hm[ry1:ry2, rx1:rx2]

        # Zone 1: Inner core (erode slightly if object is large enough)
        core_m = cv2.erode(m_local, k3) if area >= 40.0 else m_local
        if int(core_m.sum()) < 4:
            core_m = m_local
        core_bool = core_m > 0
        full_bool = m_local > 0

        core_gray_mean = float(np.mean(g_loc[core_bool]))
        core_trans_mean = float(np.mean(lr_loc[core_bool]))
        core_trans_std = float(np.std(lr_loc[core_bool]))
        core_lz_mean = float(np.mean(lz_loc[core_bool]))

        # Local texture entropy inside object (16-bin fast histogram)
        vals_u8 = np.clip(lr_loc[full_bool] * 15.99, 0, 15).astype(np.int32)
        hist = np.bincount(vals_u8, minlength=16).astype(np.float32)
        p_h = hist / max(1.0, float(hist.sum()))
        p_h = p_h[p_h > 0]
        core_entropy = float(-np.sum(p_h * np.log2(p_h))) / 4.0  # normalized to [0, 1]

        # Zone 2: Membrane boundary ring
        edge_m = (cv2.morphologyEx(m_local, cv2.MORPH_GRADIENT, k3) > 0)
        if not np.any(edge_m):
            edge_m = full_bool
        edge_grad_mean = float(np.mean(gr_loc[edge_m]))
        edge_grad_std = float(np.std(gr_loc[edge_m]))

        # Zone 3: Outer 1.5x Halo Ring (dilate by halo_pad, exclude object & neighboring objects)
        k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_pad + 1, 2 * halo_pad + 1))
        dil_m = cv2.dilate(m_local, k_halo) > 0
        ring_all = dil_m & (~full_bool)
        other_objs = (inst_map[ry1:ry2, rx1:rx2] > 0) & (~full_bool)
        bg_halo_strict = ring_all & (~other_objs)
        halo_bool = bg_halo_strict if int(bg_halo_strict.sum()) >= 4 else ring_all
        if not np.any(halo_bool):
            halo_bool = edge_m

        # Spheroid-core rim & colony-context biophysical features (separates unannotated 3D granular cores vs glass!)
        halo_bg_grad = float(np.mean(gr_loc[bg_halo_strict])) if np.any(bg_halo_strict) else 0.0
        neighbor_frac = float(np.sum(ring_all & other_objs) / max(1, int(np.sum(ring_all))))
        halo_bg_fg_mean = (
            float(np.mean(fg_prob[ry1:ry2, rx1:rx2][bg_halo_strict]))
            if (fg_prob is not None and np.any(bg_halo_strict))
            else 0.0
        )

        halo_gray_mean = float(np.mean(g_loc[halo_bool]))
        halo_trans_mean = float(np.mean(lr_loc[halo_bool]))
        halo_to_core_ratio = float((halo_gray_mean + 0.04) / (core_gray_mean + 0.04))
        halo_ring_contrast = float(halo_trans_mean - core_trans_mean)

        # Halo quadrant angular symmetry (high for intact round cells, low for broken/asymmetric debris)
        hy_c = (ry2 - ry1) // 2
        hx_c = (rx2 - rx1) // 2
        q_means = []
        for q_slice in (
            (slice(0, hy_c), slice(0, hx_c)),
            (slice(0, hy_c), slice(hx_c, rx2 - rx1)),
            (slice(hy_c, ry2 - ry1), slice(0, hx_c)),
            (slice(hy_c, ry2 - ry1), slice(hx_c, rx2 - rx1)),
        ):
            qb = halo_bool[q_slice]
            if np.any(qb):
                q_means.append(float(np.mean(lr_loc[q_slice][qb])))
        halo_sym = float(1.0 - min(1.0, np.std(q_means) * 4.0)) if len(q_means) >= 2 else 0.5

        # Morphometrics: Solidity, Circularity, Eccentricity
        cnts, _ = cv2.findContours(m_local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            perim = float(cv2.arcLength(cnt, True))
            hull = cv2.convexHull(cnt)
            hull_area = max(1.0, float(cv2.contourArea(hull)))
            solidity = float(np.clip(area / hull_area, 0.0, 1.0))
            circularity = float(np.clip(4.0 * np.pi * area / max(1.0, perim * perim), 0.0, 1.0))
            if len(cnt) >= 5:
                (_, _), (ma, mi), _ = cv2.fitEllipse(cnt)
                a_maj = max(ma, mi, 1e-3)
                a_min = min(ma, mi)
                eccentricity = float(np.sqrt(max(0.0, 1.0 - (a_min / a_maj) ** 2)))
            else:
                bw_l = max(1.0, float(x2 - x1 + 1))
                bh_l = max(1.0, float(y2 - y1 + 1))
                eccentricity = float(np.sqrt(max(0.0, 1.0 - (min(bw_l, bh_l) / max(bw_l, bh_l)) ** 2)))
        else:
            solidity, circularity, eccentricity = 0.85, 0.70, 0.30

        # Scale-intrinsic log area (self-calibrates with FOV-relative rel_area; immune to noisy mag_str!)
        log_area_norm = float(np.tanh((np.log1p(area) - 5.2) * 0.4))
        s1_heat_mean = float(np.mean(hm_loc[full_bool]))

        # Stage-2 5-class semantic probabilities pooled over object mask
        sem_vec = sem_probs[:, ry1:ry2, rx1:rx2][:, full_bool].mean(axis=1).astype(np.float32)  # (5,)

        # Stage-2 32-dim deep feature ROI average pooling (clamped so slice is never empty!)
        fy1 = int(np.clip(round(y1 * sy), 0, hf - 1))
        fy2 = int(np.clip(round((y2 + 1) * sy), fy1 + 1, hf))
        fx1 = int(np.clip(round(x1 * sx), 0, wf - 1))
        fx2 = int(np.clip(round((x2 + 1) * sx), fx1 + 1, wf))
        roi_vec = dec_feat[:, fy1:fy2, fx1:fx2].mean(axis=(1, 2)).astype(np.float32)  # (32,)

        # Stage-2 instance, geodesic flow, Cellpose flow-error & membrane boundary cues!
        if fg_prob is not None:
            fg_vals_obj = fg_prob[ry1:ry2, rx1:rx2][full_bool]
            fg_m_val = float(np.mean(fg_vals_obj))
            fg_q20_val = float(np.percentile(fg_vals_obj, 20))
        else:
            fg_m_val = 1.0
            fg_q20_val = 1.0
        flow_mse_val = 0.0
        if flow_pred is not None:
            fy_loc = flow_pred[0, ry1:ry2, rx1:rx2]
            fx_loc = flow_pred[1, ry1:ry2, rx1:rx2]
            py_v = fy_loc[full_bool]
            px_v = fx_loc[full_bool]
            fmag = np.hypot(py_v, px_v)
            c_max_val = float(np.mean(fmag))
            yy_l, xx_l = np.nonzero(full_bool)
            vy = (cy - float(ry1)) - yy_l.astype(np.float32)
            vx = (cx - float(rx1)) - xx_l.astype(np.float32)
            vn = np.hypot(vy, vx) + 1e-6
            uy, ux = vy / vn, vx / vn
            d_max_val = float(np.mean(py_v * uy + px_v * ux))
            # Cellpose flow consistency error: low for true intact cells, high for unannotated/noisy regions!
            flow_mse_val = float(np.clip(np.mean((py_v - uy) ** 2 + (px_v - ux) ** 2), 0.0, 4.0)) * 0.25
        else:
            c_max_val = float(np.max(center_prob[ry1:ry2, rx1:rx2][full_bool])) if center_prob is not None else 1.0
            d_max_val = float(np.max(dist_pred[ry1:ry2, rx1:rx2][full_bool])) if dist_pred is not None else 1.0
        bnd_e_val = float(np.mean(boundary_prob[ry1:ry2, rx1:rx2][edge_m])) if boundary_prob is not None else 0.5

        phys_25 = np.array(
            [
                core_trans_mean,
                core_trans_std * 4.0,
                core_lz_mean,
                core_entropy,
                edge_grad_mean,
                edge_grad_std * 3.0,
                halo_trans_mean,
                float(np.tanh((halo_to_core_ratio - 1.0) * 3.0)),
                halo_ring_contrast * 3.0,
                halo_sym,
                log_area_norm,
                solidity,
                circularity,
                eccentricity,
                s1_heat_mean,
                float(np.tanh(rad / 18.0)),
                fg_m_val,
                c_max_val,
                d_max_val,
                bnd_e_val,
                flow_mse_val,
                halo_bg_grad,
                fg_q20_val,
                neighbor_frac,
                halo_bg_fg_mean,
            ],
            dtype=np.float32,
        )

        raw_phys.append(phys_25)
        raw_sem.append(sem_vec)
        raw_roi.append(roi_vec)
        obj_records.append(
            {
                "inst_id": uid,
                "centroid_work": [cy, cx],
                "bbox_work": [x1, y1, x2, y2],
                "area_work": area,
                "halo_to_core_ratio": halo_to_core_ratio,
                "solidity": solidity,
                "core_trans_mean": core_trans_mean,
                "fg_prob_mean": fg_m_val,
                "center_prob_max": c_max_val,
            }
        )

    if not obj_records:
        return [], np.zeros((0, 68), dtype=np.float32)

    phys_arr = np.stack(raw_phys, axis=0)  # (M, 25)
    sem_arr = np.stack(raw_sem, axis=0)    # (M, 5)
    roi_arr = np.stack(raw_roi, axis=0)    # (M, 32)

    # Append 6 FOV-relative & spatial-proximity context features:
    #   rel_area, rel_halo, min_nb_dist_norm (over-split twin detector!), nb_count_2r (colony packing!),
    #   norm_cy, norm_cx (2D spatial coordinates for Cross-Object Self-Attention!)
    m_cnt = len(obj_records)
    cents = np.array([o["centroid_work"] for o in obj_records], dtype=np.float32)  # (M, 2) [cy, cx]
    rads = np.sqrt(np.array([o["area_work"] for o in obj_records], dtype=np.float32) / np.pi)
    norm_cy = (cents[:, 0] / float(h) - 0.5) * 2.0
    norm_cx = (cents[:, 1] / float(w) - 0.5) * 2.0
    if m_cnt >= 2:
        areas_v = np.log1p(np.array([o["area_work"] for o in obj_records], dtype=np.float32))
        halos_v = np.array([o["halo_to_core_ratio"] for o in obj_records], dtype=np.float32)
        rel_area = np.tanh((areas_v - float(np.median(areas_v))) / (float(np.std(areas_v)) + 0.15))
        rel_halo = np.tanh((halos_v - float(np.median(halos_v))) / (float(np.std(halos_v)) + 0.05))
        dmat = np.hypot(cents[:, 0:1] - cents[None, :, 0], cents[:, 1:2] - cents[None, :, 1])
        np.fill_diagonal(dmat, 1e6)
        min_d = np.min(dmat, axis=1)
        min_nb_dist_norm = np.tanh((min_d / np.maximum(rads, 3.0) - 2.0) * 0.6)
        nb_count_2r = np.tanh(np.sum(dmat <= (2.8 * np.maximum(rads[:, None], 6.0)), axis=1).astype(np.float32) / 5.0)
    else:
        rel_area = np.zeros(m_cnt, dtype=np.float32)
        rel_halo = np.zeros(m_cnt, dtype=np.float32)
        min_nb_dist_norm = np.ones(m_cnt, dtype=np.float32)
        nb_count_2r = np.zeros(m_cnt, dtype=np.float32)

    rel_arr = np.stack([rel_area, rel_halo, min_nb_dist_norm, nb_count_2r, norm_cy, norm_cx], axis=1).astype(np.float32)  # (M, 6)
    token_feats = np.concatenate([phys_arr, rel_arr, sem_arr, roi_arr], axis=1).astype(np.float32)  # (M, 68)
    token_feats = np.nan_to_num(token_feats, nan=0.0, posinf=1.0, neginf=-1.0)
    return obj_records, token_feats


def compute_microbe_evidence_features(
    s1_risk: float,
    sem_probs: np.ndarray,           # (5, H, W)
    probs_3: np.ndarray | None,      # (M, 5) or None
    obj_recs: List[Dict[str, Any]],
) -> np.ndarray:
    """
    6 calibrated microbial evidence scalars fusing Stage 1 + Stage 2 + Stage 3 for
    Split Conformal contamination detection (robust against dead cells & heavy debris!):
      0: s1_risk          (Stage 1 Universal contamination prior)
      1: s2_top025        (Stage 2 top 0.25% pixel class-4 microbe probability)
      2: s2_frac45        (Stage 2 normalized area of high-confidence class-4 pixels > 0.45)
      3: s3_max_mic       (Max Stage 3 class-4 microbe prob across detected objects)
      4: s3_top2_mic      (Mean of top-2 Stage 3 class-4 probs — suppresses single outlier FP)
      5: s3_mic_area_norm (Normalized total area of objects predicted as class 4)
    """
    p4 = sem_probs[4]
    flat = p4.ravel()
    k = max(16, len(flat) // 400)
    s2_top025 = float(np.partition(flat, -k)[-k:].mean())
    s2_frac45 = float(np.tanh(float(np.mean(p4 > 0.45)) * 45.0))

    s3_max_mic = 0.0
    s3_top2_mic = 0.0
    s3_mic_area = 0.0
    if probs_3 is not None and len(probs_3) > 0:
        p_mic = probs_3[:, -1]  # index 4 (5-class) or index 3 (4-class)
        s3_max_mic = float(np.max(p_mic))
        if len(p_mic) >= 2:
            top2 = np.partition(p_mic, -2)[-2:]
            s3_top2_mic = float(np.mean(top2))
        else:
            s3_top2_mic = s3_max_mic * 0.5
        preds = np.argmax(probs_3, axis=-1)
        mic_cls_idx = probs_3.shape[1] - 1
        for rec, pred_i in zip(obj_recs, preds):
            if int(pred_i) == mic_cls_idx:
                s3_mic_area += float(rec["area_work"])

    s3_mic_area_norm = float(np.tanh(s3_mic_area / 900.0))
    return np.array(
        [float(s1_risk), s2_top025, s2_frac45, s3_max_mic, s3_top2_mic, s3_mic_area_norm],
        dtype=np.float32,
    )
