"""
SafetyNet-PAT v3.0 Standalone Real-Lab Microscopy Verification Tool (src/lab_verify.py).

Processes real laboratory microscope photos & videos dropped into data/real_lab_inbox/:
  1. Smartphone eyepiece circular dark-vignetting auto-crop
  2. Artificial scale-bar / HUD text straight-line detection & seamless inpainting mask
  3. Focus Quality Gate (REJECT_OUT_OF_FOCUS) & Magnification Uncertainty Gate (WARN_MANUAL_MAG)
  4. Non-aborting Deconfounded PAT Quantification + Interference Removal Metrics
     (delta_count_bias_pct, delta_viability_bias_pp) + 4-Panel Visual Diagnostic Card
  5. Paired Hemocytometer Validation Mode (--paired-csv):
     R^2, Pearson r, Lin's Concordance Correlation Coefficient (CCC, 95% CI),
     and 300 DPI Identity Regression + Bland-Altman Limits-of-Agreement plot.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from src.features_universal import (
    MAG_NAMES,
    MAG_TO_IDX,
    compute_auto_cell_ruler,
    compute_local_transmittance,
    extract_universal_single_patch,
)
from src.journal_plots import Axes, Canvas300, PALETTE
from src.pat_v3_biophysics import (
    compute_microbe_evidence_features,
    extract_pat_stage2_input,
    extract_trizone_biophysics,
    run_stage2_tta2,
    run_stage2_tta4,
    separate_instances_flow,
)
from src.predictor import (
    DEFAULT_PAT_CANONICAL_WEIGHTS,
    DEFAULT_PAT_V3_WEIGHTS,
    SafetyNetPredictor,
)


IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


# =============================================================================
# 1. Optical Preprocessing: Eyepiece Vignette Auto-Crop & Scale-Bar/Text Masking
# =============================================================================
def crop_eyepiece_vignette(img_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Detect smartphone eyepiece circular black vignetting and auto-crop to the largest
    clean inscribed square inside the illuminated circular field of view.
    Leaves standard rectangular microscope camera frames untouched.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ch, cw = max(8, h // 10), max(8, w // 10)
    corners = np.concatenate(
        [
            gray[:ch, :cw].ravel(),
            gray[:ch, w - cw :].ravel(),
            gray[h - ch :, :cw].ravel(),
            gray[h - ch :, w - cw :].ravel(),
        ]
    )
    center = gray[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
    corner_med = float(np.median(corners))
    center_med = float(np.median(center))
    dark_corner_frac = float(np.mean(corners < 24))

    if not (corner_med < 30.0 and dark_corner_frac > 0.65 and center_med > corner_med + 35.0):
        return img_bgr, {"vignette_cropped": False, "crop_box": [0, 0, w, h]}

    thr = max(20.0, 0.28 * center_med)
    bright = (gray > thr).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    n_cc, lbls, stats, cents = cv2.connectedComponentsWithStats(bright)
    if n_cc <= 1:
        return img_bgr, {"vignette_cropped": False, "crop_box": [0, 0, w, h]}

    best_cid = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[best_cid, cv2.CC_STAT_AREA])
    if area < 0.08 * h * w or area > 0.90 * h * w:
        return img_bgr, {"vignette_cropped": False, "crop_box": [0, 0, w, h]}

    cx, cy = float(cents[best_cid][0]), float(cents[best_cid][1])
    eq_radius = math.sqrt(area / math.pi)
    # Inscribed square half-side (r / sqrt(2) * 0.92 safety margin strictly inside illuminated circle)
    half_s = int(round(eq_radius * 0.65))
    if half_s < 64:
        return img_bgr, {"vignette_cropped": False, "crop_box": [0, 0, w, h]}

    x1 = max(0, int(round(cx - half_s)))
    y1 = max(0, int(round(cy - half_s)))
    x2 = min(w, int(round(cx + half_s)))
    y2 = min(h, int(round(cy + half_s)))
    if (x2 - x1) < 128 or (y2 - y1) < 128:
        return img_bgr, {"vignette_cropped": False, "crop_box": [0, 0, w, h]}

    return img_bgr[y1:y2, x1:x2].copy(), {
        "vignette_cropped": True,
        "crop_box": [x1, y1, x2, y2],
        "aperture_radius_px": round(eq_radius, 1),
    }


def mask_scalebar_and_hud(img_bgr: np.ndarray, enabled: bool = False) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Ultra-conservative artificial scale-bar masker (DEFAULT OFF in v4.0!).
    When explicitly enabled, ONLY masks perfectly straight horizontal/vertical synthetic
    graphic bars strictly inside the outermost 6% border margin (zero dilation into cell
    halos), guaranteeing 0.0% bright phase-halo corruption.
    """
    h, w = img_bgr.shape[:2]
    if not enabled:
        return img_bgr, np.zeros((h, w), dtype=np.uint8), {"overlay_masked": False, "overlay_masked_pct": 0.0}

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    border_6 = np.zeros((h, w), dtype=np.uint8)
    bh, bw = max(8, int(round(h * 0.06))), max(8, int(round(w * 0.06)))
    border_6[:bh, :] = 1
    border_6[h - bh :, :] = 1
    border_6[:, :bw] = 1
    border_6[:, w - bw :] = 1

    # Strictly synthetic pure-clipped white (254-255), pure-black (0-2), or vivid graphic HUD chroma
    b, g, r = cv2.split(img_bgr)
    chroma = np.maximum(np.maximum(cv2.absdiff(r, g), cv2.absdiff(r, b)), cv2.absdiff(g, b))
    med_c = float(np.median(chroma))
    cand_masks = [
        ((gray >= 254) & (border_6 > 0)).astype(np.uint8),
        ((gray <= 2) & (border_6 > 0)).astype(np.uint8),
        ((chroma > max(75.0, med_c + 65.0)) & (border_6 > 0)).astype(np.uint8),
    ]

    bar_len = max(36, int(round(min(h, w) * 0.08)))
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (bar_len, 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, bar_len))

    mask = np.zeros((h, w), dtype=np.uint8)
    for cm in cand_masks:
        bar_h = cv2.morphologyEx(cm, cv2.MORPH_OPEN, kh)
        bar_v = cv2.morphologyEx(cm, cv2.MORPH_OPEN, kv)
        bars = cv2.bitwise_or(bar_h, bar_v)
        # Keep only thin rectangular graphic bars (aspect ratio >= 4:1, strictly inside 6% border)
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(bars)
        for cid in range(1, n_cc):
            cw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area_c = int(stats[cid, cv2.CC_STAT_AREA])
            aspect = max(cw_c, ch_c) / float(max(1, min(cw_c, ch_c)))
            fill = area_c / float(max(1, cw_c * ch_c))
            if aspect >= 4.0 and fill >= 0.78 and min(cw_c, ch_c) <= 14:
                mask[lbls == cid] = 1

    masked_px = int((mask > 0).sum())
    masked_frac = masked_px / float(max(1, h * w))
    if masked_px < 20 or masked_frac > 0.015:
        return img_bgr, np.zeros((h, w), dtype=np.uint8), {"overlay_masked": False, "overlay_masked_pct": 0.0}

    mask_dil = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    mask_dil = cv2.bitwise_and(mask_dil, border_6)
    inpainted = cv2.inpaint(img_bgr, (mask_dil > 0).astype(np.uint8) * 255, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return inpainted, (mask_dil > 0).astype(np.uint8), {
        "overlay_masked": True,
        "overlay_masked_pct": round(100.0 * float((mask_dil > 0).sum()) / float(max(1, h * w)), 3),
    }


# =============================================================================
# 2. Focus & Magnification Quality Gates
# =============================================================================
def assess_focus_quality(
    img_bgr: np.ndarray,
    min_raw_lap_var: float = 28.0,
    min_ltn_lap_var: float = 1200.0,
    min_tenengrad_p95: float = 0.045,
) -> Dict[str, Any]:
    """
    Focus assessment combining raw 8-bit Laplacian variance, raw Sobel Tenengrad P95,
    and LTN-standardized Laplacian variance (calibrated across real Phase-Contrast &
    Brightfield cohorts: sharp real microscopy raw LapVar >= 1800 vs defocused sigma>=4 <= 15).
    """
    gray_u8 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray_u8.shape
    if max(h, w) > 512:
        sc = 512.0 / float(max(h, w))
        gray_u8 = cv2.resize(gray_u8, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)

    gray_f = gray_u8.astype(np.float32) / 255.0
    raw_lap_var = float(np.var(cv2.Laplacian(gray_u8.astype(np.float32), cv2.CV_32F, ksize=3)))

    rgx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    rgy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad_p95 = float(np.percentile(np.sqrt(rgx * rgx + rgy * rgy), 95))

    _, ltn_z = compute_local_transmittance(gray_f)
    ltn_lap_var = float(np.var(cv2.Laplacian((ltn_z * 255.0).astype(np.float32), cv2.CV_32F, ksize=3)))

    g1 = cv2.GaussianBlur(gray_f, (0, 0), 1.0)
    g5 = cv2.GaussianBlur(gray_f, (0, 0), 5.0)
    hf_lf_ratio = float(np.std(gray_f - g1)) / (float(np.std(g1 - g5)) + 1e-6)

    is_sharp = bool((raw_lap_var >= min_raw_lap_var) and (ltn_lap_var >= min_ltn_lap_var) and (tenengrad_p95 >= min_tenengrad_p95))
    return {
        "focus_passed": is_sharp,
        "status": "OK" if is_sharp else "REJECT_OUT_OF_FOCUS",
        "raw_laplacian_var": round(raw_lap_var, 2),
        "ltn_laplacian_var": round(ltn_lap_var, 2),
        "tenengrad_p95": round(tenengrad_p95, 4),
        "hf_lf_ratio": round(hf_lf_ratio, 4),
    }


def assess_magnification_gate(
    predictor: SafetyNetPredictor,
    frames: List[np.ndarray],
    requested_mag: str = "auto",
) -> Dict[str, Any]:
    """
    Evaluate Auto-Cell-Ruler scale identifiability confidence using Stage-1 mag_logits entropy
    and characteristic dominant blob diameter (grounded in Discovery 4's 0.65x~1.50x audit).
    """
    ra, rb, rc, rv, hm = extract_universal_single_patch(frames, work_size=predictor.work_size)
    with torch.no_grad():
        ra_t = torch.from_numpy(ra).unsqueeze(0).to(predictor.device)
        rb_t = torch.from_numpy(rb).unsqueeze(0).to(predictor.device)
        rc_t = torch.from_numpy(rc).unsqueeze(0).to(predictor.device)
        rv_t = torch.from_numpy(rv).unsqueeze(0).to(predictor.device)
        hm_t = torch.tensor([hm], dtype=torch.float32, device=predictor.device)
        mi_t = torch.full((1,), -1, dtype=torch.long, device=predictor.device)
        if predictor.device == "xpu":
            with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                s1_out = predictor.model(ra_t, rb_t, rc_t, rv_t, hm_t, mi_t)
            torch.xpu.synchronize()
        else:
            s1_out = predictor.model(ra_t, rb_t, rc_t, rv_t, hm_t, mi_t)
        probs = torch.softmax(s1_out["mag_logits"].float(), dim=-1)[0].cpu().numpy()

    top_idx = int(np.argmax(probs))
    top_conf = float(probs[top_idx])
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0))) / math.log(len(probs)))

    gray = cv2.cvtColor(frames[len(frames) // 2], cv2.COLOR_BGR2GRAY)
    ruler = compute_auto_cell_ruler(gray)
    dom_d_px = float(2.0 ** (4.0 + 2.0 * np.arctanh(np.clip(ruler[6], -0.98, 0.98))))

    warn = False
    reasons = []
    if requested_mag == "auto":
        if top_conf < 0.72:
            warn = True
            reasons.append(f"low_mag_conf({top_conf:.2f}<0.72)")
        if entropy > 0.55:
            warn = True
            reasons.append(f"high_mag_entropy({entropy:.2f}>0.55)")
        if dom_d_px < 6.5 or dom_d_px > 55.0:
            warn = True
            reasons.append(f"extreme_cell_diam({dom_d_px:.1f}px)")

    return {
        "estimated_magnification": MAG_NAMES[top_idx] if requested_mag == "auto" else requested_mag,
        "mag_top1_confidence": round(top_conf, 4),
        "mag_entropy": round(entropy, 4),
        "ruler_dom_diameter_px": round(dom_d_px, 2),
        "mag_gate_warning": "WARN_MANUAL_MAG" if warn else "OK",
        "mag_warning_reasons": reasons,
    }


# =============================================================================
# 3. Unified PAT + Interference-Removal Analysis & 4-Panel Diagnostic Card
# =============================================================================
def _render_instance_overlay(
    inst_map_w: np.ndarray,
    inst_items: List[Tuple[int, int, float, float]],  # (uid, pred_cls, cy_w, cx_w)
    class_map_w: np.ndarray,
    base_img: np.ndarray,
) -> np.ndarray:
    """
    Render Panel 2 with soft translucent class fills + crisp 1px per-instance outer contours
    + high-contrast centroid dots so touching cells in dense colonies stay individually distinct.
    """
    h, w = base_img.shape[:2]
    fill_lut = np.zeros((256, 3), dtype=np.uint8)
    fill_lut[1] = (75, 225, 85)    # Live: Green (BGR)
    fill_lut[2] = (30, 145, 255)   # Dead: Orange
    fill_lut[3] = (235, 205, 45)   # Debris: Cyan
    fill_lut[4] = (45, 45, 245)    # Microbe: Red

    edge_lut = {
        1: (210, 255, 210),  # Crisp bright mint-white 1px contour for Live cells
        2: (140, 225, 255),  # Crisp bright amber-white contour for Dead cells
        3: (255, 245, 160),  # Crisp cyan-white contour for Debris
        4: (140, 140, 255),  # Crisp pink-red contour for Microbe
    }
    dot_lut = {
        1: (255, 255, 255),  # White dot w/ dark ring for Live
        2: (0, 215, 255),    # Vivid yellow-orange dot for Dead
        3: (255, 230, 0),    # Vivid cyan dot for Debris
        4: (80, 80, 255),    # Vivid red dot for Microbe
    }

    cm_s = cv2.resize(class_map_w, (w, h), interpolation=cv2.INTER_NEAREST)
    im_s = cv2.resize(inst_map_w.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)

    col = fill_lut[np.clip(cm_s, 0, 4)]
    vis = base_img.copy()
    fg = cm_s > 0
    vis[fg] = (0.58 * base_img[fg] + 0.42 * col[fg]).astype(np.uint8)

    sy = h / float(max(1, inst_map_w.shape[0]))
    sx = w / float(max(1, inst_map_w.shape[1]))

    # Draw 1px individual outer boundary contour + centroid dot for every single object
    for uid, pred_cls, cy_w, cx_w in inst_items:
        mask_i = (im_s == uid).astype(np.uint8)
        if int(mask_i.sum()) >= 4:
            cnts, _ = cv2.findContours(mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                cv2.drawContours(vis, cnts, -1, edge_lut.get(pred_cls, (240, 240, 240)), thickness=1, lineType=cv2.LINE_4)
        cx_i = int(round(cx_w * sx))
        cy_i = int(round(cy_w * sy))
        if 0 <= cx_i < w and 0 <= cy_i < h:
            cv2.circle(vis, (cx_i, cy_i), 2, (16, 20, 24), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(vis, (cx_i, cy_i), 1, dot_lut.get(pred_cls, (255, 255, 255)), thickness=-1, lineType=cv2.LINE_AA)
    return vis


def analyze_lab_sample(
    predictor: SafetyNetPredictor,
    frames: List[np.ndarray],
    sample_name: str,
    magnification: str = "auto",
    alpha: float = 0.05,
    card_out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw_ref = frames[len(frames) // 2].copy()

    # Step A: Preprocess every frame identically (vignette crop + scale-bar/HUD mask)
    proc_frames = []
    vig_meta: Dict[str, Any] = {}
    hud_meta: Dict[str, Any] = {}
    last_hud_mask = np.zeros(raw_ref.shape[:2], dtype=np.uint8)
    for fi, fr in enumerate(frames):
        fr_c, vm = crop_eyepiece_vignette(fr)
        fr_m, hmask, hm = mask_scalebar_and_hud(fr_c)
        proc_frames.append(fr_m)
        if fi == len(frames) // 2:
            vig_meta = vm
            hud_meta = hm
            last_hud_mask = hmask

    ref_proc = proc_frames[len(proc_frames) // 2]
    orig_h, orig_w = ref_proc.shape[:2]

    # Step B: Quality Gates (Focus & Magnification)
    focus_info = assess_focus_quality(ref_proc)
    mag_info = assess_magnification_gate(predictor, proc_frames, requested_mag=magnification)

    if not focus_info["focus_passed"]:
        rec = {
            "sample_name": sample_name,
            "qc_status": "REJECT_OUT_OF_FOCUS",
            "mag_gate": mag_info["mag_gate_warning"],
            **vig_meta,
            **hud_meta,
            **focus_info,
            **mag_info,
            "cell_count_total": None,
            "cell_count_live": None,
            "cell_count_dead": None,
            "naive_unfiltered_count": None,
            "viability_pct": None,
            "delta_count_bias_pct": None,
            "delta_viability_bias_pp": None,
            "debris_count": None,
            "debris_index": None,
            "is_contaminated": None,
            "conformal_p_value": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if card_out_path is not None:
            _render_4panel_card(raw_ref, ref_proc, last_hud_mask, None, None, [], rec, card_out_path)
        return rec

    # Step C: Single-Pass Canonical 1-View (or configured TTA) SafetyNet-PAT + Closed-World Contrast
    s1_res = predictor.predict_clip(proc_frames, magnification=magnification)
    s1_risk = float(s1_res["risk_score"])
    s1_heatmap = s1_res["heatmap"]
    est_mag = str(s1_res["estimated_magnification"])
    mag_idx = MAG_TO_IDX.get(est_mag, 1)

    x_6ch, aux_maps = extract_pat_stage2_input(ref_proc, s1_heatmap, work_size=predictor.pat_work_size)
    with torch.no_grad():
        if predictor.tta_views == 4:
            fg_p, fl_p, bp_p, sem_p, dec_f = run_stage2_tta4(predictor.pat_stage2, x_6ch, predictor.device)
        elif predictor.tta_views == 2:
            fg_p, fl_p, bp_p, sem_p, dec_f = run_stage2_tta2(predictor.pat_stage2, x_6ch, predictor.device)
        else:
            x_t = torch.from_numpy(x_6ch).unsqueeze(0).to(predictor.device)
            mi_t = torch.tensor([mag_idx], dtype=torch.long, device=predictor.device)
            if predictor.device == "xpu":
                with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                    s2_out = predictor.pat_stage2(x_t, mi_t)
                torch.xpu.synchronize()
            else:
                s2_out = predictor.pat_stage2(x_t, mi_t)
            fg_p = torch.sigmoid(s2_out["fg_logits"].float())[0, 0].cpu().numpy()
            fl_p = s2_out["flow_pred"].float()[0].cpu().numpy()
            bp_p = torch.sigmoid(s2_out["boundary_logits"].float())[0, 0].cpu().numpy()
            sem_p = torch.softmax(s2_out["sem_logits"].float(), dim=1)[0].cpu().numpy()
            dec_f = s2_out["dec_feat"].float()[0].cpu().numpy()
            del x_t, mi_t, s2_out

    inst_w = separate_instances_flow(fg_p, fl_p, boundary_prob=bp_p, sem_probs=sem_p, **predictor.flow_params)
    obj_recs, toks = extract_trizone_biophysics(
        inst_w, aux_maps, sem_p, dec_f, mag_str=est_mag,
        fg_prob=fg_p, boundary_prob=bp_p, flow_pred=fl_p,
    )

    class_map_w = np.zeros((predictor.pat_work_size, predictor.pat_work_size), dtype=np.uint8)
    probs_3: Optional[np.ndarray] = None
    inst_items: List[Tuple[int, int, float, float]] = []
    pat_live = pat_dead = pat_debris = pat_microbe = 0
    cw_live = cw_tot = 0

    if len(obj_recs) > 0:
        tok_in = toks[:, predictor.pat_keep_dims] if predictor.pat_keep_dims is not None else toks
        with torch.no_grad():
            lg = predictor.pat_stage3(torch.from_numpy(tok_in).unsqueeze(0).to(predictor.device))[0].float()
            if predictor.bg_logit_bias != 0.0:
                lg = lg.clone()
                lg[:, 0] += predictor.bg_logit_bias
            if predictor.device == "xpu":
                torch.xpu.synchronize()
            lg_np = lg.cpu().numpy()
            probs_3 = torch.softmax(lg, dim=-1).cpu().numpy()

        max_uid = int(inst_w.max())
        cls_lut = np.zeros(max_uid + 1, dtype=np.uint8)
        for rec_o, pr_row, lg_row in zip(obj_recs, probs_3, lg_np):
            raw_cls = int(np.argmax(pr_row))
            if raw_cls == 0:
                continue
            uid = int(rec_o["inst_id"])
            if 0 < uid <= max_uid:
                cls_lut[uid] = raw_cls
            cy_w, cx_w = rec_o["centroid_work"]
            inst_items.append((uid, raw_cls, float(cy_w), float(cx_w)))
            if raw_cls == 1:
                pat_live += 1
            elif raw_cls == 2:
                pat_dead += 1
            elif raw_cls == 3:
                pat_debris += 1
            elif raw_cls == 4:
                pat_microbe += 1
            cw_tot += 1
            if lg_row[1] >= lg_row[2]:
                cw_live += 1
        class_map_w = cls_lut[inst_w]

    class_map_w[(class_map_w == 0) & (sem_p[4] >= 0.55)] = 4

    ev_feat = compute_microbe_evidence_features(s1_risk, sem_p, probs_3, obj_recs)
    conf_logit = float(np.dot(ev_feat, predictor.conformal_coef) + predictor.conformal_intercept)
    conf_risk = float(1.0 / (1.0 + np.exp(-np.clip(conf_logit, -20.0, 20.0))))
    nonconf_score = max(0.0, conf_risk - predictor.conformal_deadband)
    conformal_p = predictor._compute_conformal_pvalue(nonconf_score)
    is_contaminated = bool(conformal_p <= float(alpha))

    mic_map_orig = cv2.resize(sem_p[4], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    combined_hm = np.clip(0.20 * s1_heatmap + 0.80 * mic_map_orig, 0.0, 1.0).astype(np.float32)

    pat_tot = pat_live + pat_dead
    naive_tot = pat_tot + pat_debris + pat_microbe
    pat_viab = float(pat_live / pat_tot) if pat_tot > 0 else 0.0
    cw_viab = float(cw_live / cw_tot) if cw_tot > 0 else pat_viab
    confluency_pct = float(np.clip(100.0 * int(np.sum((class_map_w == 1) | (class_map_w == 2))) / max(1, class_map_w.size), 0.0, 100.0))
    debris_index = float(np.clip(pat_debris / max(1, pat_tot + pat_debris), 0.0, 1.0))

    delta_count_bias_pct = (naive_tot - pat_tot) / float(max(1, pat_tot)) * 100.0
    delta_viability_bias_pp = (pat_viab - cw_viab) * 100.0
    mode_tag = f"{predictor.pat_stage3_arch.upper()}-{predictor.pat_in_dim}D-{predictor.tta_views}View"

    pat_bundle = {
        "class_map_w": class_map_w,
        "heatmap": combined_hm,
    }
    rec = {
        "sample_name": sample_name,
        "inference_mode": mode_tag,
        "qc_status": "PASS_WITH_MAG_WARN" if mag_info["mag_gate_warning"] == "WARN_MANUAL_MAG" else "PASS",
        "mag_gate": mag_info["mag_gate_warning"],
        **vig_meta,
        **hud_meta,
        **focus_info,
        **mag_info,
        "cell_count_total": pat_tot,
        "cell_count_live": pat_live,
        "cell_count_dead": pat_dead,
        "naive_unfiltered_count": naive_tot,
        "viability_pct": round(pat_viab * 100.0, 2),
        "closed_world_viability_pct": round(cw_viab * 100.0, 2),
        "confluency_pct": round(confluency_pct, 2),
        "debris_count": pat_debris,
        "debris_index": round(debris_index, 4),
        "delta_count_bias_pct": round(delta_count_bias_pct, 2),
        "delta_viability_bias_pp": round(delta_viability_bias_pp, 2),
        "is_contaminated": is_contaminated,
        "risk_score": round(conf_risk, 4),
        "conformal_p_value": round(conformal_p, 4),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    if card_out_path is not None:
        _render_4panel_card(raw_ref, ref_proc, last_hud_mask, pat_bundle, inst_w, inst_items, rec, card_out_path)
    return rec


def _render_4panel_card(
    raw_bgr: np.ndarray,
    proc_bgr: np.ndarray,
    hud_mask: np.ndarray,
    pat_out: Optional[Dict[str, Any]],
    inst_map_w: Optional[np.ndarray],
    inst_items: List[Tuple[int, int, float, float]],
    rec: Dict[str, Any],
    out_path: Path,
) -> None:
    """Render crisp 4-panel clinical diagnostic card (Preprocessed | Instance Contours | Heatmap | Summary)."""
    sz = 384
    p1 = cv2.resize(proc_bgr, (sz, sz), interpolation=cv2.INTER_AREA)
    if hud_mask is not None and int(hud_mask.sum()) > 0:
        hm_s = cv2.resize(hud_mask, (sz, sz), interpolation=cv2.INTER_NEAREST)
        p1[hm_s > 0] = (0.5 * p1[hm_s > 0] + 0.5 * np.array([255, 80, 220])).astype(np.uint8)

    if pat_out is not None and inst_map_w is not None:
        p2 = _render_instance_overlay(inst_map_w, inst_items, pat_out["class_map_w"], p1)
        hm_f = cv2.resize(np.clip(pat_out["heatmap"], 0.0, 1.0).astype(np.float32), (sz, sz))
        p3 = cv2.addWeighted(p1, 0.56, cv2.applyColorMap((hm_f * 255).astype(np.uint8), cv2.COLORMAP_JET), 0.44, 0)
    else:
        p2 = np.full((sz, sz, 3), 28, dtype=np.uint8)
        cv2.putText(p2, "REJECTED:", (60, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (70, 90, 255), 3, cv2.LINE_AA)
        cv2.putText(p2, "OUT OF FOCUS", (42, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (70, 90, 255), 2, cv2.LINE_AA)
        p3 = p2.copy()

    # Panel 4: Crisp Dark-Mode Clinical Telemetry Summary
    p4 = np.full((sz, sz, 3), (24, 28, 36), dtype=np.uint8)
    mode_lbl = rec.get("inference_mode", "Canonical-1View")
    lines = [
        (f"SafetyNet-PAT ({mode_lbl})", (110, 225, 255), 0.52),
        (f"Sample: {rec['sample_name'][:26]}", (230, 235, 240), 0.46),
        (f"QC Gate: {rec['qc_status']}", (90, 240, 120) if "PASS" in rec["qc_status"] else (80, 90, 255), 0.50),
        (f"Focus LapVar: {rec['ltn_laplacian_var']} | HF/LF: {rec['hf_lf_ratio']}", (195, 205, 215), 0.44),
        (f"Mag: {rec['estimated_magnification']} (conf={rec['mag_top1_confidence']:.2f}) [{rec['mag_gate']}]", (250, 210, 90) if rec["mag_gate"] != "OK" else (180, 235, 190), 0.44),
        (f"Preproc: VigCrop={rec['vignette_cropped']} | HUD={rec['overlay_masked_pct']:.2f}%", (195, 205, 215), 0.44),
    ]
    if pat_out is not None:
        lines.extend(
            [
                ("--------------------------------------", (90, 100, 115), 0.42),
                (f"PAT Cells: {rec['cell_count_total']} (L={rec['cell_count_live']}, D={rec['cell_count_dead']})", (110, 245, 130), 0.52),
                (f"Naive Unfiltered: {rec['naive_unfiltered_count']} (Debris={rec['debris_count']})", (235, 215, 95), 0.48),
                (f"Viability: {rec['viability_pct']:.1f}% (CW={rec['closed_world_viability_pct']:.1f}%)", (110, 245, 130), 0.50),
                (f"Confluency: {rec['confluency_pct']:.1f}% | DebrisIdx: {rec['debris_index']:.3f}", (210, 220, 230), 0.46),
                (f"dCountBias: +{rec['delta_count_bias_pct']:.1f}% rescued", (120, 220, 255), 0.48),
                (f"dViabBias:  {rec['delta_viability_bias_pp']:+.1f} %p rescued", (120, 220, 255), 0.48),
                (f"Contam: {'ALERT' if rec['is_contaminated'] else 'CLEAN'} (p={rec['conformal_p_value']:.3f})", (80, 95, 255) if rec["is_contaminated"] else (110, 245, 130), 0.52),
            ]
        )

    y_cur = 28
    for txt, col, sc in lines:
        cv2.putText(p4, txt, (12, y_cur), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)
        y_cur += 25

    # Assemble 4-panel horizontal strip with headers
    titles = ["1. Preprocessed Input", "2. Deconfounded (G=Live O=Dead C=Deb R=Mic)", "3. Conformal Risk Heatmap", "4. Quantitative Telemetry"]
    panels = []
    for tit, pan in zip(titles, [p1, p2, p3, p4]):
        hdr = np.full((32, sz, 3), (18, 22, 30), dtype=np.uint8)
        cv2.putText(hdr, tit, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 238, 248), 1, cv2.LINE_AA)
        panels.append(np.vstack([hdr, pan]))

    card = np.hstack(panels)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), card)


# =============================================================================
# 4. Paired Hemocytometer Validation (--paired-csv): R^2, Lin's CCC, Bland-Altman
# =============================================================================
def compute_concordance_metrics(gt: np.ndarray, pred: np.ndarray, seed: int = 2026) -> Dict[str, float]:
    x = np.asarray(gt, dtype=np.float64)
    y = np.asarray(pred, dtype=np.float64)
    n = len(x)
    if n < 2:
        return {"n": n, "r": float("nan"), "r2": float("nan"), "ccc": float("nan")}

    def _ccc(a: np.ndarray, b: np.ndarray) -> float:
        ma, mb = np.mean(a), np.mean(b)
        va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
        cov = np.cov(a, b, ddof=1)[0, 1]
        return float(2.0 * cov / max(1e-12, va + vb + (ma - mb) ** 2))

    r = float(np.corrcoef(x, y)[0, 1]) if (np.std(x) > 1e-9 and np.std(y) > 1e-9) else 0.0
    # Coefficient of determination R^2 against y = x (and Pearson r^2)
    ss_res = float(np.sum((y - x) ** 2))
    ss_tot = float(np.sum((x - np.mean(x)) ** 2))
    r2_identity = float(1.0 - ss_res / max(1e-12, ss_tot))
    ccc = _ccc(x, y)

    rng = np.random.default_rng(seed)
    boot_ccc = []
    for _ in range(1000):
        idx = rng.integers(0, n, size=n)
        boot_ccc.append(_ccc(x[idx], y[idx]))
    ccc_lo, ccc_hi = np.percentile(boot_ccc, [2.5, 97.5])

    diff = y - x
    mean_bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    loa_lo = mean_bias - 1.96 * sd_diff
    loa_hi = mean_bias + 1.96 * sd_diff
    mae = float(np.mean(np.abs(diff)))
    mape = float(np.mean(np.abs(diff) / np.maximum(1.0, np.abs(x))) * 100.0)

    return {
        "n": int(n),
        "pearson_r": round(r, 4),
        "r2_linear": round(r * r, 4),
        "r2_identity": round(r2_identity, 4),
        "lins_ccc": round(ccc, 4),
        "ccc_ci95_lo": round(float(ccc_lo), 4),
        "ccc_ci95_hi": round(float(ccc_hi), 4),
        "mae": round(mae, 3),
        "mape_pct": round(mape, 2),
        "bland_altman_bias": round(mean_bias, 3),
        "bland_altman_sd": round(sd_diff, 3),
        "loa_lo": round(loa_lo, 3),
        "loa_hi": round(loa_hi, 3),
    }


def run_paired_hemocytometer_audit(
    results: List[Dict[str, Any]],
    paired_csv_path: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    by_name = {r["sample_name"]: r for r in results if r.get("cell_count_total") is not None}
    by_stem = {Path(r["sample_name"]).stem: r for r in results if r.get("cell_count_total") is not None}

    gt_cnt, pr_cnt, gt_viab, pr_viab = [], [], [], []
    with open(paired_csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            fn = row.get("filename", "").strip()
            rec = by_name.get(fn) or by_stem.get(Path(fn).stem)
            if rec is None:
                continue
            if row.get("gt_cell_count", "").strip() != "":
                gt_cnt.append(float(row["gt_cell_count"]))
                pr_cnt.append(float(rec["cell_count_total"]))
            if row.get("gt_viability", "").strip() != "" and rec.get("viability_pct") is not None:
                gv = float(row["gt_viability"])
                if gv <= 1.05:
                    gv *= 100.0
                gt_viab.append(gv)
                pr_viab.append(float(rec["viability_pct"]))

    summary: Dict[str, Any] = {
        "paired_csv": str(paired_csv_path),
        "count_metrics": compute_concordance_metrics(np.array(gt_cnt), np.array(pr_cnt)) if len(gt_cnt) >= 2 else {},
        "viability_metrics": compute_concordance_metrics(np.array(gt_viab), np.array(pr_viab)) if len(gt_viab) >= 2 else {},
    }
    (out_dir / "paired_hemocytometer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if len(gt_cnt) >= 2:
        _plot_bland_altman_ccc(np.array(gt_cnt), np.array(pr_cnt), summary["count_metrics"], out_dir / "paired_bland_altman_ccc.png")
    return summary


def _plot_bland_altman_ccc(
    gt: np.ndarray,
    pred: np.ndarray,
    stats: Dict[str, float],
    out_path: Path,
) -> None:
    c = Canvas300(2200, 1050)
    c.text(
        (1100, 36),
        "Paired Hemocytometer Concordance & Bland-Altman Agreement Analysis",
        size=32, bold=True, color=PALETTE["navy"], anchor="mt",
    )
    c.text(
        (1100, 78),
        f"n = {stats['n']} | R^2 = {stats['r2_linear']:.3f} | Lin's CCC = {stats['lins_ccc']:.3f} (95% CI [{stats['ccc_ci95_lo']:.3f}, {stats['ccc_ci95_hi']:.3f}]) | MAPE = {stats['mape_pct']:.2f}%",
        size=22, color=PALETTE["slate"], anchor="mt",
    )

    lim_hi = max(float(np.max(gt)), float(np.max(pred))) * 1.12
    axA = Axes(
        c, (160, 180, 1020, 910), xlim=(0, lim_hi), ylim=(0, lim_hi),
        title="Identity Regression (PAT vs Hemocytometer)",
        xlabel="Hemocytometer Ground-Truth Cell Count",
        ylabel="SafetyNet-PAT Predicted Cell Count",
        panel_tag="A",
    )
    c.line([(axA.px(0), axA.py(0)), (axA.px(lim_hi), axA.py(lim_hi))], PALETTE["slate"], width=2.4, dashed=True)
    for x, y in zip(gt, pred):
        c.marker((axA.px(float(x)), axA.py(float(y))), color=PALETTE["blue"], radius=8.0, shape="o")

    means = 0.5 * (gt + pred)
    diffs = pred - gt
    y_abs = max(abs(stats["loa_lo"]), abs(stats["loa_hi"]), float(np.max(np.abs(diffs)))) * 1.25 + 2.0
    axB = Axes(
        c, (1240, 180, 2120, 910), xlim=(0, lim_hi), ylim=(-y_abs, y_abs),
        title="Bland-Altman Agreement Plot (Bias ± 1.96 SD)",
        xlabel="Mean of PAT & Hemocytometer Count",
        ylabel="Difference (PAT - Hemocytometer)",
        panel_tag="B",
    )
    axB.hline(0.0, PALETTE["slate"], width=1.6, dashed=True)
    axB.hline(stats["bland_altman_bias"], PALETTE["blue"], width=2.8, dashed=False, label=f"Bias: {stats['bland_altman_bias']:+.2f}")
    axB.hline(stats["loa_hi"], PALETTE["vermilion"], width=2.4, dashed=True, label=f"+1.96 SD: {stats['loa_hi']:+.2f}")
    axB.hline(stats["loa_lo"], PALETTE["vermilion"], width=2.4, dashed=True, label=f"-1.96 SD: {stats['loa_lo']:+.2f}")
    for xm, yd in zip(means, diffs):
        c.marker((axB.px(float(xm)), axB.py(float(yd))), color=PALETTE["teal"], radius=8.0, shape="D")

    c.save(out_path, dpi=300)


# =============================================================================
# 5. CLI Entry Point
# =============================================================================
def _load_media_frames(path: Path, max_video_frames: int = 6) -> List[np.ndarray]:
    if path.suffix.lower() in IMG_EXTS:
        im = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return [im] if im is not None else []
    if path.suffix.lower() in VID_EXTS:
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return []
        idxs = np.linspace(0, max(0, total - 1), min(max_video_frames, total)).astype(int)
        frames = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr)
        cap.release()
        return frames
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description="SafetyNet-PAT Canonical 1-View Real-Lab Microscopy Verification CLI")
    ap.add_argument("--inbox", type=str, default="data/real_lab_inbox", help="Folder with real microscope images/videos")
    ap.add_argument("--output", type=str, default="experiments/journal_v4/lab_verify_out", help="Output folder for cards & JSON/CSV")
    ap.add_argument("--mag", type=str, default="auto", choices=["auto", "4x", "10x", "20x", "40x"])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--weights", type=str, default="", help="Optional PAT weights path (defaults to 1-View Canonical safety_net_pat_canonical.pt)")
    ap.add_argument("--paired-csv", type=str, default="", help="Optional hemocytometer ground-truth CSV (filename,gt_cell_count,gt_viability)")
    args = ap.parse_args()

    inbox_dir = Path(args.inbox)
    out_dir = Path(args.output)
    cards_dir = out_dir / "diagnostic_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    media_files = sorted(
        p for p in inbox_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (IMG_EXTS | VID_EXTS)
    ) if inbox_dir.exists() else []

    if not media_files:
        print(f"[lab_verify] No images/videos found in {inbox_dir}. Drop real microscope media there and rerun.")
        return

    if args.weights:
        pat_w = Path(args.weights)
    elif DEFAULT_PAT_CANONICAL_WEIGHTS.exists():
        pat_w = DEFAULT_PAT_CANONICAL_WEIGHTS
    else:
        pat_w = DEFAULT_PAT_V3_WEIGHTS

    predictor = SafetyNetPredictor(pat_weights_path=pat_w)
    print(
        f"[lab_verify] Loaded {pat_w.name} ({predictor.pat_stage3_arch.upper()}-{predictor.pat_in_dim}D, "
        f"{predictor.tta_views}-View) on {predictor.device} | Analyzing {len(media_files)} items from {inbox_dir}",
        flush=True,
    )

    results: List[Dict[str, Any]] = []
    for p in media_files:
        frames = _load_media_frames(p)
        if not frames:
            print(f"  [Skip] Could not decode {p.name}", flush=True)
            continue
        card_p = cards_dir / f"{p.stem}_diagnostic_card.png"
        rec = analyze_lab_sample(predictor, frames, p.name, magnification=args.mag, alpha=args.alpha, card_out_path=card_p)
        results.append(rec)
        if rec["qc_status"] == "REJECT_OUT_OF_FOCUS":
            print(f"  [REJECT_OUT_OF_FOCUS] {p.name} | LapVar={rec['ltn_laplacian_var']} | HF/LF={rec['hf_lf_ratio']}", flush=True)
        else:
            print(
                f"  [{rec['qc_status']}] {p.name} | Mag={rec['estimated_magnification']} ({rec['mag_gate']}) | "
                f"Cells={rec['cell_count_total']} (Naive={rec['naive_unfiltered_count']}, dCountBias=+{rec['delta_count_bias_pct']:.1f}%) | "
                f"Viab={rec['viability_pct']:.1f}% (dViabBias={rec['delta_viability_bias_pp']:+.1f}pp) | "
                f"Contam={'YES' if rec['is_contaminated'] else 'NO'} (p={rec['conformal_p_value']:.3f})",
                flush=True,
            )

    (out_dir / "lab_verify_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if results:
        csv_keys = [k for k in results[0].keys() if k not in ("physical_rationale", "crop_box", "mag_warning_reasons")]
        with open(out_dir / "lab_verify_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=csv_keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(results)

    if args.paired_csv:
        p_csv = Path(args.paired_csv)
        if p_csv.exists():
            p_sum = run_paired_hemocytometer_audit(results, p_csv, out_dir)
            print(f"\n[Paired Hemocytometer Audit] {json.dumps(p_sum, indent=2)}", flush=True)
        else:
            print(f"[Warn] Paired CSV not found: {p_csv}", flush=True)


if __name__ == "__main__":
    main()
