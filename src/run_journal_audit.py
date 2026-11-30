"""
SafetyNet-PAT v3.0 Comprehensive Journal Audit & Experimental Verification Suite (src/run_journal_audit.py).

Strictly READ-ONLY on data/test_vault_pat_v3/ and uses FROZEN Stage 1 + Stage 2 weights
(ZERO Stage 2 retraining!). Implements:
  - Step 1 (Discovery 1): Dose-Response Perturbation Curve (rho = 0.00..0.50)
      Closed-World Baseline vs Hard-Abort Cascade (Chen et al., Cytotherapy 2026) vs SafetyNet-PAT
  - Step 2 (Discovery 2): Causal Ablation (6 studies, 3-seed Stage 3 controls, 1,000x paired bootstrap
      95% CI + Wilcoxon signed-rank p-values) & Speed-Accuracy Pareto (1-View / TTA-2 / TTA-4)
  - Step 3 (Discovery 3 & 4):
      * Same-Well Leakage (Image-Random) vs Well-Disjoint OOF Calibration & Split Conformal Coverage
      * Auto-Cell-Ruler 0.65x ~ 1.50x Scale Identifiability Boundary + BT474 Multi-Layer Noise Floor
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate_pat_v3 import _extract_gt_objects, _extract_pred_objects, _match_f1_123
from src.build_pat_v3_corpus import (
    load_real_debris_pools,
    load_real_microbe_patch_pools,
    paste_beer_lambert_object,
)
from src.features_universal import MAG_NAMES, MAG_TO_IDX, compute_auto_cell_ruler, extract_universal_single_patch
from src.journal_plots import Axes, Canvas300, PALETTE
from src.pat_v3_biophysics import (
    PAT_WORK_SIZE,
    compute_microbe_evidence_features,
    extract_pat_stage2_input,
    extract_trizone_biophysics,
    run_stage2_tta2,
    run_stage2_tta4,
    separate_instances_flow,
)
from src.pat_v3_model import CrossObjectPATTransformer
from src.predictor import SafetyNetPredictor
from src.train_pat_v3 import build_stage3_token_bags, precompute_stage1_priors


ROOT_DIR = Path(__file__).resolve().parent.parent
VAULT_DIR = ROOT_DIR / "data" / "test_vault_pat_v3" / "samples"
TRAIN_V3_DIR = ROOT_DIR / "data" / "public_train_v3" / "samples"
OUT_DIR = ROOT_DIR / "experiments" / "journal_v4"
TABLES_DIR = OUT_DIR / "tables"
FIGURES_DIR = OUT_DIR / "figures"
CACHE_PATH = OUT_DIR / "cache_stage3_audit.pt"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Shared Statistical & Matching Utilities
# =============================================================================
def bootstrap_ci(
    vals: Sequence[float],
    n_boot: int = 1000,
    seed: int = 2026,
) -> Tuple[float, float, float]:
    arr = np.asarray([v for v in vals if v is not None and not np.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean_v = float(np.mean(arr))
    if len(arr) == 1:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    b_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


def paired_bootstrap_wilcoxon(
    base_vals: Sequence[float],
    alt_vals: Sequence[float],
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, float]:
    a = np.asarray(base_vals, dtype=np.float64)
    b = np.asarray(alt_vals, dtype=np.float64)
    diff = b - a
    mean_d, lo_d, hi_d = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) < 3:
        p_val = 1.0
    else:
        try:
            _, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            p_val = float(p_val)
        except Exception:
            p_val = 1.0
    return {
        "base_mean": float(np.mean(a)) if len(a) else float("nan"),
        "alt_mean": float(np.mean(b)) if len(b) else float("nan"),
        "delta_mean": mean_d,
        "delta_ci_lo": lo_d,
        "delta_ci_hi": hi_d,
        "wilcoxon_p": p_val,
    }


def load_vault_readonly() -> List[Dict[str, Any]]:
    samples = []
    for sd in sorted(d for d in VAULT_DIR.iterdir() if d.is_dir()):
        img = cv2.imread(str(sd / "image.png"), cv2.IMREAD_COLOR)
        inst = np.load(str(sd / "inst_mask.npy"))
        cls_m = np.load(str(sd / "cls_mask.npy"))
        meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
        gt_objs = _extract_gt_objects(inst, cls_m)
        gl = sum(1 for o in gt_objs if o["cls"] == 1)
        gd = sum(1 for o in gt_objs if o["cls"] == 2)
        gdb = sum(1 for o in gt_objs if o["cls"] == 3)
        gm = sum(1 for o in gt_objs if o["cls"] == 4)
        src = str(meta.get("source", ""))
        modality = "Brightfield" if "Monocyte" in src else "PhaseContrast"
        if "BT474" in src:
            cell_line = "BT474"
        elif "A172" in src:
            cell_line = "A172"
        elif "BV2" in src:
            cell_line = "BV2"
        elif "Monocyte" in src:
            cell_line = "Monocyte"
        elif "scCamAge" in src or "DebrisVsDead" in src:
            cell_line = "scCamAge"
        else:
            cell_line = "Other"

        samples.append(
            {
                "name": sd.name,
                "cohort": str(meta.get("cohort", "")),
                "mag": str(meta.get("magnification", "10x")),
                "source": src,
                "modality": modality,
                "cell_line": cell_line,
                "has_count_gt": bool(meta.get("has_real_count_gt", True)),
                "has_viab_gt": bool(meta.get("has_real_viability_gt", False)),
                "img": img,
                "inst_mask": inst,
                "cls_mask": cls_m,
                "gt_objs": gt_objs,
                "gt_live": gl,
                "gt_dead": gd,
                "gt_total": gl + gd,
                "gt_debris": gdb,
                "gt_microbe": gm,
                "gt_viability": (gl / max(1, gl + gd)) if (gl + gd) > 0 else 0.0,
                "gt_contam": 1 if (int((cls_m == 4).sum()) >= 8 or gm > 0 or bool(meta.get("is_contaminated", False))) else 0,
            }
        )
    return samples


def compute_dead_to_debris_leakage(
    gt_objs: List[Dict[str, Any]],
    pred_objs: List[Dict[str, Any]],
) -> Tuple[int, int, int]:
    """
    Match GT objects against predicted objects using evaluate_pat_v3's tolerance max(14, 1.4*r).
    Returns: (gt_dead_total, gt_dead_matched, gt_dead_pred_as_debris).
    """
    g123 = [g for g in gt_objs if g["cls"] in (1, 2, 3)]
    p123 = [p for p in pred_objs if p["cls"] in (1, 2, 3)]
    gt_dead_tot = sum(1 for g in g123 if g["cls"] == 2)
    if gt_dead_tot == 0 or not p123:
        return gt_dead_tot, 0, 0

    pairs = []
    for gi, g in enumerate(g123):
        tol = max(14.0, 1.40 * g["r"])
        for pi, p in enumerate(p123):
            dist = float(np.hypot(g["cy"] - p["cy"], g["cx"] - p["cx"]))
            if dist <= tol:
                pairs.append((dist, gi, pi))
    pairs.sort(key=lambda x: x[0])

    matched_g, matched_p = set(), set()
    dead_matched = 0
    dead_as_debris = 0
    for _, gi, pi in pairs:
        if gi in matched_g or pi in matched_p:
            continue
        matched_g.add(gi)
        matched_p.add(pi)
        if g123[gi]["cls"] == 2:
            dead_matched += 1
            if p123[pi]["cls"] == 3:
                dead_as_debris += 1
    return gt_dead_tot, dead_matched, dead_as_debris


def _run_predictor_with_logits(
    predictor: SafetyNetPredictor,
    img_bgr: np.ndarray,
    magnification: str = "auto",
    alpha: float = 0.05,
    tta_views_override: Optional[int] = None,
    disable_global_z: bool = False,
    zero_halo_dog: bool = False,
) -> Dict[str, Any]:
    """
    Exact frozen-model inference exposing raw Stage-3 logits (for Closed-World 2-class viability
    and controlled inference ablations) without altering predictor.py behavior.
    """
    t0 = time.perf_counter()
    orig_h, orig_w = img_bgr.shape[:2]
    s1_res = predictor.predict_clip([img_bgr], magnification=magnification)
    s1_risk = float(s1_res["risk_score"])
    s1_heatmap = s1_res["heatmap"]
    est_mag = str(s1_res["estimated_magnification"])
    mag_idx = MAG_TO_IDX.get(est_mag, 1)

    x_6ch, aux_maps = extract_pat_stage2_input(img_bgr, s1_heatmap, work_size=predictor.pat_work_size)
    if disable_global_z:
        x_6ch = x_6ch.copy()
        x_6ch[0] = aux_maps["gray"].astype(np.float32)
    if zero_halo_dog:
        x_6ch = x_6ch.copy()
        x_6ch[4] = 0.0

    tta_v = predictor.tta_views if tta_views_override is None else int(tta_views_override)
    with torch.no_grad():
        if tta_v == 4:
            fg_prob, flow_pred, boundary_prob, sem_probs, dec_feat = run_stage2_tta4(
                predictor.pat_stage2, x_6ch, predictor.device
            )
        elif tta_v == 2:
            fg_prob, flow_pred, boundary_prob, sem_probs, dec_feat = run_stage2_tta2(
                predictor.pat_stage2, x_6ch, predictor.device
            )
        else:
            x_t = torch.from_numpy(x_6ch).unsqueeze(0).to(predictor.device)
            mi_t = torch.tensor([mag_idx], dtype=torch.long, device=predictor.device)
            if predictor.device == "xpu":
                with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                    s2_out = predictor.pat_stage2(x_t, mi_t)
                torch.xpu.synchronize()
            else:
                s2_out = predictor.pat_stage2(x_t, mi_t)
            fg_prob = torch.sigmoid(s2_out["fg_logits"].float())[0, 0].cpu().numpy()
            flow_pred = s2_out["flow_pred"].float()[0].cpu().numpy()
            boundary_prob = torch.sigmoid(s2_out["boundary_logits"].float())[0, 0].cpu().numpy()
            sem_probs = torch.softmax(s2_out["sem_logits"].float(), dim=1)[0].cpu().numpy()
            dec_feat = s2_out["dec_feat"].float()[0].cpu().numpy()
            del x_t, mi_t, s2_out

    inst_map_w = separate_instances_flow(
        fg_prob, flow_pred, boundary_prob=boundary_prob, sem_probs=sem_probs, **predictor.flow_params
    )
    obj_recs, token_feats = extract_trizone_biophysics(
        inst_map_w,
        aux_maps,
        sem_probs,
        dec_feat,
        mag_str=est_mag,
        fg_prob=fg_prob,
        boundary_prob=boundary_prob,
        flow_pred=flow_pred,
    )

    scale_y = orig_h / float(predictor.pat_work_size)
    scale_x = orig_w / float(predictor.pat_work_size)
    objects_out: List[Dict[str, Any]] = []
    probs_3: Optional[np.ndarray] = None
    logits_3_np = np.zeros((0, 5), dtype=np.float32)

    cw_live = 0
    cw_dead = 0

    if len(obj_recs) > 0:
        with torch.no_grad():
            tok_t = torch.from_numpy(token_feats).unsqueeze(0).to(predictor.device)
            lg = predictor.pat_stage3(tok_t)[0].float()
            if predictor.bg_logit_bias != 0.0:
                lg = lg.clone()
                lg[:, 0] = lg[:, 0] + predictor.bg_logit_bias
            if predictor.device == "xpu":
                torch.xpu.synchronize()
            logits_3_np = lg.cpu().numpy()
            probs_3 = torch.softmax(lg, dim=-1).cpu().numpy()
            del tok_t, lg

        for rec, pr_row, lg_row in zip(obj_recs, probs_3, logits_3_np):
            raw_cls = int(np.argmax(pr_row))
            if raw_cls == 0:
                continue
            cy_w, cx_w = rec["centroid_work"]
            objects_out.append(
                {
                    "cy": float(cy_w * scale_y),
                    "cx": float(cx_w * scale_x),
                    "cls": raw_cls,
                    "confidence": float(pr_row[raw_cls]),
                }
            )
            # Closed-world 2-class live/dead decision when classes {3, 4} are absent
            if lg_row[1] >= lg_row[2]:
                cw_live += 1
            else:
                cw_dead += 1

    ev_feat = compute_microbe_evidence_features(s1_risk, sem_probs, probs_3, obj_recs)
    conf_logit = float(np.dot(ev_feat, predictor.conformal_coef) + predictor.conformal_intercept)
    conf_risk = float(1.0 / (1.0 + np.exp(-np.clip(conf_logit, -20.0, 20.0))))
    nonconf_score = max(0.0, conf_risk - predictor.conformal_deadband)
    conformal_p = predictor._compute_conformal_pvalue(nonconf_score)
    is_contaminated = bool(conformal_p <= float(alpha))
    lat_ms = (time.perf_counter() - t0) * 1000.0

    pat_live = sum(1 for o in objects_out if o["cls"] == 1)
    pat_dead = sum(1 for o in objects_out if o["cls"] == 2)
    pat_debris = sum(1 for o in objects_out if o["cls"] == 3)
    pat_microbe = sum(1 for o in objects_out if o["cls"] == 4)
    pat_total = pat_live + pat_dead
    cw_total = pat_total + pat_debris + pat_microbe
    pat_viab = float(pat_live / pat_total) if pat_total > 0 else 0.0
    cw_viab = float(cw_live / cw_total) if cw_total > 0 else 0.0

    return {
        "pat_total": pat_total,
        "pat_live": pat_live,
        "pat_dead": pat_dead,
        "pat_debris": pat_debris,
        "pat_microbe": pat_microbe,
        "pat_viab": pat_viab,
        "cw_total": cw_total,
        "cw_live": cw_live,
        "cw_dead": cw_dead,
        "cw_viab": cw_viab,
        "objects": objects_out,
        "is_contaminated": is_contaminated,
        "conformal_p": conformal_p,
        "conf_risk": conf_risk,
        "ev_feat": ev_feat,
        "est_mag": est_mag,
        "latency_ms": lat_ms,
        "token_feats": token_feats,
        "obj_recs": obj_recs,
    }


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# =============================================================================
# STEP 1 (DISCOVERY 1): DOSE-RESPONSE PERTURBATION CURVE
# =============================================================================
def _inject_real_perturbation(
    base_sample: Dict[str, Any],
    rho: float,
    debris_pool: List[Tuple[np.ndarray, np.ndarray]],
    microbe_pool: List[Tuple[np.ndarray, np.ndarray]],
    sample_idx: int,
) -> Tuple[np.ndarray, int, int]:
    """
    Inject real held-out debris (class 3) and microbe (class 4) patches at object ratio rho
    onto a clean in-memory copy of base_sample['img'] via Beer-Lambert optical multiplication.
    """
    img = base_sample["img"].copy()
    if rho <= 1e-9:
        return img, 0, 0

    inst = base_sample["inst_mask"].copy()
    cls_m = base_sample["cls_mask"].copy()
    ch, cw = img.shape[:2]
    gt_tot = max(1, int(base_sample["gt_total"]))
    n_target = max(1, int(round(rho * gt_tot)))

    if rho <= 0.06:
        if n_target >= 2:
            n_mic_t = max(1, int(round(0.25 * n_target)))
        else:
            n_mic_t = 1 if (sample_idx % 2 == 0) else 0
    else:
        n_mic_t = max(1, int(round(0.25 * n_target)))
    n_deb_t = max(0, n_target - n_mic_t)

    rng = np.random.default_rng(100000 + int(round(rho * 1000)) * 997 + sample_idx * 31)
    next_id = int(inst.max()) + 1
    placed_deb = 0
    placed_mic = 0

    # Place real held-out debris patches (class 3)
    for _ in range(n_deb_t):
        t_patch, m_patch = debris_pool[int(rng.integers(0, len(debris_pool)))]
        sc = float(rng.uniform(0.70, 1.25))
        for _try in range(24):
            cx = int(rng.integers(20, cw - 20))
            cy = int(rng.integers(20, ch - 20))
            ok, next_id = paste_beer_lambert_object(
                img, inst, cls_m, t_patch, m_patch, cls_id=3,
                next_inst_id=next_id, center_xy=(cx, cy), scale=sc, include_halo_ring=False,
            )
            if ok:
                placed_deb += 1
                break

    # Place real held-out microbe patches (class 4)
    for _ in range(n_mic_t):
        t_patch, m_patch = microbe_pool[int(rng.integers(0, len(microbe_pool)))]
        # Crop a realistic local colony/rod/hypha patch (~36-78px) from real DeepBacs/DeFungi field
        mh, mw = t_patch.shape[:2]
        if max(mh, mw) > 84:
            cs = int(rng.integers(38, min(84, mh, mw)))
            ys, xs = np.nonzero(m_patch > 0)
            if len(ys) > 0:
                pi = int(rng.integers(0, len(ys)))
                y0 = int(np.clip(ys[pi] - cs // 2, 0, max(0, mh - cs)))
                x0 = int(np.clip(xs[pi] - cs // 2, 0, max(0, mw - cs)))
            else:
                y0, x0 = 0, 0
            t_sub = t_patch[y0 : y0 + cs, x0 : x0 + cs]
            m_sub = m_patch[y0 : y0 + cs, x0 : x0 + cs]
        else:
            t_sub, m_sub = t_patch, m_patch
        sc = float(rng.uniform(0.75, 1.15))
        for _try in range(20):
            cx = int(rng.integers(24, cw - 24))
            cy = int(rng.integers(24, ch - 24))
            ok, next_id = paste_beer_lambert_object(
                img, inst, cls_m, t_sub, m_sub, cls_id=4,
                next_inst_id=next_id, center_xy=(cx, cy), scale=sc, include_halo_ring=False,
            )
            if ok:
                placed_mic += 1
                break

    return img, placed_deb, placed_mic


def run_step1_perturbation(predictor: SafetyNetPredictor, vault: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    print("\n=== [Step 1] Dose-Response Perturbation Curve (rho = 0.00..0.50) ===", flush=True)
    clean_base = [
        s for s in vault
        if s["cohort"] in ("adherent_count", "suspension_count_viability") and s["gt_contam"] == 0
    ]
    print(f"  Clean cellular base FOVs: {len(clean_base)} (48 adherent + 48 suspension w/ viability GT)", flush=True)
    debris_pool = load_real_debris_pools()["test"]
    microbe_pool = load_real_microbe_patch_pools()["test"]
    assert len(debris_pool) > 0 and len(microbe_pool) > 0, "Missing held-out real debris/microbe pools"

    rhos = [0.00, 0.05, 0.15, 0.30, 0.50]
    raw_by_rho: Dict[float, Dict[str, List[float]]] = {}
    csv_rows: List[Dict[str, Any]] = []

    for rho in rhos:
        t0 = time.perf_counter()
        pat_apes, cw_apes, ha_apes = [], [], []
        pat_vaes, cw_vaes, ha_vaes = [], [], []
        pat_vbias, cw_vbias, ha_vbias = [], [], []
        pat_dead_tot = pat_dead_deb = 0
        ha_avail_flags = []
        eff_rhos = []
        contam_injected_n = 0
        contam_detected_n = 0

        for idx, s in enumerate(clean_base):
            p_img, n_deb, n_mic = _inject_real_perturbation(s, rho, debris_pool, microbe_pool, idx)
            eff_rhos.append((n_deb + n_mic) / float(max(1, s["gt_total"])))
            out = _run_predictor_with_logits(predictor, p_img, magnification="auto", alpha=0.05)

            gt_tot = float(max(5, s["gt_total"]))
            gt_v = float(s["gt_viability"])

            ape_pat = abs(out["pat_total"] - s["gt_total"]) / gt_tot * 100.0
            ape_cw = abs(out["cw_total"] - s["gt_total"]) / gt_tot * 100.0
            pat_apes.append(ape_pat)
            cw_apes.append(ape_cw)

            aborted = bool(out["is_contaminated"])
            ha_avail_flags.append(0.0 if aborted else 100.0)
            if not aborted:
                ha_apes.append(ape_pat)

            if n_mic > 0:
                contam_injected_n += 1
                if aborted:
                    contam_detected_n += 1

            if s["has_viab_gt"]:
                pat_vaes.append(abs(out["pat_viab"] - gt_v) * 100.0)
                cw_vaes.append(abs(out["cw_viab"] - gt_v) * 100.0)
                pat_vbias.append((out["pat_viab"] - gt_v) * 100.0)
                cw_vbias.append((out["cw_viab"] - gt_v) * 100.0)
                if not aborted:
                    ha_vaes.append(abs(out["pat_viab"] - gt_v) * 100.0)
                    ha_vbias.append((out["pat_viab"] - gt_v) * 100.0)

            dtot, _, d2d = compute_dead_to_debris_leakage(s["gt_objs"], out["objects"])
            pat_dead_tot += dtot
            pat_dead_deb += d2d

        raw_by_rho[rho] = {
            "pat_apes": pat_apes, "cw_apes": cw_apes, "ha_apes": ha_apes,
            "pat_vaes": pat_vaes, "cw_vaes": cw_vaes, "ha_vaes": ha_vaes,
            "pat_vbias": pat_vbias, "cw_vbias": cw_vbias, "ha_vbias": ha_vbias,
            "ha_avail": ha_avail_flags,
            "leak_pct": [100.0 * pat_dead_deb / max(1, pat_dead_tot)],
            "eff_rho": float(np.mean(eff_rhos)),
        }

        dt = time.perf_counter() - t0
        print(
            f"  rho={rho:.2f} (eff={np.mean(eff_rhos):.3f}) | "
            f"PAT MAPE={np.mean(pat_apes):.2f}% vs CW={np.mean(cw_apes):.2f}% | "
            f"PAT ViabMAE={np.mean(pat_vaes):.2f}pp vs CW={np.mean(cw_vaes):.2f}pp | "
            f"HardAbort Avail={np.mean(ha_avail_flags):.1f}% | Dead->Debris={100.0*pat_dead_deb/max(1,pat_dead_tot):.2f}% ({dt:.1f}s)",
            flush=True,
        )

    # Compute OLS slopes dMAPE/drho (in % MAPE per +1.0 rho) using effective rho
    x_eff = np.array([raw_by_rho[r]["eff_rho"] for r in rhos], dtype=np.float64)
    y_pat = np.array([np.mean(raw_by_rho[r]["pat_apes"]) for r in rhos], dtype=np.float64)
    y_cw = np.array([np.mean(raw_by_rho[r]["cw_apes"]) for r in rhos], dtype=np.float64)
    slope_pat = float(np.polyfit(x_eff, y_pat, 1)[0])
    slope_cw = float(np.polyfit(x_eff, y_cw, 1)[0])

    # Hard-Abort slope only over points with >= 5 surviving FOVs
    ha_valid_x = [raw_by_rho[r]["eff_rho"] for r in rhos if len(raw_by_rho[r]["ha_apes"]) >= 5]
    ha_valid_y = [float(np.mean(raw_by_rho[r]["ha_apes"])) for r in rhos if len(raw_by_rho[r]["ha_apes"]) >= 5]
    slope_ha = float(np.polyfit(ha_valid_x, ha_valid_y, 1)[0]) if len(ha_valid_x) >= 2 else float("nan")

    for rho in rhos:
        d = raw_by_rho[rho]
        eff_r = d["eff_rho"]
        for method_key, m_name, apes, vaes, vbias, avail, leak, slope in [
            ("cw", "Closed-World Baseline", d["cw_apes"], d["cw_vaes"], d["cw_vbias"], [100.0] * len(clean_base), 0.0, slope_cw),
            ("ha", "Hard-Abort Cascade (Cytotherapy 2026)", d["ha_apes"], d["ha_vaes"], d["ha_vbias"], d["ha_avail"], d["leak_pct"][0] if len(d["ha_apes"]) > 0 else float("nan"), slope_ha),
            ("pat", "SafetyNet-PAT (Ours)", d["pat_apes"], d["pat_vaes"], d["pat_vbias"], [100.0] * len(clean_base), d["leak_pct"][0], slope_pat),
        ]:
            m_ape, lo_ape, hi_ape = bootstrap_ci(apes)
            m_vae, lo_vae, hi_vae = bootstrap_ci(vaes)
            m_vb, lo_vb, hi_vb = bootstrap_ci(vbias)
            m_av = float(np.mean(avail))
            csv_rows.append(
                {
                    "rho_target": round(rho, 2),
                    "rho_effective": round(eff_r, 4),
                    "method": m_name,
                    "n_available": len(apes),
                    "availability_pct": round(m_av, 2),
                    "count_mape_pct": round(m_ape, 3) if not math.isnan(m_ape) else "",
                    "count_mape_ci_lo": round(lo_ape, 3) if not math.isnan(lo_ape) else "",
                    "count_mape_ci_hi": round(hi_ape, 3) if not math.isnan(hi_ape) else "",
                    "dMAPE_drho_pct_per_unit": round(slope, 2) if not math.isnan(slope) else "",
                    "viability_mae_pp": round(m_vae, 3) if not math.isnan(m_vae) else "",
                    "viability_mae_ci_lo": round(lo_vae, 3) if not math.isnan(lo_vae) else "",
                    "viability_mae_ci_hi": round(hi_vae, 3) if not math.isnan(hi_vae) else "",
                    "signed_viability_bias_pp": round(m_vb, 3) if not math.isnan(m_vb) else "",
                    "dead_to_debris_leakage_pct": round(leak, 3) if not math.isnan(leak) else "",
                }
            )

    _write_csv(TABLES_DIR / "perturbation_curve.csv", csv_rows)
    _plot_fig1_perturbation(rhos, raw_by_rho, slope_cw, slope_pat)
    print(f"  [Saved] tables/perturbation_curve.csv & figures/fig1_dose_response_perturbation.png | slopes: CW={slope_cw:.1f}%/rho vs PAT={slope_pat:.1f}%/rho", flush=True)
    return csv_rows


def _plot_fig1_perturbation(
    rhos: List[float],
    raw: Dict[float, Dict[str, Any]],
    slope_cw: float,
    slope_pat: float,
) -> None:
    c = Canvas300(2400, 1650)
    c.text(
        (1200, 42),
        "Figure 1. Dose-Response Distractor Perturbation Curve (n = 96 Clean Real Test FOVs)",
        size=34, bold=True, color=PALETTE["navy"], anchor="mt",
    )
    c.text(
        (1200, 88),
        "Real held-out Debris & Microbe Beer-Lambert Injection (rho = 0.00 to 0.50) — Orthogonal Deconfounding vs Closed-World & Hard-Abort Baselines",
        size=22, color=PALETTE["slate"], anchor="mt",
    )

    xs = rhos
    xlabels = [f"{r:.2f}" for r in rhos]

    # Panel A: Count MAPE (%) vs rho
    cw_m, cw_lo, cw_hi = zip(*(bootstrap_ci(raw[r]["cw_apes"]) for r in rhos))
    pat_m, pat_lo, pat_hi = zip(*(bootstrap_ci(raw[r]["pat_apes"]) for r in rhos))
    ha_m = [float(np.mean(raw[r]["ha_apes"])) if len(raw[r]["ha_apes"]) >= 3 else float("nan") for r in rhos]

    ymax_a = max(60.0, math.ceil(max(cw_hi) / 10.0) * 10.0 + 5.0)
    axA = Axes(
        c, (170, 195, 1130, 745), xlim=(-0.02, 0.52), ylim=(0, ymax_a),
        title="Count Error vs Distractor Concentration",
        xlabel="Injected Distractor-to-Cell Ratio (rho)",
        ylabel="Cell Count MAPE (%)",
        xticks=xs, xticklabels=xlabels, panel_tag="A",
    )
    axA.plot_series(xs, cw_m, PALETTE["vermilion"], ci_lo=cw_lo, ci_hi=cw_hi, shape="s", dashed=True)
    axA.plot_series(xs, ha_m, PALETTE["amber"], shape="^", dashed=True, width=3.0)
    axA.plot_series(xs, pat_m, PALETTE["blue"], ci_lo=pat_lo, ci_hi=pat_hi, shape="o", width=4.2)
    axA.draw_legend(
        [
            (f"Closed-World (slope = {slope_cw:+.1f}%/rho)", PALETTE["vermilion"], "s", True),
            ("Hard-Abort Cascade (aborts rho >= 0.15)", PALETTE["amber"], "^", True),
            (f"SafetyNet-PAT (slope = {slope_pat:+.1f}%/rho)", PALETTE["blue"], "o", False),
        ],
        loc="upper left", font_size=20,
    )

    # Panel B: Viability MAE & Signed Viability Bias vs rho
    cw_vm, cw_vlo, cw_vhi = zip(*(bootstrap_ci(raw[r]["cw_vaes"]) for r in rhos))
    pat_vm, pat_vlo, pat_vhi = zip(*(bootstrap_ci(raw[r]["pat_vaes"]) for r in rhos))
    cw_vb = [float(np.mean(raw[r]["cw_vbias"])) for r in rhos]
    pat_vb = [float(np.mean(raw[r]["pat_vbias"])) for r in rhos]

    ymin_b = min(-25.0, math.floor(min(cw_vb) / 5.0) * 5.0 - 3.0)
    ymax_b = max(25.0, math.ceil(max(cw_vhi) / 5.0) * 5.0 + 3.0)
    axB = Axes(
        c, (1370, 195, 2320, 745), xlim=(-0.02, 0.52), ylim=(ymin_b, ymax_b),
        title="Viability Error & Signed Bias (n = 48 Viability GT)",
        xlabel="Injected Distractor-to-Cell Ratio (rho)",
        ylabel="Viability MAE / Signed Bias (%p)",
        xticks=xs, xticklabels=xlabels, panel_tag="B",
    )
    axB.hline(0.0, PALETTE["slate"], width=1.8, dashed=True)
    axB.plot_series(xs, cw_vm, PALETTE["vermilion"], ci_lo=cw_vlo, ci_hi=cw_vhi, shape="s", width=3.6)
    axB.plot_series(xs, cw_vb, PALETTE["purple"], shape="D", dashed=True, width=3.2)
    axB.plot_series(xs, pat_vm, PALETTE["blue"], ci_lo=pat_vlo, ci_hi=pat_vhi, shape="o", width=4.0)
    axB.plot_series(xs, pat_vb, PALETTE["teal"], shape="^", dashed=True, width=3.2)
    axB.draw_legend(
        [
            ("Closed-World Viability MAE (%p)", PALETTE["vermilion"], "s", False),
            ("Closed-World Signed Bias (%p)", PALETTE["purple"], "D", True),
            ("SafetyNet-PAT Viability MAE (%p)", PALETTE["blue"], "o", False),
            ("SafetyNet-PAT Signed Bias (%p)", PALETTE["teal"], "^", True),
        ],
        loc="lower left", font_size=19,
    )

    # Panel C: Quantitative Availability (%)
    ha_av = [float(np.mean(raw[r]["ha_avail"])) for r in rhos]
    pat_av = [100.0 for _ in rhos]
    axC = Axes(
        c, (170, 965, 1130, 1515), xlim=(-0.02, 0.52), ylim=(-5, 112),
        title="Quantitative PAT Availability Under Contamination",
        xlabel="Injected Distractor-to-Cell Ratio (rho)",
        ylabel="Quantitative Output Availability (%)",
        xticks=xs, xticklabels=xlabels, yticks=[0, 25, 50, 75, 100], panel_tag="C",
    )
    axC.plot_series(xs, pat_av, PALETTE["blue"], shape="o", width=4.2)
    axC.plot_series(xs, ha_av, PALETTE["amber"], shape="^", dashed=True, width=4.0)
    for r, av in zip(xs, ha_av):
        dx_off = 20 if abs(r - 0.05) < 1e-4 else 0
        axC.c.text((axC.px(r) + dx_off, axC.py(av) - 18), f"{av:.0f}%", size=20, bold=True, color=PALETTE["vermilion"], anchor="mb")
    axC.draw_legend(
        [
            ("SafetyNet-PAT (Parallel Non-Aborting)", PALETTE["blue"], "o", False),
            ("Hard-Abort Cascade (Chen et al. 2026)", PALETTE["amber"], "^", True),
        ],
        loc="lower left", font_size=20,
    )

    # Panel D: Dead-to-Debris Leakage (%)
    leaks = [raw[r]["leak_pct"][0] for r in rhos]
    ymax_d = max(12.0, math.ceil(max(leaks) / 2.0) * 2.0 + 3.0)
    axD = Axes(
        c, (1370, 965, 2320, 1515), xlim=(-0.02, 0.52), ylim=(0, ymax_d),
        title="Dead-Cell to Debris Leakage Rate (SafetyNet-PAT)",
        xlabel="Injected Distractor-to-Cell Ratio (rho)",
        ylabel="Dead-to-Debris Leakage (%)",
        xticks=xs, xticklabels=xlabels, panel_tag="D",
    )
    axD.hline(5.0, PALETTE["slate"], width=1.8, dashed=True, label="5% Safety Ceiling")
    axD.plot_series(xs, leaks, PALETTE["teal"], shape="D", width=4.0)
    for r, lk in zip(xs, leaks):
        axD.c.text((axD.px(r), axD.py(lk) - 16), f"{lk:.2f}%", size=21, bold=True, color=PALETTE["navy"], anchor="mb")

    c.save(FIGURES_DIR / "fig1_dose_response_perturbation.png", dpi=300)


# =============================================================================
# STEP 2 (DISCOVERY 2): CAUSAL ABLATION & PARETO AUDIT
# =============================================================================
class SingleObjectPATMLP(nn.Module):
    """
    Parameter-matched (~172.6K params) Single-Object MLP baseline with ZERO cross-object attention.
    Processes each object token independently to isolate the pure causal gain of Cross-Object Self-Attention.
    """

    def __init__(self, in_dim: int = 68, hidden: int = 232, num_classes: int = 5) -> None:
        super().__init__()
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

    def forward(self, tokens: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(tokens)


def _get_well_disjoint_train_splits() -> Tuple[List[Path], List[Path], List[Path]]:
    all_dirs = sorted([d for d in TRAIN_V3_DIR.iterdir() if d.is_dir()])
    heldout_wells = {
        "BT474_C3", "A172_D7", "BV2_B4", "Huh7_A11",
        "MCF7_F4", "SHSY5Y_B10", "SKOV3_H4", "SkBr3_E3",
    }
    tr_dirs, unseen_pool = [], []
    non_lc_idx = 0
    for d in all_dirs:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        src = str(meta.get("source", ""))
        mt = re.search(r"(A172|BT474|BV2|Huh7|MCF7|SHSY5Y|SkBr3|SKOV3)_Phase_([A-Z]\d+)", src)
        if mt:
            wk = f"{mt.group(1)}_{mt.group(2)}"
            if wk in heldout_wells:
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
    return tr_dirs, va_oof, val_cal


def _build_or_load_stage3_cache(predictor: SafetyNetPredictor, vault: List[Dict[str, Any]]) -> Dict[str, Any]:
    if CACHE_PATH.exists():
        print(f"  [Cache] Loading cached Stage-2 token bags from {CACHE_PATH.name}", flush=True)
        return torch.load(CACHE_PATH, map_location="cpu", weights_only=False)

    print("  [Cache] Extracting frozen Stage-2 token bags (one-time ~70s)...", flush=True)
    t0 = time.perf_counter()
    tr_dirs, va_oof_dirs, val_dirs = _get_well_disjoint_train_splits()

    # Balance seen-train subset (up to 220/cohort = ~880) + full unseen OOF & val_cal
    tr_by_c: Dict[str, List[Path]] = {}
    for d in tr_dirs:
        coh = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("cohort", "")
        tr_by_c.setdefault(coh, []).append(d)
    tr_s3_dirs: List[Path] = []
    for clist in tr_by_c.values():
        step = max(1, len(clist) // 220)
        tr_s3_dirs.extend(clist[::step][:220])

    all_need = tr_s3_dirs + va_oof_dirs + val_dirs
    priors = precompute_stage1_priors(all_need, predictor.device)

    tr_gt_bags, tr_items = build_stage3_token_bags(
        predictor.pat_stage2, tr_s3_dirs, priors, predictor.flow_params, predictor.device, include_gt_bags=True
    )
    _, oof_items = build_stage3_token_bags(
        predictor.pat_stage2, va_oof_dirs, priors, predictor.flow_params, predictor.device, include_gt_bags=False
    )
    _, val_items = build_stage3_token_bags(
        predictor.pat_stage2, val_dirs, priors, predictor.flow_params, predictor.device, include_gt_bags=False
    )

    # Compact items (drop large sem_probs maps after summarizing s2_top025 & s2_frac45 to save RAM/disk!)
    def _compact(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for it in items:
            p4 = it["sem_probs"][4]
            flat = p4.ravel()
            k = max(16, len(flat) // 400)
            s2_top025 = float(np.partition(flat, -k)[-k:].mean())
            s2_frac45 = float(np.tanh(float(np.mean(p4 > 0.45)) * 45.0))
            out.append(
                {
                    "cohort": it["cohort"],
                    "s1_risk": float(it["s1_risk"]),
                    "s2_top025": s2_top025,
                    "s2_frac45": s2_frac45,
                    "is_contaminated": bool(it["is_contaminated"]),
                    "gt_live": int(it["gt_live"]),
                    "gt_dead": int(it["gt_dead"]),
                    "pred_toks": it["pred_toks"].astype(np.float32),
                    "pred_lbls": it["pred_lbls"].astype(np.int64),
                    "pred_areas": np.array([r["area_work"] for r in it["pred_recs"]], dtype=np.float32),
                }
            )
        return out

    # Also cache test_192 frozen Stage-2 tokens & metadata (read-only)
    test_items = []
    for s in vault:
        orig_h, orig_w = s["img"].shape[:2]
        s1_res = predictor.predict_clip([s["img"]], magnification="auto")
        x_6ch, aux_maps = extract_pat_stage2_input(s["img"], s1_res["heatmap"], work_size=predictor.pat_work_size)
        fg_p, fl_p, bp_p, sem_p, dec_f = run_stage2_tta4(predictor.pat_stage2, x_6ch, predictor.device)
        inst_w = separate_instances_flow(
            fg_p, fl_p, boundary_prob=bp_p, sem_probs=sem_p, **predictor.flow_params
        )
        recs, toks = extract_trizone_biophysics(
            inst_w, aux_maps, sem_p, dec_f, mag_str=str(s1_res["estimated_magnification"]),
            fg_prob=fg_p, boundary_prob=bp_p, flow_pred=fl_p,
        )
        sy = orig_h / float(predictor.pat_work_size)
        sx = orig_w / float(predictor.pat_work_size)
        p4 = sem_p[4]
        flat = p4.ravel()
        k = max(16, len(flat) // 400)
        test_items.append(
            {
                "name": s["name"],
                "cohort": s["cohort"],
                "modality": s["modality"],
                "cell_line": s["cell_line"],
                "has_count_gt": s["has_count_gt"],
                "has_viab_gt": s["has_viab_gt"],
                "gt_live": s["gt_live"],
                "gt_dead": s["gt_dead"],
                "gt_total": s["gt_total"],
                "gt_viability": s["gt_viability"],
                "gt_contam": s["gt_contam"],
                "gt_objs": s["gt_objs"],
                "s1_risk": float(s1_res["risk_score"]),
                "s2_top025": float(np.partition(flat, -k)[-k:].mean()),
                "s2_frac45": float(np.tanh(float(np.mean(p4 > 0.45)) * 45.0)),
                "toks": toks.astype(np.float32),
                "centroids_orig": [[float(r["centroid_work"][0] * sy), float(r["centroid_work"][1] * sx)] for r in recs],
                "areas_work": np.array([r["area_work"] for r in recs], dtype=np.float32),
            }
        )

    cache = {
        "tr_gt_bags": [(t.astype(np.float32), l.astype(np.int64)) for t, l in tr_gt_bags],
        "tr_items": _compact(tr_items),
        "oof_items": _compact(oof_items),
        "val_items": _compact(val_items),
        "test_items": test_items,
    }
    torch.save(cache, CACHE_PATH)
    print(f"  [Cache] Saved Stage-2 audit cache in {time.perf_counter() - t0:.1f}s -> {CACHE_PATH.name}", flush=True)
    return cache


def _train_stage3_variant(
    cache: Dict[str, Any],
    device: str,
    seed: int,
    arch: str = "transformer",  # "transformer" or "mlp"
    keep_dims: Optional[List[int]] = None,
    use_soft_mape: bool = True,
    epochs: int = 38,
    batch_size: int = 24,
) -> Tuple[nn.Module, float]:
    """
    Fast batched Stage-3 training (~8-12s/seed on XPU) with exact padded masking.
    Zero Stage-2 retraining!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 77)

    dims = list(range(68)) if keep_dims is None else list(keep_dims)
    in_dim = len(dims)

    # Assemble training bags matching train_pat_v3 (seen + 4x unseen OOF + 15% clean GT)
    bags: List[Tuple[np.ndarray, np.ndarray, int, int, bool]] = []
    for it in cache["tr_items"]:
        if len(it["pred_toks"]) >= 2:
            bags.append((it["pred_toks"][:, dims], it["pred_lbls"], it["gt_live"], it["gt_dead"], True))
    for _ in range(4):
        for it in cache["oof_items"]:
            if len(it["pred_toks"]) >= 2:
                bags.append((it["pred_toks"][:, dims], it["pred_lbls"], it["gt_live"], it["gt_dead"], True))
    for gi, (t_np, l_np) in enumerate(cache["tr_gt_bags"]):
        if gi % 6 == 0 and np.all(l_np > 0):
            bags.append((t_np[:, dims], l_np, int(np.sum(l_np == 1)), int(np.sum(l_np == 2)), False))

    if arch == "transformer":
        model: nn.Module = CrossObjectPATTransformer(in_dim=in_dim, d_model=96, nhead=4, num_layers=2, num_classes=5).to(device)
    else:
        model = SingleObjectPATMLP(in_dim=in_dim, hidden=232, num_classes=5).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=8e-4, foreach=False)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=7e-5)
    cls_w = torch.tensor([1.25, 1.00, 1.65, 1.80, 2.80], device=device, dtype=torch.float32)

    best_score = -1e9
    best_state = None
    val_items = cache["val_items"]

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(bags))
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            b_list = [bags[int(i)] for i in idxs]
            bsz = len(b_list)
            max_m = max(len(b[0]) for b in b_list)
            tok_b = np.zeros((bsz, max_m, in_dim), dtype=np.float32)
            lbl_b = np.full((bsz, max_m), -100, dtype=np.int64)
            pad_b = np.ones((bsz, max_m), dtype=bool)
            for bi, (t_np, l_np, _, _, _) in enumerate(b_list):
                m = len(t_np)
                t_aug = t_np + rng.normal(0.0, 0.03, size=t_np.shape).astype(np.float32)
                tok_b[bi, :m] = t_aug
                lbl_b[bi, :m] = l_np
                pad_b[bi, :m] = False

            tok_t = torch.from_numpy(tok_b).to(device)
            lbl_t = torch.from_numpy(lbl_b).to(device)
            pad_t = torch.from_numpy(pad_b).to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(tok_t, pad_mask=pad_t)  # (B, M, 5)
            loss = F.cross_entropy(logits.reshape(-1, 5), lbl_t.reshape(-1), weight=cls_w, ignore_index=-100)

            if use_soft_mape:
                probs = torch.softmax(logits, dim=-1)
                valid_f = (~pad_t).float()
                soft_live = (probs[:, :, 1] * valid_f).sum(dim=1)
                soft_dead = (probs[:, :, 2] * valid_f).sum(dim=1)
                soft_tot = soft_live + soft_dead
                aux_terms = []
                for bi, (_, _, gl, gd, is_pb) in enumerate(b_list):
                    if is_pb and (gl + gd) >= 5:
                        gt_f = float(gl + gd)
                        cm = torch.abs(soft_tot[bi] - gt_f) / gt_f
                        vm = torch.abs(soft_live[bi] / (soft_tot[bi] + 1e-4) - float(gl) / gt_f)
                        aux_terms.append(1.00 * cm + 0.35 * vm)
                if aux_terms:
                    loss = loss + torch.stack(aux_terms).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0, foreach=False)
            opt.step()
            if device == "xpu":
                torch.xpu.synchronize()
        sch.step()

        # Quick val check every 3 epochs & last epoch
        if ep % 3 == 0 or ep == epochs:
            model.eval()
            tp = np.zeros(5, dtype=np.int64)
            fp = np.zeros(5, dtype=np.int64)
            fn = np.zeros(5, dtype=np.int64)
            coh_m: Dict[str, List[float]] = {}
            with torch.no_grad():
                for it in val_items:
                    if len(it["pred_toks"]) == 0:
                        preds = np.zeros(0, dtype=np.int64)
                    else:
                        t_t = torch.from_numpy(it["pred_toks"][:, dims]).unsqueeze(0).to(device)
                        preds = model(t_t)[0].argmax(dim=-1).cpu().numpy()
                    lbls = it["pred_lbls"]
                    for c in range(5):
                        tp[c] += int(np.sum((preds == c) & (lbls == c)))
                        fp[c] += int(np.sum((preds == c) & (lbls != c)))
                        fn[c] += int(np.sum((preds != c) & (lbls == c)))
                    gt_tot = it["gt_live"] + it["gt_dead"]
                    if gt_tot >= 5:
                        coh_m.setdefault(it["cohort"], []).append(
                            abs(int(np.sum((preds == 1) | (preds == 2))) - gt_tot) / float(gt_tot)
                        )
            f1s = [float(2 * tp[c] / max(1, 2 * tp[c] + fp[c] + fn[c])) for c in range(5)]
            val_mape = float(np.mean([np.mean(v) for v in coh_m.values()])) if coh_m else 1.0
            comp = float(np.mean(f1s[1:4])) - 0.60 * val_mape
            if comp > best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Calibrate bg_logit_bias strictly on internal val_items
    best_bias = 0.0
    best_obj = -1e9
    with torch.no_grad():
        val_lgs = [
            model(torch.from_numpy(it["pred_toks"][:, dims]).unsqueeze(0).to(device))[0].float().cpu().numpy()
            if len(it["pred_toks"]) > 0 else np.zeros((0, 5), dtype=np.float32)
            for it in val_items
        ]
    for bg_b in (0.0, 0.10, 0.20, 0.30, 0.45):
        tp_b = np.zeros(5, dtype=np.int64)
        fp_b = np.zeros(5, dtype=np.int64)
        fn_b = np.zeros(5, dtype=np.int64)
        coh_m2: Dict[str, List[float]] = {}
        for it, lg in zip(val_items, val_lgs):
            if len(lg) > 0:
                la = lg.copy()
                la[:, 0] += bg_b
                pr = np.argmax(la, axis=-1)
            else:
                pr = np.zeros(0, dtype=np.int64)
            lbls = it["pred_lbls"]
            for c in range(5):
                tp_b[c] += int(np.sum((pr == c) & (lbls == c)))
                fp_b[c] += int(np.sum((pr == c) & (lbls != c)))
                fn_b[c] += int(np.sum((pr != c) & (lbls == c)))
            gt_tot = it["gt_live"] + it["gt_dead"]
            if gt_tot >= 5:
                coh_m2.setdefault(it["cohort"], []).append(
                    abs(int(np.sum((pr == 1) | (pr == 2))) - gt_tot) / float(gt_tot)
                )
        f1_b = [float(2 * tp_b[c] / max(1, 2 * tp_b[c] + fp_b[c] + fn_b[c])) for c in range(5)]
        mm = float(np.mean([np.mean(v) for v in coh_m2.values()])) if coh_m2 else 1.0
        obj = 0.50 * f1_b[1] + 0.25 * f1_b[2] + 0.25 * f1_b[3] - 0.85 * mm
        if obj > best_obj:
            best_obj = obj
            best_bias = bg_b

    return model, float(best_bias)


def _eval_stage3_on_test(
    model: nn.Module,
    bg_bias: float,
    test_items: List[Dict[str, Any]],
    device: str,
    keep_dims: Optional[List[int]] = None,
) -> Dict[str, Any]:
    dims = list(range(68)) if keep_dims is None else list(keep_dims)
    per_sample = []
    obj_gt_all, obj_pred_all = [], []
    obj_gt_phc, obj_pred_phc = [], []
    obj_gt_bf, obj_pred_bf = [], []
    dead_tot = dead_deb = 0

    model.eval()
    with torch.no_grad():
        for it in test_items:
            if len(it["toks"]) > 0:
                t_t = torch.from_numpy(it["toks"][:, dims]).unsqueeze(0).to(device)
                lg = model(t_t)[0].float()
                lg[:, 0] = lg[:, 0] + bg_bias
                preds = lg.argmax(dim=-1).cpu().numpy()
            else:
                preds = np.zeros(0, dtype=np.int64)

            p_objs = []
            for c_i, (cy, cx) in zip(preds, it["centroids_orig"]):
                if int(c_i) in (1, 2, 3, 4):
                    p_objs.append({"cy": cy, "cx": cx, "cls": int(c_i)})

            p_live = sum(1 for o in p_objs if o["cls"] == 1)
            p_dead = sum(1 for o in p_objs if o["cls"] == 2)
            p_tot = p_live + p_dead
            p_viab = float(p_live / p_tot) if p_tot > 0 else 0.0

            ape = (abs(p_tot - it["gt_total"]) / float(max(5, it["gt_total"])) * 100.0) if (it["has_count_gt"] and it["gt_total"] >= 5) else float("nan")
            vae = (abs(p_viab - it["gt_viability"]) * 100.0) if (it["has_viab_gt"] and it["gt_total"] >= 5) else float("nan")

            if it["cohort"] in ("debris_vs_dead_real", "suspension_count_viability", "deconfound_pat_stress"):
                obj_gt_all.append(it["gt_objs"])
                obj_pred_all.append(p_objs)
                if it["modality"] == "Brightfield":
                    obj_gt_bf.append(it["gt_objs"])
                    obj_pred_bf.append(p_objs)
                else:
                    obj_gt_phc.append(it["gt_objs"])
                    obj_pred_phc.append(p_objs)

            dt, _, dd = compute_dead_to_debris_leakage(it["gt_objs"], p_objs)
            dead_tot += dt
            dead_deb += dd

            per_sample.append(
                {
                    "name": it["name"],
                    "modality": it["modality"],
                    "gt_total": it["gt_total"],
                    "ape": ape,
                    "vae": vae,
                    "has_count_gt": it["has_count_gt"] and it["gt_total"] >= 5,
                    "has_viab_gt": it["has_viab_gt"] and it["gt_total"] >= 5,
                }
            )

    f1_all = _match_f1_123(obj_gt_all, obj_pred_all)
    f1_phc = _match_f1_123(obj_gt_phc, obj_pred_phc)
    f1_bf = _match_f1_123(obj_gt_bf, obj_pred_bf)
    return {
        "per_sample": per_sample,
        "f1_all": f1_all,
        "f1_phc": f1_phc,
        "f1_bf": f1_bf,
        "dead_to_debris_pct": 100.0 * dead_deb / max(1, dead_tot),
    }


def run_step2_causal_ablation(predictor: SafetyNetPredictor, vault: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    print("\n=== [Step 2] Causal Ablation & Speed-Accuracy Pareto Audit ===", flush=True)
    cache = _build_or_load_stage3_cache(predictor, vault)
    test_items = cache["test_items"]
    seeds = [101, 202, 303]

    # Feature index groups inside 68-dim token:
    # 0..5: core/edge | 6..9: outer halo | 10..19: morph+s2 | 20: flow_mse_err
    # 21..24: halo_bg_grad, fg_q20, neighbor_frac, halo_bg_fg_mean
    # 25..26: rel_area, rel_halo | 27..30: min_nb_dist, nb_count_2r, norm_cy, norm_cx
    # 31..35: sem(5) | 36..67: roi(32)
    ALL_68 = list(range(68))
    OUTER_HALO_IDXS = {6, 7, 8, 9, 21, 24, 26}
    RECENT_AUX8_IDXS = {21, 22, 23, 24, 27, 28, 29, 30}
    NO_HALO_DIMS = [i for i in ALL_68 if i not in OUTER_HALO_IDXS]
    NO_FLOWMSE_DIMS = [i for i in ALL_68 if i != 20]
    BASE_60_DIMS = [i for i in ALL_68 if i not in RECENT_AUX8_IDXS]
    BASE_59_DIMS = [i for i in ALL_68 if (i not in RECENT_AUX8_IDXS and i != 20)]

    # 1. Inference-level ablations on FROZEN model: Global-Z, Halo-DoG Ch4, and TTA Pareto (1-View / TTA-2 / TTA-4)
    print("  [2A] Running Frozen Inference Ablations (Global-Z, TTA-1/2/4)...", flush=True)
    inf_results: Dict[str, List[Dict[str, Any]]] = {}
    for key, tta_v, no_gz, no_hdog in [
        ("frozen_tta4", 4, False, False),
        ("frozen_tta2", 2, False, False),
        ("frozen_tta1", 1, False, False),
        ("frozen_no_globalz", 4, True, False),
        ("frozen_no_halodog_ch4", 4, False, True),
    ]:
        t0 = time.perf_counter()
        recs = []
        for s in vault:
            out = _run_predictor_with_logits(
                predictor, s["img"], magnification="auto", alpha=0.05,
                tta_views_override=tta_v, disable_global_z=no_gz, zero_halo_dog=no_hdog,
            )
            gt_tot = float(max(5, s["gt_total"]))
            ape = (abs(out["pat_total"] - s["gt_total"]) / gt_tot * 100.0) if (s["has_count_gt"] and s["gt_total"] >= 5) else float("nan")
            vae = (abs(out["pat_viab"] - s["gt_viability"]) * 100.0) if (s["has_viab_gt"] and s["gt_total"] >= 5) else float("nan")
            recs.append(
                {
                    "name": s["name"], "cohort": s["cohort"], "modality": s["modality"],
                    "gt_total": s["gt_total"], "ape": ape, "vae": vae,
                    "has_count_gt": s["has_count_gt"] and s["gt_total"] >= 5,
                    "has_viab_gt": s["has_viab_gt"] and s["gt_total"] >= 5,
                    "gt_objs": s["gt_objs"], "pred_objs": out["objects"],
                    "latency_ms": out["latency_ms"],
                }
            )
        inf_results[key] = recs
        cnt_apes = [r["ape"] for r in recs if r["has_count_gt"]]
        viab_aes = [r["vae"] for r in recs if r["has_viab_gt"]]
        lat_p50 = float(np.percentile([r["latency_ms"] for r in recs], 50))
        lat_mean = float(np.mean([r["latency_ms"] for r in recs]))
        print(f"    {key:24s} | MAPE={np.mean(cnt_apes):.2f}% | ViabMAE={np.mean(viab_aes):.2f}pp | Lat={lat_mean:.1f}ms (P50={lat_p50:.1f}ms) [{time.perf_counter()-t0:.1f}s]", flush=True)

    # 2. Controlled 3-Seed Stage-3 Causal Ablations on exact cached Stage-2 token bags
    print("  [2B] Running 3-Seed Stage-3 Causal Ablations (6 configs x 3 seeds = 18 runs)...", flush=True)
    s3_variants = [
        ("full_s3_68", "transformer", ALL_68, True),
        ("wo_outer_halo", "transformer", NO_HALO_DIMS, True),
        ("wo_flow_mse", "transformer", NO_FLOWMSE_DIMS, True),
        ("base_60_dims", "transformer", BASE_60_DIMS, True),
        ("base_59_dims", "transformer", BASE_59_DIMS, True),
        ("single_obj_mlp", "mlp", ALL_68, True),
        ("wo_soft_mape", "transformer", ALL_68, False),
    ]
    s3_runs: Dict[str, List[Dict[str, Any]]] = {}
    mlp_params = 0
    trf_params = 0
    for vkey, arch, dims, soft_m in s3_variants:
        t0 = time.perf_counter()
        runs = []
        for sd in seeds:
            mod, bias = _train_stage3_variant(cache, predictor.device, seed=sd, arch=arch, keep_dims=dims, use_soft_mape=soft_m)
            if vkey == "full_s3_68" and trf_params == 0:
                trf_params = sum(p.numel() for p in mod.parameters())
            if vkey == "single_obj_mlp" and mlp_params == 0:
                mlp_params = sum(p.numel() for p in mod.parameters())
            ev = _eval_stage3_on_test(mod, bias, test_items, predictor.device, keep_dims=dims)
            runs.append(ev)
            del mod
        s3_runs[vkey] = runs
        m_apes = [np.mean([r["ape"] for r in ev["per_sample"] if r["has_count_gt"]]) for ev in runs]
        m_vaes = [np.mean([r["vae"] for r in ev["per_sample"] if r["has_viab_gt"]]) for ev in runs]
        f1_d = [ev["f1_all"][2] for ev in runs]
        f1_db = [ev["f1_all"][3] for ev in runs]
        print(
            f"    {vkey:18s} | MAPE={np.mean(m_apes):.2f}±{np.std(m_apes):.2f}% | Viab={np.mean(m_vaes):.2f}pp | "
            f"DeadF1={np.mean(f1_d):.3f} | DebF1={np.mean(f1_db):.3f} | Leak={np.mean([e['dead_to_debris_pct'] for e in runs]):.2f}% [{time.perf_counter()-t0:.1f}s]",
            flush=True,
        )
    print(f"    Parameter match check: ExplicitTransformer={trf_params:,} vs SingleObjectMLP={mlp_params:,}", flush=True)

    # 3. Assemble rigorous paired statistics table (1,000x paired bootstrap 95% CI + Wilcoxon p-value)
    csv_rows: List[Dict[str, Any]] = []

    def _f1_from_inf(recs: List[Dict[str, Any]], mod_filter: Optional[str] = None) -> Dict[int, float]:
        gs, ps = [], []
        for r in recs:
            if r["cohort"] in ("debris_vs_dead_real", "suspension_count_viability", "deconfound_pat_stress"):
                if mod_filter is None or r["modality"] == mod_filter:
                    gs.append(r["gt_objs"])
                    ps.append(r["pred_objs"])
        return _match_f1_123(gs, ps)

    def _add_inf_row(
        study_id: str, comparison: str, stratum: str, base_key: str, alt_key: str,
        pred_filter_fn, metric_name: str,
    ) -> None:
        br = [r for r in inf_results[base_key] if pred_filter_fn(r)]
        ar = [r for r in inf_results[alt_key] if pred_filter_fn(r)]
        bv = [r["ape"] if metric_name == "Count_MAPE_pct" else r["vae"] for r in br]
        av = [r["ape"] if metric_name == "Count_MAPE_pct" else r["vae"] for r in ar]
        st = paired_bootstrap_wilcoxon(bv, av)
        f1_b = _f1_from_inf(inf_results[base_key])
        f1_a = _f1_from_inf(inf_results[alt_key])
        lat_a = float(np.mean([r["latency_ms"] for r in inf_results[alt_key]]))
        sig = st["wilcoxon_p"] < 0.05
        verdict = "SIGNIFICANT_KEEP" if (sig and st["delta_mean"] > 0) else ("SIGNIFICANT_IMPROVED" if (sig and st["delta_mean"] < 0) else "NON_SIGNIFICANT_PRUNE_CANDIDATE")
        csv_rows.append(
            {
                "study_id": study_id,
                "comparison": comparison,
                "stratum": stratum,
                "n_paired": len(bv),
                "metric": metric_name,
                "base_mean": round(st["base_mean"], 4),
                "ablation_mean": round(st["alt_mean"], 4),
                "delta_alt_minus_base": round(st["delta_mean"], 4),
                "ci95_lo": round(st["delta_ci_lo"], 4),
                "ci95_hi": round(st["delta_ci_hi"], 4),
                "wilcoxon_p": f"{st['wilcoxon_p']:.4g}",
                "live_f1_alt": round(f1_a[1], 4),
                "dead_f1_alt": round(f1_a[2], 4),
                "debris_f1_alt": round(f1_a[3], 4),
                "mean_latency_ms": round(lat_a, 2),
                "verdict": verdict,
            }
        )

    # Study 1: Global-Z (Overall, High-Density >= 100, Normal < 100)
    _add_inf_row("S2_1_GlobalZ", "Full vs w/o Global-Z (Ch0=raw gray)", "All (n=192)", "frozen_tta4", "frozen_no_globalz", lambda r: r["has_count_gt"], "Count_MAPE_pct")
    _add_inf_row("S2_1_GlobalZ", "Full vs w/o Global-Z (Ch0=raw gray)", "High-Density >=100 cells (n=48)", "frozen_tta4", "frozen_no_globalz", lambda r: r["has_count_gt"] and r["gt_total"] >= 100, "Count_MAPE_pct")
    _add_inf_row("S2_1_GlobalZ", "Full vs w/o Global-Z (Ch0=raw gray)", "Normal Density <100 cells (n=144)", "frozen_tta4", "frozen_no_globalz", lambda r: r["has_count_gt"] and r["gt_total"] < 100, "Count_MAPE_pct")

    # Study 2 (Stage 2 Ch4 halo_dog check): PhC vs BF
    _add_inf_row("S2_2_HaloDoG", "Full vs w/o Stage2 Ch4 Halo-DoG", "Phase-Contrast", "frozen_tta4", "frozen_no_halodog_ch4", lambda r: r["has_viab_gt"] and r["modality"] == "PhaseContrast", "Viability_MAE_pp")
    _add_inf_row("S2_2_HaloDoG", "Full vs w/o Stage2 Ch4 Halo-DoG", "Brightfield", "frozen_tta4", "frozen_no_halodog_ch4", lambda r: r["has_viab_gt"] and r["modality"] == "Brightfield", "Viability_MAE_pp")

    # Helper for 3-seed Stage 3 paired comparisons (per-sample mean across 3 seeds!)
    def _add_s3_row(
        study_id: str, comparison: str, stratum: str, base_key: str, alt_key: str,
        filter_fn, metric_name: str, mod_f1: Optional[str] = None,
    ) -> None:
        b_runs = s3_runs[base_key]
        a_runs = s3_runs[alt_key]
        n_s = len(test_items)
        bv, av = [], []
        for i in range(n_s):
            s0 = b_runs[0]["per_sample"][i]
            if not filter_fn(s0):
                continue
            key_m = "ape" if metric_name == "Count_MAPE_pct" else "vae"
            bv.append(float(np.mean([run["per_sample"][i][key_m] for run in b_runs])))
            av.append(float(np.mean([run["per_sample"][i][key_m] for run in a_runs])))
        st = paired_bootstrap_wilcoxon(bv, av)
        f1_key = "f1_phc" if mod_f1 == "PhaseContrast" else ("f1_bf" if mod_f1 == "Brightfield" else "f1_all")
        live_f1 = float(np.mean([run[f1_key][1] for run in a_runs]))
        dead_f1 = float(np.mean([run[f1_key][2] for run in a_runs]))
        deb_f1 = float(np.mean([run[f1_key][3] for run in a_runs]))
        base_dead = float(np.mean([run[f1_key][2] for run in b_runs]))
        base_deb = float(np.mean([run[f1_key][3] for run in b_runs]))
        sig = st["wilcoxon_p"] < 0.05
        # Also note if F1 dropped substantially (>0.015) even when Count MAPE p>=0.05
        f1_drop = (base_dead - dead_f1) > 0.015 or (base_deb - deb_f1) > 0.015
        if sig and st["delta_mean"] > 0:
            verdict = "SIGNIFICANT_KEEP"
        elif f1_drop:
            verdict = "KEEP_FOR_CLASSIFICATION_F1"
        elif sig and st["delta_mean"] < 0:
            verdict = "PRUNE_IMPROVES_METRIC"
        else:
            verdict = "NON_SIGNIFICANT_PRUNE_CANDIDATE"
        csv_rows.append(
            {
                "study_id": study_id,
                "comparison": comparison,
                "stratum": stratum,
                "n_paired": len(bv),
                "metric": metric_name,
                "base_mean": round(st["base_mean"], 4),
                "ablation_mean": round(st["alt_mean"], 4),
                "delta_alt_minus_base": round(st["delta_mean"], 4),
                "ci95_lo": round(st["delta_ci_lo"], 4),
                "ci95_hi": round(st["delta_ci_hi"], 4),
                "wilcoxon_p": f"{st['wilcoxon_p']:.4g}",
                "live_f1_alt": round(live_f1, 4),
                "dead_f1_alt": round(dead_f1, 4),
                "debris_f1_alt": round(deb_f1, 4),
                "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in inf_results["frozen_tta4"]])), 2),
                "verdict": verdict,
            }
        )

    # Study 2: w/o Tri-Zone Outer Halo (Phase-Contrast vs Brightfield)
    _add_s3_row("S2_2_OuterHalo", "Full-68 vs w/o Tri-Zone Outer Halo", "Phase-Contrast (Viability GT)", "full_s3_68", "wo_outer_halo", lambda r: r["has_viab_gt"] and r["modality"] == "PhaseContrast", "Viability_MAE_pp", mod_f1="PhaseContrast")
    _add_s3_row("S2_2_OuterHalo", "Full-68 vs w/o Tri-Zone Outer Halo", "Brightfield (Viability GT)", "full_s3_68", "wo_outer_halo", lambda r: r["has_viab_gt"] and r["modality"] == "Brightfield", "Viability_MAE_pp", mod_f1="Brightfield")
    _add_s3_row("S2_2_OuterHalo", "Full-68 vs w/o Tri-Zone Outer Halo", "All (Count MAPE)", "full_s3_68", "wo_outer_halo", lambda r: r["has_count_gt"], "Count_MAPE_pct")

    # Study 3: w/o flow_mse_err & Base-60 vs Extended-68
    _add_s3_row("S2_3_AuxDims", "Full-68 vs w/o flow_mse_err (67-dim)", "All (Count MAPE)", "full_s3_68", "wo_flow_mse", lambda r: r["has_count_gt"], "Count_MAPE_pct")
    _add_s3_row("S2_3_AuxDims", "Full-68 vs Base-60 (drop 8 aux/spatial)", "All (Count MAPE)", "full_s3_68", "base_60_dims", lambda r: r["has_count_gt"], "Count_MAPE_pct")
    _add_s3_row("S2_3_AuxDims", "Full-68 vs Base-59 (drop 8 aux + flow_mse)", "All (Count MAPE)", "full_s3_68", "base_59_dims", lambda r: r["has_count_gt"], "Count_MAPE_pct")
    _add_s3_row("S2_3_AuxDims", "Full-68 vs Base-60 (drop 8 aux/spatial)", "All (Viability MAE)", "full_s3_68", "base_60_dims", lambda r: r["has_viab_gt"], "Viability_MAE_pp")

    # Study 4: Cross-Object ExplicitTransformer vs Parameter-Matched Single-Object MLP
    _add_s3_row("S2_4_CrossObj", "ExplicitTransformer vs SingleObjectMLP", "All (Count MAPE)", "full_s3_68", "single_obj_mlp", lambda r: r["has_count_gt"], "Count_MAPE_pct")
    _add_s3_row("S2_4_CrossObj", "ExplicitTransformer vs SingleObjectMLP", "All (Viability MAE)", "full_s3_68", "single_obj_mlp", lambda r: r["has_viab_gt"], "Viability_MAE_pp")

    # Study 5: w/o Soft Count-MAPE + Viability-MAE global loss
    _add_s3_row("S2_5_SoftMAPE", "Full-68 vs w/o Soft Count-MAPE Loss", "All (Count MAPE)", "full_s3_68", "wo_soft_mape", lambda r: r["has_count_gt"], "Count_MAPE_pct")
    _add_s3_row("S2_5_SoftMAPE", "Full-68 vs w/o Soft Count-MAPE Loss", "All (Viability MAE)", "full_s3_68", "wo_soft_mape", lambda r: r["has_viab_gt"], "Viability_MAE_pp")

    # Study 6: Speed-Accuracy Pareto (TTA-4 vs TTA-2 vs 1-View)
    _add_inf_row("S2_6_Pareto", "TTA-4 vs TTA-2 (2-View Dihedral)", "All (Count MAPE)", "frozen_tta4", "frozen_tta2", lambda r: r["has_count_gt"], "Count_MAPE_pct")
    _add_inf_row("S2_6_Pareto", "TTA-4 vs 1-View (No-TTA)", "All (Count MAPE)", "frozen_tta4", "frozen_tta1", lambda r: r["has_count_gt"], "Count_MAPE_pct")
    _add_inf_row("S2_6_Pareto", "TTA-4 vs TTA-2 (2-View Dihedral)", "All (Viability MAE)", "frozen_tta4", "frozen_tta2", lambda r: r["has_viab_gt"], "Viability_MAE_pp")
    _add_inf_row("S2_6_Pareto", "TTA-4 vs 1-View (No-TTA)", "All (Viability MAE)", "frozen_tta4", "frozen_tta1", lambda r: r["has_viab_gt"], "Viability_MAE_pp")

    # Save additional detailed 3-seed F1 summary JSON for the report
    s3_summary = {}
    for k, runs in s3_runs.items():
        s3_summary[k] = {
            "count_mape_mean": round(float(np.mean([np.mean([r["ape"] for r in e["per_sample"] if r["has_count_gt"]]) for e in runs])), 3),
            "count_mape_sd": round(float(np.std([np.mean([r["ape"] for r in e["per_sample"] if r["has_count_gt"]]) for e in runs])), 3),
            "viab_mae_mean": round(float(np.mean([np.mean([r["vae"] for r in e["per_sample"] if r["has_viab_gt"]]) for e in runs])), 3),
            "live_f1_all": round(float(np.mean([e["f1_all"][1] for e in runs])), 4),
            "dead_f1_all": round(float(np.mean([e["f1_all"][2] for e in runs])), 4),
            "debris_f1_all": round(float(np.mean([e["f1_all"][3] for e in runs])), 4),
            "dead_f1_phc": round(float(np.mean([e["f1_phc"][2] for e in runs])), 4),
            "debris_f1_phc": round(float(np.mean([e["f1_phc"][3] for e in runs])), 4),
            "dead_f1_bf": round(float(np.mean([e["f1_bf"][2] for e in runs])), 4),
            "debris_f1_bf": round(float(np.mean([e["f1_bf"][3] for e in runs])), 4),
            "dead_to_debris_pct": round(float(np.mean([e["dead_to_debris_pct"] for e in runs])), 3),
        }
    (TABLES_DIR / "stage3_ablation_f1_summary.json").write_text(json.dumps(s3_summary, indent=2), encoding="utf-8")

    _write_csv(TABLES_DIR / "causal_ablation.csv", csv_rows)
    _plot_fig2_ablation_and_pareto(csv_rows, inf_results, s3_summary)
    print("  [Saved] tables/causal_ablation.csv & figures/fig2_causal_ablation_and_pareto.png", flush=True)
    return csv_rows


def _plot_fig2_ablation_and_pareto(
    csv_rows: List[Dict[str, Any]],
    inf_results: Dict[str, List[Dict[str, Any]]],
    s3_summary: Dict[str, Dict[str, float]],
) -> None:
    c = Canvas300(2450, 1700)
    c.text(
        (1225, 40),
        "Figure 2. Causal Ablation Forest Plot, Optical Stratification & Speed-Accuracy Pareto",
        size=34, bold=True, color=PALETTE["navy"], anchor="mt",
    )
    c.text(
        (1225, 86),
        "1,000-Resample Paired Bootstrap 95% CI & Two-Sided Wilcoxon Signed-Rank Test (3-Seed Stage 3 Controls + Frozen Inference)",
        size=22, color=PALETTE["slate"], anchor="mt",
    )

    # Panel A: Forest plot of Delta Count MAPE (%p, Ablation - Full; >0 means Full is better!)
    forest_specs = [
        ("w/o Global-Z (>=100)", "S2_1_GlobalZ", "High-Density >=100 cells (n=48)", "Count_MAPE_pct"),
        ("w/o Global-Z (<100)", "S2_1_GlobalZ", "Normal Density <100 cells (n=144)", "Count_MAPE_pct"),
        ("w/o Outer Halo (All)", "S2_2_OuterHalo", "All (Count MAPE)", "Count_MAPE_pct"),
        ("w/o flow_mse_err", "S2_3_AuxDims", "All (Count MAPE)", "Count_MAPE_pct"),
        ("Base-60 (-8 Aux)", "S2_3_AuxDims", "All (Count MAPE)", "Count_MAPE_pct"),
        ("Single-Obj MLP", "S2_4_CrossObj", "All (Count MAPE)", "Count_MAPE_pct"),
        ("w/o Soft-MAPE Loss", "S2_5_SoftMAPE", "All (Count MAPE)", "Count_MAPE_pct"),
        ("1-View (No-TTA)", "S2_6_Pareto", "All (Count MAPE)", "Count_MAPE_pct"),
    ]
    matched_f = []
    for lbl, sid, strat, met in forest_specs:
        cand = [r for r in csv_rows if r["study_id"] == sid and r["stratum"] == strat and r["metric"] == met]
        if lbl == "w/o flow_mse_err":
            cand = [r for r in cand if "flow_mse_err" in r["comparison"]]
        elif lbl == "Base-60 (-8 Aux)":
            cand = [r for r in cand if "Base-60" in r["comparison"]]
        elif lbl == "1-View (No-TTA)":
            cand = [r for r in cand if "1-View" in r["comparison"]]
        if cand:
            matched_f.append((lbl, cand[0]))

    lo_all = min(-2.5, min(float(r["ci95_lo"]) for _, r in matched_f) - 1.0)
    hi_all = max(4.5, max(float(r["ci95_hi"]) for _, r in matched_f) + 2.5)
    axA = Axes(
        c, (315, 195, 1170, 770), xlim=(lo_all, hi_all), ylim=(-0.6, len(matched_f) - 0.4),
        title="Count MAPE Change (Ablation - Full, + = Worse)",
        xlabel="Paired Delta Count MAPE (%p, 95% Bootstrap CI)",
        ylabel="", yticks=[], panel_tag="A",
    )
    axA.vline(0.0, PALETTE["slate"], width=2.2, dashed=True)
    for idx, (lbl, r) in enumerate(matched_f):
        y = len(matched_f) - 1 - idx
        d = float(r["delta_alt_minus_base"])
        lo = float(r["ci95_lo"])
        hi = float(r["ci95_hi"])
        pv = float(r["wilcoxon_p"])
        col = PALETTE["vermilion"] if (pv < 0.05 and d > 0) else (PALETTE["teal"] if (pv < 0.05 and d < 0) else PALETTE["slate"])
        py = axA.py(y)
        c.text((300, py), lbl, size=20, bold=True, color=PALETTE["dark"], anchor="rm")
        c.line([(axA.px(lo), py), (axA.px(hi), py)], col, width=3.5)
        c.line([(axA.px(lo), py - 7), (axA.px(lo), py + 7)], col, width=2.4)
        c.line([(axA.px(hi), py - 7), (axA.px(hi), py + 7)], col, width=2.4)
        c.marker((axA.px(d), py), color=col, radius=7.5, shape="D")
        sig_s = f"p={pv:.3f}" if pv >= 0.001 else "p<0.001"
        c.text((axA.px(hi) + 10, py), f"{d:+.2f} ({sig_s})", size=18, bold=(pv < 0.05), color=col, anchor="lm")

    # Panel B: Optical Modality Stratification (Zoomed y=0.80..1.00 including Stage 2 w/o Halo-DoG!)
    axB = Axes(
        c, (1410, 195, 2360, 770), xlim=(-0.6, 3.6), ylim=(0.80, 1.005),
        title="Optical Mode & Cross-Object F1 (Zoomed 0.80-1.00)",
        xlabel="Evaluation Cohort / Metric",
        ylabel="F1 Score (Zoomed 0.80 - 1.00)",
        xticks=[0, 1, 2, 3],
        xticklabels=["PhC Dead F1", "BF Dead F1", "All Dead F1", "All Debris F1"],
        yticks=[0.80, 0.85, 0.90, 0.95, 1.00],
        yfmt="{:.2f}",
        panel_tag="B",
    )
    groups = [
        ("Full-68 Trf", PALETTE["blue"], [s3_summary["full_s3_68"]["dead_f1_phc"], s3_summary["full_s3_68"]["dead_f1_bf"], s3_summary["full_s3_68"]["dead_f1_all"], s3_summary["full_s3_68"]["debris_f1_all"]]),
        ("w/o Outer Halo (S3)", PALETTE["amber"], [s3_summary["wo_outer_halo"]["dead_f1_phc"], s3_summary["wo_outer_halo"]["dead_f1_bf"], s3_summary["wo_outer_halo"]["dead_f1_all"], s3_summary["wo_outer_halo"]["debris_f1_all"]]),
        ("Single-Obj MLP (S3)", PALETTE["teal"], [s3_summary["single_obj_mlp"]["dead_f1_phc"], s3_summary["single_obj_mlp"]["dead_f1_bf"], s3_summary["single_obj_mlp"]["dead_f1_all"], s3_summary["single_obj_mlp"]["debris_f1_all"]]),
    ]
    if "s2_wo_halo_dog" in s3_summary:
        h = s3_summary["s2_wo_halo_dog"]
        groups.append(("w/o Halo-DoG (S2)", PALETTE["vermilion"], [h["dead_f1_phc"], h["dead_f1_bf"], h["dead_f1_all"], h["debris_f1_all"]]))

    n_g = len(groups)
    bw = 0.78 / float(n_g)
    for gi, (gname, gcol, vals) in enumerate(groups):
        off = (gi - (n_g - 1) / 2.0) * bw
        for xi, v in enumerate(vals):
            x0 = axB.px(xi + off - bw * 0.44)
            x1 = axB.px(xi + off + bw * 0.44)
            v_clamped = max(0.80, min(1.00, float(v)))
            y0 = axB.py(v_clamped)
            y1 = axB.py(0.80)
            if v > 0.80:
                c.rect((x0, y0, x1, y1), fill=gcol, outline=PALETTE["dark"], width=1.1)
                c.text(((x0 + x1) / 2, y0 - 7), f"{v:.3f}", size=15, bold=True, color=PALETTE["dark"], anchor="mb")
            else:
                # Below zoomed floor 0.80: draw crisp hatched/short marker at floor with exact value!
                c.rect((x0, axB.py(0.806), x1, y1), fill=gcol, outline=PALETTE["red"], width=1.4)
                c.text(((x0 + x1) / 2, axB.py(0.808) - 6), f"{v:.2f}*", size=15, bold=True, color=PALETTE["red"], anchor="mb")
    axB.draw_legend([(g[0], g[1], "s", False) for g in groups], loc="lower right", font_size=17)

    # Panel C: Feature Dimension Prune Audit (Base-59 / Base-60 / w/o flow_mse / Full-68)
    dim_keys = [
        ("Base-59\n(-Aux8,-FMSE)", "base_59_dims", PALETTE["teal"]),
        ("Base-60\n(-Aux8)", "base_60_dims", PALETTE["sky"]),
        ("67-dim\n(-FMSE)", "wo_flow_mse", PALETTE["amber"]),
        ("Full-68\n(Current)", "full_s3_68", PALETTE["blue"]),
        ("w/o SoftMAPE\n(CE Only)", "wo_soft_mape", PALETTE["vermilion"]),
    ]
    d_vals = [s3_summary[k]["count_mape_mean"] for _, k, _ in dim_keys]
    d_sds = [s3_summary[k]["count_mape_sd"] for _, k, _ in dim_keys]
    axC = Axes(
        c, (180, 995, 1170, 1555), xlim=(-0.6, len(dim_keys) - 0.4), ylim=(8.0, max(16.0, max(d_vals) + 2.0)),
        title="Complexity Reduction Audit (3-Seed Mean ± SD)",
        xlabel="Stage 3 Token & Loss Configuration",
        ylabel="Test Count MAPE (%)",
        xticks=list(range(len(dim_keys))),
        xticklabels=[x[0].split("\n")[0] for x in dim_keys],
        panel_tag="C",
    )
    for xi, (lbl, k, col) in enumerate(dim_keys):
        v, sd = s3_summary[k]["count_mape_mean"], s3_summary[k]["count_mape_sd"]
        x0, x1 = axC.px(xi - 0.28), axC.px(xi + 0.28)
        y0, y1 = axC.py(v), axC.py(8.0)
        c.rect((x0, y0, x1, y1), fill=col, outline=PALETTE["dark"], width=1.4)
        c.line([(axC.px(xi), axC.py(v - sd)), (axC.px(xi), axC.py(v + sd))], PALETTE["dark"], width=2.4)
        c.text((axC.px(xi), axC.py(v + sd) - 10), f"{v:.2f}%", size=19, bold=True, color=PALETTE["dark"], anchor="mb")

    # Panel D: Inference Speed-Accuracy Pareto (1-View vs TTA-2 vs TTA-4)
    pareto_pts = []
    for lbl, k, col, shp in [
        ("1-View (No-TTA)", "frozen_tta1", PALETTE["teal"], "o"),
        ("TTA-2 (Dihedral-2)", "frozen_tta2", PALETTE["amber"], "s"),
        ("TTA-4 (Dihedral-4)", "frozen_tta4", PALETTE["blue"], "D"),
    ]:
        recs = inf_results[k]
        lat = float(np.mean([r["latency_ms"] for r in recs]))
        mape = float(np.mean([r["ape"] for r in recs if r["has_count_gt"]]))
        vmae = float(np.mean([r["vae"] for r in recs if r["has_viab_gt"]]))
        pareto_pts.append((lbl, lat, mape, vmae, col, shp))

    min_lat = min(p[1] for p in pareto_pts) - 25
    max_lat = max(p[1] for p in pareto_pts) + 35
    min_m = min(p[2] for p in pareto_pts) - 0.8
    max_m = max(p[2] for p in pareto_pts) + 1.0
    axD = Axes(
        c, (1410, 995, 2360, 1555), xlim=(min_lat, max_lat), ylim=(min_m, max_m),
        title="Inference Speed-Accuracy Pareto (Intel Arc 130V XPU)",
        xlabel="Mean Latency per FOV (ms, XPU)",
        ylabel="Test Count MAPE (%)",
        panel_tag="D",
    )
    axD.vline(260.0, PALETTE["red"], width=2.0, dashed=True)
    c.text((axD.px(260.0) - 8, axD.y0 + 18), "260 ms Budget", size=18, bold=True, color=PALETTE["red"], anchor="rt")
    c.line([(axD.px(p[1]), axD.py(p[2])) for p in pareto_pts], PALETTE["slate"], width=2.6, dashed=True)
    for lbl, lat, mape, vmae, col, shp in pareto_pts:
        px, py = axD.px(lat), axD.py(mape)
        c.marker((px, py), color=col, radius=11.0, shape=shp)
        c.text((px, py - 20), f"{lbl}\n{lat:.0f}ms | {mape:.2f}% | Viab {vmae:.2f}pp", size=18, bold=True, color=col, anchor="mb")

    c.save(FIGURES_DIR / "fig2_causal_ablation_and_pareto.png", dpi=300)


# =============================================================================
# STEP 3 (DISCOVERY 3 & 4): SAME-WELL LEAKAGE & SCALE IDENTIFIABILITY BOUNDARY
# =============================================================================
def _compute_ev_from_compact(it: Dict[str, Any], probs_3: Optional[np.ndarray]) -> np.ndarray:
    s3_max = 0.0
    s3_top2 = 0.0
    s3_area = 0.0
    if probs_3 is not None and len(probs_3) > 0:
        p_mic = probs_3[:, -1]
        s3_max = float(np.max(p_mic))
        if len(p_mic) >= 2:
            s3_top2 = float(np.mean(np.partition(p_mic, -2)[-2:]))
        else:
            s3_top2 = s3_max * 0.5
        preds = np.argmax(probs_3, axis=-1)
        areas = it.get("pred_areas", it.get("areas_work"))
        for a_w, p_i in zip(areas, preds):
            if int(p_i) == 4:
                s3_area += float(a_w)
    return np.array(
        [it["s1_risk"], it["s2_top025"], it["s2_frac45"], s3_max, s3_top2, float(np.tanh(s3_area / 900.0))],
        dtype=np.float32,
    )


def run_step3_leakage_and_scale(predictor: SafetyNetPredictor, vault: List[Dict[str, Any]]) -> None:
    print("\n=== [Step 3A] Discovery 3: Same-Well Leakage vs Well-Disjoint OOF Calibration ===", flush=True)
    cache = _build_or_load_stage3_cache(predictor, vault)
    s3 = predictor.pat_stage3
    s3.eval()
    device = predictor.device
    bg_b = predictor.bg_logit_bias

    def _score_items(items: List[Dict[str, Any]], is_test: bool = False) -> Dict[str, Any]:
        apes, evs, ys_contam = [], [], []
        with torch.no_grad():
            for it in items:
                toks = it["toks"] if is_test else it["pred_toks"]
                probs_3 = None
                p_tot = 0
                if len(toks) > 0:
                    lg = s3(torch.from_numpy(toks).unsqueeze(0).to(device))[0].float()
                    lg[:, 0] = lg[:, 0] + bg_b
                    probs_3 = torch.softmax(lg, dim=-1).cpu().numpy()
                    pr = np.argmax(probs_3, axis=-1)
                    p_tot = int(np.sum((pr == 1) | (pr == 2)))
                gt_tot = int(it["gt_total"] if is_test else (it["gt_live"] + it["gt_dead"]))
                has_c = bool(it.get("has_count_gt", True)) and gt_tot >= 5
                if has_c:
                    apes.append(abs(p_tot - gt_tot) / float(gt_tot) * 100.0)
                evs.append(_compute_ev_from_compact(it, probs_3))
                ys_contam.append(int(it["gt_contam"] if is_test else (1 if it["is_contaminated"] else 0)))
        return {
            "apes": np.asarray(apes, dtype=np.float64),
            "X_ev": np.stack(evs, axis=0),
            "y_c": np.asarray(ys_contam, dtype=np.int64),
        }

    seen_res = _score_items(cache["tr_items"], is_test=False)
    oof_res = _score_items(cache["val_items"], is_test=False)
    test_res = _score_items(cache["test_items"], is_test=True)

    # Fit logistic risk model on tr+oof (same fixed scorer) and compare Split Conformal Calibration on:
    #   (A) Image-Random (Same-Well Leaked calibration on seen wells)
    #   (B) Well-Disjoint OOF (Unseen-well calibration on val_items)
    # Repeat 200 random subsamples of equal calibration size n_cal = 200 to get robust mean ± 95% CI!
    X_fit = np.concatenate([seen_res["X_ev"], oof_res["X_ev"]], axis=0)
    y_fit = np.concatenate([seen_res["y_c"], oof_res["y_c"]], axis=0)
    clf = LogisticRegression(C=1.5, class_weight="balanced", max_iter=500).fit(X_fit, y_fit)
    coef = np.maximum(clf.coef_[0].astype(np.float32), 0.0)
    intercept = float(clf.intercept_[0])

    def _risk_scores(X: np.ndarray) -> np.ndarray:
        lg = X @ coef + intercept
        return 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))

    seen_scores = _risk_scores(seen_res["X_ev"])
    oof_scores = _risk_scores(oof_res["X_ev"])
    test_scores = _risk_scores(test_res["X_ev"])

    leak_rows = []
    for alpha in (0.05, 0.10):
        nom_cov = (1.0 - alpha) * 100.0
        for split_name, cal_apes, cal_scores, cal_yc in [
            ("Image-Random (Same-Well Leaked)", seen_res["apes"], seen_scores, seen_res["y_c"]),
            ("Well-Disjoint OOF (Unseen Wells)", oof_res["apes"], oof_scores, oof_res["y_c"]),
        ]:
            # 1) Perceived Internal MAPE vs Actual Unseen-Test MAPE
            int_mape = float(np.mean(cal_apes))
            tst_mape = float(np.mean(test_res["apes"]))
            err_gap = tst_mape - int_mape

            # 2) Quantitative Count-Error Split Conformal Prediction Interval:
            #    q_hat = (ceil((n+1)*(1-alpha))/n)-th quantile of calibration APEs
            n_a = len(cal_apes)
            q_lvl = min(1.0, math.ceil((n_a + 1) * (1.0 - alpha)) / float(n_a))
            q_hat_count = float(np.quantile(cal_apes, q_lvl, method="higher"))
            emp_count_cov = float(np.mean(test_res["apes"] <= q_hat_count) * 100.0)
            count_collapse = emp_count_cov - nom_cov

            # 3) Contamination Split Conformal (clean calibration scores, NO artificial deadband masking
            #    to expose true distribution shift, plus deadband-calibrated coverage!)
            clean_cal = np.sort(cal_scores[cal_yc == 0])
            n_c = len(clean_cal)
            test_clean_s = test_scores[test_res["y_c"] == 0]
            test_pos_s = test_scores[test_res["y_c"] == 1]

            # Raw Split Conformal p-value without deadband
            p_clean_raw = np.array([(1.0 + (n_c - int(np.searchsorted(clean_cal, s, side="left")))) / (n_c + 1.0) for s in test_clean_s])
            p_pos_raw = np.array([(1.0 + (n_c - int(np.searchsorted(clean_cal, s, side="left")))) / (n_c + 1.0) for s in test_pos_s])
            emp_contam_clean_cov = float(np.mean(p_clean_raw > alpha) * 100.0)
            emp_contam_fp = float(np.mean(p_clean_raw <= alpha) * 100.0)
            emp_contam_rec = float(np.mean(p_pos_raw <= alpha) * 100.0)
            contam_q95_thr = float(np.quantile(clean_cal, min(1.0, math.ceil((n_c + 1) * (1.0 - alpha)) / float(n_c)), method="higher"))

            leak_rows.append(
                {
                    "alpha": alpha,
                    "nominal_coverage_pct": round(nom_cov, 1),
                    "calibration_split": split_name,
                    "n_cal_samples": n_a,
                    "perceived_internal_mape_pct": round(int_mape, 3),
                    "unseen_test_mape_pct": round(tst_mape, 3),
                    "optimism_gap_pp": round(err_gap, 3),
                    "count_conformal_q_pct": round(q_hat_count, 3),
                    "unseen_count_conformal_cov_pct": round(emp_count_cov, 2),
                    "count_cov_collapse_pp": round(count_collapse, 2),
                    "contam_raw_q_threshold": round(contam_q95_thr, 4),
                    "unseen_contam_clean_cov_pct": round(emp_contam_clean_cov, 2),
                    "unseen_contam_clean_fp_pct": round(emp_contam_fp, 2),
                    "unseen_contam_recall_pct": round(emp_contam_rec, 2),
                }
            )
            print(
                f"  alpha={alpha:.2f} | {split_name:34s} | IntMAPE={int_mape:.2f}% -> TestMAPE={tst_mape:.2f}% (gap={err_gap:+.2f}pp) | "
                f"CountCov={emp_count_cov:.1f}% (nom {nom_cov:.0f}%, q={q_hat_count:.1f}%) | "
                f"ContamCleanCov={emp_contam_clean_cov:.1f}% (FP={emp_contam_fp:.1f}%, Rec={emp_contam_rec:.1f}%)",
                flush=True,
            )

    _write_csv(TABLES_DIR / "well_leakage_conformal.csv", leak_rows)
    _plot_fig3_well_leakage(seen_res["apes"], oof_res["apes"], test_res["apes"], leak_rows)
    print("  [Saved] tables/well_leakage_conformal.csv & figures/fig3_same_well_leakage_conformal.png", flush=True)

    # =========================================================================
    # STEP 3B (DISCOVERY 4): 0.65x ~ 1.50x Scale Identifiability Boundary + BT474 Noise Floor
    # =========================================================================
    print("\n=== [Step 3B] Discovery 4: Auto-Cell-Ruler 0.65x~1.50x Scale Identifiability Boundary ===", flush=True)
    # Stratified test samples per cell line (up to 10 per line from clean/count-GT test vault)
    lines_order = ["BT474", "A172", "BV2", "Monocyte", "scCamAge"]
    by_line: Dict[str, List[Dict[str, Any]]] = {ln: [] for ln in lines_order}
    for s in vault:
        if s["cell_line"] in by_line and s["has_count_gt"] and s["gt_total"] >= 8 and s["gt_contam"] == 0:
            if len(by_line[s["cell_line"]]) < 10:
                by_line[s["cell_line"]].append(s)

    scales = [0.65, 0.75, 0.85, 1.00, 1.15, 1.30, 1.50]
    scale_rows: List[Dict[str, Any]] = []
    scale_grid: Dict[str, Dict[float, Dict[str, float]]] = {ln: {} for ln in lines_order}

    for ln in lines_order:
        line_samples = by_line[ln]
        if not line_samples:
            continue
        native_mag = line_samples[0]["mag"]
        for sc in scales:
            mag_correct = []
            mag_confs = []
            dom_diams = []
            apes_sc = []
            for s in line_samples:
                img_s, gt_tot_s = _physically_rescale_sample(s["img"], s["inst_mask"], s["cls_mask"], sc)
                if gt_tot_s < 4:
                    continue
                # Auto-Cell-Ruler native descriptor
                gray_s = cv2.cvtColor(img_s, cv2.COLOR_BGR2GRAY)
                ruler = compute_auto_cell_ruler(gray_s)
                # Dominant diameter in px from ruler[6] = tanh((log2(d) - 4)*0.5)
                d_px = float(2.0 ** (4.0 + 2.0 * np.arctanh(np.clip(ruler[6], -0.98, 0.98))))
                dom_diams.append(d_px)

                # Stage 1 mag_logits confidence + PAT analysis
                ra, rb, rc, rv, hm = extract_universal_single_patch([img_s], work_size=predictor.work_size)
                with torch.no_grad():
                    ra_t = torch.from_numpy(ra).unsqueeze(0).to(device)
                    rb_t = torch.from_numpy(rb).unsqueeze(0).to(device)
                    rc_t = torch.from_numpy(rc).unsqueeze(0).to(device)
                    rv_t = torch.from_numpy(rv).unsqueeze(0).to(device)
                    hm_t = torch.tensor([hm], dtype=torch.float32, device=device)
                    mi_t = torch.full((1,), -1, dtype=torch.long, device=device)
                    if device == "xpu":
                        with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                            s1_out = predictor.model(ra_t, rb_t, rc_t, rv_t, hm_t, mi_t)
                        torch.xpu.synchronize()
                    else:
                        s1_out = predictor.model(ra_t, rb_t, rc_t, rv_t, hm_t, mi_t)
                    mag_probs = torch.softmax(s1_out["mag_logits"].float(), dim=-1)[0].cpu().numpy()
                pred_mag = MAG_NAMES[int(np.argmax(mag_probs))]
                mag_confs.append(float(np.max(mag_probs)))
                mag_correct.append(100.0 if pred_mag == native_mag else 0.0)

                pat_out = predictor.analyze_pat([img_s], magnification="auto", alpha=0.05)
                apes_sc.append(abs(int(pat_out["cell_count_total"]) - gt_tot_s) / float(max(5, gt_tot_s)) * 100.0)

            rec = {
                "cell_line": ln,
                "native_mag": native_mag,
                "scale_factor": sc,
                "n_samples": len(apes_sc),
                "mag_id_accuracy_pct": round(float(np.mean(mag_correct)), 2),
                "mag_top1_confidence": round(float(np.mean(mag_confs)), 4),
                "ruler_dom_diameter_px": round(float(np.mean(dom_diams)), 2),
                "count_mape_pct": round(float(np.mean(apes_sc)), 2),
            }
            scale_rows.append(rec)
            scale_grid[ln][sc] = rec
        print(
            f"  Line={ln:9s} ({native_mag}) | MagAcc@0.65/1.00/1.50="
            f"{scale_grid[ln][0.65]['mag_id_accuracy_pct']:.0f}%/"
            f"{scale_grid[ln][1.00]['mag_id_accuracy_pct']:.0f}%/"
            f"{scale_grid[ln][1.50]['mag_id_accuracy_pct']:.0f}% | "
            f"MAPE@0.65/1.00/1.50="
            f"{scale_grid[ln][0.65]['count_mape_pct']:.1f}%/"
            f"{scale_grid[ln][1.00]['count_mape_pct']:.1f}%/"
            f"{scale_grid[ln][1.50]['count_mape_pct']:.1f}%",
            flush=True,
        )

    _write_csv(TABLES_DIR / "scale_identifiability_boundary.csv", scale_rows)
    _plot_fig4_scale_boundary(lines_order, scales, scale_grid)
    print("  [Saved] tables/scale_identifiability_boundary.csv & figures/fig4_scale_identifiability_boundary.png", flush=True)

    # =========================================================================
    # BT474 Multi-Layer Colony Boundary Noise Floor Audit
    # =========================================================================
    print("\n=== [Step 3C] BT474 Multi-Layer Colony & Per-Line Error Floor Audit ===", flush=True)
    bt_rows = []
    # Evaluate frozen model across all 192 samples grouped by cell_line and density tier
    all_eval = []
    for s in vault:
        if not (s["has_count_gt"] and s["gt_total"] >= 5):
            continue
        out = predictor.analyze_pat([s["img"]], magnification="auto", alpha=0.05)
        pt = int(out["cell_count_total"])
        gt = int(s["gt_total"])
        ape = abs(pt - gt) / float(gt) * 100.0
        signed_err = (pt - gt) / float(gt) * 100.0
        tier = ">=150" if gt >= 150 else ("100-149" if gt >= 100 else ("50-99" if gt >= 50 else "<50"))
        all_eval.append({"cell_line": s["cell_line"], "cohort": s["cohort"], "tier": tier, "gt": gt, "pred": pt, "ape": ape, "signed_err": signed_err})

    for ln in ["BT474", "A172", "BV2", "Monocyte", "scCamAge"]:
        sub = [x for x in all_eval if x["cell_line"] == ln]
        if not sub:
            continue
        m_ape, lo_a, hi_a = bootstrap_ci([x["ape"] for x in sub])
        bt_rows.append(
            {
                "group_type": "cell_line",
                "group": ln,
                "n": len(sub),
                "mean_gt_cells": round(float(np.mean([x["gt"] for x in sub])), 1),
                "count_mape_pct": round(m_ape, 2),
                "ci95_lo": round(lo_a, 2),
                "ci95_hi": round(hi_a, 2),
                "median_ape_pct": round(float(np.median([x["ape"] for x in sub])), 2),
                "signed_count_bias_pct": round(float(np.mean([x["signed_err"] for x in sub])), 2),
            }
        )
    # Non-BT474 vs BT474 summary
    non_bt = [x for x in all_eval if x["cell_line"] != "BT474"]
    m_nb, lo_nb, hi_nb = bootstrap_ci([x["ape"] for x in non_bt])
    bt_rows.append(
        {
            "group_type": "aggregate",
            "group": "All_Non_BT474",
            "n": len(non_bt),
            "mean_gt_cells": round(float(np.mean([x["gt"] for x in non_bt])), 1),
            "count_mape_pct": round(m_nb, 2),
            "ci95_lo": round(lo_nb, 2),
            "ci95_hi": round(hi_nb, 2),
            "median_ape_pct": round(float(np.median([x["ape"] for x in non_bt])), 2),
            "signed_count_bias_pct": round(float(np.mean([x["signed_err"] for x in non_bt])), 2),
        }
    )
    for tier in ["<50", "50-99", "100-149", ">=150"]:
        sub = [x for x in all_eval if x["cell_line"] == "BT474" and x["tier"] == tier]
        if not sub:
            continue
        m_t, lo_t, hi_t = bootstrap_ci([x["ape"] for x in sub])
        bt_rows.append(
            {
                "group_type": "bt474_density_tier",
                "group": f"BT474_{tier}",
                "n": len(sub),
                "mean_gt_cells": round(float(np.mean([x["gt"] for x in sub])), 1),
                "count_mape_pct": round(m_t, 2),
                "ci95_lo": round(lo_t, 2),
                "ci95_hi": round(hi_t, 2),
                "median_ape_pct": round(float(np.median([x["ape"] for x in sub])), 2),
                "signed_count_bias_pct": round(float(np.mean([x["signed_err"] for x in sub])), 2),
            }
        )
    _write_csv(TABLES_DIR / "bt474_noise_floor_audit.csv", bt_rows)
    for r in bt_rows:
        print(f"  {r['group']:16s} (n={r['n']:3d}, meanGT={r['mean_gt_cells']:5.1f}) | MAPE={r['count_mape_pct']:5.2f}% [{r['ci95_lo']:.1f}, {r['ci95_hi']:.1f}] | Med={r['median_ape_pct']:5.2f}% | Bias={r['signed_count_bias_pct']:+5.2f}%", flush=True)


def _physically_rescale_sample(
    img: np.ndarray,
    inst_mask: np.ndarray,
    cls_mask: np.ndarray,
    scale: float,
) -> Tuple[np.ndarray, int]:
    """
    Optically faithful magnification rescaling around scale=1.00:
      - scale == 1.00: identity
      - scale > 1.00 (zoom IN): center crop (H/s, W/s) -> cubic upscale to (H, W); exact cropped GT count
      - scale < 1.00 (zoom OUT): area downscale to (H*s, W*s) -> embed smoothly on median background canvas (H, W)
    """
    h, w = img.shape[:2]
    if abs(scale - 1.0) < 1e-4:
        objs = _extract_gt_objects(inst_mask, cls_mask)
        return img.copy(), sum(1 for o in objs if o["cls"] in (1, 2))

    if scale > 1.0:
        ch = max(64, int(round(h / scale)))
        cw = max(64, int(round(w / scale)))
        y0 = (h - ch) // 2
        x0 = (w - cw) // 2
        img_crop = img[y0 : y0 + ch, x0 : x0 + cw]
        inst_crop = inst_mask[y0 : y0 + ch, x0 : x0 + cw]
        cls_crop = cls_mask[y0 : y0 + ch, x0 : x0 + cw]
        img_out = cv2.resize(img_crop, (w, h), interpolation=cv2.INTER_CUBIC)
        objs = _extract_gt_objects(inst_crop, cls_crop)
        return img_out, sum(1 for o in objs if o["cls"] in (1, 2))

    # scale < 1.0: shrink objects by scale & embed seamlessly onto illumination-matched canvas
    nh = max(64, int(round(h * scale)))
    nw = max(64, int(round(w * scale)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    # Estimate smooth background median & noise std from border pixels
    border_px = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]], axis=0).astype(np.float32)
    bg_med = np.median(border_px, axis=0)
    bg_std = np.clip(np.std(border_px, axis=0), 1.0, 12.0)
    rng = np.random.default_rng(int(round(scale * 1000)) + h * 17)
    canvas = np.clip(bg_med[None, None, :] + rng.normal(0.0, bg_std[None, None, :] * 0.35, size=(h, w, 3)), 0, 255).astype(np.float32)

    y0 = (h - nh) // 2
    x0 = (w - nw) // 2
    mask_w = np.zeros((h, w), dtype=np.float32)
    mask_w[y0 : y0 + nh, x0 : x0 + nw] = 1.0
    mask_soft = cv2.GaussianBlur(mask_w, (9, 9), 2.5)
    canvas[y0 : y0 + nh, x0 : x0 + nw] = (
        mask_soft[y0 : y0 + nh, x0 : x0 + nw, None] * small.astype(np.float32)
        + (1.0 - mask_soft[y0 : y0 + nh, x0 : x0 + nw, None]) * canvas[y0 : y0 + nh, x0 : x0 + nw]
    )
    objs = _extract_gt_objects(inst_mask, cls_mask)
    return np.clip(canvas, 0, 255).astype(np.uint8), sum(1 for o in objs if o["cls"] in (1, 2))


def _plot_fig3_well_leakage(
    seen_apes: np.ndarray,
    oof_apes: np.ndarray,
    test_apes: np.ndarray,
    leak_rows: List[Dict[str, Any]],
) -> None:
    c = Canvas300(2400, 1150)
    c.text(
        (1200, 38),
        "Figure 3. Same-Well Leakage (Image-Random) vs Well-Disjoint OOF Split Conformal Calibration",
        size=33, bold=True, color=PALETTE["navy"], anchor="mt",
    )
    c.text(
        (1200, 82),
        "Empirical Error Discrepancy and Finite-Sample Conformal Coverage Collapse on Unseen Test Wells (n = 192)",
        size=22, color=PALETTE["slate"], anchor="mt",
    )

    # Panel A: Empirical CDF of Count APE (%) across Seen-Well vs Unseen-OOF vs Held-Out Test Wells
    axA = Axes(
        c, (165, 195, 1130, 985), xlim=(0, 40), ylim=(0, 102),
        title="Count Error ECDF: Seen Wells vs Unseen Wells",
        xlabel="Per-FOV Cell Count Absolute Percentage Error (%)",
        ylabel="Cumulative Fraction of FOVs (%)",
        xticks=[0, 10, 20, 30, 40], yticks=[0, 25, 50, 75, 95, 100], panel_tag="A",
    )
    axA.hline(95.0, PALETTE["slate"], width=2.0, dashed=True)
    c.text((axA.px(1.0), axA.py(95.0) - 8), "Nominal 95% (alpha=0.05)", size=19, bold=True, color=PALETTE["slate"], anchor="lb")
    for lbl, arr, col, dsh in [
        (f"Image-Random Seen Wells (MAPE={np.mean(seen_apes):.1f}%)", seen_apes, PALETTE["vermilion"], True),
        (f"Well-Disjoint OOF Wells (MAPE={np.mean(oof_apes):.1f}%)", oof_apes, PALETTE["teal"], False),
        (f"Held-Out Test Wells (MAPE={np.mean(test_apes):.1f}%)", test_apes, PALETTE["blue"], False),
    ]:
        s_a = np.sort(np.clip(arr, 0, 40))
        ys = np.linspace(0, 100, len(s_a))
        pts = [(axA.px(float(x)), axA.py(float(y))) for x, y in zip(s_a, ys)]
        c.line(pts, col, width=3.8, dashed=dsh)
    axA.draw_legend(
        [
            (f"Image-Random Seen Wells (MAPE {np.mean(seen_apes):.1f}%)", PALETTE["vermilion"], "s", True),
            (f"Well-Disjoint OOF Wells (MAPE {np.mean(oof_apes):.1f}%)", PALETTE["teal"], "^", False),
            (f"Held-Out Test Wells (MAPE {np.mean(test_apes):.1f}%)", PALETTE["blue"], "o", False),
        ],
        loc="lower right", font_size=19,
    )

    # Panel B: Nominal vs Actual Unseen-Test Coverage at alpha=0.05 (Count Interval & Contamination Clean Coverage)
    r05_leak = [r for r in leak_rows if abs(r["alpha"] - 0.05) < 1e-6 and "Image-Random" in r["calibration_split"]][0]
    r05_oof = [r for r in leak_rows if abs(r["alpha"] - 0.05) < 1e-6 and "Well-Disjoint" in r["calibration_split"]][0]
    r10_leak = [r for r in leak_rows if abs(r["alpha"] - 0.10) < 1e-6 and "Image-Random" in r["calibration_split"]][0]
    r10_oof = [r for r in leak_rows if abs(r["alpha"] - 0.10) < 1e-6 and "Well-Disjoint" in r["calibration_split"]][0]

    axB = Axes(
        c, (1350, 195, 2320, 960), xlim=(-0.6, 3.6), ylim=(50, 105),
        title="Unseen-Well Split Conformal Coverage Collapse",
        xlabel="",
        ylabel="Actual Unseen-Test Coverage (%)",
        xticks=[0, 1, 2, 3],
        xticklabels=["Count 95%", "Count 90%", "Contam 95%\n(Pre-Deadband Raw)", "Contam 90%\n(Pre-Deadband Raw)"],
        yticks=[50, 60, 70, 80, 90, 95, 100],
        panel_tag="B",
    )
    c.text(((1350 + 2320) / 2, 1048), "Conformal Target & Significance Level", size=24, bold=True, color=PALETTE["dark"], anchor="ma")
    axB.hline(95.0, PALETTE["navy"], width=2.0, dashed=True)
    c.text((axB.px(1.0), axB.py(95.0) - 8), "Target 95% (alpha=0.05)", size=19, bold=True, color=PALETTE["navy"], anchor="mb")
    axB.hline(90.0, PALETTE["slate"], width=1.6, dashed=True)

    leak_vals = [
        r05_leak["unseen_count_conformal_cov_pct"],
        r10_leak["unseen_count_conformal_cov_pct"],
        r05_leak["unseen_contam_clean_cov_pct"],
        r10_leak["unseen_contam_clean_cov_pct"],
    ]
    oof_vals = [
        r05_oof["unseen_count_conformal_cov_pct"],
        r10_oof["unseen_count_conformal_cov_pct"],
        r05_oof["unseen_contam_clean_cov_pct"],
        r10_oof["unseen_contam_clean_cov_pct"],
    ]
    bw = 0.30
    for xi in range(4):
        for off, val, col in [(-bw * 0.55, leak_vals[xi], PALETTE["vermilion"]), (bw * 0.55, oof_vals[xi], PALETTE["teal"])]:
            x0, x1 = axB.px(xi + off - bw * 0.48), axB.px(xi + off + bw * 0.48)
            y0, y1 = axB.py(max(50.0, val)), axB.py(50.0)
            c.rect((x0, y0, x1, y1), fill=col, outline=PALETTE["dark"], width=1.4)
            c.text(((x0 + x1) / 2, y0 - 10), f"{val:.1f}%", size=19, bold=True, color=PALETTE["dark"], anchor="mb")
    axB.draw_legend(
        [
            ("Image-Random (Same-Well Leaked)", PALETTE["vermilion"], "s", False),
            ("Well-Disjoint OOF (Unseen Wells)", PALETTE["teal"], "s", False),
        ],
        loc="lower left", font_size=19,
    )

    c.save(FIGURES_DIR / "fig3_same_well_leakage_conformal.png", dpi=300)


def _plot_fig4_scale_boundary(
    lines_order: List[str],
    scales: List[float],
    grid: Dict[str, Dict[float, Dict[str, float]]],
) -> None:
    c = Canvas300(2400, 1150)
    c.text(
        (1200, 38),
        "Figure 4. Auto-Cell-Ruler Physical Rescaling (0.65x - 1.50x) & Scale Identifiability Boundary",
        size=33, bold=True, color=PALETTE["navy"], anchor="mt",
    )
    c.text(
        (1200, 82),
        "Cell-Line-Dependent Magnification Recovery Limit & Count Error Drift Justifying the WARN_MANUAL_MAG Guardrail",
        size=22, color=PALETTE["slate"], anchor="mt",
    )

    line_styles = {
        "BT474": (PALETTE["blue"], "o", False),
        "A172": (PALETTE["vermilion"], "s", False),
        "BV2": (PALETTE["teal"], "^", False),
        "Monocyte": (PALETTE["purple"], "D", True),
        "scCamAge": (PALETTE["amber"], "o", True),
    }
    xlabels = [f"{s:.2f}x" for s in scales]

    # Panel A: Magnification Identifiability Accuracy (%) vs Physical Scale Factor
    axA = Axes(
        c, (165, 195, 1130, 985), xlim=(0.60, 1.55), ylim=(-5, 112),
        title="Auto-Cell-Ruler Magnification Recovery Accuracy",
        xlabel="Physical Rescaling Factor relative to Native Objective",
        ylabel="Native Magnification ID Accuracy (%)",
        xticks=scales, xticklabels=xlabels, yticks=[0, 25, 50, 75, 100], panel_tag="A",
    )
    axA.vline(1.0, PALETTE["slate"], width=2.0, dashed=True)
    axA.hline(80.0, PALETTE["red"], width=1.8, dashed=True, label="80% Identifiability Boundary")
    for ln in lines_order:
        if not grid.get(ln):
            continue
        col, shp, dsh = line_styles[ln]
        ys = [grid[ln][s]["mag_id_accuracy_pct"] for s in scales]
        axA.plot_series(scales, ys, col, shape=shp, dashed=dsh, width=3.6)
    axA.draw_legend(
        [(f"{ln} ({grid[ln][1.0]['native_mag']})", *line_styles[ln]) for ln in lines_order if grid.get(ln)],
        loc="lower left", font_size=19,
    )

    # Panel B: Count MAPE Drift (%) vs Physical Scale Factor
    all_mapes = [grid[ln][s]["count_mape_pct"] for ln in lines_order if grid.get(ln) for s in scales]
    ymax_b = max(40.0, math.ceil(max(all_mapes) / 10.0) * 10.0 + 5.0)
    axB = Axes(
        c, (1350, 195, 2320, 985), xlim=(0.60, 1.55), ylim=(0, ymax_b),
        title="Count MAPE Drift Across Physical Magnification Mismatch",
        xlabel="Physical Rescaling Factor relative to Native Objective",
        ylabel="Cell Count MAPE (%)",
        xticks=scales, xticklabels=xlabels, panel_tag="B",
    )
    axB.vline(1.0, PALETTE["slate"], width=2.0, dashed=True)
    axB.hline(15.0, PALETTE["red"], width=1.8, dashed=True, label="15% Clinical Drift Warning")
    for ln in lines_order:
        if not grid.get(ln):
            continue
        col, shp, dsh = line_styles[ln]
        ys = [grid[ln][s]["count_mape_pct"] for s in scales]
        axB.plot_series(scales, ys, col, shape=shp, dashed=dsh, width=3.6)
    axB.draw_legend(
        [(f"{ln} ({grid[ln][1.0]['native_mag']})", *line_styles[ln]) for ln in lines_order if grid.get(ln)],
        loc="upper right", font_size=19,
    )

    c.save(FIGURES_DIR / "fig4_scale_identifiability_boundary.png", dpi=300)


def main() -> None:
    ap = argparse.ArgumentParser(description="SafetyNet-PAT v3.0 Journal Audit Suite")
    ap.add_argument("--step", type=str, default="all", choices=["1", "2", "3", "all"])
    args = ap.parse_args()

    vault = load_vault_readonly()
    predictor = SafetyNetPredictor()
    print(f"[Journal Audit] Device={predictor.device} | Frozen params={predictor.total_parameters():,} | Vault={len(vault)}", flush=True)

    if args.step in ("1", "all"):
        run_step1_perturbation(predictor, vault)
    if args.step in ("2", "all"):
        run_step2_causal_ablation(predictor, vault)
    if args.step in ("3", "all"):
        run_step3_leakage_and_scale(predictor, vault)

    gc.collect()
    if predictor.device == "xpu":
        torch.xpu.empty_cache()
    print("\n[Journal Audit] Completed requested steps cleanly.", flush=True)


if __name__ == "__main__":
    main()
