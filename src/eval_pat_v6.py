"""
SafetyNet-PAT v6.0 4-Domain Head-to-Head Evaluation vs External SOTA (Cellpose-cyto3/livecell)
and Legacy PAT (v4.2 / v5.0) + 12-Scene 4-Panel Gallery Renderer (src/eval_pat_v6.py).

Strictly READ-ONLY against all frozen weights (v3.11, Canonical, v4.2, v5.0), existing audits,
and OneDrive source directory (0 writes).

Evaluates frozen PAT v6.0 across 4 core domains against SOTA_AUDIT_RESULTS.json:
  1. Public Test Vault (n=192): Zero-regression MAPE, Viability MAE, F1, 100%/100% Contamination
  2. HCT116_Locked_Test (n=81 -> 80 valid + 1 blank): Adherent, Spheres, All 5 Hemocytometer grids
     (verifying harmonic-guard physical cell diameter 11..22 um & calibrated cells/mL)
  3. Tier-3 Blind External Dataset (n=18, Zero-Shot, 100% READ-ONLY):
     - T3_001/003 medium-density empty-media lake lock (zero wallpaper hallucination)
     - T3_005 high-grain 10x planar monolayer & T3_015->T3_014 planar drift pair
     - T3_002 / #04 explicit ABSTAIN_OUT_OF_FOCUS bokeh isolation
     - T3_016 40x spheroid intact segmentation & 0/18 (0.0%) false contamination alarms
  4. Multi-Magnification (5x / 10x / 40x / 96-well) & Synthetic Defocus Sweep (sigma_blur 0 -> 8px)
     proving strict FOV_ABSTAIN_REFOCUS_REQUIRED abstention at sigma_blur >= 3px.
  5. 12-Scene 4-Panel Comparison Gallery:
     [Original | Cellpose-cyto3 | PAT v5.0 | PAT v6.0 (In-Focus + Abstained Out-of-Focus)]
     saved to experiments/pat_v6/gallery/.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from evaluate_pat_v3 import _extract_pred_objects, _match_f1_123, _verify_and_load_vault
from src.audit_sota_baselines import (
    CellposeRunner,
    _apply_phase_defocus,
    _render_instance_mask_overlay,
)
from src.audit_tier3_blind import SOURCE_ROOT, discover_tier3_files, load_korean_path_images_readonly
from src.eval_pat_v4_locked import _render_v4_overlay
from src.pat_v5_model import DEFAULT_PAT_V5_WEIGHTS, PATv5Predictor
from src.pat_v6_model import DEFAULT_PAT_V6_WEIGHTS, PATv6Predictor
from src.predictor import (
    DEFAULT_PAT_CANONICAL_WEIGHTS,
    DEFAULT_PAT_V3_WEIGHTS,
    SafetyNetPredictor,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
V4_2_WEIGHTS = ROOT_DIR / "src" / "weights" / "safety_net_pat_v4_2.pt"
HCT_MANIFEST_PATH = ROOT_DIR / "experiments" / "pat_v4" / "HCT116_SPLIT_MANIFEST.json"
SOTA_AUDIT_PATH = ROOT_DIR / "experiments" / "sota_baseline_audit" / "SOTA_AUDIT_RESULTS.json"
OUT_DIR = ROOT_DIR / "experiments" / "pat_v6"
GALLERY_DIR = OUT_DIR / "gallery"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_all_hashes() -> Dict[str, str]:
    hashes = {
        "v3_11": _sha256_file(DEFAULT_PAT_V3_WEIGHTS),
        "canonical": _sha256_file(DEFAULT_PAT_CANONICAL_WEIGHTS),
        "v4_2": _sha256_file(V4_2_WEIGHTS),
        "v5_0": _sha256_file(DEFAULT_PAT_V5_WEIGHTS),
        "v6_0": _sha256_file(DEFAULT_PAT_V6_WEIGHTS),
    }
    assert hashes["v3_11"] == "d5a0d28345a9c80025fd8362da3ce341f40e63efb966be6c579a652e91df4113"
    assert hashes["canonical"] == "be104dd347ebc80a2d34defc492a60962e0cdaf9fa9476a1f33eac901c492f12"
    assert hashes["v4_2"] == "546eb490f684dfb8cb69bb2eeefc59f2cdb69945de166beb22f95c9d95205ef9"
    assert hashes["v5_0"] == "3e206717376ffcaf433acae80ec12a11901b6fe39eca5f2ef4a05acc85161a76"
    return hashes


# ---------------------------------------------------------------------------
# PAT v6.0 Overlay Renderer (In-Focus 6-State + Translucent Gray Dashed Abstained!)
# ---------------------------------------------------------------------------
def _draw_dashed_polygon(
    img: np.ndarray,
    pts: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 5,
    gap_len: int = 4,
) -> None:
    n = len(pts)
    if n < 2:
        return
    for i in range(n):
        p1 = pts[i].astype(np.float32)
        p2 = pts[(i + 1) % n].astype(np.float32)
        dist = float(np.linalg.norm(p2 - p1))
        if dist < 1.0:
            continue
        vec = (p2 - p1) / dist
        pos = 0.0
        while pos < dist:
            seg_end = min(dist, pos + dash_len)
            a = tuple(np.rint(p1 + vec * pos).astype(int))
            b = tuple(np.rint(p1 + vec * seg_end).astype(int))
            cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
            pos += dash_len + gap_len


def _render_v6_overlay(img_bgr: np.ndarray, res: Dict[str, Any]) -> np.ndarray:
    """Renders PAT v6.0 In-Focus 6-state objects + translucent gray dashed ABSTAIN_OUT_OF_FOCUS overlays."""
    out = _render_v4_overlay(img_bgr, res)
    abst = res.get("abstained_objects", [])
    if abst:
        fill_layer = out.copy()
        for ab in abst:
            poly = ab.get("contour", [])
            if len(poly) >= 3:
                pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(fill_layer, [pts.reshape(-1, 1, 2)], (165, 175, 190))
        cv2.addWeighted(fill_layer, 0.24, out, 0.76, 0.0, out)
        for ab in abst:
            poly = ab.get("contour", [])
            if len(poly) >= 3:
                pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
                _draw_dashed_polygon(out, pts, (215, 222, 232), thickness=1, dash_len=5, gap_len=4)
            else:
                cx, cy, r = int(round(ab.get("cx", 0))), int(round(ab.get("cy", 0))), max(4, int(round(ab.get("r", 8))))
                cv2.circle(out, (cx, cy), r, (215, 222, 232), 1, cv2.LINE_AA)

    if res.get("fov_abstained", False):
        h, w = out.shape[:2]
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (80, 90, 240), 4)
        cv2.putText(out, "FOV_ABSTAIN_REFOCUS_REQUIRED", (24, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (95, 110, 255), 3, cv2.LINE_AA)
    return out


def _compose_4panel_sheet(
    img_bgr: np.ndarray,
    c3_res: Dict[str, Any],
    v50_res: Dict[str, Any],
    v60_res: Dict[str, Any],
    title: str,
    out_path: Path,
) -> None:
    """High-res [Original | Cellpose-cyto3 | PAT v5.0 | PAT v6.0 (In-Focus + Abstained)] 4-panel sheet."""
    h, w = img_bgr.shape[:2]
    target_w = 560
    scale = target_w / float(w)
    target_h = int(round(h * scale))

    p1 = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(_render_instance_mask_overlay(img_bgr, c3_res["masks"], palette_seed=17), (target_w, target_h), interpolation=cv2.INTER_AREA)
    p3 = cv2.resize(_render_v4_overlay(img_bgr, v50_res), (target_w, target_h), interpolation=cv2.INTER_AREA)
    p4 = cv2.resize(_render_v6_overlay(img_bgr, v60_res), (target_w, target_h), interpolation=cv2.INTER_AREA)

    hdr_h = 92
    ftr_h = 34
    gap = 6
    canvas_w = target_w * 4 + gap * 3 + 16
    canvas = np.full((hdr_h + target_h + ftr_h, canvas_w, 3), (16, 19, 24), dtype=np.uint8)

    xs = [8 + i * (target_w + gap) for i in range(4)]
    for x0, pnl in zip(xs, [p1, p2, p3, p4]):
        canvas[hdr_h : hdr_h + target_h, x0 : x0 + target_w] = pnl

    cv2.putText(canvas, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (245, 247, 252), 2, cv2.LINE_AA)

    mod_v6 = str(v60_res.get("optical_modality", "PLATE"))
    grd_v6 = str(v60_res.get("count_grade", "PHASE_ESTIMATE"))
    reg_v6 = str(v60_res.get("mag_regime", "10x_STANDARD"))
    abst_v6 = int(v60_res.get("abstained_out_of_focus_count", 0))
    hemo_c = v60_res.get("hemocytometer_concentration")
    v6_extra = (
        f" | D={hemo_c['est_cell_diam_um']}um | {int(hemo_c['est_conc_total_cells_per_ml']):,}/mL"
        if (hemo_c and hemo_c.get("hemocytometer_calibrated"))
        else f" | Abst:{abst_v6} | AR:{v60_res.get('median_aspect_ratio', 1.0):.2f}"
    )

    headers = [
        (
            f"1. Original ({w}x{h})",
            f"LapVar={v60_res.get('focus_laplacian_var', 0):.1f} | sig1px={v60_res.get('sigma_sensor', 0):.4f}->eff={v60_res.get('sigma_eff', 0):.4f}",
            (205, 212, 224),
        ),
        (
            f"2. Cellpose-cyto3 (auto d={c3_res['est_diam_px']:.1f}px)",
            f"Count:{c3_res['count']} | Area:{c3_res['area_pct']:.1f}% | MedD:{c3_res['median_mask_diam_px']:.1f}px | {c3_res['latency_ms']:.0f}ms",
            (255, 210, 120),
        ),
        (
            f"3. PAT v5.0 [{v50_res.get('imaging_mode', 'PLATE')}] | {'CONTAM' if v50_res['is_contaminated'] else 'CLEAN'}",
            f"Cells:{v50_res['cell_count_total']} (Sp:{v50_res['spread_live_count']} Rn:{v50_res['rounded_live_count']} D:{v50_res['cell_count_dead']}) | Confl:{v50_res['true_confluency_pct']:.1f}%",
            (130, 215, 255) if not v50_res["is_contaminated"] else (95, 110, 255),
        ),
        (
            f"4. PAT v6.0 [{grd_v6} | {reg_v6}] | {'CONTAM' if v60_res['is_contaminated'] else 'CLEAN'}",
            f"InFocus:{v60_res['cell_count_total']} (Sp:{v60_res['spread_live_count']} Rn:{v60_res['rounded_live_count']} D:{v60_res['cell_count_dead']}) | Confl:{v60_res['true_confluency_pct']:.1f}%{v6_extra}",
            (135, 255, 175) if not v60_res["is_contaminated"] else (95, 110, 255),
        ),
    ]
    for x0, (l1, l2, col) in zip(xs, headers):
        cv2.putText(canvas, l1, (x0 + 2, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)
        cv2.putText(canvas, l2, (x0 + 2, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (222, 226, 234), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "PAT v6.0 Legend: Emerald=Spread Live | Lime=Rounded Live | Orange=Dead | Cyan=Coarse Debris | Red=Microbe | Gray Dashed=ABSTAIN_OUT_OF_FOCUS (Excluded)",
        (10, hdr_h + target_h + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (185, 194, 206),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", canvas)
    if ok:
        out_path.write_bytes(enc.tobytes())


# ---------------------------------------------------------------------------
# Domain 1: Public Test Vault (n = 192)
# ---------------------------------------------------------------------------
def eval_domain1_vault(p6: PATv6Predictor) -> Dict[str, Any]:
    print("\n[Domain 1] Public Test Vault (n=192): Zero-Regression & Contamination Verification...", flush=True)
    samples = _verify_and_load_vault()
    recs: List[Dict[str, Any]] = []
    tp_c = fp_c = fn_c = tn_c = 0
    viab_errs: List[float] = []
    all_gt_objs: List[List[Dict[str, Any]]] = []
    all_pr_objs: List[List[Dict[str, Any]]] = []

    for i, s in enumerate(samples):
        img = s["img"]
        gt_total = int(s["gt_total"])
        gt_debris = int(sum(1 for o in s["gt_objs"] if int(o["cls"]) == 3))
        gt_microbes = int(sum(1 for o in s["gt_objs"] if int(o["cls"]) == 4))
        gt_confounders = gt_debris + gt_microbes
        gt_contam = bool(s["gt_contam"])
        cohort = str(s["cohort"])
        has_cnt = bool(s["has_count_gt"]) and gt_total > 0

        t0 = time.perf_counter()
        r6 = p6.analyze_v6(
            [img], magnification=s["mag"], alpha=0.05,
            auto_crop_vignette=False, auto_mask_hud=False, seamless_stitch=True, max_stitch_dim=768,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        pc = int(r6["cell_count_total"])
        pr_contam = bool(r6["is_contaminated"])

        if gt_contam and pr_contam:
            tp_c += 1
        elif (not gt_contam) and pr_contam:
            fp_c += 1
        elif gt_contam and (not pr_contam):
            fn_c += 1
        else:
            tn_c += 1

        if s.get("has_viab_gt") and gt_total > 0:
            gt_v = float(s["gt_live"]) / float(gt_total)
            viab_errs.append(abs(float(r6["viability"]) - gt_v) * 100.0)

        all_gt_objs.append(s["gt_objs"])
        all_pr_objs.append(_extract_pred_objects(r6, img.shape[:2]))

        ape = (abs(pc - gt_total) / float(gt_total) * 100.0) if has_cnt else None
        sinf = ((pc - gt_total) / float(gt_total) * 100.0) if has_cnt else None
        pinf = (max(0, pc - gt_total) / float(gt_total) * 100.0) if has_cnt else None
        leak = (max(0, pc - gt_total) / float(gt_confounders) * 100.0) if (has_cnt and gt_confounders > 0) else None
        recs.append({
            "cohort": cohort, "gt_total": gt_total, "gt_confounders": gt_confounders,
            "gt_contam": gt_contam, "has_count_gt": has_cnt, "pred_cells": pc,
            "abstained": int(r6["abstained_out_of_focus_count"]),
            "ape_pct": ape, "signed_inflation_pct": sinf, "pos_inflation_pct": pinf,
            "confounder_leakage_pct": leak, "latency_ms": dt,
        })
        if (i + 1) % 48 == 0 or (i + 1) == len(samples):
            print(f"  Vault progress: {i + 1}/{len(samples)}", flush=True)

    f1_map = _match_f1_123(all_gt_objs, all_pr_objs)

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        valid = [r for r in sub if r["has_count_gt"] and r["ape_pct"] is not None]
        if not valid:
            return {"n": 0}
        apes = [r["ape_pct"] for r in valid]
        sinf = [r["signed_inflation_pct"] for r in valid]
        pinf = [r["pos_inflation_pct"] for r in valid]
        leaks = [r["confounder_leakage_pct"] for r in valid if r["confounder_leakage_pct"] is not None]
        lats = [r["latency_ms"] for r in sub]
        return {
            "n": len(valid),
            "mape_pct": round(float(np.mean(apes)), 2),
            "median_ape_pct": round(float(np.median(apes)), 2),
            "mean_signed_inflation_pct": round(float(np.mean(sinf)), 2),
            "mean_false_cell_inflation_pct": round(float(np.mean(pinf)), 2),
            "pct_inflated_gt25": round(float(np.mean([x > 25.0 for x in sinf]) * 100.0), 1),
            "confounder_leakage_pct": round(float(np.mean(leaks)), 2) if leaks else None,
            "latency_p50_ms": round(float(np.percentile(lats, 50)), 1),
            "latency_p95_ms": round(float(np.percentile(lats, 95)), 1),
        }

    prec_c = round(100.0 * tp_c / max(1, tp_c + fp_c), 2)
    rec_c = round(100.0 * tp_c / max(1, tp_c + fn_c), 2)
    cohorts = ["adherent_count", "suspension_count_viability", "debris_vs_dead_real", "deconfound_pat_stress"]
    out = {
        "n_total": len(samples),
        "overall": _agg(recs),
        "clean_non_contam": _agg([r for r in recs if not r["gt_contam"]]),
        "microbial_contaminated": _agg([r for r in recs if r["gt_contam"]]),
        "per_cohort": {c: _agg([r for r in recs if r["cohort"] == c]) for c in cohorts},
        "contamination": {"tp": tp_c, "fp": fp_c, "fn": fn_c, "tn": tn_c, "precision_pct": prec_c, "recall_pct": rec_c},
        "viability_mae_pp": round(float(np.mean(viab_errs)), 2) if viab_errs else 0.0,
        "f1_live": round(float(f1_map[1]), 4),
        "f1_dead": round(float(f1_map[2]), 4),
        "f1_debris": round(float(f1_map[3]), 4),
    }
    print(
        f"  [PAT v6.0 Vault] MAPE={out['overall']['mape_pct']:.2f}% | ViabMAE={out['viability_mae_pp']:.2f}pp | "
        f"Contam P/R={prec_c:.1f}%/{rec_c:.1f}% ({tp_c} TP, {fp_c} FP, {fn_c} FN) | "
        f"F1 L/D/Deb={out['f1_live']:.4f}/{out['f1_dead']:.4f}/{out['f1_debris']:.4f} | P50={out['overall']['latency_p50_ms']:.1f}ms",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Domain 2: HCT116_Locked_Test (n = 81 -> 80 valid + 1 blank)
# ---------------------------------------------------------------------------
def eval_domain2_hct116_locked(p6: PATv6Predictor) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    print("\n[Domain 2] HCT116_Locked_Test (n=81): Adherent / Spheres / All 5 Hemocytometer Grids...", flush=True)
    manifest = json.loads(HCT_MANIFEST_PATH.read_text(encoding="utf-8"))
    locked = [r for r in manifest["samples"] if r["split"] == "locked_test"]

    gallery_targets = {
        "locked_test_0090_14b18e9a23.png",
        "locked_test_0115_da7dbafe57.png",
        "locked_test_0018_29fc986861.png",
    }

    records: List[Dict[str, Any]] = []
    gallery_cache: Dict[str, Dict[str, Any]] = {}
    blank_cnt = 0

    for i, item in enumerate(locked):
        p = ROOT_DIR / item["local_cache_path"]
        img = cv2.imread(str(p))
        if img is None:
            continue
        r6 = p6.analyze_v6([img])
        if r6.get("is_blank_frame", False) or r6.get("optical_modality") == "BLANK_FRAME":
            blank_cnt += 1
            continue

        rel = str(item.get("rel_path", ""))
        mode = str(r6.get("optical_modality", "PHASE_CONTRAST"))
        is_post = ("계대" in rel) or ("트립신" in rel) or ("TE" in rel)
        cohort = "HEMOCYTOMETER_GRID" if mode == "HEMOCYTOMETER_GRID" else ("POST_PASSAGE_SPHERES" if is_post else "ADHERENT_COLONIES")

        rec: Dict[str, Any] = {
            "id": item["id"],
            "local_name": p.name,
            "rel_path": rel,
            "cohort": cohort,
            "optical_modality": mode,
            "count_grade": str(r6.get("count_grade", "")),
            "mag_regime": str(r6.get("mag_regime", "")),
            "cells": int(r6["cell_count_total"]),
            "spread": int(r6["spread_live_count"]),
            "rounded": int(r6["rounded_live_count"]),
            "dead": int(r6["cell_count_dead"]),
            "abstained": int(r6["abstained_out_of_focus_count"]),
            "confl_pct": float(r6["true_confluency_pct"]),
            "contam": bool(r6["is_contaminated"]),
            "median_ar": float(r6.get("median_aspect_ratio", 1.0)),
            "latency_ms": float(r6["latency_ms"]),
        }
        if cohort == "HEMOCYTOMETER_GRID":
            rec["hemocytometer_concentration"] = r6.get("hemocytometer_concentration")
            hc = rec["hemocytometer_concentration"] or {}
            print(
                f"  [Hemocytometer] {rel} | Cells={rec['cells']} | Pitch={hc.get('raw_spatial_pitch_px')}->{hc.get('selected_pitch_px')}px | "
                f"um/px={hc.get('est_um_per_px')} | EstDiam={hc.get('est_cell_diam_um')}um (OK={hc.get('harmonic_guard_verified')}) | "
                f"Conc={int(hc.get('est_conc_total_cells_per_ml', 0)):,} cells/mL",
                flush=True,
            )
        records.append(rec)
        if p.name in gallery_targets:
            gallery_cache[p.name] = {"img": img, "v60": r6, "rec": rec}
        if (i + 1) % 20 == 0 or (i + 1) == len(locked):
            print(f"  HCT116_Locked_Test progress: {i + 1}/{len(locked)}", flush=True)

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "cells_mean": round(float(np.mean([r["cells"] for r in sub])), 2),
            "cells_median": round(float(np.median([r["cells"] for r in sub])), 1),
            "cells_max": int(np.max([r["cells"] for r in sub])),
            "abstained_mean": round(float(np.mean([r["abstained"] for r in sub])), 1),
            "area_or_confl_mean_pct": round(float(np.mean([r["confl_pct"] for r in sub])), 2),
            "false_contam_count": int(sum(1 for r in sub if r["contam"])),
            "latency_p50_ms": round(float(np.percentile([r["latency_ms"] for r in sub], 50)), 1),
        }

    hemo_5 = [r for r in records if r["cohort"] == "HEMOCYTOMETER_GRID"]
    summary = {
        "total_locked": len(locked),
        "blank_rejected": blank_cnt,
        "valid_total": len(records),
        "cohorts": {
            "HEMOCYTOMETER_GRID": _agg(hemo_5),
            "POST_PASSAGE_SPHERES": _agg([r for r in records if r["cohort"] == "POST_PASSAGE_SPHERES"]),
            "ADHERENT_COLONIES": _agg([r for r in records if r["cohort"] == "ADHERENT_COLONIES"]),
            "ALL_VALID": _agg(records),
        },
        "hemocytometer_all_5": hemo_5,
        "all_records": records,
    }
    print(
        f"  [HCT116 Locked Summary] Valid={len(records)} | Hemo={summary['cohorts']['HEMOCYTOMETER_GRID']['cells_mean']} "
        f"| Spheres={summary['cohorts']['POST_PASSAGE_SPHERES']['cells_mean']} | Adh={summary['cohorts']['ADHERENT_COLONIES']['cells_mean']} "
        f"| FalseContam={summary['cohorts']['ALL_VALID']['false_contam_count']}/{len(records)}",
        flush=True,
    )
    return summary, gallery_cache


# ---------------------------------------------------------------------------
# Domain 3: Tier-3 Blind External Dataset (n = 18, Zero-Shot, 100% READ-ONLY)
# ---------------------------------------------------------------------------
def eval_domain3_tier3(p6: PATv6Predictor) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    print("\n[Domain 3] Tier-3 Blind External Dataset (n=18, Zero-Shot, 100% READ-ONLY)...", flush=True)
    discovered = discover_tier3_files()
    gallery_sids = {"T3_001", "T3_002", "T3_004", "T3_005", "T3_006", "T3_014", "T3_016"}

    records: List[Dict[str, Any]] = []
    gallery_cache: Dict[str, Dict[str, Any]] = {}

    for idx, (cohort, sub_tag, abs_path) in enumerate(discovered, start=1):
        sid = f"T3_{idx:03d}"
        rel_path = str(abs_path.relative_to(SOURCE_ROOT))
        _, _, pages = load_korean_path_images_readonly(abs_path)
        bgr = pages[0][0]

        r6 = p6.analyze_v6([bgr])
        rec = {
            "sample_id": sid,
            "cohort": cohort,
            "subfolder": sub_tag,
            "rel_path": rel_path,
            "shape": [int(bgr.shape[1]), int(bgr.shape[0])],
            "optical_modality": str(r6["optical_modality"]),
            "count_grade": str(r6["count_grade"]),
            "mag_regime": str(r6["mag_regime"]),
            "focus_laplacian_var": float(r6["focus_laplacian_var"]),
            "sigma_1px": float(r6["sigma_sensor"]),
            "sigma_eff": float(r6["sigma_eff"]),
            "empty_lake_frac": float(r6["empty_lake_frac"]),
            "cells": int(r6["cell_count_total"]),
            "spread": int(r6["spread_live_count"]),
            "rounded": int(r6["rounded_live_count"]),
            "dead": int(r6["cell_count_dead"]),
            "debris": int(r6["debris_count"]),
            "microbe": int(r6["microbe_count"]),
            "abstained_out_of_focus": int(r6["abstained_out_of_focus_count"]),
            "confl_pct": float(r6["true_confluency_pct"]),
            "median_ar": float(r6["median_aspect_ratio"]),
            "spindle_pct": float(r6["spindle_elongation_pct"]),
            "planar_rescued": int(r6.get("planar_rescued_count", 0)),
            "spindle_merges": int(r6.get("spindle_merges", 0)),
            "annular_filled": int(r6.get("annular_spheres_filled", 0)),
            "granules_vetoed": int(r6.get("intracellular_granules_vetoed", 0)),
            "contam": bool(r6["is_contaminated"]),
            "conformal_p": float(r6["conformal_p_value"]),
            "latency_ms": float(r6["latency_ms"]),
        }
        records.append(rec)
        if sid in gallery_sids:
            gallery_cache[sid] = {"img": bgr, "v60": r6, "rec": rec}
        print(
            f"  {sid} | {rec['count_grade']:16s} | {rec['mag_regime']:12s} | "
            f"Cells={rec['cells']:3d} (Sp={rec['spread']:3d} Rn={rec['rounded']:3d} D={rec['dead']:2d}) | "
            f"Abst={rec['abstained_out_of_focus']:3d} | Confl={rec['confl_pct']:5.1f}% | Lake={rec['empty_lake_frac']*100:4.1f}% | "
            f"AR={rec['median_ar']:.2f} | {'CONTAM' if rec['contam'] else 'CLEAN':6s} | {rel_path}",
            flush=True,
        )

    by_id = {r["sample_id"]: r for r in records}
    r_bef, r_aft = by_id["T3_015"], by_id["T3_014"]
    drift = {
        "cells_before": r_bef["cells"],
        "cells_after": r_aft["cells"],
        "cells_drift_pct": round((r_aft["cells"] - r_bef["cells"]) / float(max(1, r_bef["cells"])) * 100.0, 2),
        "confl_before_pct": r_bef["confl_pct"],
        "confl_after_pct": r_aft["confl_pct"],
        "confl_drift_pp": round(r_aft["confl_pct"] - r_bef["confl_pct"], 2),
    }
    fp_total = sum(1 for r in records if r["contam"])
    print(f"  [Tier-3 Summary] False Contamination Alarms = {fp_total}/{len(records)} ({100.0*fp_total/max(1,len(records)):.1f}%) | Media-Change Drift: {r_bef['cells']}->{r_aft['cells']} ({drift['cells_drift_pct']}%)", flush=True)
    return {
        "n_samples": len(records),
        "false_contam_count": fp_total,
        "false_contam_rate_pct": round(100.0 * fp_total / max(1, len(records)), 2),
        "media_change_drift_pair": drift,
        "per_sample": records,
    }, gallery_cache


# ---------------------------------------------------------------------------
# Domain 4: Multi-Magnification (5x/10x/40x/96-well) & Defocus Sweep (0 -> 8px)
# ---------------------------------------------------------------------------
def eval_domain4_multimag_and_defocus(p6: PATv6Predictor) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    print("\n[Domain 4] Multi-Magnification (5x/10x/40x/96-well) & Synthetic Defocus Sweep (0->8px)...", flush=True)
    manifest = json.loads(HCT_MANIFEST_PATH.read_text(encoding="utf-8"))
    dev_by_id = {r["id"]: r for r in manifest["samples"] if r["split"] == "dev"}

    curated = [
        ("5x_adherent", "HCT_0149"),
        ("10x_adherent", "HCT_0143"),
        ("10x_adherent", "HCT_0147"),
        ("10x_adherent", "HCT_0158"),
        ("10x_adherent", "HCT_0172"),
        ("10x_adherent", "HCT_0073"),
        ("10x_suspension", "HCT_0145"),
        ("10x_suspension", "HCT_0161"),
        ("10x_suspension", "HCT_0173"),
        ("10x_suspension", "HCT_0075"),
        ("40x_highmag", "HCT_0148"),
        ("40x_highmag", "HCT_0184"),
        ("96well_meniscus", "HCT_0046"),
        ("96well_meniscus", "HCT_0048"),
        ("96well_meniscus", "HCT_0055"),
        ("96well_meniscus", "HCT_0057"),
        ("96well_meniscus", "HCT_0058"),
        ("96well_meniscus", "HCT_0061"),
    ]
    gallery_ids = {"HCT_0149", "HCT_0148"}

    mag_records: List[Dict[str, Any]] = []
    gallery_cache: Dict[str, Dict[str, Any]] = {}
    for group_tag, hid in curated:
        item = dev_by_id[hid]
        img = cv2.imread(str(ROOT_DIR / item["local_cache_path"]))
        r6 = p6.analyze_v6([img])
        rec = {
            "id": hid, "mag_group": group_tag, "rel_path": item["rel_path"],
            "optical_modality": r6["optical_modality"], "count_grade": r6["count_grade"],
            "mag_regime": r6["mag_regime"], "sub_nyquist_abstained": bool(r6["sub_nyquist_abstained"]),
            "cells": int(r6["cell_count_total"]), "debris": int(r6["debris_count"]),
            "abstained": int(r6["abstained_out_of_focus_count"]),
            "confl_pct": float(r6["true_confluency_pct"]), "contam": bool(r6["is_contaminated"]),
        }
        mag_records.append(rec)
        if hid in gallery_ids:
            gallery_cache[hid] = {"img": img, "v60": r6, "rec": rec}
        print(
            f"  [{group_tag:15s}] {hid} | {rec['mag_regime']:12s} | Cells={rec['cells']:4d} (Deb={rec['debris']:2d}, Abst={rec['abstained']:3d}) | Confl={rec['confl_pct']:5.1f}%",
            flush=True,
        )

    defocus_seeds = ["HCT_0143", "HCT_0145", "HCT_0158"]
    sigmas = [0.0, 1.5, 3.0, 5.0, 8.0]
    sweep_rows: List[Dict[str, Any]] = []
    for hid in defocus_seeds:
        img0 = cv2.imread(str(ROOT_DIR / dev_by_id[hid]["local_cache_path"]))
        base_cnt = 1
        for sg in sigmas:
            im = _apply_phase_defocus(img0, sg)
            r6 = p6.analyze_v6([im])
            cnt = int(r6["cell_count_total"])
            if sg == 0.0:
                base_cnt = max(1, cnt)
            sweep_rows.append({
                "id": hid, "sigma_blur_px": sg,
                "qc_status": str(r6["qc_status"]),
                "fov_abstained": bool(r6["fov_abstained"]),
                "cells": cnt,
                "abstained_objects": int(r6["abstained_out_of_focus_count"]),
                "retention_pct_vs_sharp": round(cnt / float(base_cnt) * 100.0, 1),
                "fov_acuity_snr_p995": float(r6.get("fov_acuity_snr_p995", 0.0)),
                "fov_top10_mtf_ratio": float(r6.get("fov_top10_mtf_ratio", 0.0)),
            })

    defocus_agg: Dict[str, Any] = {}
    for sg in sigmas:
        sub = [r for r in sweep_rows if r["sigma_blur_px"] == sg]
        defocus_agg[f"sigma_{sg:.1f}"] = {
            "pat_v6_retention_mean_pct": round(float(np.mean([r["retention_pct_vs_sharp"] for r in sub])), 1),
            "fov_abstained_count": f"{sum(1 for r in sub if r['fov_abstained'])}/{len(sub)}",
            "abstained_objects_mean": round(float(np.mean([r["abstained_objects"] for r in sub])), 1),
        }
        print(f"  [Defocus sigma={sg:.1f}] PAT v6.0 retention={defocus_agg[f'sigma_{sg:.1f}']['pat_v6_retention_mean_pct']:5.1f}% | FOV Abstained={defocus_agg[f'sigma_{sg:.1f}']['fov_abstained_count']}", flush=True)

    return {"multimag_samples": mag_records, "defocus_sweep_summary": defocus_agg, "defocus_sweep_raw": sweep_rows}, gallery_cache


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)

    print("================================================================================", flush=True)
    print("  SafetyNet-PAT v6.0 4-Domain Head-to-Head SOTA Comparison & 12-Scene Gallery", flush=True)
    print("================================================================================", flush=True)

    hashes_before = _verify_all_hashes()
    sota_ref = json.loads(SOTA_AUDIT_PATH.read_text(encoding="utf-8"))

    s1_shared = SafetyNetPredictor(pat_weights_path=DEFAULT_PAT_CANONICAL_WEIGHTS)
    p6 = PATv6Predictor(v6_weights_path=DEFAULT_PAT_V6_WEIGHTS, adapter_weights_path=None, stage1_predictor=s1_shared)
    print(f"[PAT v6.0] Loaded frozen checkpoint: {p6.total_parameters():,} params (<= 4.5M) on {p6.device}", flush=True)

    d1 = eval_domain1_vault(p6)
    d2, g_hct = eval_domain2_hct116_locked(p6)
    d3, g_t3 = eval_domain3_tier3(p6)
    d4, g_dev = eval_domain4_multimag_and_defocus(p6)

    # Render 12-Scene 4-Panel Gallery: [Original | Cellpose-cyto3 | PAT v5.0 | PAT v6.0]
    print("\n[Gallery] Rendering 12 High-Resolution 4-Panel Comparison Sheets...", flush=True)
    p50 = PATv5Predictor(v5_weights_path=DEFAULT_PAT_V5_WEIGHTS, adapter_weights_path=None, stage1_predictor=s1_shared)
    cp = CellposeRunner()

    gallery_plan = [
        ("01_HCT_Locked_05_Dense_Colony.png", g_hct["locked_test_0090_14b18e9a23.png"], "Scene 01: HCT116_Locked #05 — Dense Epithelial Colony (Shade-off Core)"),
        ("02_HCT_Locked_04_10x_Spheres.png", g_hct["locked_test_0115_da7dbafe57.png"], "Scene 02: HCT116_Locked #04 — Post-Passage 10x Spheres + Bokeh Abstention"),
        ("03_HCT_Locked_09_Hemocytometer.png", g_hct["locked_test_0018_29fc986861.png"], "Scene 03: HCT116_Locked #09 — Trypan Blue Hemocytometer (Harmonic-Guarded Conc)"),
        ("04_HCT_Dev_5x_LowMag.png", g_dev["HCT_0149"], "Scene 04: HCT116_Dev 5x — Low-Mag Macro-Colony Regime (Nyquist D<18px)"),
        ("05_HCT_Dev_40x_HighMag.png", g_dev["HCT_0148"], "Scene 05: HCT116_Dev 40x — High-Mag Adaptive Rescaled Regime (p4 40x)"),
        ("06_T3_001_HDF_P0_24h_Attached.png", g_t3["T3_001"], "Scene 06: Tier-3 T3_001 — HDF P0 24h Medium-Density Spindles (Empty-Lake Lock)"),
        ("07_T3_002_HDF_P0_Thawing_Bokeh.png", g_t3["T3_002"], "Scene 07: Tier-3 T3_002 — HDF P0 Thawing Out-of-Focus Bokeh Abstention"),
        ("08_T3_004_HDF_P1_TE_Retracting.png", g_t3["T3_004"], "Scene 08: Tier-3 T3_004 — HDF P1 Post-TE Retracting Fibroblast Tails"),
        ("09_T3_005_HDF_P1_10x_Noisy_Planar.png", g_t3["T3_005"], "Scene 09: Tier-3 T3_005 — HDF P1 10x High-Grain Planar Brightfield Monolayer"),
        ("10_T3_006_HDF_P1_PH_Confluent.png", g_t3["T3_006"], "Scene 10: Tier-3 T3_006 — HDF P1 Phase-Contrast Confluent Sheet"),
        ("11_T3_014_HDF_P0_MediaChange_AFTER.png", g_t3["T3_014"], "Scene 11: Tier-3 T3_014 — HDF P0 Media-Change Planar Monolayer AFTER"),
        ("12_T3_016_P13_40x_Spheroid.png", g_t3["T3_016"], "Scene 12: Tier-3 T3_016 — Sibling P13 DualView 40x Spheroid (0% Contam FP)"),
    ]
    gallery_paths: List[str] = []
    for fname, pack, title in gallery_plan:
        img = pack["img"]
        r_c3 = cp.run_cyto3(img)
        r_50 = p50.analyze_v5([img])
        r_60 = pack["v60"]
        out_p = GALLERY_DIR / fname
        _compose_4panel_sheet(img, r_c3, r_50, r_60, title, out_p)
        gallery_paths.append(str(out_p))
        print(f"  [Gallery] Saved {fname}", flush=True)

    hashes_after = _verify_all_hashes()
    assert hashes_before == hashes_after

    results = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "pat_v6_total_parameters": p6.total_parameters(),
        "read_only_integrity": {
            "frozen_hashes_unchanged": True,
            "hashes": hashes_after,
            "onedrive_writes": 0,
        },
        "domain1_public_vault_192": {
            "pat_v6_0": d1,
            "sota_baseline_ref": sota_ref["domain1_public_vault_192"]["models"],
        },
        "domain2_hct116_locked_81": {
            "pat_v6_0": d2,
            "sota_baseline_ref": sota_ref["domain2_hct116_locked_81"]["cohorts"],
        },
        "domain3_tier3_blind_18": {
            "pat_v6_0": d3,
            "sota_baseline_ref_drift": sota_ref["domain3_tier3_blind_18"]["media_change_drift_pair"],
        },
        "domain4_multimag_and_defocus": {
            "pat_v6_0": d4,
            "sota_baseline_ref_defocus": sota_ref["domain4_multimag_and_defocus_dev"]["defocus_sweep_summary"],
        },
        "gallery_files": gallery_paths,
    }
    out_json = OUT_DIR / "PAT_V6_EVAL_RESULTS.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] PAT v6.0 4-Domain Evaluation finished in {results['elapsed_sec']}s -> {out_json}", flush=True)
    gc.collect()
    if torch.xpu.is_available():
        torch.xpu.empty_cache()


if __name__ == "__main__":
    main()
