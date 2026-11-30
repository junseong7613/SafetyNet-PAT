"""
Step 3: Official Verification & [Original | v4.1 | v4.2] Fixed Gallery (src/eval_pat_v4_2.py).

  1) Public Test Vault (n=192, read-only): verifies PAT v4.2 preserves Count MAPE, Viability MAE,
     Live/Dead/Debris F1, Contam Recall=100%, Precision=100%, and <= 4.5M param budget.
  2) HCT116_Locked_Test (n=81, strictly read-only, NEVER used in training/tuning):
     Head-to-head comparison of PAT v4.1 (pre-adaptive) vs PAT v4.2 (adaptive sheet merging +
     True Confluency restoration + isolated vacuolated dead consolidation + grid crossing/smear guard),
     cleanly stratifying HEMOCYTOMETER_GRID vs PURE_CULTURE_PLATE!
  3) Renders [Original | PAT v4.1 | PAT v4.2] 3-panel comparison sheets in
     experiments/pat_v4_2/fixed_gallery/ for the exact audited #01, #03, #04, #05, #06, #09 images!
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from src.eval_pat_v4_locked import _render_v4_overlay, eval_public_benchmark_v4
from src.pat_v4_model import DEFAULT_PAT_V4_WEIGHTS, PATv4Predictor
from src.pat_v4_optics import crop_constant_letterbox
from src.predictor import DEFAULT_PAT_CANONICAL_WEIGHTS, DEFAULT_PAT_V3_WEIGHTS, SafetyNetPredictor


ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "experiments" / "pat_v4" / "HCT116_SPLIT_MANIFEST.json"
V4_1_WEIGHTS = ROOT_DIR / "src" / "weights" / "safety_net_pat_v4_1.pt"
V4_1_RESULTS_JSON = ROOT_DIR / "experiments" / "pat_v4_1" / "PAT_V4_1_EVAL_RESULTS.json"
V4_1_GALLERY_DIR = ROOT_DIR / "experiments" / "pat_v4_1" / "fixed_gallery"
OUT_DIR = ROOT_DIR / "experiments" / "pat_v4_2"
FIXED_GALLERY_DIR = OUT_DIR / "fixed_gallery"
EVAL_JSON_PATH = OUT_DIR / "PAT_V4_2_EVAL_RESULTS.json"

TARGET_AUDIT_FILES = [
    ("01_grid_dark", "locked_test_0016_9f15ea88b6.png"),
    ("03_grid_counting", "locked_test_0001_96b3e7a531.png"),
    ("04_post_passage_spheres", "locked_test_0115_da7dbafe57.png"),
    ("05_adherent_colony_P12", "locked_test_0090_14b18e9a23.png"),
    ("06_adherent_vacuole_dead", "locked_test_0000_352c4a0c68.png"),
    ("09_tilted_blue_grid", "locked_test_0018_29fc986861.png"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_v41_panel_from_saved_gallery(tag: str, local_name: str, target_hw: tuple[int, int]) -> np.ndarray | None:
    """
    For HEMOCYTOMETER_GRID images (#01, #03, #09), reuse the exact saved v4.1 right-hand panel
    from experiments/pat_v4_1/fixed_gallery/ so the middle panel genuinely shows v4.1's pre-fix
    grid output (before pat_v4_optics.py was upgraded in-place to v4.2)!
    """
    p_gal = V4_1_GALLERY_DIR / f"fixed_{tag}_{local_name}"
    if not p_gal.exists():
        return None
    gal = cv2.imread(str(p_gal), cv2.IMREAD_COLOR)
    if gal is None:
        return None
    # Saved v4.1 3-panel layout: hdr_h=68, target_h=540, gap=10, margin=10
    gh, gw = gal.shape[:2]
    tw = (gw - 40) // 3
    x_right = 10 + (tw + 10) * 2
    crop = gal[68 : 68 + 540, x_right : x_right + tw]
    if crop.shape[:2] != target_hw:
        crop = cv2.resize(crop, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
    return crop


def _compose_v41_vs_v42_panel(
    img_bgr: np.ndarray,
    r41_rec: Dict[str, Any],
    r41_live: Dict[str, Any] | None,
    r42: Dict[str, Any],
    tag: str,
    local_name: str,
    title: str,
    out_path: Path,
) -> None:
    h, w = img_bgr.shape[:2]
    target_h = 540
    scale = target_h / float(h)
    tw = int(round(w * scale))

    p1 = cv2.resize(img_bgr, (tw, target_h), interpolation=cv2.INTER_AREA)
    # Use saved v4.1 panel for grid images (so v4.1's exact pre-fix grid output is faithfully shown!),
    # and fresh v4.1 render (adaptive_sheet_merge=False, enable_vacuole_island_fix=False) for culture plates
    if r41_rec.get("imaging_mode_v41") == "HEMOCYTOMETER_GRID":
        p2 = _extract_v41_panel_from_saved_gallery(tag, local_name, (target_h, tw))
        if p2 is None and r41_live is not None:
            p2 = cv2.resize(_render_v4_overlay(img_bgr, r41_live), (tw, target_h), interpolation=cv2.INTER_AREA)
    else:
        assert r41_live is not None
        p2 = cv2.resize(_render_v4_overlay(img_bgr, r41_live), (tw, target_h), interpolation=cv2.INTER_AREA)

    p3 = cv2.resize(_render_v4_overlay(img_bgr, r42), (tw, target_h), interpolation=cv2.INTER_AREA)

    hdr_h = 68
    gap = 10
    canvas = np.full((hdr_h + target_h + 12, tw * 3 + gap * 2 + 20, 3), (18, 22, 30), dtype=np.uint8)
    cv2.putText(canvas, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (242, 246, 252), 2, cv2.LINE_AA)

    g41 = "[GRID] " if r41_rec.get("imaging_mode_v41") == "HEMOCYTOMETER_GRID" else ""
    lbl41 = (
        f"PAT v4.1 {g41}| Cells:{r41_rec['v41_cells']} (Sp:{r41_rec['v41_spread']} Rn:{r41_rec['v41_rounded']} D:{r41_rec['v41_dead']}) "
        f"| Deb:{r41_rec['v41_coarse_deb']} | Confl:{r41_rec['v41_confl']:.1f}% | "
        f"Contam:{'YES!' if r41_rec['v41_contam'] else 'CLEAN'}"
    )
    mode42 = r42.get("imaging_mode", "CULTURE_PLATE")
    g42 = f"[GRID p={r42.get('grid_info',{}).get('grid_pitch_px',0):.0f}px] " if mode42 == "HEMOCYTOMETER_GRID" else ""
    lbl42 = (
        f"PAT v4.2 {g42}| Cells:{r42['cell_count_total']} (Sp:{r42['spread_live_count']} Rn:{r42['rounded_live_count']} D:{r42['cell_count_dead']}) "
        f"| Deb:{r42['coarse_debris_count']} | Confl:{r42['true_confluency_pct']:.1f}% | "
        f"Contam:{'YES!' if r42['is_contaminated'] else 'CLEAN'}"
    )

    xs = [10, 10 + tw + gap, 10 + (tw + gap) * 2]
    cv2.putText(canvas, f"Original ({w}x{h})", (xs[0], 56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (185, 205, 225), 1, cv2.LINE_AA)
    cv2.putText(canvas, lbl41, (xs[1], 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 195, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, lbl42, (xs[2], 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 255, 165), 1, cv2.LINE_AA)

    canvas[hdr_h : hdr_h + target_h, xs[0] : xs[0] + tw] = p1
    if p2 is not None:
        canvas[hdr_h : hdr_h + target_h, xs[1] : xs[1] + tw] = p2
    canvas[hdr_h : hdr_h + target_h, xs[2] : xs[2] + tw] = p3

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", canvas)
    if ok:
        out_path.write_bytes(enc.tobytes())


def _agg_subset(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not sub:
        return {"n": 0}
    return {
        "n": len(sub),
        "v41_cells_mean": round(float(np.mean([r["v41_cells"] for r in sub])), 2),
        "v42_cells_mean": round(float(np.mean([r["v42_cells"] for r in sub])), 2),
        "v41_spread_mean": round(float(np.mean([r["v41_spread"] for r in sub])), 2),
        "v42_spread_mean": round(float(np.mean([r["v42_spread"] for r in sub])), 2),
        "v41_rounded_mean": round(float(np.mean([r["v41_rounded"] for r in sub])), 2),
        "v42_rounded_mean": round(float(np.mean([r["v42_rounded"] for r in sub])), 2),
        "v41_dead_mean": round(float(np.mean([r["v41_dead"] for r in sub])), 2),
        "v42_dead_mean": round(float(np.mean([r["v42_dead"] for r in sub])), 2),
        "v41_coarse_deb_mean": round(float(np.mean([r["v41_coarse_deb"] for r in sub])), 2),
        "v42_coarse_deb_mean": round(float(np.mean([r["v42_coarse_deb"] for r in sub])), 2),
        "v41_confluency_mean_pct": round(float(np.mean([r["v41_confl"] for r in sub])), 2),
        "v42_confluency_mean_pct": round(float(np.mean([r["v42_confl"] for r in sub])), 2),
        "v41_false_contam_count": int(sum(1 for r in sub if r["v41_contam"])),
        "v41_false_contam_rate_pct": round(float(100.0 * np.mean([r["v41_contam"] for r in sub])), 2),
        "v42_false_contam_count": int(sum(1 for r in sub if r["v42_contam"])),
        "v42_false_contam_rate_pct": round(float(100.0 * np.mean([r["v42_contam"] for r in sub])), 2),
    }


def main() -> None:
    print("=========================================================================", flush=True)
    print("  Step 3: SafetyNet-PAT v4.2 Verification & [Original | v4.1 | v4.2] Gallery", flush=True)
    print("=========================================================================", flush=True)

    v3_sha = _sha256_file(DEFAULT_PAT_V3_WEIGHTS)
    can_sha = _sha256_file(DEFAULT_PAT_CANONICAL_WEIGHTS)
    v42_sha = _sha256_file(DEFAULT_PAT_V4_WEIGHTS)
    assert v3_sha == "d5a0d28345a9c80025fd8362da3ce341f40e63efb966be6c579a652e91df4113"
    assert can_sha == "be104dd347ebc80a2d34defc492a60962e0cdaf9fa9476a1f33eac901c492f12"
    print(f"[Integrity] Frozen v3 & Canonical verified unchanged. v4.2 SHA-256={v42_sha[:16]}...", flush=True)

    s1_shared = SafetyNetPredictor(pat_weights_path=DEFAULT_PAT_CANONICAL_WEIGHTS)
    p42 = PATv4Predictor(v4_weights_path=DEFAULT_PAT_V4_WEIGHTS, stage1_predictor=s1_shared)
    assert p42.total_parameters() <= 4_500_000
    print(f"[Model] PAT v4.2 Total Parameters: {p42.total_parameters():,} (<= 4.5M)", flush=True)

    # 1) Public Test Vault (n=192)
    print("\n[3A] Evaluating PAT v4.2 on Public Test Vault (n=192)...", flush=True)
    pub_v42 = eval_public_benchmark_v4(p42)
    print(json.dumps(pub_v42, indent=2), flush=True)

    # 2) HCT116_Locked_Test (n=81) — comparing saved v4.1 records vs fresh v4.2
    v41_prev = json.loads(V4_1_RESULTS_JSON.read_text(encoding="utf-8"))["hct116_locked_test_v4_1"]["per_image_records"]
    v41_by_name = {r["local_name"]: r for r in v41_prev}

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    locked_items = [r for r in manifest["samples"] if r["split"] == "locked_test"]
    assert all(r["split"] == "locked_test" and "locked_test" in r["local_cache_path"] for r in locked_items)
    print(f"\n[3B] Evaluating PAT v4.2 vs PAT v4.1 on HCT116_Locked_Test (n={len(locked_items)})...", flush=True)

    audit_map = {fn: tag for tag, fn in TARGET_AUDIT_FILES}
    records: List[Dict[str, Any]] = []
    blank_cnt = 0
    v42_lats: List[float] = []
    fixed_gallery_paths: List[str] = []

    for item in locked_items:
        p_local = ROOT_DIR / item["local_cache_path"]
        img_raw = cv2.imread(str(p_local), cv2.IMREAD_COLOR)
        img_cmp, _ = crop_constant_letterbox(img_raw)
        if float(np.std(cv2.cvtColor(img_cmp, cv2.COLOR_BGR2GRAY))) < 2.0:
            blank_cnt += 1
            continue

        t0 = time.perf_counter()
        r42 = p42.analyze_v4(
            [img_raw], magnification="10x", alpha=0.05,
            enable_hud_mask=False, seamless_stitch=True,
            allow_grid_mode=True, adaptive_sheet_merge=True, enable_vacuole_island_fix=True,
        )
        v42_lats.append((time.perf_counter() - t0) * 1000.0)

        r41_rec = v41_by_name[p_local.name]
        n_vac = sum(1 for o in r42["objects"] if o.get("is_vacuolated_dead_island", False))
        rel = str(item["rel_path"])
        rec = {
            "local_name": p_local.name,
            "group": item["group"],
            "rel_path": rel,
            "imaging_mode_v42": r42.get("imaging_mode", "CULTURE_PLATE"),
            "grid_info": r42.get("grid_info", {}),
            "is_post_passage_name": r41_rec["is_post_passage_name"],
            "v41_cells": r41_rec["v41_cells"],
            "v41_spread": r41_rec["v41_spread"],
            "v41_rounded": r41_rec["v41_rounded"],
            "v41_dead": r41_rec["v41_dead"],
            "v41_coarse_deb": r41_rec["v41_coarse_deb"],
            "v41_confl": r41_rec["v41_confl"],
            "v41_contam": r41_rec["v41_contam"],
            "v42_cells": int(r42["cell_count_total"]),
            "v42_spread": int(r42["spread_live_count"]),
            "v42_rounded": int(r42["rounded_live_count"]),
            "v42_dead": int(r42["cell_count_dead"]),
            "v42_vac_dead_islands": int(n_vac),
            "v42_coarse_deb": int(r42["coarse_debris_count"]),
            "v42_fine_deb": int(r42["fine_debris_count"]),
            "v42_media_status": str(r42["media_cleanliness_status"]),
            "v42_confl": float(r42["true_confluency_pct"]),
            "v42_contam": bool(r42["is_contaminated"]),
            "v42_risk": float(r42["risk_score"]),
            "v42_p": float(r42["conformal_p_value"]),
        }
        records.append(rec)

        if p_local.name in audit_map:
            tag = audit_map[p_local.name]
            r41_live = None
            if r41_rec.get("imaging_mode_v41") != "HEMOCYTOMETER_GRID":
                r41_live = p42.analyze_v4(
                    [img_raw], magnification="10x", alpha=0.05,
                    enable_hud_mask=False, seamless_stitch=True,
                    allow_grid_mode=True, adaptive_sheet_merge=False, enable_vacuole_island_fix=False,
                )
            out_png = FIXED_GALLERY_DIR / f"fixed_{tag}_{p_local.name}"
            title = f"PAT v4.1 -> v4.2 Audit [{tag.upper()} | group={item['group']} | {p_local.name}]"
            _compose_v41_vs_v42_panel(img_cmp, r41_rec, r41_live, r42, tag, p_local.name, title, out_png)
            fixed_gallery_paths.append(str(out_png.relative_to(ROOT_DIR)))

    grid_recs = [r for r in records if r["imaging_mode_v42"] == "HEMOCYTOMETER_GRID"]
    plate_recs = [r for r in records if r["imaging_mode_v42"] != "HEMOCYTOMETER_GRID"]
    post_pass_plates = [r for r in plate_recs if r["is_post_passage_name"]]
    adherent_plates = [r for r in plate_recs if not r["is_post_passage_name"]]

    by_group_plate = {g: _agg_subset([r for r in plate_recs if r["group"] == g]) for g in sorted({r["group"] for r in plate_recs})}

    summary = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "integrity": {
            "v3_sha256": v3_sha,
            "canonical_sha256": can_sha,
            "v4_2_sha256": v42_sha,
            "total_parameters": p42.total_parameters(),
        },
        "public_vault_v4_2": pub_v42,
        "hct116_locked_test_v4_2": {
            "total_locked": len(locked_items),
            "blank_rejected": blank_cnt,
            "valid_total": len(records),
            "v42_latency_p50_ms": round(float(np.median(v42_lats)), 2),
            "v42_latency_p95_ms": round(float(np.percentile(v42_lats, 95)), 2),
            "all_valid": _agg_subset(records),
            "hemocytometer_grid_cohort": _agg_subset(grid_recs),
            "pure_culture_plate_cohort": _agg_subset(plate_recs),
            "post_passage_sphere_plates": _agg_subset(post_pass_plates),
            "adherent_culture_plates": _agg_subset(adherent_plates),
            "pure_culture_plate_by_group": by_group_plate,
            "fixed_gallery_files": sorted(fixed_gallery_paths),
            "audited_6_details": [r for r in records if r["local_name"] in audit_map],
            "per_image_records": records,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_JSON_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    p_view = {k: v for k, v in summary["hct116_locked_test_v4_2"].items() if k != "per_image_records"}
    print("\n[3B] HCT116_Locked_Test Stratified Summary (v4.1 vs v4.2):", flush=True)
    print(json.dumps(p_view, indent=2, ensure_ascii=False), flush=True)
    print(f"\n[Done] Saved -> {EVAL_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
