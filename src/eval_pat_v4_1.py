"""
Step 4: Official Verification & Before/After Fixed Gallery for SafetyNet-PAT v4.1 (src/eval_pat_v4_1.py).

  1) Public Test Vault (n=192, read-only): verifies PAT v4.1 preserves Microbe Recall >= 97%,
     Count MAPE, Viability MAE, 6-state F1, and <= 4.5M parameter budget.
  2) HCT116_Locked_Test (n=81, strictly read-only, NEVER used in training/tuning):
     Head-to-head comparison of PAT v4.0 (pre-fix) vs PAT v4.1, cleanly stratifying:
       - HEMOCYTOMETER_GRID images vs PURE_CULTURE_PLATE images
       - Post-passage / suspension sphere fields vs Adherent colony fields
       - Per passage group (P12, P13, 4개의 플라스크 결과, p11, root)
  3) Generates 3-panel [Original | PAT v4.0 오판 | PAT v4.1 교정] high-res comparison sheets
     in experiments/pat_v4_1/fixed_gallery/ for the exact audited #01..#06 (+ #09 tilted grid) images!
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
V4_0_BACKUP_WEIGHTS = ROOT_DIR / "experiments" / "pat_v4_1" / "safety_net_pat_v4_0_pre_fix.pt"
V4_1_WEIGHTS = ROOT_DIR / "src" / "weights" / "safety_net_pat_v4_1.pt"
OUT_DIR = ROOT_DIR / "experiments" / "pat_v4_1"
FIXED_GALLERY_DIR = OUT_DIR / "fixed_gallery"
EVAL_JSON_PATH = OUT_DIR / "PAT_V4_1_EVAL_RESULTS.json"

# Exact audited locked-test files from v4.0 gallery (#01..#06 + #09 tilted grid + #07/#08)
TARGET_AUDIT_FILES = [
    ("01_grid_dark", "locked_test_0016_9f15ea88b6.png"),
    ("02_grid_dualview", "locked_test_0026_6ebee4f02d.png"),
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


def _compose_v40_vs_v41_panel(
    img_bgr: np.ndarray,
    r40: Dict[str, Any],
    r41: Dict[str, Any],
    title: str,
    out_path: Path,
) -> None:
    h, w = img_bgr.shape[:2]
    target_h = 540
    scale = target_h / float(h)
    tw = int(round(w * scale))

    p1 = cv2.resize(img_bgr, (tw, target_h), interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(_render_v4_overlay(img_bgr, r40), (tw, target_h), interpolation=cv2.INTER_AREA)
    p3 = cv2.resize(_render_v4_overlay(img_bgr, r41), (tw, target_h), interpolation=cv2.INTER_AREA)

    hdr_h = 68
    gap = 10
    canvas = np.full((hdr_h + target_h + 12, tw * 3 + gap * 2 + 20, 3), (18, 22, 30), dtype=np.uint8)
    cv2.putText(canvas, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (242, 246, 252), 2, cv2.LINE_AA)

    lbl40 = (
        f"PAT v4.0 | Cells:{r40['cell_count_total']} (Sp:{r40['spread_live_count']} Rn:{r40['rounded_live_count']} D:{r40['cell_count_dead']}) "
        f"| Deb:{r40['coarse_debris_count']} | Confl:{r40['true_confluency_pct']:.1f}% | "
        f"Contam:{'YES!' if r40['is_contaminated'] else 'CLEAN'}"
    )
    mode41 = r41.get("imaging_mode", "CULTURE_PLATE")
    g_tag = ""
    if mode41 == "HEMOCYTOMETER_GRID":
        gi = r41.get("grid_info", {})
        g_tag = f"[GRID p={gi.get('grid_pitch_px',0):.0f}px] "
    lbl41 = (
        f"PAT v4.1 {g_tag}| Cells:{r41['cell_count_total']} (Sp:{r41['spread_live_count']} Rn:{r41['rounded_live_count']} D:{r41['cell_count_dead']}) "
        f"| Deb:{r41['coarse_debris_count']} | Confl:{r41['true_confluency_pct']:.1f}% | "
        f"Contam:{'YES!' if r41['is_contaminated'] else 'CLEAN'}"
    )

    xs = [10, 10 + tw + gap, 10 + (tw + gap) * 2]
    cv2.putText(canvas, f"Original ({w}x{h})", (xs[0], 56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (185, 205, 225), 1, cv2.LINE_AA)
    cv2.putText(canvas, lbl40, (xs[1], 56), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 195, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, lbl41, (xs[2], 56), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 255, 165), 1, cv2.LINE_AA)

    canvas[hdr_h : hdr_h + target_h, xs[0] : xs[0] + tw] = p1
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
        "v40_cells_mean": round(float(np.mean([r["v40_cells"] for r in sub])), 2),
        "v41_cells_mean": round(float(np.mean([r["v41_cells"] for r in sub])), 2),
        "v40_spread_mean": round(float(np.mean([r["v40_spread"] for r in sub])), 2),
        "v41_spread_mean": round(float(np.mean([r["v41_spread"] for r in sub])), 2),
        "v40_rounded_mean": round(float(np.mean([r["v40_rounded"] for r in sub])), 2),
        "v41_rounded_mean": round(float(np.mean([r["v41_rounded"] for r in sub])), 2),
        "v40_dead_mean": round(float(np.mean([r["v40_dead"] for r in sub])), 2),
        "v41_dead_mean": round(float(np.mean([r["v41_dead"] for r in sub])), 2),
        "v40_coarse_deb_mean": round(float(np.mean([r["v40_coarse_deb"] for r in sub])), 2),
        "v41_coarse_deb_mean": round(float(np.mean([r["v41_coarse_deb"] for r in sub])), 2),
        "v40_confluency_mean_pct": round(float(np.mean([r["v40_confl"] for r in sub])), 2),
        "v41_confluency_mean_pct": round(float(np.mean([r["v41_confl"] for r in sub])), 2),
        "v40_false_contam_count": int(sum(1 for r in sub if r["v40_contam"])),
        "v40_false_contam_rate_pct": round(float(100.0 * np.mean([r["v40_contam"] for r in sub])), 2),
        "v41_false_contam_count": int(sum(1 for r in sub if r["v41_contam"])),
        "v41_false_contam_rate_pct": round(float(100.0 * np.mean([r["v41_contam"] for r in sub])), 2),
    }


def main() -> None:
    print("=========================================================================", flush=True)
    print("  Step 4: SafetyNet-PAT v4.1 Verification & Fixed Gallery (#01~#06 + #09)", flush=True)
    print("=========================================================================", flush=True)

    # Verify v3 frozen weights 100% untouched
    v3_sha = _sha256_file(DEFAULT_PAT_V3_WEIGHTS)
    can_sha = _sha256_file(DEFAULT_PAT_CANONICAL_WEIGHTS)
    v41_sha = _sha256_file(DEFAULT_PAT_V4_WEIGHTS)
    assert v3_sha == "d5a0d28345a9c80025fd8362da3ce341f40e63efb966be6c579a652e91df4113"
    assert can_sha == "be104dd347ebc80a2d34defc492a60962e0cdaf9fa9476a1f33eac901c492f12"
    print(f"[Integrity] Frozen v3 & Canonical verified unchanged. v4.1 SHA-256={v41_sha[:16]}...", flush=True)

    s1_shared = SafetyNetPredictor(pat_weights_path=DEFAULT_PAT_CANONICAL_WEIGHTS)
    p40 = PATv4Predictor(v4_weights_path=V4_0_BACKUP_WEIGHTS, stage1_predictor=s1_shared)
    p41 = PATv4Predictor(v4_weights_path=DEFAULT_PAT_V4_WEIGHTS, stage1_predictor=s1_shared)
    assert p41.total_parameters() <= 4_500_000
    print(f"[Model] PAT v4.1 Total Parameters: {p41.total_parameters():,} (<= 4.5M)", flush=True)

    # 1) Public Test Vault (n=192)
    print("\n[4A] Evaluating PAT v4.1 on Public Test Vault (n=192)...", flush=True)
    pub_v41 = eval_public_benchmark_v4(p41)
    print(json.dumps(pub_v41, indent=2), flush=True)

    # 2) HCT116_Locked_Test (n=81) — STRICTLY stratifying HEMOCYTOMETER_GRID vs PURE_CULTURE_PLATE!
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    locked_items = [r for r in manifest["samples"] if r["split"] == "locked_test"]
    assert all(r["split"] == "locked_test" and "locked_test" in r["local_cache_path"] for r in locked_items)
    print(f"\n[4B] Evaluating PAT v4.0 vs PAT v4.1 on HCT116_Locked_Test (n={len(locked_items)})...", flush=True)

    audit_map = {fn: tag for tag, fn in TARGET_AUDIT_FILES}
    records: List[Dict[str, Any]] = []
    blank_cnt = 0
    v41_lats: List[float] = []
    fixed_gallery_paths: List[str] = []

    for item in locked_items:
        p_local = ROOT_DIR / item["local_cache_path"]
        img_raw = cv2.imread(str(p_local), cv2.IMREAD_COLOR)
        img_cmp, _ = crop_constant_letterbox(img_raw)
        if float(np.std(cv2.cvtColor(img_cmp, cv2.COLOR_BGR2GRAY))) < 2.0:
            blank_cnt += 1
            continue

        # PAT v4.0 (pre-fix, allow_grid_mode=False)
        r40 = p40.analyze_v4([img_raw], magnification="10x", alpha=0.05, enable_hud_mask=False, seamless_stitch=True, allow_grid_mode=False)
        # PAT v4.1 (full grid-aware + sphere-restored + clean-baseline conformal)
        t0 = time.perf_counter()
        r41 = p41.analyze_v4([img_raw], magnification="10x", alpha=0.05, enable_hud_mask=False, seamless_stitch=True, allow_grid_mode=True)
        v41_lats.append((time.perf_counter() - t0) * 1000.0)

        rel = str(item["rel_path"])
        is_susp_name = any(k in rel for k in ("계대 후", "부유후", "계대배양 후", "입고 직전"))
        rec = {
            "local_name": p_local.name,
            "group": item["group"],
            "rel_path": rel,
            "imaging_mode_v41": r41.get("imaging_mode", "CULTURE_PLATE"),
            "grid_info": r41.get("grid_info", {}),
            "is_post_passage_name": is_susp_name,
            "v40_cells": int(r40["cell_count_total"]),
            "v40_spread": int(r40["spread_live_count"]),
            "v40_rounded": int(r40["rounded_live_count"]),
            "v40_dead": int(r40["cell_count_dead"]),
            "v40_coarse_deb": int(r40["coarse_debris_count"]),
            "v40_confl": float(r40["true_confluency_pct"]),
            "v40_contam": bool(r40["is_contaminated"]),
            "v41_cells": int(r41["cell_count_total"]),
            "v41_spread": int(r41["spread_live_count"]),
            "v41_rounded": int(r41["rounded_live_count"]),
            "v41_dead": int(r41["cell_count_dead"]),
            "v41_coarse_deb": int(r41["coarse_debris_count"]),
            "v41_fine_deb": int(r41["fine_debris_count"]),
            "v41_media_status": str(r41["media_cleanliness_status"]),
            "v41_confl": float(r41["true_confluency_pct"]),
            "v41_contam": bool(r41["is_contaminated"]),
            "v41_risk": float(r41["risk_score"]),
            "v41_p": float(r41["conformal_p_value"]),
        }
        records.append(rec)

        if p_local.name in audit_map:
            tag = audit_map[p_local.name]
            out_png = FIXED_GALLERY_DIR / f"fixed_{tag}_{p_local.name}"
            title = f"PAT v4.0 -> v4.1 Audit [{tag.upper()} | group={item['group']} | {p_local.name}]"
            _compose_v40_vs_v41_panel(img_cmp, r40, r41, title, out_png)
            fixed_gallery_paths.append(str(out_png.relative_to(ROOT_DIR)))

    grid_recs = [r for r in records if r["imaging_mode_v41"] == "HEMOCYTOMETER_GRID"]
    plate_recs = [r for r in records if r["imaging_mode_v41"] != "HEMOCYTOMETER_GRID"]
    post_pass_plates = [r for r in plate_recs if r["is_post_passage_name"]]
    adherent_plates = [r for r in plate_recs if not r["is_post_passage_name"]]

    by_group_plate: Dict[str, Any] = {}
    for g in sorted({r["group"] for r in plate_recs}):
        by_group_plate[g] = _agg_subset([r for r in plate_recs if r["group"] == g])

    summary = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "integrity": {
            "v3_sha256": v3_sha,
            "canonical_sha256": can_sha,
            "v4_1_sha256": v41_sha,
            "total_parameters": p41.total_parameters(),
        },
        "public_vault_v4_1": pub_v41,
        "hct116_locked_test_v4_1": {
            "total_locked": len(locked_items),
            "blank_rejected": blank_cnt,
            "valid_total": len(records),
            "v41_latency_p50_ms": round(float(np.median(v41_lats)), 2),
            "v41_latency_p95_ms": round(float(np.percentile(v41_lats, 95)), 2),
            "all_valid": _agg_subset(records),
            "hemocytometer_grid_cohort": _agg_subset(grid_recs),
            "pure_culture_plate_cohort": _agg_subset(plate_recs),
            "post_passage_sphere_plates": _agg_subset(post_pass_plates),
            "adherent_culture_plates": _agg_subset(adherent_plates),
            "pure_culture_plate_by_group": by_group_plate,
            "detected_grid_files": [
                {
                    "local_name": r["local_name"],
                    "rel_path": r["rel_path"],
                    "grid_info": r["grid_info"],
                    "v40_cells": r["v40_cells"],
                    "v41_cells": r["v41_cells"],
                    "v41_rounded_live": r["v41_rounded"],
                    "v41_dead": r["v41_dead"],
                }
                for r in grid_recs
            ],
            "fixed_gallery_files": sorted(fixed_gallery_paths),
            "audited_6_details": [r for r in records if r["local_name"] in audit_map],
            "per_image_records": records,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_JSON_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Concise console summary
    p_view = {k: v for k, v in summary["hct116_locked_test_v4_1"].items() if k != "per_image_records"}
    print("\n[4B] HCT116_Locked_Test Stratified Summary (v4.0 vs v4.1):", flush=True)
    print(json.dumps(p_view, indent=2, ensure_ascii=False), flush=True)
    print(f"\n[Done] Saved -> {EVAL_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
