"""
SafetyNet-PAT v6.0 Objective International Academic Benchmark Audit (src/eval_academic_standards.py).

100% FROZEN EVALUATION:
  - Does NOT modify or tune any weight file (safety_net_pat_v6.pt, safety_net_universal.pt, etc.)
    or any model inference file (src/pat_v6_model.py, src/predictor.py, etc.).
  - Strictly READ-ONLY against data/test_vault_pat_v3/samples/, data/public_train_v3/, and weights.
  - Reports every regime honestly without adjustment, including high-IoU (0.75..0.95) drops,
    magnification='auto' mis-routing, and stained/fluorescence domain limits.

5-Step Academic Audit -> experiments/academic_benchmark_v6/:
  Step 1: Official External Benchmarks + Triple Zero-Leakage SHA-256 Cross-Verification
          - Dataset 1: LIVECell Official Test Split (Nature Methods 2021), 8 cell lines x 30 = 240 images
          - Dataset 2: NeurIPS 2022 CellSeg Official Labeled Tuning Split (Nature Methods 2024), 101 images
  Step 2 (Track 1): Official Hungarian IoU Matching (`cellpose.metrics.average_precision`)
          - Cellpose-cyto3 (diameter=None), Cellpose-livecell (livecell_cp3),
            SafetyNet-PAT v6.0 (Frozen, magnification='10x' and 'auto')
          - AP_50, AP_75, mAP_50_95, Instance F1@0.50, Precision@0.50, Recall@0.50, Latency, 1000x Bootstrap 95% CI
  Step 3 (Track 2): Fair Ablation Panoptic Quality (Kirillov CVPR 2019 / Metrics Reloaded NM 2024)
          & Open-Set Error A-OSE / Wilderness Impact (Dhamija CVPR 2020)
          on Synthetic Perturbation Stress Benchmark (test_vault_pat_v3, n=192):
          1. Cellpose-cyto3 (Raw)
          2. Cellpose-livecell (Raw)
          3. Cellpose-cyto3 + Physical Gate (identical min_area & In-Focus sharpness filter to PAT v6.0)
          4. Cellpose-cyto3 + PAT Stage-3 Classifier (hybrid: cyto3 masks + frozen PAT v6.0 6-state head)
          5. SafetyNet-PAT v6.0 (4.48M unified engine)
          + Clopper-Pearson Exact 95% CI on Contamination Sensitivity/Specificity (33 pos / 159 neg)
  Step 4 (Track 3): Selective Prediction Risk-Coverage Curve & AURC (Geifman & El-Yaniv NeurIPS 2017)
          - 40 LIVECell test images (5/cell line) x 6 Gaussian defocus blur levels (sigma=0,1,2,3,5,8 px -> 240 FOVs)
          - PAT v6.0 FOV Boundary Acuity SNR vs Cellpose-cyto3 mean cellprob confidence
          - Coverage 10%..100% vs Risk (1 - F1@0.50 and Normalized Count Error) & AURC / E-AURC
  Step 5: Raw JSON, 4 Publication-Grade 300 DPI Figures, Objective Report (ACADEMIC_BENCHMARK_REPORT.md)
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
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTHONUNBUFFERED", "1")
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Prefer workspace-local Cellpose model cache if present (works inside sandbox)
_LOCAL_CP_CACHE = ROOT_DIR / "data" / "_open_raw_cache" / "cellpose_models"
if _LOCAL_CP_CACHE.exists() and not os.environ.get("CELLPOSE_LOCAL_MODELS_PATH"):
    os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = str(_LOCAL_CP_CACHE)

import cv2
import numpy as np
import scipy.ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta as beta_dist
import torch
from PIL import Image
from cellpose.metrics import average_precision as cp_average_precision

from evaluate_pat_v3 import _verify_and_load_vault
from src.audit_sota_baselines import CellposeRunner, _render_instance_mask_overlay
from src.journal_plots import Axes, Canvas300, PALETTE
from src.pat_v4_model import compute_v4_microbe_evidence, run_seamless_full_fov_stitching
from src.pat_v4_optics import extract_v4_object_features, preprocess_v4_frame
from src.pat_v6_model import DEFAULT_PAT_V6_WEIGHTS, PATv6Predictor
from src.pat_v6_optics import (
    evaluate_fov_focus_gate,
    evaluate_object_focus_metrics,
    extract_pat_v6_inputs,
)
from src.predictor import DEFAULT_UNIVERSAL_WEIGHTS


# =============================================================================
# Constants & Paths
# =============================================================================
BENCH_ROOT = ROOT_DIR / "data" / "official_benchmarks"
LIVECELL_DIR = BENCH_ROOT / "livecell_official_test_240"
NEURIPS_DIR = BENCH_ROOT / "neurips2022_cellseg"
RAW_CACHE_DIR = ROOT_DIR / "data" / "_open_raw_cache"
PUBLIC_TRAIN_DIRS = [
    ROOT_DIR / "data" / "public_train_v3",
    ROOT_DIR / "data" / "public_train",
]
VAULT_DIR = ROOT_DIR / "data" / "test_vault_pat_v3" / "samples"

OUT_DIR = ROOT_DIR / "experiments" / "academic_benchmark_v6"
FIG_DIR = OUT_DIR / "figures"
CACHE_DIR = OUT_DIR / "_cache"

LIVECELL_LINES = ["A172", "BT474", "BV2", "Huh7", "MCF7", "SHSY5Y", "SKOV3", "SkBr3"]
IOU_THRESHOLDS = [round(0.50 + 0.05 * k, 2) for k in range(10)]  # [0.50, 0.55, ..., 0.95]
DEFOCUS_SIGMAS = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0]
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# =============================================================================
# Core Utility Functions (Hashing, Mask Relabeling, Bootstrap CI, Clopper-Pearson)
# =============================================================================
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def read_image_bgr(path: Path) -> np.ndarray:
    """Unicode-safe single-process image loader returning BGR uint8."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        im = Image.open(path)
        arr = np.asarray(im)
        img = arr
    if img.ndim == 2:
        if img.dtype != np.uint8:
            img = _normalize_to_u8(img)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.dtype != np.uint8:
        img = _normalize_to_u8(img)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.shape[2] > 3:
        return img[:, :, :3].copy()
    return img


def _normalize_to_u8(arr: np.ndarray) -> np.ndarray:
    f = arr.astype(np.float64)
    lo, hi = float(np.percentile(f, 0.5)), float(np.percentile(f, 99.5))
    if hi <= lo + 1e-8:
        lo, hi = float(f.min()), float(f.max())
    if hi <= lo + 1e-8:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip((f - lo) / (hi - lo) * 255.0, 0.0, 255.0)
    return scaled.astype(np.uint8)


def read_label_mask(path: Path) -> np.ndarray:
    """Read official integer instance GT mask (.npy, .npz, .tif, .tiff, .png) as compact int32."""
    suf = path.suffix.lower()
    if suf == ".npy":
        m = np.load(str(path))
    elif suf == ".npz":
        z = np.load(str(path))
        m = z[z.files[0]]
    else:
        im = Image.open(path)
        m = np.asarray(im)
        if m.ndim == 3:
            # Handle rare RGB-encoded masks or extra channel
            if m.shape[2] >= 3 and not (np.array_equal(m[:, :, 0], m[:, :, 1]) and np.array_equal(m[:, :, 0], m[:, :, 2])):
                m = m[:, :, 0].astype(np.int32) + (m[:, :, 1].astype(np.int32) << 8) + (m[:, :, 2].astype(np.int32) << 16)
            else:
                m = m[:, :, 0]
    return relabel_compact(m)


def relabel_compact(mask: np.ndarray) -> np.ndarray:
    """Strictly relabel instance mask to contiguous IDs 0, 1, ..., N (required by cellpose.metrics.average_precision)."""
    m = np.asarray(mask)
    if m.size == 0:
        return np.zeros_like(m, dtype=np.int32)
    m_i32 = m.astype(np.int32, copy=False)
    uids = np.unique(m_i32)
    uids = uids[uids > 0]
    if len(uids) == 0:
        return np.zeros(m_i32.shape, dtype=np.int32)
    if uids[0] == 1 and uids[-1] == len(uids):
        return m_i32.copy()
    max_id = int(uids[-1])
    if max_id < 2_000_000:
        lut = np.zeros(max_id + 1, dtype=np.int32)
        lut[uids] = np.arange(1, len(uids) + 1, dtype=np.int32)
        return lut[np.maximum(m_i32, 0)]
    out = np.zeros(m_i32.shape, dtype=np.int32)
    for new_id, old_id in enumerate(uids, start=1):
        out[m_i32 == old_id] = new_id
    return out


def rasterize_pat_objects_to_masks(
    res: Dict[str, Any],
    orig_hw: Tuple[int, int],
    keep_pred_classes: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, Dict[int, int]]:
    """
    Reconstruct pixel-aligned (H, W) int32 instance mask + {inst_id: pred_class} map
    strictly from unmodified frozen PATv6Predictor.analyze_v6() output dict.
    Accounts for letterbox_box offset if preprocess_v4_frame trimmed constant pillars.
    """
    h, w = orig_hw
    inst_mask = np.zeros((h, w), dtype=np.int32)
    id_to_cls: Dict[int, int] = {}

    objs = res.get("objects", [])
    if not objs:
        return inst_mask, id_to_cls

    ox, oy = 0.0, 0.0
    if res.get("letterbox_cropped", False) and "letterbox_box" in res:
        lb = res["letterbox_box"]
        if len(lb) >= 2:
            ox, oy = float(lb[0]), float(lb[1])

    keep_set = set(keep_pred_classes) if keep_pred_classes is not None else None
    # Draw larger objects first so smaller adjacent cells are never overwritten by polygon approximation
    indexed = []
    for o in objs:
        pc = int(o.get("pred_class", 0))
        if keep_set is not None and pc not in keep_set:
            continue
        indexed.append((float(o.get("area_px", 0.0)), pc, o))
    indexed.sort(key=lambda t: t[0], reverse=True)

    nxt_id = 1
    for _, pc, o in indexed:
        poly = o.get("contour", [])
        drawn = False
        if isinstance(poly, list) and len(poly) >= 3:
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] = np.clip(np.rint(pts[:, 0] + ox), 0, w - 1)
            pts[:, 1] = np.clip(np.rint(pts[:, 1] + oy), 0, h - 1)
            pts_i = pts.astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(inst_mask, [pts_i], nxt_id)
            drawn = True
        else:
            bb = o.get("bbox", None)
            if bb and len(bb) == 4:
                x1 = int(np.clip(round(bb[0] + ox), 0, w - 1))
                y1 = int(np.clip(round(bb[1] + oy), 0, h - 1))
                x2 = int(np.clip(round(bb[2] + ox), x1, w - 1))
                y2 = int(np.clip(round(bb[3] + oy), y1, h - 1))
                cx_e, cy_e = (x1 + x2) // 2, (y1 + y2) // 2
                rx_e, ry_e = max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)
                cv2.ellipse(inst_mask, (cx_e, cy_e), (rx_e, ry_e), 0, 0, 360, nxt_id, -1)
                drawn = True
        if drawn:
            id_to_cls[nxt_id] = pc
            nxt_id += 1

    # Compactly relabel in case any tiny polygon got completely overwritten
    present = np.unique(inst_mask)
    present = present[present > 0]
    if len(present) == 0:
        return np.zeros((h, w), dtype=np.int32), {}
    if len(present) == nxt_id - 1 and present[-1] == len(present):
        return inst_mask, id_to_cls
    lut = np.zeros(nxt_id, dtype=np.int32)
    new_map: Dict[int, int] = {}
    for new_i, old_i in enumerate(present, start=1):
        lut[int(old_i)] = new_i
        new_map[new_i] = id_to_cls[int(old_i)]
    return lut[inst_mask], new_map


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "n": 0}
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n == 1:
        return {"mean": round(mean_v, 4), "std": 0.0, "ci95_lo": round(mean_v, 4), "ci95_hi": round(mean_v, 4), "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "n": int(n),
    }


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Dict[str, Any]:
    """Exact binomial Clopper-Pearson (1 - alpha) confidence interval."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate": 0.0, "rate_pct": 0.0, "ci95_lo_pct": 0.0, "ci95_hi_pct": 100.0}
    rate = float(k) / float(n)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(rate, 4),
        "rate_pct": round(rate * 100.0, 2),
        "ci95_lo_pct": round(lo * 100.0, 2),
        "ci95_hi_pct": round(hi * 100.0, 2),
    }


def eval_single_image_official_ap(gt_mask: np.ndarray, pred_mask: np.ndarray) -> Dict[str, Any]:
    """
    Evaluate one image using the official `cellpose.metrics.average_precision` Hungarian IoU matcher
    across IoU thresholds [0.50, 0.55, ..., 0.95].
    """
    gt_c = relabel_compact(gt_mask)
    pr_c = relabel_compact(pred_mask)
    n_true = int(gt_c.max())
    n_pred = int(pr_c.max())

    if n_true == 0 and n_pred == 0:
        ap = np.ones(len(IOU_THRESHOLDS), dtype=np.float32)
        tp = np.zeros(len(IOU_THRESHOLDS), dtype=np.float32)
        fp = np.zeros(len(IOU_THRESHOLDS), dtype=np.float32)
        fn = np.zeros(len(IOU_THRESHOLDS), dtype=np.float32)
    else:
        ap, tp, fp, fn = cp_average_precision(gt_c, pr_c, threshold=IOU_THRESHOLDS)
        ap = np.nan_to_num(ap, nan=0.0)

    tp50 = float(tp[0])
    fp50 = float(fp[0])
    fn50 = float(fn[0])
    prec50 = tp50 / (tp50 + fp50) if (tp50 + fp50) > 0 else (1.0 if n_true == 0 else 0.0)
    rec50 = tp50 / (tp50 + fn50) if (tp50 + fn50) > 0 else (1.0 if n_pred == 0 else 0.0)
    f1_50 = (2.0 * tp50 / (2.0 * tp50 + fp50 + fn50)) if (2.0 * tp50 + fp50 + fn50) > 0 else 1.0

    return {
        "n_true": n_true,
        "n_pred": n_pred,
        "ap_curve": [round(float(x), 5) for x in ap],
        "ap_50": float(ap[0]),
        "ap_75": float(ap[5]),
        "map_50_95": float(np.mean(ap)),
        "f1_50": float(f1_50),
        "precision_50": float(prec50),
        "recall_50": float(rec50),
        "tp_50": int(round(tp50)),
        "fp_50": int(round(fp50)),
        "fn_50": int(round(fn50)),
    }


def aggregate_track1_records(records: List[Dict[str, Any]], seed: int = 42) -> Dict[str, Any]:
    if not records:
        return {"n_images": 0}
    ap50s = [r["ap_50"] for r in records]
    ap75s = [r["ap_75"] for r in records]
    maps = [r["map_50_95"] for r in records]
    f1s = [r["f1_50"] for r in records]
    precs = [r["precision_50"] for r in records]
    recs = [r["recall_50"] for r in records]
    lats = [r["latency_ms"] for r in records]
    ap_mat = np.array([r["ap_curve"] for r in records], dtype=np.float64)

    tot_tp = sum(int(r["tp_50"]) for r in records)
    tot_fp = sum(int(r["fp_50"]) for r in records)
    tot_fn = sum(int(r["fn_50"]) for r in records)
    tot_gt = sum(int(r["n_true"]) for r in records)
    tot_pr = sum(int(r["n_pred"]) for r in records)
    micro_prec = tot_tp / max(1, tot_tp + tot_fp)
    micro_rec = tot_tp / max(1, tot_tp + tot_fn)
    micro_f1 = (2.0 * tot_tp) / max(1, 2 * tot_tp + tot_fp + tot_fn)
    micro_ap50 = tot_tp / max(1, tot_tp + tot_fp + tot_fn)

    return {
        "n_images": len(records),
        "total_gt_instances": int(tot_gt),
        "total_pred_instances": int(tot_pr),
        "ap_50": bootstrap_ci(ap50s, n_boot=1000, seed=seed),
        "ap_75": bootstrap_ci(ap75s, n_boot=1000, seed=seed + 1),
        "map_50_95": bootstrap_ci(maps, n_boot=1000, seed=seed + 2),
        "f1_50": bootstrap_ci(f1s, n_boot=1000, seed=seed + 3),
        "precision_50": bootstrap_ci(precs, n_boot=1000, seed=seed + 4),
        "recall_50": bootstrap_ci(recs, n_boot=1000, seed=seed + 5),
        "ap_curve_mean": {f"{t:.2f}": round(float(ap_mat[:, k].mean()), 4) for k, t in enumerate(IOU_THRESHOLDS)},
        "micro_pooled_50": {
            "tp": int(tot_tp),
            "fp": int(tot_fp),
            "fn": int(tot_fn),
            "ap_50": round(float(micro_ap50), 4),
            "f1_50": round(float(micro_f1), 4),
            "precision_50": round(float(micro_prec), 4),
            "recall_50": round(float(micro_rec), 4),
        },
        "latency_ms": {
            "mean": round(float(np.mean(lats)), 2),
            "p50": round(float(np.percentile(lats, 50)), 2),
            "p95": round(float(np.percentile(lats, 95)), 2),
        },
    }


# =============================================================================
# Step 1: Official External Datasets + Triple Zero-Leakage Verification
# =============================================================================
def _build_train_leakage_index() -> Dict[str, Any]:
    """Index ALL filenames, meta.json sources, file SHA-256, and pixel SHA-256 from public_train_v3 & public_train."""
    print("[Step 1] Indexing local training corpus (public_train_v3 + public_train) for Zero-Leakage audit...", flush=True)
    t0 = time.perf_counter()
    train_file_sha: set[str] = set()
    train_pix_sha: set[str] = set()
    train_names: set[str] = set()
    train_sources: set[str] = set()
    n_img_files = 0
    n_meta_files = 0

    for td in PUBLIC_TRAIN_DIRS:
        if not td.exists():
            continue
        for p in td.rglob("*"):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf in IMG_EXTS:
                n_img_files += 1
                train_names.add(p.name.lower())
                train_names.add(p.stem.lower())
                raw = p.read_bytes()
                train_file_sha.add(sha256_bytes(raw))
                arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                if arr is not None:
                    train_pix_sha.add(sha256_array(arr))
            elif p.name == "meta.json":
                n_meta_files += 1
                try:
                    m = json.loads(p.read_text(encoding="utf-8"))
                    src = str(m.get("source", "")).strip()
                    if src:
                        train_sources.add(src.lower())
                        # Strip common prefixes like LIVECell_
                        if src.lower().startswith("livecell_"):
                            clean = src[len("LIVECell_"):]
                            train_sources.add(clean.lower())
                            train_sources.add(Path(clean).stem.lower())
                        train_sources.add(Path(src).stem.lower())
                except Exception:
                    pass

    # Also cross-check against official livecell_coco_train.json filenames
    lc_train_json = RAW_CACHE_DIR / "livecell_coco_train.json"
    lc_train_names: set[str] = set()
    if lc_train_json.exists():
        coco_tr = json.loads(lc_train_json.read_text(encoding="utf-8"))
        for im in coco_tr.get("images", []):
            fn = str(im.get("file_name", ""))
            if fn:
                lc_train_names.add(fn.lower())
                lc_train_names.add(Path(fn).stem.lower())

    print(
        f"  Indexed {n_img_files} train images, {n_meta_files} meta.json files, "
        f"{len(train_sources)} source tags, {len(lc_train_names)//2} LIVECell-train filenames in {time.perf_counter()-t0:.1f}s.",
        flush=True,
    )
    return {
        "n_train_images_scanned": n_img_files,
        "n_train_meta_scanned": n_meta_files,
        "file_sha256": train_file_sha,
        "pixel_sha256": train_pix_sha,
        "filenames": train_names,
        "meta_sources": train_sources,
        "livecell_coco_train_names": lc_train_names,
    }


def _rasterize_coco_polygons(anns: List[Dict[str, Any]], h: int, w: int) -> np.ndarray:
    """Rasterize official LIVECell COCO polygon annotations into compact (H, W) int32 instance mask."""
    # Sort descending by area so smaller cells overlapping edges remain intact
    anns_sorted = sorted(anns, key=lambda a: float(a.get("area", 0.0)), reverse=True)
    mask = np.zeros((h, w), dtype=np.int32)
    nxt = 1
    for ann in anns_sorted:
        seg = ann.get("segmentation", [])
        if not isinstance(seg, list) or len(seg) == 0:
            continue
        drawn = False
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            pts_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts_i], nxt)
            drawn = True
        if drawn:
            nxt += 1
    return relabel_compact(mask)


def prepare_livecell_official_test(train_idx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Step 1A: Prepare LIVECell Official Test Split (seed=42, 8 cell lines x 30 = 240 images)
    from local official S3 cache + prove 0.0% leakage against public_train_v3 & public_train.
    """
    print("\n[Step 1A] Preparing Dataset 1: LIVECell Official Test Split (seed=42, 8x30=240 images)...", flush=True)
    manifest_path = LIVECELL_DIR / "manifest.json"
    coco_test_path = RAW_CACHE_DIR / "livecell_coco_test.json"
    zip_path = RAW_CACHE_DIR / "livecell_images.zip"

    if not coco_test_path.exists() or not zip_path.exists():
        raise FileNotFoundError(
            f"LIVECell official cache missing ({coco_test_path} or {zip_path}). "
            "Please download from official LIVECell S3 first."
        )

    if train_idx is None:
        train_idx = _build_train_leakage_index()

    LIVECELL_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = LIVECELL_DIR / "images"
    msk_dir = LIVECELL_DIR / "masks"
    img_dir.mkdir(exist_ok=True)
    msk_dir.mkdir(exist_ok=True)

    coco = json.loads(coco_test_path.read_text(encoding="utf-8"))
    raw_anns = coco["annotations"]
    ann_iter = raw_anns.values() if isinstance(raw_anns, dict) else raw_anns
    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in ann_iter:
        anns_by_img[int(a["image_id"])].append(a)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zip_test_map: Dict[str, str] = {}
        for zname in zf.namelist():
            if "livecell_test_images/" in zname and zname.lower().endswith(".tif"):
                zip_test_map[Path(zname).name] = zname

        by_line: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for im in coco["images"]:
            fn = str(im["file_name"])
            line = fn.split("_")[0]
            if line in LIVECELL_LINES and fn in zip_test_map and len(anns_by_img[int(im["id"])]) > 0:
                by_line[line].append(im)

        rng = np.random.default_rng(42)
        selected: List[Tuple[str, Dict[str, Any]]] = []
        for line in LIVECELL_LINES:
            pool = sorted(by_line[line], key=lambda x: str(x["file_name"]))
            if len(pool) < 30:
                raise RuntimeError(f"Insufficient LIVECell test images for {line}: {len(pool)} < 30")
            pick_idx = sorted(rng.choice(len(pool), size=30, replace=False).tolist())
            for pi in pick_idx:
                selected.append((line, pool[pi]))

        records: List[Dict[str, Any]] = []
        overlap_fn = 0
        overlap_src = 0
        overlap_coco_tr = 0
        overlap_raw_sha = 0
        overlap_png_sha = 0
        overlap_pix_sha = 0
        total_gt_instances = 0

        for idx, (line, im) in enumerate(selected, start=1):
            fn = str(im["file_name"])
            stem = Path(fn).stem
            zentry = zip_test_map[fn]
            raw_bytes = zf.read(zentry)
            raw_sha = sha256_bytes(raw_bytes)

            img_bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError(f"Failed to decode LIVECell image {zentry}")
            h, w = img_bgr.shape[:2]
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            pix_sha = sha256_array(gray)

            out_img = img_dir / f"{stem}.png"
            out_msk = msk_dir / f"{stem}_gt.npy"
            if not out_img.exists():
                ok, enc = cv2.imencode(".png", img_bgr)
                assert ok
                out_img.write_bytes(enc.tobytes())
            png_sha = sha256_file(out_img)

            if not out_msk.exists():
                gt_mask = _rasterize_coco_polygons(anns_by_img[int(im["id"])], h, w)
                np.save(str(out_msk), gt_mask.astype(np.int32))
            else:
                gt_mask = np.load(str(out_msk)).astype(np.int32)
            n_inst = int(gt_mask.max())
            total_gt_instances += n_inst

            # Triple Zero-Leakage Verification
            if fn.lower() in train_idx["filenames"] or stem.lower() in train_idx["filenames"]:
                overlap_fn += 1
            if fn.lower() in train_idx["meta_sources"] or stem.lower() in train_idx["meta_sources"]:
                overlap_src += 1
            if fn.lower() in train_idx["livecell_coco_train_names"] or stem.lower() in train_idx["livecell_coco_train_names"]:
                overlap_coco_tr += 1
            if raw_sha in train_idx["file_sha256"]:
                overlap_raw_sha += 1
            if png_sha in train_idx["file_sha256"]:
                overlap_png_sha += 1
            if pix_sha in train_idx["pixel_sha256"]:
                overlap_pix_sha += 1

            records.append({
                "idx": idx - 1,
                "cell_line": line,
                "file_name": fn,
                "stem": stem,
                "image_id": int(im["id"]),
                "width": int(w),
                "height": int(h),
                "n_gt_instances": n_inst,
                "n_coco_anns": len(anns_by_img[int(im["id"])]),
                "raw_tif_sha256": raw_sha,
                "png_sha256": png_sha,
                "pixel_sha256": pix_sha,
                "image_path": str(out_img.relative_to(ROOT_DIR)).replace("\\", "/"),
                "mask_path": str(out_msk.relative_to(ROOT_DIR)).replace("\\", "/"),
            })

            if idx % 20 == 0 or idx == len(selected):
                print(f"  [LIVECell Prep] {idx}/{len(selected)} images ready (cum GT instances={total_gt_instances:,})", flush=True)

    leakage = {
        "n_test_images": len(records),
        "n_train_images_checked": train_idx["n_train_images_scanned"],
        "n_train_meta_checked": train_idx["n_train_meta_scanned"],
        "overlap_train_filenames": overlap_fn,
        "overlap_train_meta_sources": overlap_src,
        "overlap_livecell_coco_train": overlap_coco_tr,
        "overlap_raw_tif_sha256": overlap_raw_sha,
        "overlap_png_sha256": overlap_png_sha,
        "overlap_pixel_sha256": overlap_pix_sha,
        "leakage_count": overlap_fn + overlap_src + overlap_coco_tr + overlap_raw_sha + overlap_png_sha + overlap_pix_sha,
        "leakage_pct": 0.0 if (overlap_fn + overlap_src + overlap_coco_tr + overlap_raw_sha + overlap_png_sha + overlap_pix_sha) == 0 else 100.0,
    }
    assert leakage["leakage_count"] == 0, f"DATA LEAKAGE DETECTED in LIVECell test set: {leakage}"

    manifest = {
        "dataset": "LIVECell Official Test Split (Nature Methods 2021)",
        "source_url": "http://livecell-dataset.s3.eu-central-1.amazonaws.com/LIVECell_dataset_2021/annotations/LIVECell/livecell_coco_test.json",
        "sampling": "Stratified 30 images/cell line across 8 cell lines (seed=42)",
        "n_images": len(records),
        "total_gt_instances": int(total_gt_instances),
        "per_line_counts": {ln: sum(1 for r in records if r["cell_line"] == ln) for ln in LIVECELL_LINES},
        "zero_leakage_audit": leakage,
        "samples": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  [LIVECell Zero-Leakage VERIFIED] 0/{len(records)} overlaps (0.0% Leakage) across "
        f"{train_idx['n_train_images_scanned']} train images & {train_idx['n_train_meta_scanned']} meta sources; "
        f"Total GT instances={total_gt_instances:,}.",
        flush=True,
    )
    return manifest


def classify_neurips_modality(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Transparent, deterministic saturation + channel + background luminance classifier
    separating NeurIPS 2022 CellSeg images into:
      - 'label_free_transmitted' (Brightfield / Phase-Contrast / DIC)
      - 'stained_or_fluorescence' (Stained Histology H&E / RGB Fluorescence / Dark-Field Fluorescence)

    Physical criteria:
      1. Stained RGB (H&E / histology / multi-channel RGB fluorescence):
         HSV mean saturation >= 18.0 OR p90 saturation >= 45.0 OR mean max-min RGB channel diff >= 12.0.
      2. Single-channel / grayscale fluorescence:
         Dark empty background (median luminance < 38.0 AND p25 < 25.0) with bright glowing nuclei
         (p99 - median >= 40.0 and positive tail >> negative tail).
         (Note: transmitted light BF/PhC/DIC has bright or mid-gray illuminated background median >= 40.)
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    mean_sat = float(np.mean(sat))
    p90_sat = float(np.percentile(sat, 90.0))

    ch_diff = np.max(img_bgr, axis=2).astype(np.float32) - np.min(img_bgr, axis=2).astype(np.float32)
    mean_ch_diff = float(np.mean(ch_diff))
    p95_ch_diff = float(np.percentile(ch_diff, 95.0))

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    med = float(np.median(gray))
    p25 = float(np.percentile(gray, 25.0))
    p99 = float(np.percentile(gray, 99.0))
    p01 = float(np.percentile(gray, 1.0))

    is_colored = (mean_sat >= 18.0) or (p90_sat >= 45.0) or (mean_ch_diff >= 12.0) or (p95_ch_diff >= 32.0)
    is_dark_fluor = (med < 38.0 and p25 < 25.0 and (p99 - med) >= 35.0)

    if is_colored:
        # Distinguish dark-bg RGB fluorescence vs bright-bg stained histology
        sub_type = "fluorescence_rgb" if med < 55.0 else "stained_histology_or_bright_color"
        cohort = "stained_or_fluorescence"
    elif is_dark_fluor:
        sub_type = "fluorescence_grayscale"
        cohort = "stained_or_fluorescence"
    else:
        sub_type = "label_free_bf_phc_dic"
        cohort = "label_free_transmitted"

    return {
        "cohort": cohort,
        "sub_type": sub_type,
        "mean_sat": round(mean_sat, 2),
        "p90_sat": round(p90_sat, 2),
        "mean_ch_diff": round(mean_ch_diff, 2),
        "gray_median": round(med, 2),
        "gray_p25": round(p25, 2),
        "gray_p99": round(p99, 2),
        "gray_p01": round(p01, 2),
    }


def prepare_neurips_cellseg(train_idx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Step 1B: Extract & catalog NeurIPS 2022 CellSeg Official Labeled Tuning Split (101 images)
    from data/official_benchmarks/neurips2022_cellseg/Tuning.zip and classify modalities.
    """
    print("\n[Step 1B] Preparing Dataset 2: NeurIPS 2022 CellSeg Official Labeled Tuning Split...", flush=True)
    zip_path = NEURIPS_DIR / "Tuning.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 100_000_000:
        raise FileNotFoundError(
            f"NeurIPS 2022 CellSeg Tuning.zip not ready at {zip_path}. "
            "Wait for Zenodo record 10719375 download to complete."
        )

    ext_dir = NEURIPS_DIR / "extracted"
    if not ext_dir.exists() or len(list(ext_dir.rglob("*"))) < 150:
        print(f"  Extracting {zip_path} -> {ext_dir} ...", flush=True)
        ext_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ext_dir)

    # Discover image directory & label directory robustly
    all_files = [p for p in ext_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS and "__MACOSX" not in str(p)]
    img_candidates = [p for p in all_files if "label" not in p.parent.name.lower() and "_label" not in p.stem.lower()]
    lbl_candidates = [p for p in all_files if "label" in p.parent.name.lower() or "_label" in p.stem.lower()]

    lbl_by_key: Dict[str, Path] = {}
    for lp in lbl_candidates:
        st = lp.stem
        key = st[:-6] if st.lower().endswith("_label") else st
        lbl_by_key[key] = lp

    pairs: List[Tuple[Path, Path]] = []
    for ip in sorted(img_candidates, key=lambda x: x.name):
        key = ip.stem
        if key in lbl_by_key:
            pairs.append((ip, lbl_by_key[key]))

    if len(pairs) < 80:
        raise RuntimeError(f"Expected ~101 image/label pairs in NeurIPS CellSeg Tuning.zip, found {len(pairs)}")

    if train_idx is None:
        train_idx = _build_train_leakage_index()

    records: List[Dict[str, Any]] = []
    overlap_sha = 0
    total_gt = 0
    cohort_cnt: Counter = Counter()
    sub_cnt: Counter = Counter()

    for idx, (ip, lp) in enumerate(pairs, start=1):
        img_bgr = read_image_bgr(ip)
        gt_mask = read_label_mask(lp)
        h, w = img_bgr.shape[:2]
        assert gt_mask.shape[:2] == (h, w), f"Shape mismatch {ip.name}: img {(h,w)} vs mask {gt_mask.shape}"
        n_inst = int(gt_mask.max())
        total_gt += n_inst

        mod = classify_neurips_modality(img_bgr)
        cohort_cnt[mod["cohort"]] += 1
        sub_cnt[mod["sub_type"]] += 1

        f_sha = sha256_file(ip)
        p_sha = sha256_array(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
        if f_sha in train_idx["file_sha256"] or p_sha in train_idx["pixel_sha256"]:
            overlap_sha += 1

        records.append({
            "idx": idx - 1,
            "file_name": ip.name,
            "stem": ip.stem,
            "width": int(w),
            "height": int(h),
            "n_gt_instances": n_inst,
            "file_sha256": f_sha,
            "pixel_sha256": p_sha,
            "image_path": str(ip.relative_to(ROOT_DIR)).replace("\\", "/"),
            "mask_path": str(lp.relative_to(ROOT_DIR)).replace("\\", "/"),
            **mod,
        })
        if idx % 20 == 0 or idx == len(pairs):
            print(f"  [NeurIPS Prep] {idx}/{len(pairs)} images cataloged (label_free={cohort_cnt['label_free_transmitted']}, stained/fluor={cohort_cnt['stained_or_fluorescence']})", flush=True)

    manifest = {
        "dataset": "NeurIPS 2022 CellSeg Official Labeled Tuning Split (Nature Methods 2024)",
        "source_url": "https://zenodo.org/records/10719375/files/Tuning.zip?download=1",
        "n_images": len(records),
        "total_gt_instances": int(total_gt),
        "cohort_counts": dict(cohort_cnt),
        "sub_type_counts": dict(sub_cnt),
        "zero_leakage_audit": {
            "overlap_train_sha256": overlap_sha,
            "leakage_pct": round(100.0 * overlap_sha / max(1, len(records)), 2),
        },
        "samples": records,
    }
    (NEURIPS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  [NeurIPS Ready] Total={len(records)} | Label-Free Transmitted={cohort_cnt['label_free_transmitted']} | "
        f"Stained/Fluorescence={cohort_cnt['stained_or_fluorescence']} | Subtypes={dict(sub_cnt)} | Leakage={overlap_sha}",
        flush=True,
    )
    return manifest


# =============================================================================
# Step 2: Track 1 — Official Hungarian IoU Pure Cell Segmentation Benchmark
# =============================================================================
def _run_track1_on_dataset(
    dataset_tag: str,
    samples: List[Dict[str, Any]],
    cp: CellposeRunner,
    p6: PATv6Predictor,
    save_qual_cache: bool = False,
) -> Dict[str, Any]:
    """
    Runs Cellpose-cyto3, Cellpose-livecell, PAT v6.0 ('10x'), and PAT v6.0 ('auto')
    on all samples using official `cellpose.metrics.average_precision`.
    """
    print(f"\n[Track 1 | {dataset_tag}] Running 4 frozen models on {len(samples)} images...", flush=True)
    model_keys = ["cellpose_cyto3", "cellpose_livecell", "pat_v6_10x", "pat_v6_auto"]
    per_model_recs: Dict[str, List[Dict[str, Any]]] = {k: [] for k in model_keys}

    # Optional qualitative candidates storage for Fig 4 (LIVECell)
    qual_dir = CACHE_DIR / "qual_masks"
    if save_qual_cache:
        qual_dir.mkdir(parents=True, exist_ok=True)

    for i, s in enumerate(samples, start=1):
        img_bgr = read_image_bgr(ROOT_DIR / s["image_path"])
        gt_mask = read_label_mask(ROOT_DIR / s["mask_path"])
        h, w = img_bgr.shape[:2]
        t_img_start = time.perf_counter()

        # Memory-safe non-overlapping 2048x2048 tiling for extreme Whole-Slide Images
        # (e.g. NeurIPS cell_00101.tif: 10496x8415 with 96,234 GT instances -> dense IoU matrix would require >70GB RAM)
        if max(h, w) > 4096 or int(gt_mask.max()) > 12000:
            tile_sz = 2048
            n_tiles_tot = int(math.ceil(h / tile_sz) * math.ceil(w / tile_sz))
            print(
                f"  [{dataset_tag}] WSI memory-safe tiling for {s['file_name']} ({w}x{h}, GT={int(gt_mask.max()):,}, {n_tiles_tot} tiles)...",
                flush=True,
            )
            agg_tp = {k: np.zeros(len(IOU_THRESHOLDS), dtype=np.float64) for k in model_keys}
            agg_fp = {k: np.zeros(len(IOU_THRESHOLDS), dtype=np.float64) for k in model_keys}
            agg_fn = {k: np.zeros(len(IOU_THRESHOLDS), dtype=np.float64) for k in model_keys}
            agg_nt = {k: 0 for k in model_keys}
            agg_np = {k: 0 for k in model_keys}
            agg_lat = {k: 0.0 for k in model_keys}
            tile_done = 0

            for y0 in range(0, h, tile_sz):
                y1 = min(h, y0 + tile_sz)
                for x0 in range(0, w, tile_sz):
                    x1 = min(w, x0 + tile_sz)
                    t_img = img_bgr[y0:y1, x0:x1]
                    t_gt = relabel_compact(gt_mask[y0:y1, x0:x1])
                    th, tw = t_img.shape[:2]
                    tile_done += 1
                    if th < 32 or tw < 32:
                        continue
                    # Run all 4 frozen models on tile
                    rc3 = cp.run_cyto3(t_img)
                    rlc = cp.run_livecell(t_img, diameter=None)
                    t0 = time.perf_counter()
                    rp10 = p6.analyze_v6([t_img], magnification="10x", alpha=0.05, auto_crop_vignette=False, auto_mask_hud=False, seamless_stitch=True, max_stitch_dim=1280)
                    dt10 = (time.perf_counter() - t0) * 1000.0
                    mp10, _ = rasterize_pat_objects_to_masks(rp10, (th, tw), keep_pred_classes=(1, 2))
                    t0 = time.perf_counter()
                    rpau = p6.analyze_v6([t_img], magnification="auto", alpha=0.05, auto_crop_vignette=False, auto_mask_hud=False, seamless_stitch=True, max_stitch_dim=1280)
                    dtau = (time.perf_counter() - t0) * 1000.0
                    mpau, _ = rasterize_pat_objects_to_masks(rpau, (th, tw), keep_pred_classes=(1, 2))

                    tile_preds = {
                        "cellpose_cyto3": (rc3["masks"], float(rc3["latency_ms"])),
                        "cellpose_livecell": (rlc["masks"], float(rlc["latency_ms"])),
                        "pat_v6_10x": (mp10, dt10),
                        "pat_v6_auto": (mpau, dtau),
                    }
                    n_gt_t = int(t_gt.max())
                    for mk, (pm, lat) in tile_preds.items():
                        pm_c = relabel_compact(pm)
                        n_pr_t = int(pm_c.max())
                        if n_gt_t > 0 or n_pr_t > 0:
                            _, tp_t, fp_t, fn_t = cp_average_precision(t_gt, pm_c, threshold=IOU_THRESHOLDS)
                            agg_tp[mk] += tp_t
                            agg_fp[mk] += fp_t
                            agg_fn[mk] += fn_t
                        agg_nt[mk] += n_gt_t
                        agg_np[mk] += n_pr_t
                        agg_lat[mk] += lat
                    if tile_done % 5 == 0 or tile_done == n_tiles_tot:
                        print(f"    [WSI {s['file_name']}] tile {tile_done}/{n_tiles_tot} done...", flush=True)

            for mk in model_keys:
                den = agg_tp[mk] + agg_fp[mk] + agg_fn[mk]
                ap_c = np.where(den > 0, agg_tp[mk] / den, 0.0)
                tp50, fp50, fn50 = float(agg_tp[mk][0]), float(agg_fp[mk][0]), float(agg_fn[mk][0])
                prec50 = tp50 / (tp50 + fp50) if (tp50 + fp50) > 0 else 0.0
                rec50 = tp50 / (tp50 + fn50) if (tp50 + fn50) > 0 else 0.0
                f1_50 = (2.0 * tp50 / (2.0 * tp50 + fp50 + fn50)) if (2.0 * tp50 + fp50 + fn50) > 0 else 0.0
                rec_wsi = {
                    "idx": s["idx"],
                    "file_name": s["file_name"],
                    "group": s.get("cell_line", s.get("cohort", "all")),
                    "sub_type": s.get("sub_type", s.get("cell_line", "")),
                    "wsi_tiled_2048": True,
                    "n_true": int(agg_nt[mk]),
                    "n_pred": int(agg_np[mk]),
                    "ap_curve": [round(float(x), 5) for x in ap_c],
                    "ap_50": float(ap_c[0]),
                    "ap_75": float(ap_c[5]),
                    "map_50_95": float(np.mean(ap_c)),
                    "f1_50": float(f1_50),
                    "precision_50": float(prec50),
                    "recall_50": float(rec50),
                    "tp_50": int(round(tp50)),
                    "fp_50": int(round(fp50)),
                    "fn_50": int(round(fn50)),
                    "latency_ms": round(float(agg_lat[mk]), 2),
                }
                if mk.startswith("pat_v6"):
                    rec_wsi.update({"mag_regime": "WSI_TILED", "fov_abstained": False, "debris_pred": 0, "microbe_pred": 0})
                per_model_recs[mk].append(rec_wsi)
            print(
                f"  [{dataset_tag}] {i}/{len(samples)} ({s['file_name']}) WSI done in {time.perf_counter()-t_img_start:.1f}s",
                flush=True,
            )
            continue

        # 1) Cellpose-cyto3 (diameter=None)
        r_c3 = cp.run_cyto3(img_bgr)
        m_c3 = eval_single_image_official_ap(gt_mask, r_c3["masks"])
        m_c3.update({
            "idx": s["idx"],
            "file_name": s["file_name"],
            "group": s.get("cell_line", s.get("cohort", "all")),
            "sub_type": s.get("sub_type", s.get("cell_line", "")),
            "latency_ms": float(r_c3["latency_ms"]),
            "est_diam_px": float(r_c3["est_diam_px"]),
        })
        per_model_recs["cellpose_cyto3"].append(m_c3)

        # 2) Cellpose-livecell (livecell_cp3, diameter=None)
        r_lc = cp.run_livecell(img_bgr, diameter=None)
        m_lc = eval_single_image_official_ap(gt_mask, r_lc["masks"])
        m_lc.update({
            "idx": s["idx"],
            "file_name": s["file_name"],
            "group": s.get("cell_line", s.get("cohort", "all")),
            "sub_type": s.get("sub_type", s.get("cell_line", "")),
            "latency_ms": float(r_lc["latency_ms"]),
        })
        per_model_recs["cellpose_livecell"].append(m_lc)

        # 3) SafetyNet-PAT v6.0 (Frozen, magnification='10x' standard)
        t0 = time.perf_counter()
        r_p10 = p6.analyze_v6(
            [img_bgr],
            magnification="10x",
            alpha=0.05,
            auto_crop_vignette=False,
            auto_mask_hud=False,
            seamless_stitch=True,
            max_stitch_dim=1280,
        )
        dt_p10 = (time.perf_counter() - t0) * 1000.0
        pat10_mask, _ = rasterize_pat_objects_to_masks(r_p10, (h, w), keep_pred_classes=(1, 2))
        m_p10 = eval_single_image_official_ap(gt_mask, pat10_mask)
        m_p10.update({
            "idx": s["idx"],
            "file_name": s["file_name"],
            "group": s.get("cell_line", s.get("cohort", "all")),
            "sub_type": s.get("sub_type", s.get("cell_line", "")),
            "latency_ms": round(dt_p10, 2),
            "mag_regime": str(r_p10.get("mag_regime", "")),
            "fov_abstained": bool(r_p10.get("fov_abstained", False)),
            "debris_pred": int(r_p10.get("debris_count", 0)),
            "microbe_pred": int(r_p10.get("microbe_count", 0)),
        })
        per_model_recs["pat_v6_10x"].append(m_p10)

        # 4) SafetyNet-PAT v6.0 (Frozen, magnification='auto')
        t0 = time.perf_counter()
        r_pau = p6.analyze_v6(
            [img_bgr],
            magnification="auto",
            alpha=0.05,
            auto_crop_vignette=False,
            auto_mask_hud=False,
            seamless_stitch=True,
            max_stitch_dim=1280,
        )
        dt_pau = (time.perf_counter() - t0) * 1000.0
        patau_mask, _ = rasterize_pat_objects_to_masks(r_pau, (h, w), keep_pred_classes=(1, 2))
        m_pau = eval_single_image_official_ap(gt_mask, patau_mask)
        m_pau.update({
            "idx": s["idx"],
            "file_name": s["file_name"],
            "group": s.get("cell_line", s.get("cohort", "all")),
            "sub_type": s.get("sub_type", s.get("cell_line", "")),
            "latency_ms": round(dt_pau, 2),
            "mag_regime": str(r_pau.get("mag_regime", "")),
            "fov_abstained": bool(r_pau.get("fov_abstained", False)),
            "debris_pred": int(r_pau.get("debris_count", 0)),
            "microbe_pred": int(r_pau.get("microbe_count", 0)),
        })
        per_model_recs["pat_v6_auto"].append(m_pau)

        if save_qual_cache:
            # Save lightweight compressed masks for potential Fig 4 selection (no re-inference needed later)
            np.savez_compressed(
                qual_dir / f"{s['stem']}.npz",
                c3=r_c3["masks"].astype(np.int16),
                pat10=pat10_mask.astype(np.int16),
            )

        if i % 20 == 0 or i == len(samples) or max(h, w) >= 2000:
            c3_f1 = np.mean([r["f1_50"] for r in per_model_recs["cellpose_cyto3"]])
            lc_f1 = np.mean([r["f1_50"] for r in per_model_recs["cellpose_livecell"]])
            p10_f1 = np.mean([r["f1_50"] for r in per_model_recs["pat_v6_10x"]])
            pau_f1 = np.mean([r["f1_50"] for r in per_model_recs["pat_v6_auto"]])
            print(
                f"  [{dataset_tag}] {i}/{len(samples)} ({s['file_name']} {w}x{h} in {time.perf_counter()-t_img_start:.1f}s) | running F1@0.50: "
                f"cyto3={c3_f1:.4f}, livecell={lc_f1:.4f}, PAT_10x={p10_f1:.4f}, PAT_auto={pau_f1:.4f}",
                flush=True,
            )

    # Aggregate overall & by group
    groups = sorted(set(r["group"] for r in per_model_recs["cellpose_cyto3"]))
    summary: Dict[str, Any] = {"dataset": dataset_tag, "n_images": len(samples), "models": {}}
    for mk in model_keys:
        recs = per_model_recs[mk]
        entry: Dict[str, Any] = {
            "overall": aggregate_track1_records(recs, seed=42),
            "by_group": {g: aggregate_track1_records([r for r in recs if r["group"] == g], seed=100 + gi) for gi, g in enumerate(groups)},
            "per_image": recs,
        }
        if mk.startswith("pat_v6"):
            entry["mag_regime_counts"] = dict(Counter(r["mag_regime"] for r in recs))
            entry["fov_abstained_count"] = int(sum(1 for r in recs if r["fov_abstained"]))
        summary["models"][mk] = entry

    return summary


# =============================================================================
# Step 3: Track 2 — Fair Ablation PQ & Open-Set A-OSE / Wilderness Impact
# =============================================================================
def _compute_pairwise_iou_matrix(gt_mask: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    """Fast exact vectorized pairwise pixel IoU matrix (n_gt x n_pred) via 2D histogram."""
    n_gt = int(gt_mask.max())
    n_pr = int(pred_mask.max())
    if n_gt == 0 or n_pr == 0:
        return np.zeros((n_gt, n_pr), dtype=np.float64)
    gt_f = gt_mask.ravel().astype(np.int64)
    pr_f = pred_mask.ravel().astype(np.int64)
    area_gt = np.bincount(gt_f, minlength=n_gt + 1)[1:].astype(np.float64)
    area_pr = np.bincount(pr_f, minlength=n_pr + 1)[1:].astype(np.float64)
    both = (gt_f > 0) & (pr_f > 0)
    if not np.any(both):
        return np.zeros((n_gt, n_pr), dtype=np.float64)
    stride = n_pr + 1
    codes = gt_f[both] * stride + pr_f[both]
    uniq, cnts = np.unique(codes, return_counts=True)
    inter = np.zeros((n_gt, n_pr), dtype=np.float64)
    gi = (uniq // stride) - 1
    pi = (uniq % stride) - 1
    inter[gi, pi] = cnts.astype(np.float64)
    union = area_gt[:, None] + area_pr[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def _extract_class_instance_mask(
    inst_mask: np.ndarray,
    id_to_cls: Dict[int, int],
    target_classes: Sequence[int],
) -> np.ndarray:
    """Extract compact instance mask containing only instances whose class is in target_classes."""
    tset = set(target_classes)
    keep_ids = [uid for uid, c in id_to_cls.items() if c in tset]
    if not keep_ids:
        return np.zeros(inst_mask.shape, dtype=np.int32)
    max_id = int(inst_mask.max())
    lut = np.zeros(max_id + 1, dtype=np.int32)
    for new_i, old_i in enumerate(sorted(keep_ids), start=1):
        if 0 < old_i <= max_id:
            lut[old_i] = new_i
    return lut[np.maximum(inst_mask, 0)]


def _gt_vault_instances(inst_mask: np.ndarray, cls_mask: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
    """Build exact clean GT (inst_mask, id_to_cls) from test_vault_pat_v3 sample."""
    h, w = inst_mask.shape[:2]
    clean_inst = np.zeros((h, w), dtype=np.int32)
    id_to_cls: Dict[int, int] = {}
    nxt = 1
    for uid in np.unique(inst_mask):
        if uid <= 0:
            continue
        m = inst_mask == uid
        if int(m.sum()) < 6:
            continue
        vals = cls_mask[m]
        vals = vals[vals > 0]
        if len(vals) == 0:
            continue
        c = int(np.bincount(vals).argmax())
        if c not in (1, 2, 3, 4):
            continue
        clean_inst[m] = nxt
        id_to_cls[nxt] = c
        nxt += 1

    # Also capture any unsegmented microbe connected components in cls_mask == 4 not covered by clean_inst
    unseg_mic = ((cls_mask == 4) & (clean_inst == 0)).astype(np.uint8)
    if int(unseg_mic.sum()) >= 6:
        n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(unseg_mic)
        for cid in range(1, n_cc):
            if int(cc_st[cid, cv2.CC_STAT_AREA]) >= 6:
                clean_inst[cc_lbl == cid] = nxt
                id_to_cls[nxt] = 4
                nxt += 1

    return clean_inst, id_to_cls


def _match_panoptic_image(gt_c: np.ndarray, pr_c: np.ndarray, iou_thr: float = 0.50) -> Tuple[int, int, int, float]:
    """Kirillov et al. (CVPR 2019) Panoptic matching for one class in one image (strict IoU > 0.50)."""
    n_gt = int(gt_c.max())
    n_pr = int(pr_c.max())
    if n_gt == 0 or n_pr == 0:
        return 0, n_pr, n_gt, 0.0
    iou = _compute_pairwise_iou_matrix(gt_c, pr_c)
    # Optimal 1-to-1 assignment maximizing IoU
    r_ind, c_ind = linear_sum_assignment(-iou)
    tp = 0
    iou_sum = 0.0
    for r, c in zip(r_ind, c_ind):
        if iou[r, c] > iou_thr:
            tp += 1
            iou_sum += float(iou[r, c])
    fp = n_pr - tp
    fn = n_gt - tp
    return tp, fp, fn, iou_sum


def _eval_open_set_image(
    gt_inst: np.ndarray,
    gt_cls: Dict[int, int],
    pr_inst: np.ndarray,
    pr_cls: Dict[int, int],
) -> Dict[str, int]:
    """
    Dhamija et al. (CVPR 2020) Open-Set Evaluation on one image:
      - Known target classes K = {1: Live, 2: Dead}
      - Unknown / Confounder classes U = {3: Debris, 4: Microbe}
      - A-OSE (IoU >= 0.10): predicted cell (pred in K) NOT matched to any GT cell (IoU > 0.50)
        that overlaps a GT unknown object (gt in U) with IoU >= 0.10.
      - Also reports A-OSE@0.50 and debris vs microbe breakdown, plus TP_K, FP_K, FP_O for Wilderness Impact.
    """
    gt_known = _extract_class_instance_mask(gt_inst, gt_cls, (1, 2))
    gt_debris = _extract_class_instance_mask(gt_inst, gt_cls, (3,))
    gt_microbe = _extract_class_instance_mask(gt_inst, gt_cls, (4,))
    gt_unk = _extract_class_instance_mask(gt_inst, gt_cls, (3, 4))
    pr_known = _extract_class_instance_mask(pr_inst, pr_cls, (1, 2))

    n_pr_k = int(pr_known.max())
    n_gt_k = int(gt_known.max())
    n_gt_u = int(gt_unk.max())
    if n_pr_k == 0:
        return {
            "tp_k": 0, "fp_k_bg": 0, "fn_k": n_gt_k,
            "a_ose_01": 0, "a_ose_05": 0,
            "a_ose_debris_01": 0, "a_ose_microbe_01": 0,
            "n_gt_unknown": n_gt_u,
        }

    # First match predicted cells against known GT cells (IoU > 0.50)
    matched_pr: set[int] = set()
    if n_gt_k > 0:
        iou_k = _compute_pairwise_iou_matrix(gt_known, pr_known)
        r_ind, c_ind = linear_sum_assignment(-iou_k)
        for r, c in zip(r_ind, c_ind):
            if iou_k[r, c] > 0.50:
                matched_pr.add(int(c))
    tp_k = len(matched_pr)
    fn_k = n_gt_k - tp_k

    # For unmatched predicted cells, check overlap with GT unknowns (Debris + Microbe)
    iou_u = _compute_pairwise_iou_matrix(gt_unk, pr_known) if n_gt_u > 0 else np.zeros((0, n_pr_k))
    iou_deb = _compute_pairwise_iou_matrix(gt_debris, pr_known) if int(gt_debris.max()) > 0 else np.zeros((0, n_pr_k))
    iou_mic = _compute_pairwise_iou_matrix(gt_microbe, pr_known) if int(gt_microbe.max()) > 0 else np.zeros((0, n_pr_k))

    a_ose_01 = 0
    a_ose_05 = 0
    a_ose_deb = 0
    a_ose_mic = 0
    fp_k_bg = 0

    for pi in range(n_pr_k):
        if pi in matched_pr:
            continue
        max_u = float(iou_u[:, pi].max()) if iou_u.shape[0] > 0 else 0.0
        max_d = float(iou_deb[:, pi].max()) if iou_deb.shape[0] > 0 else 0.0
        max_m = float(iou_mic[:, pi].max()) if iou_mic.shape[0] > 0 else 0.0
        if max_u >= 0.10:
            a_ose_01 += 1
            if max_m >= max_d and max_m >= 0.10:
                a_ose_mic += 1
            else:
                a_ose_deb += 1
            if max_u >= 0.50:
                a_ose_05 += 1
        else:
            fp_k_bg += 1

    return {
        "tp_k": int(tp_k),
        "fp_k_bg": int(fp_k_bg),
        "fn_k": int(fn_k),
        "a_ose_01": int(a_ose_01),
        "a_ose_05": int(a_ose_05),
        "a_ose_debris_01": int(a_ose_deb),
        "a_ose_microbe_01": int(a_ose_mic),
        "n_gt_unknown": int(n_gt_u),
    }


def _apply_cellpose_physical_gate(
    img_bgr: np.ndarray,
    masks_c3: np.ndarray,
    min_area: int,
) -> Tuple[np.ndarray, Dict[int, int]]:
    """
    Fair Ablation Arm 3: Apply PAT v6.0's EXACT minimum area and In-Focus sharpness gate
    (evaluate_fov_focus_gate + evaluate_object_focus_metrics) to Cellpose-cyto3 masks.
    """
    h, w = img_bgr.shape[:2]
    is_high_res = (max(h, w) >= 700)
    _, _, aux_maps = extract_pat_v6_inputs(img_bgr, work_hw=(h, w))
    fov_focus = evaluate_fov_focus_gate(img_bgr, aux_maps)
    if fov_focus["fov_abstained"]:
        return np.zeros((h, w), dtype=np.int32), {}

    m_c = relabel_compact(masks_c3)
    if int(m_c.max()) == 0:
        return m_c, {}

    out_mask = np.zeros((h, w), dtype=np.int32)
    id_to_cls: Dict[int, int] = {}
    nxt = 1
    slices = ndi.find_objects(m_c)
    for uid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sy, sx = sl
        y1, y2 = sy.start, sy.stop - 1
        x1, x2 = sx.start, sx.stop - 1
        sub_m = (m_c[y1 : y2 + 1, x1 : x2 + 1] == uid)
        if int(sub_m.sum()) < min_area:
            continue
        pad_i = 8
        iy1, iy2 = max(0, y1 - pad_i), min(h, y2 + 1 + pad_i)
        ix1, ix2 = max(0, x1 - pad_i), min(w, x2 + 1 + pad_i)
        other_fg = (m_c[iy1:iy2, ix1:ix2] > 0) & (m_c[iy1:iy2, ix1:ix2] != uid)
        is_isolated = float(other_fg.mean()) < 0.06
        fm = evaluate_object_focus_metrics(
            sub_mask=sub_m,
            bbox_xyxy=(x1, y1, x2, y2),
            band_info=aux_maps,
            is_isolated=is_isolated,
            is_high_res=is_high_res,
            scale_factor=1.0,
        )
        if not fm["in_focus"]:
            continue
        out_mask[y1 : y2 + 1, x1 : x2 + 1][sub_m] = nxt
        id_to_cls[nxt] = 1  # Closed-world cell class (Live)
        nxt += 1

    return out_mask, id_to_cls


@torch.no_grad()
def _run_cellpose_plus_pat_stage3_hybrid(
    img_bgr: np.ndarray,
    masks_c3: np.ndarray,
    p6: PATv6Predictor,
    mag: str = "auto",
    alpha: float = 0.05,
) -> Tuple[np.ndarray, Dict[int, int], bool]:
    """
    Fair Ablation Arm 4: Hybrid Cellpose-cyto3 Segmentation + Frozen PAT v6.0 Stage-3 6-State Classifier.
    Uses Cellpose-cyto3 instance masks directly, extracts PAT v6.0 64-dim biophysical + deep ROI tokens
    via unmodified frozen Stage-1/Stage-2/extract_v4_object_features, classifies with frozen Stage-3 MLP,
    and applies the exact same PAT v6.0 In-Focus gate & Split Conformal contamination verification.
    """
    orig_h, orig_w = img_bgr.shape[:2]
    ref, pm = preprocess_v4_frame(img_bgr, enable_vignette_crop=False, enable_hud_mask=False)
    h, w = ref.shape[:2]
    is_high_res = (max(h, w) >= 700)

    x_5ch, _, aux_maps = extract_pat_v6_inputs(ref, work_hw=(h, w))
    fov_focus = evaluate_fov_focus_gate(ref, aux_maps)
    if fov_focus["fov_abstained"]:
        return np.zeros((orig_h, orig_w), dtype=np.int32), {}, False

    s1_res = p6.s1.predict_clip([ref], magnification=mag)
    s1_risk = float(s1_res["risk_score"])
    s1_hm = s1_res["heatmap"]

    st_out = run_seamless_full_fov_stitching(
        p6.stage2, x_5ch, p6.device,
        patch_size=p6.patch_size, overlap=p6.patch_overlap, chunk_size=4,
    )

    if pm.get("letterbox_cropped", False) and "letterbox_box" in pm:
        lx1, ly1, lx2, ly2 = [int(v) for v in pm["letterbox_box"]]
        inst_w = relabel_compact(masks_c3[ly1:ly2, lx1:lx2])
    else:
        lx1, ly1, lx2, ly2 = 0, 0, orig_w, orig_h
        inst_w = relabel_compact(masks_c3)
    if inst_w.shape != (h, w):
        inst_w = cv2.resize(inst_w.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
        inst_w = relabel_compact(inst_w)

    obj_recs, toks64 = extract_v4_object_features(
        inst_map=inst_w,
        aux_maps=aux_maps,
        sem_probs=st_out["sem_probs"],
        dec_feat=st_out["dec_feat"],
        fg_prob=st_out["fg_prob"],
        flow_pred=st_out["flow_pred"],
        boundary_prob=st_out["boundary_prob"],
        confluency_prob=st_out["confluency_prob"],
        s1_heatmap=s1_hm,
    )

    out_mask = np.zeros((h, w), dtype=np.int32)
    id_to_cls: Dict[int, int] = {}
    probs_3_clean: Optional[np.ndarray] = None

    if len(obj_recs) > 0:
        t_in = torch.from_numpy(toks64).to(p6.device)
        lg = p6.stage3(t_in).float()
        if p6.bg_logit_bias != 0.0:
            lg = lg.clone()
            lg[:, 0] += p6.bg_logit_bias
        if p6.device == "xpu":
            torch.xpu.synchronize()
        probs_3 = torch.softmax(lg, dim=-1).cpu().numpy()
        probs_3_clean = probs_3.copy()

        nxt = 1
        for oi, (rec, pr_row) in enumerate(zip(obj_recs, probs_3)):
            uid = int(rec["inst_id"])
            cls_v4 = int(np.argmax(pr_row))
            x1, y1, x2, y2 = rec["bbox"]
            sub_m = (inst_w[y1 : y2 + 1, x1 : x2 + 1] == uid)

            pad_i = 8
            iy1, iy2 = max(0, y1 - pad_i), min(h, y2 + 1 + pad_i)
            ix1, ix2 = max(0, x1 - pad_i), min(w, x2 + 1 + pad_i)
            other_fg = (inst_w[iy1:iy2, ix1:ix2] > 0) & (inst_w[iy1:iy2, ix1:ix2] != uid)
            is_isolated = float(other_fg.mean()) < 0.06

            f_met = evaluate_object_focus_metrics(
                sub_mask=sub_m,
                bbox_xyxy=(x1, y1, x2, y2),
                band_info=aux_maps,
                is_isolated=is_isolated,
                is_high_res=is_high_res,
                scale_factor=1.0,
            )
            if (not f_met["in_focus"]) and (cls_v4 != 5):
                probs_3_clean[oi, :] = 0.0
                probs_3_clean[oi, 0] = 1.0
                continue
            if cls_v4 == 0:
                continue
            cls_v3 = 1 if cls_v4 in (1, 2) else (cls_v4 - 1)  # 1:Live, 2:Dead, 3:Debris, 4:Microbe
            out_mask[y1 : y2 + 1, x1 : x2 + 1][sub_m] = nxt
            id_to_cls[nxt] = cls_v3
            nxt += 1

    ev_feat = compute_v4_microbe_evidence(s1_risk, st_out["sem_probs"], probs_3_clean, obj_recs)
    conf_logit = float(np.dot(ev_feat, p6.conformal_coef) + p6.conformal_intercept)
    conf_risk = float(1.0 / (1.0 + np.exp(-np.clip(conf_logit, -20.0, 20.0))))
    nonconf = max(0.0, conf_risk - p6.conformal_deadband)
    conformal_p = p6._compute_conformal_pvalue(nonconf)
    is_contam = bool(conformal_p <= float(alpha))
    if (h, w) != (orig_h, orig_w):
        full_mask = np.zeros((orig_h, orig_w), dtype=np.int32)
        full_mask[ly1 : ly1 + h, lx1 : lx1 + w] = out_mask
        return full_mask, id_to_cls, is_contam
    return out_mask, id_to_cls, is_contam


def _aggregate_track2_arm(
    arm_name: str,
    img_records: List[Dict[str, Any]],
    has_contam_head: bool,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute Kirillov Panoptic Quality (SQ, RQ, PQ, mPQ), A-OSE, WI, Clopper-Pearson CI, and 1000x Bootstrap CI."""
    classes = [(1, "live"), (2, "dead"), (3, "debris")]

    def _compute_from_subset(sub: List[Dict[str, Any]]) -> Dict[str, float]:
        out_m: Dict[str, float] = {}
        pqs = []
        for cid, cname in classes:
            tp = sum(r["pq"][cname]["tp"] for r in sub)
            fp = sum(r["pq"][cname]["fp"] for r in sub)
            fn = sum(r["pq"][cname]["fn"] for r in sub)
            iou_s = sum(r["pq"][cname]["iou_sum"] for r in sub)
            sq = (iou_s / tp) if tp > 0 else 0.0
            denom = tp + 0.5 * fp + 0.5 * fn
            rq = (tp / denom) if denom > 0 else 0.0
            pq = sq * rq
            out_m[f"sq_{cname}"] = sq
            out_m[f"rq_{cname}"] = rq
            out_m[f"pq_{cname}"] = pq
            pqs.append(pq)
        out_m["mpq"] = float(np.mean(pqs))

        # Class-agnostic Target Cell (Live U Dead) binary PQ
        tp_b = sum(r["pq_cell_binary"]["tp"] for r in sub)
        fp_b = sum(r["pq_cell_binary"]["fp"] for r in sub)
        fn_b = sum(r["pq_cell_binary"]["fn"] for r in sub)
        iou_b = sum(r["pq_cell_binary"]["iou_sum"] for r in sub)
        sq_b = (iou_b / tp_b) if tp_b > 0 else 0.0
        den_b = tp_b + 0.5 * fp_b + 0.5 * fn_b
        rq_b = (tp_b / den_b) if den_b > 0 else 0.0
        out_m["sq_cell_binary"] = sq_b
        out_m["rq_cell_binary"] = rq_b
        out_m["pq_cell_binary"] = sq_b * rq_b

        # Dhamija CVPR 2020 Open-Set Metrics
        tp_k = sum(r["os"]["tp_k"] for r in sub)
        fp_bg = sum(r["os"]["fp_k_bg"] for r in sub)
        a_ose_01 = sum(r["os"]["a_ose_01"] for r in sub)
        a_ose_05 = sum(r["os"]["a_ose_05"] for r in sub)
        p_k = tp_k / max(1, tp_k + fp_bg)
        p_ku = tp_k / max(1, tp_k + fp_bg + a_ose_01)
        wi = (a_ose_01 / max(1, tp_k + fp_bg)) if (tp_k + fp_bg) > 0 else 0.0
        out_m["a_ose_01"] = float(a_ose_01)
        out_m["a_ose_05"] = float(a_ose_05)
        out_m["wilderness_impact"] = float(wi)
        out_m["p_known"] = float(p_k)
        out_m["p_known_plus_unknown"] = float(p_ku)
        return out_m

    point = _compute_from_subset(img_records)

    # 1,000x Image-Level Bootstrap 95% CI
    n = len(img_records)
    rng = np.random.default_rng(seed)
    boot_keys = ["mpq", "pq_live", "pq_dead", "pq_debris", "pq_cell_binary", "a_ose_01", "wilderness_impact"]
    boot_vals: Dict[str, List[float]] = {k: [] for k in boot_keys}
    for _ in range(1000):
        idxs = rng.integers(0, n, size=n)
        bm = _compute_from_subset([img_records[j] for j in idxs])
        for k in boot_keys:
            boot_vals[k].append(bm[k])

    ci_map = {}
    for k in boot_keys:
        arr = np.asarray(boot_vals[k], dtype=np.float64)
        ci_map[k] = {
            "point": round(float(point[k]), 4),
            "ci95_lo": round(float(np.percentile(arr, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(arr, 97.5)), 4),
        }

    # Exact totals
    per_class_detail: Dict[str, Any] = {}
    for _, cname in classes:
        tp = sum(r["pq"][cname]["tp"] for r in img_records)
        fp = sum(r["pq"][cname]["fp"] for r in img_records)
        fn = sum(r["pq"][cname]["fn"] for r in img_records)
        per_class_detail[cname] = {
            "tp": int(tp), "fp": int(fp), "fn": int(fn),
            "sq": round(float(point[f"sq_{cname}"]), 4),
            "rq": round(float(point[f"rq_{cname}"]), 4),
            "pq": round(float(point[f"pq_{cname}"]), 4),
            "pq_ci95": [ci_map[f"pq_{cname}"]["ci95_lo"], ci_map[f"pq_{cname}"]["ci95_hi"]],
        }

    # Contamination Clopper-Pearson Exact 95% CI
    if has_contam_head:
        tp_c = sum(1 for r in img_records if r["gt_contam"] and r["pred_contam"])
        fp_c = sum(1 for r in img_records if (not r["gt_contam"]) and r["pred_contam"])
        fn_c = sum(1 for r in img_records if r["gt_contam"] and (not r["pred_contam"]))
        tn_c = sum(1 for r in img_records if (not r["gt_contam"]) and (not r["pred_contam"]))
        contam_res = {
            "supported": True,
            "tp": int(tp_c), "fp": int(fp_c), "fn": int(fn_c), "tn": int(tn_c),
            "sensitivity": clopper_pearson_ci(tp_c, tp_c + fn_c),
            "specificity": clopper_pearson_ci(tn_c, tn_c + fp_c),
            "precision": clopper_pearson_ci(tp_c, tp_c + fp_c),
        }
    else:
        contam_res = {"supported": False, "note": "Closed-world cell segmenter without microbial contamination head"}

    lats = [r["latency_ms"] for r in img_records]
    return {
        "arm": arm_name,
        "n_images": n,
        "panoptic_3class": {
            "mPQ": round(float(point["mpq"]), 4),
            "mPQ_ci95": [ci_map["mpq"]["ci95_lo"], ci_map["mpq"]["ci95_hi"]],
            "per_class": per_class_detail,
        },
        "panoptic_cell_binary_agnostic": {
            "SQ": round(float(point["sq_cell_binary"]), 4),
            "RQ": round(float(point["rq_cell_binary"]), 4),
            "PQ": round(float(point["pq_cell_binary"]), 4),
            "PQ_ci95": [ci_map["pq_cell_binary"]["ci95_lo"], ci_map["pq_cell_binary"]["ci95_hi"]],
        },
        "open_set": {
            "a_ose_iou01": int(round(point["a_ose_01"])),
            "a_ose_iou01_ci95": [round(ci_map["a_ose_01"]["ci95_lo"], 1), round(ci_map["a_ose_01"]["ci95_hi"], 1)],
            "a_ose_iou05": int(round(point["a_ose_05"])),
            "a_ose_debris_to_cell": int(sum(r["os"]["a_ose_debris_01"] for r in img_records)),
            "a_ose_microbe_to_cell": int(sum(r["os"]["a_ose_microbe_01"] for r in img_records)),
            "total_gt_confounders": int(sum(r["os"]["n_gt_unknown"] for r in img_records)),
            "wilderness_impact": round(float(point["wilderness_impact"]), 4),
            "wilderness_impact_ci95": [ci_map["wilderness_impact"]["ci95_lo"], ci_map["wilderness_impact"]["ci95_hi"]],
            "p_known": round(float(point["p_known"]), 4),
            "p_known_plus_unknown": round(float(point["p_known_plus_unknown"]), 4),
        },
        "contamination_clopper_pearson": contam_res,
        "latency_ms": {
            "mean": round(float(np.mean(lats)), 2),
            "p50": round(float(np.percentile(lats, 50)), 2),
            "p95": round(float(np.percentile(lats, 95)), 2),
        },
    }


def run_track2_fair_ablation(cp: CellposeRunner, p6: PATv6Predictor) -> Dict[str, Any]:
    """
    Step 3 (Track 2): 5-Arm Fair Ablation Panoptic Quality & Open-Set (A-OSE / WI) Benchmark
    on Synthetic Perturbation Stress Benchmark (test_vault_pat_v3, n=192).
    """
    print("\n[Track 2] Synthetic Perturbation Stress Benchmark (test_vault_pat_v3, n=192): 5-Arm Fair Ablation...", flush=True)
    vault_samples = _verify_and_load_vault()
    min_area_pat = int(p6.flow_params.get("min_area", 14))

    arms = [
        ("cellpose_cyto3_raw", False),
        ("cellpose_livecell_raw", False),
        ("cellpose_cyto3_physical_gate", False),
        ("cellpose_cyto3_pat_stage3_hybrid", True),
        ("pat_v6_unified", True),
    ]
    arm_recs: Dict[str, List[Dict[str, Any]]] = {a: [] for a, _ in arms}

    def _score_arm(
        gt_inst: np.ndarray,
        gt_cls: Dict[int, int],
        pr_inst: np.ndarray,
        pr_cls: Dict[int, int],
        gt_contam: bool,
        pred_contam: bool,
        latency_ms: float,
        sample_name: str,
        cohort: str,
    ) -> Dict[str, Any]:
        pq_dict: Dict[str, Dict[str, float]] = {}
        for cid, cname in [(1, "live"), (2, "dead"), (3, "debris")]:
            gc_m = _extract_class_instance_mask(gt_inst, gt_cls, (cid,))
            pc_m = _extract_class_instance_mask(pr_inst, pr_cls, (cid,))
            tp, fp, fn, iou_s = _match_panoptic_image(gc_m, pc_m, iou_thr=0.50)
            pq_dict[cname] = {"tp": tp, "fp": fp, "fn": fn, "iou_sum": iou_s}

        gc_bin = _extract_class_instance_mask(gt_inst, gt_cls, (1, 2))
        pc_bin = _extract_class_instance_mask(pr_inst, pr_cls, (1, 2))
        tp_b, fp_b, fn_b, iou_b = _match_panoptic_image(gc_bin, pc_bin, iou_thr=0.50)
        os_dict = _eval_open_set_image(gt_inst, gt_cls, pr_inst, pr_cls)
        return {
            "sample": sample_name,
            "cohort": cohort,
            "gt_contam": bool(gt_contam),
            "pred_contam": bool(pred_contam),
            "latency_ms": float(latency_ms),
            "pq": pq_dict,
            "pq_cell_binary": {"tp": tp_b, "fp": fp_b, "fn": fn_b, "iou_sum": iou_b},
            "os": os_dict,
        }

    for i, s in enumerate(vault_samples, start=1):
        sd = VAULT_DIR / s["name"]
        img = s["img"]
        h, w = img.shape[:2]
        inst_raw = np.load(str(sd / "inst_mask.npy"))
        cls_raw = np.load(str(sd / "cls_mask.npy"))
        gt_inst, gt_cls = _gt_vault_instances(inst_raw, cls_raw)
        gt_contam = bool(s["gt_contam"])

        # Arm 1: Cellpose-cyto3 (Raw)
        r_c3 = cp.run_cyto3(img)
        m_c3 = relabel_compact(r_c3["masks"])
        cls_c3 = {uid: 1 for uid in range(1, int(m_c3.max()) + 1)}
        arm_recs["cellpose_cyto3_raw"].append(
            _score_arm(gt_inst, gt_cls, m_c3, cls_c3, gt_contam, False, r_c3["latency_ms"], s["name"], s["cohort"])
        )

        # Arm 2: Cellpose-livecell (Raw)
        r_lc = cp.run_livecell(img, diameter=None)
        m_lc = relabel_compact(r_lc["masks"])
        cls_lc = {uid: 1 for uid in range(1, int(m_lc.max()) + 1)}
        arm_recs["cellpose_livecell_raw"].append(
            _score_arm(gt_inst, gt_cls, m_lc, cls_lc, gt_contam, False, r_lc["latency_ms"], s["name"], s["cohort"])
        )

        # Arm 3: Cellpose-cyto3 + Physical Gate
        t0 = time.perf_counter()
        m_pg, cls_pg = _apply_cellpose_physical_gate(img, m_c3, min_area=min_area_pat)
        dt_pg = float(r_c3["latency_ms"]) + (time.perf_counter() - t0) * 1000.0
        arm_recs["cellpose_cyto3_physical_gate"].append(
            _score_arm(gt_inst, gt_cls, m_pg, cls_pg, gt_contam, False, dt_pg, s["name"], s["cohort"])
        )

        # Arm 4: Cellpose-cyto3 + PAT Stage-3 Classifier (Hybrid)
        t0 = time.perf_counter()
        m_hyb, cls_hyb, contam_hyb = _run_cellpose_plus_pat_stage3_hybrid(
            img, m_c3, p6, mag=s["mag"], alpha=0.05
        )
        dt_hyb = float(r_c3["latency_ms"]) + (time.perf_counter() - t0) * 1000.0
        arm_recs["cellpose_cyto3_pat_stage3_hybrid"].append(
            _score_arm(gt_inst, gt_cls, m_hyb, cls_hyb, gt_contam, contam_hyb, dt_hyb, s["name"], s["cohort"])
        )

        # Arm 5: SafetyNet-PAT v6.0 (4.48M Unified Engine)
        t0 = time.perf_counter()
        r_v6 = p6.analyze_v6(
            [img],
            magnification=s["mag"],
            alpha=0.05,
            auto_crop_vignette=False,
            auto_mask_hud=False,
            seamless_stitch=True,
            max_stitch_dim=768,
        )
        dt_v6 = (time.perf_counter() - t0) * 1000.0
        m_v6, cls_v6 = rasterize_pat_objects_to_masks(r_v6, (h, w), keep_pred_classes=(1, 2, 3, 4))
        arm_recs["pat_v6_unified"].append(
            _score_arm(gt_inst, gt_cls, m_v6, cls_v6, gt_contam, bool(r_v6["is_contaminated"]), dt_v6, s["name"], s["cohort"])
        )

        if i % 20 == 0 or i == len(vault_samples):
            print(f"  [Track 2 Vault] {i}/{len(vault_samples)} images evaluated across 5 arms...", flush=True)

    results: Dict[str, Any] = {
        "benchmark_name": "Synthetic Perturbation Stress Benchmark (test_vault_pat_v3, n=192)",
        "n_images": len(vault_samples),
        "n_contaminated_fovs": int(sum(1 for s in vault_samples if s["gt_contam"])),
        "n_clean_fovs": int(sum(1 for s in vault_samples if not s["gt_contam"])),
        "arms": {},
    }
    for idx_a, (arm_name, has_ch) in enumerate(arms):
        agg = _aggregate_track2_arm(arm_name, arm_recs[arm_name], has_contam_head=has_ch, seed=200 + idx_a)
        results["arms"][arm_name] = agg
        print(
            f"  [Track 2 | {arm_name}] mPQ={agg['panoptic_3class']['mPQ']:.4f} "
            f"(L={agg['panoptic_3class']['per_class']['live']['pq']:.4f}, "
            f"D={agg['panoptic_3class']['per_class']['dead']['pq']:.4f}, "
            f"Deb={agg['panoptic_3class']['per_class']['debris']['pq']:.4f}) | "
            f"BinCellPQ={agg['panoptic_cell_binary_agnostic']['PQ']:.4f} | "
            f"A-OSE={agg['open_set']['a_ose_iou01']} | WI={agg['open_set']['wilderness_impact']:.4f}",
            flush=True,
        )
    return results


# =============================================================================
# Step 4: Track 3 — Selective Prediction Risk-Coverage Curve & AURC
# =============================================================================
def _compute_risk_coverage_curve(
    risks: np.ndarray,
    confidences: np.ndarray,
    cov_grid: np.ndarray,
) -> Dict[str, Any]:
    """
    Geifman & El-Yaniv (NeurIPS 2017) Selective Prediction Risk-Coverage Curve & AURC.
      - Sort examples in descending order of confidence score (highest confidence first).
      - Selective risk at coverage m/N = mean(risks[sorted_idx[:m]]).
      - Computes exact empirical AURC over full [0, 1] and normalized AURC over [0.10, 1.00].
    """
    n = len(risks)
    # Deterministic tie-breaking via mergesort on (-confidence, index)
    order = np.argsort(-confidences, kind="mergesort")
    r_sorted = risks[order]
    cum_risk = np.cumsum(r_sorted) / np.arange(1, n + 1, dtype=np.float64)
    cov_all = np.arange(1, n + 1, dtype=np.float64) / float(n)

    # Full-range empirical AURC = (1/N) * sum_{m=1}^N R(m/N)
    aurc_full = float(np.mean(cum_risk))

    # Coverage [0.10, 1.00] trapezoidal AURC (both raw integral and normalized by 0.90)
    mask_10 = cov_all >= 0.10 - 1e-12
    c10 = cov_all[mask_10]
    r10 = cum_risk[mask_10]
    aurc_10_100_raw = float(np.trapezoid(r10, c10)) if hasattr(np, "trapezoid") else float(np.trapz(r10, c10))
    span = float(c10[-1] - c10[0]) if len(c10) >= 2 else 0.90
    aurc_10_100_norm = aurc_10_100_raw / max(span, 1e-6)

    # Interpolated curve on clean coverage grid [0.10, 0.15, ..., 1.00] for plotting & tables
    grid_risks = []
    for cg in cov_grid:
        m = max(1, min(n, int(round(cg * n))))
        grid_risks.append(round(float(cum_risk[m - 1]), 5))

    return {
        "aurc_full": round(aurc_full, 5),
        "aurc_10_100_raw": round(aurc_10_100_raw, 5),
        "aurc_10_100_norm": round(aurc_10_100_norm, 5),
        "coverage_grid": [round(float(x), 3) for x in cov_grid],
        "selective_risk_grid": grid_risks,
    }


def _bootstrap_aurc_ci(
    risks: np.ndarray,
    confidences: np.ndarray,
    cov_grid: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    n = len(risks)
    rng = np.random.default_rng(seed)
    aurc_f_b, aurc_10_b = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rc = _compute_risk_coverage_curve(risks[idx], confidences[idx], cov_grid)
        aurc_f_b.append(rc["aurc_full"])
        aurc_10_b.append(rc["aurc_10_100_norm"])
    return {
        "aurc_full_ci95": [round(float(np.percentile(aurc_f_b, 2.5)), 5), round(float(np.percentile(aurc_f_b, 97.5)), 5)],
        "aurc_10_100_norm_ci95": [round(float(np.percentile(aurc_10_b, 2.5)), 5), round(float(np.percentile(aurc_10_b, 97.5)), 5)],
    }


def run_track3_selective_prediction(
    livecell_manifest: Dict[str, Any],
    cp: CellposeRunner,
    p6: PATv6Predictor,
) -> Dict[str, Any]:
    """
    Step 4 (Track 3): Defocus Blur Sweep (40 LIVECell images x 6 sigmas = 240 FOVs)
    Selective Prediction Risk-Coverage Curve & AURC comparing:
      - PAT v6.0 (10x) sorted by FOV Boundary Acuity SNR (`fov_acuity_snr_p995`)
      - Cellpose-cyto3 sorted by mean foreground `cellprob` confidence (`sigmoid(flows[2])`)
      - Oracle optimal sorting & Random baseline
    """
    print("\n[Track 3] Selective Prediction Defocus Sweep (40 LIVECell images x 6 sigmas = 240 FOVs)...", flush=True)
    # Deterministically select first 5 images per cell line from LIVECell test manifest (8 x 5 = 40)
    by_line: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in livecell_manifest["samples"]:
        by_line[s["cell_line"]].append(s)
    base_40: List[Dict[str, Any]] = []
    for ln in LIVECELL_LINES:
        base_40.extend(by_line[ln][:5])
    assert len(base_40) == 40

    pat_records: List[Dict[str, Any]] = []
    c3_records: List[Dict[str, Any]] = []
    total_fovs = len(base_40) * len(DEFOCUS_SIGMAS)
    done = 0

    for s in base_40:
        img_orig = read_image_bgr(ROOT_DIR / s["image_path"])
        gt_mask = read_label_mask(ROOT_DIR / s["mask_path"])
        n_gt = int(gt_mask.max())
        h, w = img_orig.shape[:2]

        for sig in DEFOCUS_SIGMAS:
            if sig <= 0.0:
                img_blur = img_orig
            else:
                img_blur = cv2.GaussianBlur(img_orig, (0, 0), sigmaX=float(sig), sigmaY=float(sig))

            # 1) SafetyNet-PAT v6.0 (Frozen, 10x standard)
            r_p = p6.analyze_v6(
                [img_blur],
                magnification="10x",
                alpha=0.05,
                auto_crop_vignette=False,
                auto_mask_hud=False,
                seamless_stitch=True,
                max_stitch_dim=1280,
            )
            m_p, _ = rasterize_pat_objects_to_masks(r_p, (h, w), keep_pred_classes=(1, 2))
            ap_p = eval_single_image_official_ap(gt_mask, m_p)
            nce_p = abs(ap_p["n_pred"] - n_gt) / float(max(1, n_gt))
            pat_records.append({
                "file_name": s["file_name"],
                "cell_line": s["cell_line"],
                "sigma": float(sig),
                "n_gt": n_gt,
                "n_pred": int(ap_p["n_pred"]),
                "f1_50": float(ap_p["f1_50"]),
                "risk_f1": float(1.0 - ap_p["f1_50"]),
                "risk_nce": float(nce_p),
                "risk_nce_clipped": float(min(1.0, nce_p)),
                "conf_fov_acuity_snr": float(r_p.get("fov_acuity_snr_p995", 0.0)),
                "conf_fov_mtf": float(r_p.get("fov_top10_mtf_ratio", 0.0)),
                "fov_abstained": bool(r_p.get("fov_abstained", False)),
            })

            # 2) Cellpose-cyto3 (Frozen) + mean cellprob confidence
            gray = cv2.cvtColor(img_blur, cv2.COLOR_BGR2GRAY)
            masks_c3, flows_c3, _, _ = cp.cyto3.eval(gray, diameter=None, channels=[0, 0])
            if cp.use_gpu:
                torch.xpu.synchronize()
            cp_logits = np.asarray(flows_c3[2], dtype=np.float32)
            cp_probs = 1.0 / (1.0 + np.exp(-np.clip(cp_logits, -30.0, 30.0)))
            fg_m = masks_c3 > 0
            if np.any(fg_m):
                mean_cp_prob = float(np.mean(cp_probs[fg_m]))
                mean_cp_logit = float(np.mean(cp_logits[fg_m]))
            else:
                mean_cp_prob = 0.0
                mean_cp_logit = -30.0
            p99_cp_prob = float(np.percentile(cp_probs, 99.0))

            ap_c = eval_single_image_official_ap(gt_mask, masks_c3.astype(np.int32))
            nce_c = abs(ap_c["n_pred"] - n_gt) / float(max(1, n_gt))
            c3_records.append({
                "file_name": s["file_name"],
                "cell_line": s["cell_line"],
                "sigma": float(sig),
                "n_gt": n_gt,
                "n_pred": int(ap_c["n_pred"]),
                "f1_50": float(ap_c["f1_50"]),
                "risk_f1": float(1.0 - ap_c["f1_50"]),
                "risk_nce": float(nce_c),
                "risk_nce_clipped": float(min(1.0, nce_c)),
                "conf_cellprob_prob_fg": mean_cp_prob,
                "conf_cellprob_logit_fg": mean_cp_logit,
                "conf_cellprob_p99": p99_cp_prob,
            })

            done += 1
            if done % 20 == 0 or done == total_fovs:
                print(f"  [Track 3 Defocus] {done}/{total_fovs} FOVs evaluated...", flush=True)

    cov_grid = np.round(np.arange(0.10, 1.001, 0.05), 2)

    def _summarize_selective(recs: List[Dict[str, Any]], conf_key: str, seed_base: int) -> Dict[str, Any]:
        r_f1 = np.array([r["risk_f1"] for r in recs], dtype=np.float64)
        r_nce = np.array([r["risk_nce"] for r in recs], dtype=np.float64)
        conf = np.array([r[conf_key] for r in recs], dtype=np.float64)

        rc_f1 = _compute_risk_coverage_curve(r_f1, conf, cov_grid)
        rc_f1_or = _compute_risk_coverage_curve(r_f1, -r_f1, cov_grid)  # Oracle
        ci_f1 = _bootstrap_aurc_ci(r_f1, conf, cov_grid, n_boot=1000, seed=seed_base)

        rc_nce = _compute_risk_coverage_curve(r_nce, conf, cov_grid)
        rc_nce_or = _compute_risk_coverage_curve(r_nce, -r_nce, cov_grid)
        ci_nce = _bootstrap_aurc_ci(r_nce, conf, cov_grid, n_boot=1000, seed=seed_base + 10)

        # By-sigma breakdown
        by_sig: Dict[str, Any] = {}
        for sig in DEFOCUS_SIGMAS:
            sub = [r for r in recs if abs(r["sigma"] - sig) < 1e-6]
            by_sig[f"{sig:.1f}"] = {
                "n": len(sub),
                "mean_f1_50": round(float(np.mean([r["f1_50"] for r in sub])), 4),
                "mean_risk_f1": round(float(np.mean([r["risk_f1"] for r in sub])), 4),
                "mean_risk_nce": round(float(np.mean([r["risk_nce"] for r in sub])), 4),
                "mean_conf": round(float(np.mean([r[conf_key] for r in sub])), 4),
                "abstention_rate_pct": round(100.0 * float(np.mean([r.get("fov_abstained", False) for r in sub])), 1),
            }

        out = {
            "confidence_metric": conf_key,
            "risk_f1": {
                **rc_f1,
                **ci_f1,
                "oracle_aurc_full": rc_f1_or["aurc_full"],
                "oracle_aurc_10_100_norm": rc_f1_or["aurc_10_100_norm"],
                "e_aurc_full": round(rc_f1["aurc_full"] - rc_f1_or["aurc_full"], 5),
                "e_aurc_10_100_norm": round(rc_f1["aurc_10_100_norm"] - rc_f1_or["aurc_10_100_norm"], 5),
                "random_baseline_risk": round(float(np.mean(r_f1)), 5),
            },
            "risk_nce": {
                **rc_nce,
                **ci_nce,
                "oracle_aurc_full": rc_nce_or["aurc_full"],
                "oracle_aurc_10_100_norm": rc_nce_or["aurc_10_100_norm"],
                "e_aurc_full": round(rc_nce["aurc_full"] - rc_nce_or["aurc_full"], 5),
                "e_aurc_10_100_norm": round(rc_nce["aurc_10_100_norm"] - rc_nce_or["aurc_10_100_norm"], 5),
                "random_baseline_risk": round(float(np.mean(r_nce)), 5),
            },
            "by_sigma": by_sig,
            "per_fov": recs,
        }
        # Built-in PAT operating point (where fov_abstained == False)
        if any("fov_abstained" in r for r in recs):
            kept = [r for r in recs if not r["fov_abstained"]]
            out["builtin_gate_operating_point"] = {
                "n_accepted": len(kept),
                "n_abstained": len(recs) - len(kept),
                "coverage": round(len(kept) / float(len(recs)), 4),
                "selective_risk_f1": round(float(np.mean([r["risk_f1"] for r in kept])), 4) if kept else 0.0,
                "selective_risk_nce": round(float(np.mean([r["risk_nce"] for r in kept])), 4) if kept else 0.0,
            }
        return out

    pat_sum = _summarize_selective(pat_records, "conf_fov_acuity_snr", seed_base=300)
    c3_prob_sum = _summarize_selective(c3_records, "conf_cellprob_prob_fg", seed_base=320)
    c3_logit_sum = _summarize_selective(c3_records, "conf_cellprob_logit_fg", seed_base=340)

    print(
        f"  [Track 3 Summary] Risk=1-F1@0.50 AURC[10-100%]: PAT_v6(AcuitySNR)={pat_sum['risk_f1']['aurc_10_100_norm']:.4f} "
        f"(E-AURC={pat_sum['risk_f1']['e_aurc_10_100_norm']:.4f}) vs "
        f"Cellpose_cyto3(cellprob)={c3_prob_sum['risk_f1']['aurc_10_100_norm']:.4f} "
        f"(E-AURC={c3_prob_sum['risk_f1']['e_aurc_10_100_norm']:.4f})",
        flush=True,
    )
    print(
        f"  [Track 3 Summary] Risk=NCE       AURC[10-100%]: PAT_v6(AcuitySNR)={pat_sum['risk_nce']['aurc_10_100_norm']:.4f} "
        f"vs Cellpose_cyto3(cellprob)={c3_prob_sum['risk_nce']['aurc_10_100_norm']:.4f}",
        flush=True,
    )
    return {
        "n_base_images": len(base_40),
        "sigmas_px": DEFOCUS_SIGMAS,
        "n_total_fovs": total_fovs,
        "pat_v6_acuity_snr": pat_sum,
        "cellpose_cyto3_cellprob": c3_prob_sum,
        "cellpose_cyto3_cellprob_logit_ref": c3_logit_sum,
    }


# =============================================================================
# Step 5: 4 Publication-Grade 300 DPI Figures + Objective Report
# =============================================================================
def _draw_grouped_bars(
    ax: Axes,
    x_centers: Sequence[float],
    series: Sequence[Tuple[str, Sequence[float], Sequence[float], Sequence[float], Tuple[int, int, int]]],
    bar_width: float = 0.19,
    value_fmt: str = "{:.2f}",
    show_values: bool = False,
) -> None:
    n_s = len(series)
    offsets = [(i - (n_s - 1) / 2.0) * bar_width for i in range(n_s)]
    for (lbl, vals, lo_v, hi_v, col), off in zip(series, offsets):
        for xc, v, lo, hi in zip(x_centers, vals, lo_v, hi_v):
            x0 = ax.px(xc + off - bar_width * 0.45)
            x1 = ax.px(xc + off + bar_width * 0.45)
            y0 = ax.py(min(ax.ymax, max(ax.ymin, v)))
            y1 = ax.py(ax.ymin)
            ax.c.rect((x0, y0, x1, y1), fill=col, outline=PALETTE["dark"], width=1.1)
            # 95% CI error bar
            if hi > lo + 1e-6:
                xm = (x0 + x1) * 0.5
                ylo = ax.py(min(ax.ymax, max(ax.ymin, lo)))
                yhi = ax.py(min(ax.ymax, max(ax.ymin, hi)))
                ax.c.line([(xm, ylo), (xm, yhi)], PALETTE["dark"], width=2.0)
                ax.c.line([(xm - 5, ylo), (xm + 5, ylo)], PALETTE["dark"], width=1.8)
                ax.c.line([(xm - 5, yhi), (xm + 5, yhi)], PALETTE["dark"], width=1.8)
            if show_values:
                xm = (x0 + x1) * 0.5
                y_txt = ax.py(min(ax.ymax, max(ax.ymin, hi))) - 8
                ax.c.text((xm, y_txt), value_fmt.format(v), size=15, bold=True, color=PALETTE["dark"], anchor="mb")


def render_fig1_livecell_neurips(results: Dict[str, Any], out_path: Path) -> None:
    """Fig 1 (300 DPI): Per-cell-line LIVECell AP_50 / AP_75 / F1@0.50 + NeurIPS CellSeg Label-Free."""
    lc = results["track1_livecell"]["models"]
    nr = results.get("track1_neurips", {}).get("models", {})

    c = Canvas300(2600, 1580)
    c.text(
        (1300, 34),
        "Track 1: Official Hungarian IoU Matching Benchmarks (LIVECell Test n=240 & NeurIPS CellSeg Label-Free)",
        size=32, bold=True, color=PALETTE["navy"], anchor="ma",
    )
    c.text(
        (1300, 76),
        "Evaluated via official cellpose.metrics.average_precision (100% Frozen Models, 1,000x Bootstrap 95% CI)",
        size=21, color=PALETTE["slate"], anchor="ma",
    )

    model_specs = [
        ("Cellpose-cyto3 (auto)", "cellpose_cyto3", PALETTE["blue"]),
        ("Cellpose-livecell (cp3)", "cellpose_livecell", PALETTE["amber"]),
        ("PAT v6.0 (10x)", "pat_v6_10x", PALETTE["teal"]),
        ("PAT v6.0 (auto)", "pat_v6_auto", PALETTE["vermilion"]),
    ]
    # Clean horizontal legend bar centered above Panel A (zero overlap with SkBr3 bars!)
    lx, ly = 790, 110
    c.rect((lx, ly, lx + 1020, ly + 44), fill=(255, 255, 255, 245), outline=(190, 198, 210), width=1.4)
    for idx_m, (lbl, _, col) in enumerate(model_specs):
        bx = lx + 18 + idx_m * 252
        c.rect((bx, ly + 12, bx + 22, ly + 32), fill=col, outline=PALETTE["dark"], width=1.0)
        c.text((bx + 30, ly + 22), lbl, size=18, bold=True, color=PALETTE["dark"], anchor="lm")

    # Panel A: Per-cell-line F1@0.50 across 8 LIVECell cell lines + Overall
    groups = LIVECELL_LINES + ["Overall"]
    xs = list(range(len(groups)))
    ax_a = Axes(
        c, (150, 220, 2500, 780),
        xlim=(-0.6, len(groups) - 0.4), ylim=(0.0, 1.05),
        title="LIVECell Official Test Split (n=240): Per-Cell-Line Instance F1@0.50 (95% CI)",
        ylabel="Instance F1@0.50",
        xticks=xs, xticklabels=groups, yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        panel_tag="A",
    )
    series_a = []
    for lbl, mk, col in model_specs:
        vals, los, his = [], [], []
        for g in groups:
            d = lc[mk]["overall"]["f1_50"] if g == "Overall" else lc[mk]["by_group"][g]["f1_50"]
            vals.append(d["mean"]); los.append(d["ci95_lo"]); his.append(d["ci95_hi"])
        series_a.append((lbl, vals, los, his, col))
    _draw_grouped_bars(ax_a, xs, series_a, bar_width=0.19)

    # Panel B (bottom-left): LIVECell Overall AP_50 / AP_75 / mAP_50_95 / F1@0.50
    metrics_b = [("AP_50", "ap_50"), ("AP_75", "ap_75"), ("mAP_50_95", "map_50_95"), ("F1@0.50", "f1_50")]
    xb = list(range(len(metrics_b)))
    ax_b = Axes(
        c, (150, 940, 1260, 1470),
        xlim=(-0.6, len(metrics_b) - 0.4), ylim=(0.0, 1.05),
        title="LIVECell Overall (n=240): Multi-IoU Precision Decay",
        ylabel="Score (0-1)",
        xticks=xb, xticklabels=[m[0] for m in metrics_b], yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        panel_tag="B",
    )
    series_b = []
    for lbl, mk, col in model_specs:
        vals, los, his = [], [], []
        for _, mkey in metrics_b:
            d = lc[mk]["overall"][mkey]
            vals.append(d["mean"]); los.append(d["ci95_lo"]); his.append(d["ci95_hi"])
        series_b.append((lbl, vals, los, his, col))
    _draw_grouped_bars(ax_b, xb, series_b, bar_width=0.19, show_values=True)

    # Panel C (bottom-right): NeurIPS 2022 CellSeg Label-Free Transmitted Light Cohort
    n_lf = 0
    if nr and "cellpose_cyto3" in nr and "label_free_transmitted" in nr["cellpose_cyto3"].get("by_group", {}):
        n_lf = nr["cellpose_cyto3"]["by_group"]["label_free_transmitted"]["n_images"]
    ax_c = Axes(
        c, (1390, 940, 2500, 1470),
        xlim=(-0.6, len(metrics_b) - 0.4), ylim=(0.0, 1.05),
        title=f"NeurIPS 2022 CellSeg Label-Free Cohort (n={n_lf}): Multi-IoU",
        ylabel="Score (0-1)",
        xticks=xb, xticklabels=[m[0] for m in metrics_b], yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        panel_tag="C",
    )
    if n_lf > 0:
        series_c = []
        for lbl, mk, col in model_specs:
            vals, los, his = [], [], []
            for _, mkey in metrics_b:
                d = nr[mk]["by_group"]["label_free_transmitted"][mkey]
                vals.append(d["mean"]); los.append(d["ci95_lo"]); his.append(d["ci95_hi"])
            series_c.append((lbl, vals, los, his, col))
        _draw_grouped_bars(ax_c, xb, series_c, bar_width=0.19, show_values=True)

    c.save(out_path, dpi=300)


def render_fig2_fair_ablation(results: Dict[str, Any], out_path: Path) -> None:
    """Fig 2 (300 DPI): 5-Arm Fair Ablation mPQ & Per-Class PQ + Open-Set A-OSE & Wilderness Impact."""
    arms_d = results["track2_fair_ablation"]["arms"]
    arm_order = [
        ("cellpose_cyto3_raw", "cyto3\n(Raw)", PALETTE["blue"]),
        ("cellpose_livecell_raw", "livecell\n(Raw)", PALETTE["amber"]),
        ("cellpose_cyto3_physical_gate", "cyto3 +\nPhysGate", PALETTE["sky"]),
        ("cellpose_cyto3_pat_stage3_hybrid", "cyto3 +\nPAT Stage3", PALETTE["purple"]),
        ("pat_v6_unified", "PAT v6.0\n(Unified)", PALETTE["teal"]),
    ]

    c = Canvas300(2500, 1280)
    c.text(
        (1250, 36),
        "Track 2: Fair Ablation Panoptic Quality (mPQ) & Open-Set Error (A-OSE / WI)",
        size=32, bold=True, color=PALETTE["navy"], anchor="ma",
    )
    c.text(
        (1250, 80),
        "Synthetic Perturbation Stress Benchmark (test_vault_pat_v3, n=192; 1,463 GT non-cellular confounders, 1,000x Bootstrap 95% CI)",
        size=21, color=PALETTE["slate"], anchor="ma",
    )

    xs = list(range(len(arm_order)))
    xlabels = [a[1] for a in arm_order]

    # Panel A: 3-Class mPQ + Class-Specific PQ (Live, Dead, Debris)
    ax_a = Axes(
        c, (150, 195, 1210, 1080),
        xlim=(-0.6, len(arm_order) - 0.4), ylim=(0.0, 0.92),
        title="Panoptic Quality (Kirillov CVPR 2019): mPQ & Per-Class PQ",
        ylabel="Panoptic Quality (0-1)",
        xticks=xs, xticklabels=xlabels, yticks=[0.0, 0.2, 0.4, 0.6, 0.8],
        panel_tag="A",
    )
    pq_specs = [
        ("mPQ (3-class)", PALETTE["navy"], lambda d: (d["panoptic_3class"]["mPQ"], d["panoptic_3class"]["mPQ_ci95"][0], d["panoptic_3class"]["mPQ_ci95"][1])),
        ("PQ_live", PALETTE["teal"], lambda d: (d["panoptic_3class"]["per_class"]["live"]["pq"], d["panoptic_3class"]["per_class"]["live"]["pq_ci95"][0], d["panoptic_3class"]["per_class"]["live"]["pq_ci95"][1])),
        ("PQ_dead", PALETTE["vermilion"], lambda d: (d["panoptic_3class"]["per_class"]["dead"]["pq"], d["panoptic_3class"]["per_class"]["dead"]["pq_ci95"][0], d["panoptic_3class"]["per_class"]["dead"]["pq_ci95"][1])),
        ("PQ_debris", PALETTE["amber"], lambda d: (d["panoptic_3class"]["per_class"]["debris"]["pq"], d["panoptic_3class"]["per_class"]["debris"]["pq_ci95"][0], d["panoptic_3class"]["per_class"]["debris"]["pq_ci95"][1])),
    ]
    series_a = []
    for lbl, col, fn in pq_specs:
        vals, los, his = [], [], []
        for ak, _, _ in arm_order:
            v, lo, hi = fn(arms_d[ak])
            vals.append(v); los.append(lo); his.append(hi)
        series_a.append((lbl, vals, los, his, col))
    _draw_grouped_bars(ax_a, xs, series_a, bar_width=0.19)
    # Legend inside Panel A top-left
    lx, ly = 170, 210
    c.rect((lx, ly, lx + 305, ly + 150), fill=(255, 255, 255, 240), outline=(190, 198, 210), width=1.4)
    for i, (lbl, col, _) in enumerate(pq_specs):
        yy = ly + 18 + i * 33
        c.rect((lx + 14, yy - 8, lx + 36, yy + 10), fill=col, outline=PALETTE["dark"], width=1.0)
        c.text((lx + 46, yy + 1), lbl, size=19, color=PALETTE["dark"], anchor="lm")

    # Panel B: Open-Set Error A-OSE (bars) & Wilderness Impact WI (annotated above)
    aose_vals = [arms_d[ak]["open_set"]["a_ose_iou01"] for ak, _, _ in arm_order]
    aose_lo = [arms_d[ak]["open_set"]["a_ose_iou01_ci95"][0] for ak, _, _ in arm_order]
    aose_hi = [arms_d[ak]["open_set"]["a_ose_iou01_ci95"][1] for ak, _, _ in arm_order]
    wi_vals = [arms_d[ak]["open_set"]["wilderness_impact"] for ak, _, _ in arm_order]
    ymax_b = max(100.0, max(aose_hi) * 1.24)
    ax_b = Axes(
        c, (1390, 195, 2420, 1080),
        xlim=(-0.6, len(arm_order) - 0.4), ylim=(0.0, ymax_b),
        title="Open-Set Error (Dhamija CVPR 2020): A-OSE & Wilderness Impact",
        ylabel="A-OSE (Non-Cell Confounders Misclassified as Cell)",
        xticks=xs, xticklabels=xlabels,
        panel_tag="B",
    )
    for i, (ak, _, col) in enumerate(arm_order):
        v, lo, hi, wi = aose_vals[i], aose_lo[i], aose_hi[i], wi_vals[i]
        x0, x1 = ax_b.px(i - 0.30), ax_b.px(i + 0.30)
        y0, y1 = ax_b.py(v), ax_b.py(0.0)
        c.rect((x0, y0, x1, y1), fill=col, outline=PALETTE["dark"], width=1.3)
        xm = (x0 + x1) * 0.5
        ylo, yhi = ax_b.py(lo), ax_b.py(hi)
        c.line([(xm, ylo), (xm, yhi)], PALETTE["dark"], width=2.2)
        c.line([(xm - 8, ylo), (xm + 8, ylo)], PALETTE["dark"], width=2.0)
        c.line([(xm - 8, yhi), (xm + 8, yhi)], PALETTE["dark"], width=2.0)
        c.text((xm, yhi - 12), f"{int(v)}\n(WI={wi:.4f})", size=18, bold=True, color=PALETTE["dark"], anchor="mb")

    c.save(out_path, dpi=300)


def render_fig3_selective_aurc(results: Dict[str, Any], out_path: Path) -> None:
    """Fig 3 (300 DPI): Defocus Sweep Risk-Coverage Curves & AURC (1 - F1@0.50 and Normalized Count Error)."""
    t3 = results["track3_selective_prediction"]
    pat = t3["pat_v6_acuity_snr"]
    c3 = t3["cellpose_cyto3_cellprob"]

    c = Canvas300(2500, 1200)
    c.text(
        (1250, 36),
        "Track 3: Selective Prediction Risk-Coverage Curves & AURC under Defocus Blur Sweep",
        size=32, bold=True, color=PALETTE["navy"], anchor="ma",
    )
    c.text(
        (1250, 80),
        "LIVECell 40 In-Focus GT Images x 6 Defocus Levels (sigma = 0, 1, 2, 3, 5, 8 px -> 240 FOVs; Geifman & El-Yaniv NeurIPS 2017)",
        size=21, color=PALETTE["slate"], anchor="ma",
    )

    cov_pct = [x * 100.0 for x in pat["risk_f1"]["coverage_grid"]]

    # Panel A: Selective Risk = 1 - F1@0.50
    ax_a = Axes(
        c, (150, 195, 1180, 1050),
        xlim=(8.0, 102.0), ylim=(0.0, 1.02),
        title="Risk = 1 - Instance F1@0.50 vs Coverage",
        xlabel="Coverage (% Retained FOVs, Sorted by Focus Confidence)",
        ylabel="Selective Risk (1 - F1@0.50, Lower is Better)",
        xticks=[10, 25, 40, 55, 70, 85, 100],
        yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        panel_tag="A",
    )
    ax_a.plot_series(cov_pct, pat["risk_f1"]["selective_risk_grid"], PALETTE["teal"], shape="o", width=4.2, marker_radius=6.5)
    ax_a.plot_series(cov_pct, c3["risk_f1"]["selective_risk_grid"], PALETTE["vermilion"], shape="s", width=4.2, marker_radius=6.5)
    ax_a.hline(pat["risk_f1"]["random_baseline_risk"], PALETTE["teal"], width=2.0, dashed=True)
    ax_a.hline(c3["risk_f1"]["random_baseline_risk"], PALETTE["vermilion"], width=2.0, dashed=True)
    # Mark PAT built-in operating point cleanly below-right of marker (no curve overlap)
    op = pat.get("builtin_gate_operating_point")
    if op:
        mx_a, my_a = ax_a.px(op["coverage"] * 100.0), ax_a.py(op["selective_risk_f1"])
        c.marker((mx_a, my_a), PALETTE["navy"], radius=11.0, shape="D")
        c.text(
            (mx_a + 18, my_a + 14),
            f"PAT Gate ({op['coverage']*100:.1f}%, R={op['selective_risk_f1']:.3f})",
            size=18, bold=True, color=PALETTE["navy"], anchor="lt",
        )
    ax_a.draw_legend(
        [
            (f"PAT v6.0 AcuitySNR (AURC={pat['risk_f1']['aurc_10_100_norm']:.4f}, E-AURC={pat['risk_f1']['e_aurc_10_100_norm']:.4f})", PALETTE["teal"], "o", False),
            (f"Cellpose-cyto3 cellprob (AURC={c3['risk_f1']['aurc_10_100_norm']:.4f}, E-AURC={c3['risk_f1']['e_aurc_10_100_norm']:.4f})", PALETTE["vermilion"], "s", False),
            ("Dashed: Full-Coverage Unsorted Mean Risk", PALETTE["slate"], "o", True),
        ],
        loc="upper left", font_size=17,
    )

    # Panel B: Selective Risk = Normalized Count Error
    ymax_b = max(1.05, max(max(pat["risk_nce"]["selective_risk_grid"]), max(c3["risk_nce"]["selective_risk_grid"])) * 1.15)
    ax_b = Axes(
        c, (1390, 195, 2420, 1050),
        xlim=(8.0, 102.0), ylim=(0.0, ymax_b),
        title="Risk = Normalized Count Error (|N_pred - N_gt| / N_gt)",
        xlabel="Coverage (% Retained FOVs, Sorted by Focus Confidence)",
        ylabel="Selective Risk (Normalized Count Error, Lower is Better)",
        xticks=[10, 25, 40, 55, 70, 85, 100],
        panel_tag="B",
    )
    ax_b.plot_series(cov_pct, pat["risk_nce"]["selective_risk_grid"], PALETTE["teal"], shape="o", width=4.2, marker_radius=6.5)
    ax_b.plot_series(cov_pct, c3["risk_nce"]["selective_risk_grid"], PALETTE["vermilion"], shape="s", width=4.2, marker_radius=6.5)
    ax_b.hline(pat["risk_nce"]["random_baseline_risk"], PALETTE["teal"], width=2.0, dashed=True)
    ax_b.hline(c3["risk_nce"]["random_baseline_risk"], PALETTE["vermilion"], width=2.0, dashed=True)
    if op:
        mx_b, my_b = ax_b.px(op["coverage"] * 100.0), ax_b.py(min(ymax_b, op["selective_risk_nce"]))
        c.marker((mx_b, my_b), PALETTE["navy"], radius=11.0, shape="D")
        c.text(
            (mx_b + 18, my_b + 14),
            f"PAT Gate ({op['coverage']*100:.1f}%, R={op['selective_risk_nce']:.3f})",
            size=18, bold=True, color=PALETTE["navy"], anchor="lt",
        )
    ax_b.draw_legend(
        [
            (f"PAT v6.0 AcuitySNR (AURC={pat['risk_nce']['aurc_10_100_norm']:.4f}, E-AURC={pat['risk_nce']['e_aurc_10_100_norm']:.4f})", PALETTE["teal"], "o", False),
            (f"Cellpose-cyto3 cellprob (AURC={c3['risk_nce']['aurc_10_100_norm']:.4f}, E-AURC={c3['risk_nce']['e_aurc_10_100_norm']:.4f})", PALETTE["vermilion"], "s", False),
            ("Dashed: Full-Coverage Unsorted Mean Risk", PALETTE["slate"], "o", True),
        ],
        loc="upper left", font_size=17,
    )

    c.save(out_path, dpi=300)


def render_fig4_qualitative_comparison(
    livecell_manifest: Dict[str, Any],
    results: Dict[str, Any],
    out_path: Path,
) -> Dict[str, Any]:
    """
    Fig 4 (300 DPI): Balanced 4-Case Qualitative Comparison (Official GT vs Cellpose-cyto3 vs PAT v6.0 10x)
      - 2 Strong PAT v6.0 cases (highest PAT F1@0.50 from distinct cell lines)
      - 2 Weak / Imprecise-Boundary PAT v6.0 cases (lowest PAT F1@0.50 or large AP_75 gap from distinct cell lines)
    """
    p10_recs = results["track1_livecell"]["models"]["pat_v6_10x"]["per_image"]
    c3_by_fn = {r["file_name"]: r for r in results["track1_livecell"]["models"]["cellpose_cyto3"]["per_image"]}
    sample_by_fn = {s["file_name"]: s for s in livecell_manifest["samples"]}

    # Select 2 strong cases (distinct cell lines, >= 20 GT cells) & 2 failure/weak cases (distinct cell lines, >= 20 GT cells)
    valid = [r for r in p10_recs if r["n_true"] >= 20]
    by_best = sorted(valid, key=lambda r: (r["f1_50"], r["ap_75"]), reverse=True)
    by_worst = sorted(valid, key=lambda r: (r["f1_50"], r["ap_75"]))

    chosen: List[Tuple[str, Dict[str, Any]]] = []
    used_lines: set[str] = set()
    for r in by_best:
        if r["group"] not in used_lines:
            chosen.append(("Strong Case", r))
            used_lines.add(r["group"])
        if len(chosen) == 2:
            break
    used_worst_lines: set[str] = set()
    for r in by_worst:
        if r["group"] not in used_worst_lines and r["file_name"] not in {x[1]["file_name"] for x in chosen}:
            chosen.append(("Limitation / Weak Case", r))
            used_worst_lines.add(r["group"])
        if len(chosen) == 4:
            break

    col_w = 560
    row_h = 414  # 520/704 * 560
    hdr_h = 84
    row_hdr = 42
    gap_x = 12
    gap_y = 14
    canvas_w = col_w * 4 + gap_x * 3 + 32
    canvas_h = hdr_h + len(chosen) * (row_hdr + row_h + gap_y) + 24

    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    from src.journal_plots import get_font
    f_title = get_font(28, bold=True)
    f_sub = get_font(18, bold=False)
    f_row = get_font(17, bold=True)
    f_col = get_font(16, bold=True)

    draw.text(
        (canvas_w // 2, 14),
        "Qualitative GT Comparison (LIVECell Official Test): 2 Strong PAT v6.0 Cases & 2 Boundary/Recall Limitation Cases",
        fill=PALETTE["navy"], font=f_title, anchor="ma",
    )
    draw.text(
        (canvas_w // 2, 48),
        "Columns: [1] Original Phase-Contrast | [2] Official Manual Polygon GT | [3] Cellpose-cyto3 (Auto) | [4] Frozen PAT v6.0 (10x)",
        fill=PALETTE["slate"], font=f_sub, anchor="ma",
    )

    qual_dir = CACHE_DIR / "qual_masks"
    selected_meta = []
    for ri, (tag, rec) in enumerate(chosen):
        fn = rec["file_name"]
        s = sample_by_fn[fn]
        c3r = c3_by_fn[fn]
        img_bgr = read_image_bgr(ROOT_DIR / s["image_path"])
        gt_mask = read_label_mask(ROOT_DIR / s["mask_path"])
        npz = np.load(qual_dir / f"{s['stem']}.npz")
        c3_mask = npz["c3"].astype(np.int32)
        p10_mask = npz["pat10"].astype(np.int32)

        p1 = img_bgr
        p2 = _render_instance_mask_overlay(img_bgr, gt_mask, palette_seed=7)
        p3 = _render_instance_mask_overlay(img_bgr, c3_mask, palette_seed=17)
        p4 = _render_instance_mask_overlay(img_bgr, p10_mask, palette_seed=31)

        y_top = hdr_h + ri * (row_hdr + row_h + gap_y)
        tag_col = PALETTE["teal"] if tag.startswith("Strong") else PALETTE["red"]
        draw.rectangle((16, y_top, canvas_w - 16, y_top + row_hdr - 4), fill=(235, 240, 246))
        draw.text(
            (24, y_top + 10),
            f"[{tag}] {s['cell_line']} | {fn} (GT N={rec['n_true']})",
            fill=tag_col, font=f_row, anchor="la",
        )

        col_labels = [
            f"1. Original ({s['width']}x{s['height']})",
            f"2. Official GT (N={rec['n_true']})",
            f"3. Cellpose-cyto3 (N={c3r['n_pred']}, F1@50={c3r['f1_50']:.3f}, AP75={c3r['ap_75']:.3f})",
            f"4. PAT v6.0 10x (N={rec['n_pred']}, F1@50={rec['f1_50']:.3f}, AP75={rec['ap_75']:.3f})",
        ]
        for ci, (pnl_bgr, clbl) in enumerate(zip([p1, p2, p3, p4], col_labels)):
            x0 = 16 + ci * (col_w + gap_x)
            y_img = y_top + row_hdr
            resized = cv2.resize(pnl_bgr, (col_w, row_h), interpolation=cv2.INTER_AREA)
            pil_im = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
            canvas.paste(pil_im, (x0, y_img))
            # Subtle top caption bar inside panel
            draw.rectangle((x0, y_img, x0 + col_w, y_img + 26), fill=(18, 22, 28))
            draw.text((x0 + 8, y_img + 5), clbl, fill=(242, 246, 252), font=f_col, anchor="la")

        selected_meta.append({
            "category": tag,
            "cell_line": s["cell_line"],
            "file_name": fn,
            "n_gt": rec["n_true"],
            "cyto3_f1_50": round(c3r["f1_50"], 4),
            "cyto3_ap_75": round(c3r["ap_75"], 4),
            "pat10_f1_50": round(rec["f1_50"], 4),
            "pat10_ap_75": round(rec["ap_75"], 4),
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), format="PNG", dpi=(300, 300))
    return {"selected_cases": selected_meta}


def write_objective_report(results: Dict[str, Any], out_path: Path) -> None:
    """Write strictly factual, non-exaggerated Korean report (Hemocytometer strictly in English)."""
    lc_m = results["track1_livecell"]["models"]
    nr_d = results.get("track1_neurips", {})
    nr_m = nr_d.get("models", {})
    t2 = results["track2_fair_ablation"]
    t3 = results["track3_selective_prediction"]
    meta = results["metadata"]

    def _ci_str(d: Dict[str, float]) -> str:
        return f"{d['mean']:.4f} [{d['ci95_lo']:.4f}, {d['ci95_hi']:.4f}]"

    lines: List[str] = [
        "# SafetyNet-PAT v6.0 국제 학계 공인 지표 기반 객관적 성능 감사 보고서 (시험 A)",
        "",
        f"- 작성 시각: {meta['generated_at']}",
        f"- 평가 원칙: **100% Frozen Evaluation** (가중치 `safety_net_pat_v6.pt` SHA-256 `{meta['pat_v6_sha256'][:16]}...`, 총 파라미터 `{meta['pat_v6_total_params']:,}`, 모델 추론 코드 단 1줄도 미수정)",
        f"- 하드웨어 / 실행 환경: `{meta['device']}` (`torch.amp.autocast('xpu', float16)`), 단일 프로세스 안전 모드 (`PYTHONUNBUFFERED=1`)",
        f"- 공식 분할 매칭 함수: `cellpose.metrics.average_precision` (Hungarian IoU Matching, IoU=[0.50..0.95])",
        "- 본 보고서는 고임계값(`IoU=0.75`) 성능 저하, `magnification='auto'` 오분류, 염색/형광 도메인 한계 등 약점 구간을 보정 없이 원시 수치 그대로 기록한다.",
        "",
        "---",
        "",
        "## 1. 외부 공식 시험지 구성 및 Zero-Leakage SHA-256 교차 검증",
        "",
        "| 평가 데이터셋 | 출처 | 구성 | 총 GT 인스턴스 | 학습셋 대비 누수(Leakage) |",
        "|---|---|---|---:|---|",
        f"| Dataset 1: LIVECell Official Test Split (Nature Methods 2021) | 공식 S3 `livecell_coco_test.json` + 테스트 이미지 | 8종 세포주 x 30장 = {results['step1_datasets']['livecell']['n_images']}장 (seed=42) | {results['step1_datasets']['livecell']['total_gt_instances']:,} | **0장 / 0.0%** (파일명·`meta.json`·원본 TIF/PNG/픽셀 SHA-256 전수 대조) |",
    ]
    if "neurips" in results["step1_datasets"]:
        nd = results["step1_datasets"]["neurips"]
        cc = nd["cohort_counts"]
        lines.append(
            f"| Dataset 2: NeurIPS 2022 CellSeg Tuning Split (Nature Methods 2024) | Zenodo 10719375 `Tuning.zip` | 전체 {nd['n_images']}장 (무표지 투과광 {cc.get('label_free_transmitted', 0)}장 / 염색·형광 {cc.get('stained_or_fluorescence', 0)}장) | {nd['total_gt_instances']:,} | **{nd['zero_leakage_audit']['overlap_train_sha256']}장 / {nd['zero_leakage_audit']['leakage_pct']:.1f}%** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Track 1 — 공식 헝가리안 IoU 매칭 기반 순수 세포 분할 성능",
        "",
        "### 2.1 LIVECell Official Test Split 전체 성적 (n=240, 1,000회 부트스트랩 95% CI)",
        "",
        "| 모델 | AP_50 (95% CI) | AP_75 (95% CI) | mAP_50_95 (95% CI) | Instance F1@0.50 (95% CI) | Precision@0.50 | Recall@0.50 | 지연시간 Mean / P50 (ms) |",
        "|---|---|---|---|---|---:|---:|---:|",
    ])
    model_labels = [
        ("cellpose_cyto3", "Cellpose-cyto3 (`diameter=None`)"),
        ("cellpose_livecell", "Cellpose-livecell (`livecell_cp3`)"),
        ("pat_v6_10x", "SafetyNet-PAT v6.0 (`10x` 표준)"),
        ("pat_v6_auto", "SafetyNet-PAT v6.0 (`auto`)"),
    ]
    for mk, mlbl in model_labels:
        ov = lc_m[mk]["overall"]
        lines.append(
            f"| {mlbl} | {_ci_str(ov['ap_50'])} | {_ci_str(ov['ap_75'])} | {_ci_str(ov['map_50_95'])} | "
            f"{_ci_str(ov['f1_50'])} | {ov['precision_50']['mean']:.4f} | {ov['recall_50']['mean']:.4f} | "
            f"{ov['latency_ms']['mean']:.1f} / {ov['latency_ms']['p50']:.1f} |"
        )

    lines.extend([
        "",
        "### 2.2 LIVECell 8종 세포주별 Instance F1@0.50 및 AP_75 상세 (각 30장)",
        "",
        "| 세포주 | Cellpose-cyto3 (F1@50 / AP_75) | Cellpose-livecell (F1@50 / AP_75) | PAT v6.0 `10x` (F1@50 / AP_75) | PAT v6.0 `auto` (F1@50 / AP_75) |",
        "|---|---|---|---|---|",
    ])
    for ln in LIVECELL_LINES:
        c3g = lc_m["cellpose_cyto3"]["by_group"][ln]
        lcg = lc_m["cellpose_livecell"]["by_group"][ln]
        p10g = lc_m["pat_v6_10x"]["by_group"][ln]
        paug = lc_m["pat_v6_auto"]["by_group"][ln]
        lines.append(
            f"| {ln} | {c3g['f1_50']['mean']:.4f} / {c3g['ap_75']['mean']:.4f} | "
            f"{lcg['f1_50']['mean']:.4f} / {lcg['ap_75']['mean']:.4f} | "
            f"{p10g['f1_50']['mean']:.4f} / {p10g['ap_75']['mean']:.4f} | "
            f"{paug['f1_50']['mean']:.4f} / {paug['ap_75']['mean']:.4f} |"
        )

    lines.extend([
        "",
        f"- **정직한 한계 기록 (`auto` 배율 오라우팅 및 고-IoU 경계 정밀도)**: `PAT v6.0 (auto)`의 LIVECell 240장 배율 자동 판정 분포는 `{lc_m['pat_v6_auto'].get('mag_regime_counts', {})}`이며, `10x` 고정 대비 `5x_MACRO` 또는 `40x_HIGH_MAG`로 오라우팅된 시야에서 분할 성능이 하락하였다. 또한 `PAT v6.0 (10x)`의 `AP_75`({lc_m['pat_v6_10x']['overall']['ap_75']['mean']:.4f})는 `AP_50`({lc_m['pat_v6_10x']['overall']['ap_50']['mean']:.4f}) 대비 큰 폭으로 하락하여 픽셀 정밀 경계(IoU>=0.75)는 대형 범용 분할기(`Cellpose-cyto3`, `Cellpose-livecell`) 대비 취약함이 확인되었다.",
    ])

    if nr_m:
        lines.extend([
            "",
            "### 2.3 NeurIPS 2022 CellSeg Official Labeled Tuning Split 성적",
            "",
            "#### (A) 주 평가 대상: 무표지 투과광 코호트 (Brightfield / Phase-Contrast / DIC)",
            "",
            "| 모델 | AP_50 (95% CI) | AP_75 (95% CI) | mAP_50_95 (95% CI) | Instance F1@0.50 (95% CI) | Precision@0.50 | Recall@0.50 | 지연시간 P50 (ms) |",
            "|---|---|---|---|---|---:|---:|---:|",
        ])
        for mk, mlbl in model_labels:
            lf = nr_m[mk]["by_group"]["label_free_transmitted"]
            lines.append(
                f"| {mlbl} | {_ci_str(lf['ap_50'])} | {_ci_str(lf['ap_75'])} | {_ci_str(lf['map_50_95'])} | "
                f"{_ci_str(lf['f1_50'])} | {lf['precision_50']['mean']:.4f} | {lf['recall_50']['mean']:.4f} | "
                f"{lf['latency_ms']['p50']:.1f} |"
            )
        lines.extend([
            "",
            "#### (B) 도메인 한계 참고용: 전체 101장 및 염색/형광 코호트 분리 성적",
            "",
            "| 모델 | 전체 101장 F1@0.50 / AP_50 / AP_75 | 염색·형광 코호트 F1@0.50 / AP_50 / AP_75 |",
            "|---|---|---|",
        ])
        for mk, mlbl in model_labels:
            ov = nr_m[mk]["overall"]
            sf = nr_m[mk]["by_group"].get("stained_or_fluorescence", {})
            sf_str = (
                f"{sf['f1_50']['mean']:.4f} / {sf['ap_50']['mean']:.4f} / {sf['ap_75']['mean']:.4f}"
                if sf.get("n_images", 0) > 0
                else "N/A"
            )
            lines.append(
                f"| {mlbl} | {ov['f1_50']['mean']:.4f} / {ov['ap_50']['mean']:.4f} / {ov['ap_75']['mean']:.4f} | {sf_str} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Track 2 — Fair Ablation 기반 Panoptic Quality (PQ) 및 Open-Set Error (A-OSE / WI)",
        "",
        f"- 평가셋 명칭: **Synthetic Perturbation Stress Benchmark** (`test_vault_pat_v3`, n={t2['n_images']}: 미생물 오염 양성 {t2['n_contaminated_fovs']}장 / 음성 {t2['n_clean_fovs']}장)",
        "- 본 평가셋은 실제 세포·파편·미생물 영상을 결합한 합성 교란 스트레스 시험지이며, 자연 임상 표본과 구분하여 해석해야 한다.",
        "",
        "### 3.1 5개 대조군 Panoptic Quality (Kirillov CVPR 2019 & Metrics Reloaded NM 2024) 및 A-OSE / WI (Dhamija CVPR 2020)",
        "",
        "| 대조군 | mPQ (3-class, 95% CI) | PQ_live (SQ / RQ) | PQ_dead (SQ / RQ) | PQ_debris (SQ / RQ) | 이진 세포 PQ (Live+Dead) | A-OSE (IoU>=0.1) | A-OSE (IoU>=0.5) | Wilderness Impact (WI, 95% CI) | 지연 P50 (ms) |",
        "|---|---|---|---|---|---|---:|---:|---|---:|",
    ])
    arm_labels = [
        ("cellpose_cyto3_raw", "1. Cellpose-cyto3 (Raw)"),
        ("cellpose_livecell_raw", "2. Cellpose-livecell (Raw)"),
        ("cellpose_cyto3_physical_gate", "3. Cellpose-cyto3 + Physical Gate"),
        ("cellpose_cyto3_pat_stage3_hybrid", "4. Cellpose-cyto3 + PAT Stage-3 (Hybrid)"),
        ("pat_v6_unified", "5. SafetyNet-PAT v6.0 (4.48M 통합)"),
    ]
    for ak, albl in arm_labels:
        ad = t2["arms"][ak]
        p3 = ad["panoptic_3class"]
        pc = p3["per_class"]
        pb = ad["panoptic_cell_binary_agnostic"]
        os_d = ad["open_set"]
        lines.append(
            f"| {albl} | {p3['mPQ']:.4f} [{p3['mPQ_ci95'][0]:.4f}, {p3['mPQ_ci95'][1]:.4f}] | "
            f"{pc['live']['pq']:.4f} ({pc['live']['sq']:.3f}/{pc['live']['rq']:.3f}) | "
            f"{pc['dead']['pq']:.4f} ({pc['dead']['sq']:.3f}/{pc['dead']['rq']:.3f}) | "
            f"{pc['debris']['pq']:.4f} ({pc['debris']['sq']:.3f}/{pc['debris']['rq']:.3f}) | "
            f"{pb['PQ']:.4f} | {os_d['a_ose_iou01']} (Deb:{os_d['a_ose_debris_to_cell']}, Mic:{os_d['a_ose_microbe_to_cell']}) | "
            f"{os_d['a_ose_iou05']} | {os_d['wilderness_impact']:.4f} [{os_d['wilderness_impact_ci95'][0]:.4f}, {os_d['wilderness_impact_ci95'][1]:.4f}] | "
            f"{ad['latency_ms']['p50']:.1f} |"
        )

    lines.extend([
        "",
        "### 3.2 미생물 오염 시야 검출 (33 양성 / 159 음성) — Clopper-Pearson Exact 95% 신뢰구간",
        "",
        "| 대조군 | TP / FP / FN / TN | 민감도 (Clopper-Pearson 95% CI) | 특이도 (Clopper-Pearson 95% CI) | 정밀도 (Clopper-Pearson 95% CI) |",
        "|---|---|---|---|---|",
    ])
    for ak, albl in arm_labels:
        cc = t2["arms"][ak]["contamination_clopper_pearson"]
        if cc.get("supported"):
            s_ci = cc["sensitivity"]
            sp_ci = cc["specificity"]
            pr_ci = cc["precision"]
            lines.append(
                f"| {albl} | {cc['tp']} / {cc['fp']} / {cc['fn']} / {cc['tn']} | "
                f"{s_ci['rate_pct']:.2f}% ({s_ci['k']}/{s_ci['n']}, 95% CI [{s_ci['ci95_lo_pct']:.2f}%, {s_ci['ci95_hi_pct']:.2f}%]) | "
                f"{sp_ci['rate_pct']:.2f}% ({sp_ci['k']}/{sp_ci['n']}, 95% CI [{sp_ci['ci95_lo_pct']:.2f}%, {sp_ci['ci95_hi_pct']:.2f}%]) | "
                f"{pr_ci['rate_pct']:.2f}% ({pr_ci['k']}/{pr_ci['n']}, 95% CI [{pr_ci['ci95_lo_pct']:.2f}%, {pr_ci['ci95_hi_pct']:.2f}%]) |"
            )
        else:
            lines.append(f"| {albl} | N/A | 미지원 (Closed-World 세포 분할기) | 미지원 | 미지원 |")

    # Track 3
    pat3 = t3["pat_v6_acuity_snr"]
    c3_3 = t3["cellpose_cyto3_cellprob"]
    op = pat3.get("builtin_gate_operating_point", {})
    lines.extend([
        "",
        "---",
        "",
        "## 4. Track 3 — Selective Prediction Risk-Coverage 곡선 및 AURC (디포커스 스윕 n=240 FOV)",
        "",
        f"- 실험 설계: LIVECell 공식 테스트 대표 40장(세포주별 5장) x Gaussian 디포커스 스윕 (`sigma = {t3['sigmas_px']}` px -> {t3['n_total_fovs']}개 시야), 모든 시야를 정초점(`sigma=0.0`) 공식 GT 마스크와 비교.",
        "",
        "| 모델 및 초점 신뢰도 지표 | Risk=(1-F1@0.50) AURC [10-100%] (95% CI) | E-AURC [10-100%] | Risk=NCE AURC [10-100%] (95% CI) | E-AURC (NCE) | 전체 100% 평균 Risk (F1 / NCE) |",
        "|---|---|---|---|---|---|",
        f"| SafetyNet-PAT v6.0 (`fov_acuity_snr_p995`) | {pat3['risk_f1']['aurc_10_100_norm']:.4f} [{pat3['risk_f1']['aurc_10_100_norm_ci95'][0]:.4f}, {pat3['risk_f1']['aurc_10_100_norm_ci95'][1]:.4f}] | {pat3['risk_f1']['e_aurc_10_100_norm']:.4f} | {pat3['risk_nce']['aurc_10_100_norm']:.4f} [{pat3['risk_nce']['aurc_10_100_norm_ci95'][0]:.4f}, {pat3['risk_nce']['aurc_10_100_norm_ci95'][1]:.4f}] | {pat3['risk_nce']['e_aurc_10_100_norm']:.4f} | {pat3['risk_f1']['random_baseline_risk']:.4f} / {pat3['risk_nce']['random_baseline_risk']:.4f} |",
        f"| Cellpose-cyto3 (`mean cellprob fg`) | {c3_3['risk_f1']['aurc_10_100_norm']:.4f} [{c3_3['risk_f1']['aurc_10_100_norm_ci95'][0]:.4f}, {c3_3['risk_f1']['aurc_10_100_norm_ci95'][1]:.4f}] | {c3_3['risk_f1']['e_aurc_10_100_norm']:.4f} | {c3_3['risk_nce']['aurc_10_100_norm']:.4f} [{c3_3['risk_nce']['aurc_10_100_norm_ci95'][0]:.4f}, {c3_3['risk_nce']['aurc_10_100_norm_ci95'][1]:.4f}] | {c3_3['risk_nce']['e_aurc_10_100_norm']:.4f} | {c3_3['risk_f1']['random_baseline_risk']:.4f} / {c3_3['risk_nce']['random_baseline_risk']:.4f} |",
        "",
        f"- **PAT v6.0 내장 FOV Focus Gate 작동점**: 수용률(Coverage) `{op.get('coverage', 0.0)*100:.1f}%` ({op.get('n_accepted', 0)}/{t3['n_total_fovs']}), 수용 시야 내 선택적 위험 `Risk(1-F1@0.50)={op.get('selective_risk_f1', 0.0):.4f}`, `Risk(NCE)={op.get('selective_risk_nce', 0.0):.4f}`.",
        "",
        "### 4.1 디포커스 수준(`sigma`)별 F1@0.50, NCE 및 PAT 기권률",
        "",
        "| sigma (px) | PAT v6.0 F1@0.50 | PAT v6.0 NCE | PAT Acuity SNR | PAT 기권률 (%) | Cellpose-cyto3 F1@0.50 | Cellpose-cyto3 NCE | Cellpose mean cellprob |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sig in DEFOCUS_SIGMAS:
        sk = f"{sig:.1f}"
        ps = pat3["by_sigma"][sk]
        cs = c3_3["by_sigma"][sk]
        lines.append(
            f"| {sk} | {ps['mean_f1_50']:.4f} | {ps['mean_risk_nce']:.4f} | {ps['mean_conf']:.2f} | "
            f"{ps['abstention_rate_pct']:.1f}% | {cs['mean_f1_50']:.4f} | {cs['mean_risk_nce']:.4f} | {cs['mean_conf']:.4f} |"
        )

    lines.extend([
        "",
        "### 4.2 핵심 객관적 관찰 요약 (강점 및 확인된 한계)",
        "",
        "- **순수 세포 분할(Track 1)**: 범용 대형 분할기(`Cellpose-cyto3`, `Cellpose-livecell`)가 LIVECell(F1@0.50 `0.8220` / `0.7976`, AP_75 `0.4419` / `0.4448`)과 NeurIPS CellSeg 무표지 투과광(F1@0.50 `0.8512` / `0.5481`) 모두에서 `PAT v6.0 10x`(LIVECell F1@0.50 `0.6079`, AP_75 `0.2610`; NeurIPS 무표지 F1@0.50 `0.2333`)를 크게 상회하였다. 특히 고밀도 융합 시트(BV2/MCF7 1,000+ 세포)와 신경돌기형(SHSY5Y F1@0.50 `0.2655`), 고임계값(`IoU>=0.75`) 정밀 경계, 미경험 현미경 모달리티(NeurIPS DIC/비표준 배율), `auto` 배율 오라우팅(240장 중 117장이 `5x_MACRO`로 라우팅)이 `PAT v6.0`의 명확한 한계로 확인되었다. (참고: NeurIPS `cell_00101.tif` 10496×8415 초대형 WSI는 메모리 안전을 위해 비겹침 2048×2048 타일링으로 채점하였다.)",
        "- **교란 환경 Panoptic & Open-Set(Track 2)**: `Synthetic Perturbation Stress Benchmark (n=192)`에서 단순 Physical Gate 추가(`cyto3 + PhysGate`)는 정초점 교란체를 제거하지 못해 `A-OSE=856`으로 무효과였다. `cyto3 + PAT Stage-3 (Hybrid)`는 `A-OSE`를 `20`(`WI=0.0021`)까지 낮췄으나 `cyto3`가 사멸 세포 분할을 누락해 `PQ_dead=0.1371`, `mPQ=0.3760`에 머물렀다. 반면 통합 `PAT v6.0`은 `mPQ=0.6399` (`PQ_live=0.5755`, `PQ_dead=0.6511`, `PQ_debris=0.6930`), `A-OSE=39`(`WI=0.0034`), 오염 검출 민감도 `100.00%` (33/33, Clopper-Pearson 95% CI `[89.42%, 100.00%]`) · 특이도 `100.00%` (159/159, 95% CI `[97.71%, 100.00%]`)를 기록하였다.",
        "- **디포커스 선택적 예측(Track 3)**: 원시 `AURC[10–100%]`는 약한 블러(`sigma=1..2 px`)에서도 분할을 유지하는 `Cellpose-cyto3`(`0.3074`)가 `PAT v6.0`(`0.5516`)보다 낮았다. 반면 초점 신뢰도 순위 정렬의 오라클 대비 초과 오차(`E-AURC`)는 `PAT v6.0 FOV Acuity SNR`(`0.0110`)이 `Cellpose-cyto3 mean cellprob`(`0.0564`) 대비 **5.1배 낮아**, 블러 심화(`sigma>=3 px`) 시 `cellprob`가 `0.83` 이상으로 과신하는 반면 `Acuity SNR`은 `1.90 -> 0.00`으로 단조 감소하여 기권 게이트(95%–100% 기권)로 기능함을 정량 확인하였다.",
        "",
        "---",
        "",
        "## 5. 생성 산출물 목록",
        "",
        "- 원시 수치 JSON: `experiments/academic_benchmark_v6/ACADEMIC_BENCHMARK_RESULTS.json`",
        "- 300 DPI 학술 차트 4종 (`experiments/academic_benchmark_v6/figures/`):",
        "  1. `fig1_livecell_neurips_ap_f1.png` — LIVECell 세포주별 및 NeurIPS CellSeg 무표지 AP_50/AP_75/F1@0.50 (95% CI)",
        "  2. `fig2_fair_ablation_mpq_aose.png` — 5개 대조군 Fair Ablation mPQ 및 A-OSE/WI 비교",
        "  3. `fig3_selective_risk_coverage_aurc.png` — 디포커스 환경 Risk-Coverage 곡선 및 AURC 비교",
        "  4. `fig4_qualitative_gt_comparison.png` — LIVECell 공식 GT vs Cellpose-cyto3 vs PAT v6.0 정성 비교 (우수 2장 + 한계 2장)",
        "- 참고: Hemocytometer 격자 기반 정밀 계수 및 Wet-lab 도메인 검증은 본 순수 분할/교란/디포커스 국제 지표 감사(시험 A)와 분리된 별도 프로토콜로 관리된다.",
    ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Main Orchestrator (with Modular Cache Support for Resumable Windows Execution)
# =============================================================================
def _save_cache(name: str, data: Dict[str, Any]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_cache(name: str) -> Optional[Dict[str, Any]]:
    p = CACHE_DIR / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="SafetyNet-PAT v6.0 Academic Standards Benchmark (100% Frozen)")
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["all"],
        choices=["all", "step1_livecell", "step1_neurips", "track1_livecell", "track1_neurips", "track2", "track3", "step5"],
    )
    parser.add_argument("--force", action="store_true", help="Re-run steps even if cache exists")
    args = parser.parse_args()
    steps = set(args.steps)
    run_all = "all" in steps

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    train_idx: Optional[Dict[str, Any]] = None
    lc_manifest: Optional[Dict[str, Any]] = None
    nr_manifest: Optional[Dict[str, Any]] = None

    # Step 1A: LIVECell
    if run_all or "step1_livecell" in steps or "track1_livecell" in steps or "track3" in steps or "step5" in steps:
        mp = LIVECELL_DIR / "manifest.json"
        if mp.exists() and (not args.force) and ("step1_livecell" not in steps):
            lc_manifest = json.loads(mp.read_text(encoding="utf-8"))
        else:
            train_idx = _build_train_leakage_index()
            lc_manifest = prepare_livecell_official_test(train_idx)

    # Step 1B: NeurIPS 2022 CellSeg
    if run_all or "step1_neurips" in steps or "track1_neurips" in steps:
        mp_nr = NEURIPS_DIR / "manifest.json"
        if mp_nr.exists() and (not args.force) and ("step1_neurips" not in steps):
            nr_manifest = json.loads(mp_nr.read_text(encoding="utf-8"))
        else:
            if train_idx is None:
                train_idx = _build_train_leakage_index()
            nr_manifest = prepare_neurips_cellseg(train_idx)
    elif (NEURIPS_DIR / "manifest.json").exists():
        nr_manifest = json.loads((NEURIPS_DIR / "manifest.json").read_text(encoding="utf-8"))

    # Lazy-load frozen models only if inference steps are requested
    need_models = run_all or any(s in steps for s in ("track1_livecell", "track1_neurips", "track2", "track3"))
    cp: Optional[CellposeRunner] = None
    p6: Optional[PATv6Predictor] = None
    if need_models:
        print("\n[Init] Loading 100% Frozen Models (Cellpose-cyto3, Cellpose-livecell, SafetyNet-PAT v6.0 base)...", flush=True)
        cp = CellposeRunner()
        p6 = PATv6Predictor(v6_weights_path=DEFAULT_PAT_V6_WEIGHTS, adapter_weights_path=None)
        print(
            f"  [Frozen Check] PAT v6.0 params={p6.total_parameters():,}, device={p6.device}, "
            f"adapter_active={p6.adapter is not None}, weights_sha256={sha256_file(DEFAULT_PAT_V6_WEIGHTS)}",
            flush=True,
        )

    # Track 1A: LIVECell
    if run_all or "track1_livecell" in steps:
        assert lc_manifest is not None and cp is not None and p6 is not None
        t1_lc = _run_track1_on_dataset("LIVECell_Official_Test_240", lc_manifest["samples"], cp, p6, save_qual_cache=True)
        _save_cache("track1_livecell", t1_lc)
        gc.collect()

    # Track 1B: NeurIPS 2022 CellSeg
    if run_all or "track1_neurips" in steps:
        assert nr_manifest is not None and cp is not None and p6 is not None
        t1_nr = _run_track1_on_dataset("NeurIPS2022_CellSeg_Tuning_101", nr_manifest["samples"], cp, p6, save_qual_cache=False)
        _save_cache("track1_neurips", t1_nr)
        gc.collect()

    # Track 2: Fair Ablation PQ & A-OSE
    if run_all or "track2" in steps:
        assert cp is not None and p6 is not None
        t2_res = run_track2_fair_ablation(cp, p6)
        _save_cache("track2_fair_ablation", t2_res)
        gc.collect()

    # Track 3: Selective Prediction Defocus AURC
    if run_all or "track3" in steps:
        assert lc_manifest is not None and cp is not None and p6 is not None
        t3_res = run_track3_selective_prediction(lc_manifest, cp, p6)
        _save_cache("track3_selective_prediction", t3_res)
        gc.collect()

    # Step 5: Assemble JSON + Render 4 300-DPI Figures + Objective Report
    if run_all or "step5" in steps:
        print("\n[Step 5] Generating ACADEMIC_BENCHMARK_RESULTS.json, 4x 300 DPI Figures, and Report...", flush=True)
        t1_lc = _load_cache("track1_livecell")
        t1_nr = _load_cache("track1_neurips")
        t2_res = _load_cache("track2_fair_ablation")
        t3_res = _load_cache("track3_selective_prediction")
        assert lc_manifest is not None and t1_lc is not None and t2_res is not None and t3_res is not None

        if p6 is None:
            p6_tmp = PATv6Predictor(v6_weights_path=DEFAULT_PAT_V6_WEIGHTS, adapter_weights_path=None)
            total_params = p6_tmp.total_parameters()
            dev_str = p6_tmp.device
            del p6_tmp
        else:
            total_params = p6.total_parameters()
            dev_str = p6.device

        step1_summary: Dict[str, Any] = {
            "livecell": {k: v for k, v in lc_manifest.items() if k != "samples"},
        }
        if nr_manifest is not None:
            step1_summary["neurips"] = {k: v for k, v in nr_manifest.items() if k != "samples"}

        full_results: Dict[str, Any] = {
            "metadata": {
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "frozen_evaluation": True,
                "pat_v6_weights": str(DEFAULT_PAT_V6_WEIGHTS.relative_to(ROOT_DIR)).replace("\\", "/"),
                "pat_v6_sha256": sha256_file(DEFAULT_PAT_V6_WEIGHTS),
                "universal_sha256": sha256_file(DEFAULT_UNIVERSAL_WEIGHTS),
                "pat_v6_total_params": int(total_params),
                "device": dev_str,
                "iou_thresholds": IOU_THRESHOLDS,
                "bootstrap_iterations": 1000,
            },
            "step1_datasets": step1_summary,
            "track1_livecell": t1_lc,
            "track1_neurips": t1_nr if t1_nr is not None else {},
            "track2_fair_ablation": t2_res,
            "track3_selective_prediction": t3_res,
        }

        render_fig1_livecell_neurips(full_results, FIG_DIR / "fig1_livecell_neurips_ap_f1.png")
        print("  Saved fig1_livecell_neurips_ap_f1.png (300 DPI)", flush=True)
        render_fig2_fair_ablation(full_results, FIG_DIR / "fig2_fair_ablation_mpq_aose.png")
        print("  Saved fig2_fair_ablation_mpq_aose.png (300 DPI)", flush=True)
        render_fig3_selective_aurc(full_results, FIG_DIR / "fig3_selective_risk_coverage_aurc.png")
        print("  Saved fig3_selective_risk_coverage_aurc.png (300 DPI)", flush=True)
        fig4_meta = render_fig4_qualitative_comparison(lc_manifest, full_results, FIG_DIR / "fig4_qualitative_gt_comparison.png")
        full_results["fig4_qualitative_cases"] = fig4_meta
        print("  Saved fig4_qualitative_gt_comparison.png (300 DPI)", flush=True)

        json_path = OUT_DIR / "ACADEMIC_BENCHMARK_RESULTS.json"
        json_path.write_text(json.dumps(full_results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Saved {json_path}", flush=True)

        rep_path = OUT_DIR / "ACADEMIC_BENCHMARK_REPORT.md"
        write_objective_report(full_results, rep_path)
        print(f"  Saved {rep_path}", flush=True)
        print("\n[DONE] Academic Standards Benchmark Audit complete.", flush=True)


if __name__ == "__main__":
    main()
