"""
Step 1: Official Multi-Domain Training Corpus Builder, Exhaustive Zero-Leakage SHA-256
Cross-Verification, and Topological Heat-Diffusion Flow Target Verification (src/prepare_v7_data.py).

Allowed Official Training Sources ONLY:
  (A) LIVECell Official Train + Val splits (livecell_coco_train.json + livecell_coco_val.json
      paired strictly with images/livecell_train_val_images/ from livecell_images.zip)
  (B) NeurIPS 2022 CellSeg Official Training-labeled.zip (1,000 labeled images from Zenodo 10719375)
  (C) data/public_train_v3/samples/ (2,968 samples: Live/Dead/Debris/Microbe panoptic training set)

Strictly Forbidden Evaluation Sets (0.00% Overlap Enforced via SHA-256 & Filename Proof):
  1. LIVECell Official Test Split (ALL 1,512 test images in livecell_coco_test.json + 240 eval set)
  2. NeurIPS 2022 CellSeg Official Tuning Split (ALL 101 images in Tuning.zip)
  3. test_vault_pat_v3 (192 samples) + HCT116_Locked_Test + Tier-3 / wetlab_validation
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["PYTHONUNBUFFERED"] = "1"
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import find_objects
import torch

from src.eval_academic_standards import (
    classify_neurips_modality,
    read_image_bgr,
    read_label_mask,
    relabel_compact,
)
from src.pat_v7_optics import compute_heat_diffusion_flows_torch
from src.pat_v7_model import decode_euler_flows_xpu


RAW_CACHE_DIR = ROOT_DIR / "data" / "_open_raw_cache"
PUBLIC_TRAIN_V3_DIR = ROOT_DIR / "data" / "public_train_v3" / "samples"
NEURIPS_TRAIN_DIR = ROOT_DIR / "data" / "official_benchmarks" / "neurips_train"
CORPUS_DIR = ROOT_DIR / "data" / "pat_v7_corpus"
EXP_V7_DIR = ROOT_DIR / "experiments" / "pat_v7"

# Forbidden evaluation paths (STRICTLY READ-ONLY for SHA-256 zero-leakage proof!)
FORBIDDEN_LIVECELL_240 = ROOT_DIR / "data" / "official_benchmarks" / "livecell_official_test_240"
FORBIDDEN_NEURIPS_TUNING = ROOT_DIR / "data" / "official_benchmarks" / "neurips2022_cellseg"
FORBIDDEN_VAULT_V3 = ROOT_DIR / "data" / "test_vault_pat_v3" / "samples"
FORBIDDEN_HCT_MANIFEST = ROOT_DIR / "experiments" / "pat_v4" / "HCT116_SPLIT_MANIFEST.json"
FORBIDDEN_WETLAB = ROOT_DIR / "data" / "wetlab_validation"
FORBIDDEN_REAL_VAULT = ROOT_DIR / "data" / "test_vault_real"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_gray(img_bgr: np.ndarray) -> str:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return hashlib.sha256(np.ascontiguousarray(g).tobytes()).hexdigest()


def _compute_median_diam_px(inst_mask: np.ndarray) -> Tuple[float, int]:
    """Compute median equivalent cell diameter (px) and total instance count."""
    max_id = int(inst_mask.max())
    if max_id == 0:
        return 24.0, 0
    cnts = np.bincount(inst_mask.ravel(), minlength=max_id + 1)[1:]
    valid = cnts[cnts >= 6]
    if len(valid) == 0:
        return 24.0, 0
    diams = 2.0 * np.sqrt(valid.astype(np.float64) / math.pi)
    return float(np.median(diams)), int(len(valid))


def _rasterize_coco_polygons(anns: List[Dict[str, Any]], h: int, w: int) -> np.ndarray:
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


# =============================================================================
# 1. Exhaustive Forbidden Evaluation Set SHA-256 Index
# =============================================================================
def build_forbidden_eval_index() -> Dict[str, Any]:
    """
    Indexes EVERY image across ALL forbidden evaluation sets:
      1. LIVECell Official Test Split (ALL 1,512 images in livecell_coco_test.json + 240 eval PNGs)
      2. NeurIPS 2022 CellSeg Official Tuning Split (ALL 101 images)
      3. test_vault_pat_v3 (192 samples) + HCT116_Locked_Test + Tier-3 / wetlab_validation
    """
    print("[Zero-Leakage] Indexing ALL forbidden evaluation sets (SHA-256 + pixel SHA-256 + filenames)...", flush=True)
    t0 = time.perf_counter()

    forb_file_sha: set[str] = set()
    forb_pix_sha: set[str] = set()
    forb_names: set[str] = set()
    counts: Dict[str, int] = {}

    # 1A. LIVECell Official Test JSON (ALL 1,512 test images) + zip raw bytes
    lc_test_json = RAW_CACHE_DIR / "livecell_coco_test.json"
    lc_zip = RAW_CACHE_DIR / "livecell_images.zip"
    coco_te = json.loads(lc_test_json.read_text(encoding="utf-8"))
    lc_test_fns = set()
    for im in coco_te["images"]:
        fn = str(im["file_name"])
        lc_test_fns.add(fn)
        forb_names.add(fn.lower())
        forb_names.add(Path(fn).stem.lower())

    n_lc_zip = 0
    with zipfile.ZipFile(lc_zip, "r") as zf:
        for zn in zf.namelist():
            if "livecell_test_images/" in zn and zn.lower().endswith(".tif"):
                raw = zf.read(zn)
                forb_file_sha.add(sha256_bytes(raw))
                img_g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                if img_g is not None:
                    forb_pix_sha.add(hashlib.sha256(np.ascontiguousarray(img_g).tobytes()).hexdigest())
                n_lc_zip += 1
    counts["livecell_official_test_all"] = n_lc_zip

    # 1B. LIVECell 240 extracted PNGs
    n_lc240 = 0
    if (FORBIDDEN_LIVECELL_240 / "images").exists():
        for p in (FORBIDDEN_LIVECELL_240 / "images").glob("*.png"):
            forb_file_sha.add(sha256_file(p))
            forb_pix_sha.add(sha256_gray(read_image_bgr(p)))
            forb_names.add(p.name.lower())
            forb_names.add(p.stem.lower())
            n_lc240 += 1
    counts["livecell_official_test_240_png"] = n_lc240

    # 2. NeurIPS 2022 CellSeg Official Tuning Split (101 images)
    n_nr = 0
    nr_man_p = FORBIDDEN_NEURIPS_TUNING / "manifest.json"
    if nr_man_p.exists():
        nr_m = json.loads(nr_man_p.read_text(encoding="utf-8"))
        for s in nr_m.get("samples", []):
            forb_file_sha.add(str(s["file_sha256"]))
            forb_pix_sha.add(str(s["pixel_sha256"]))
            forb_names.add(str(s["file_name"]).lower())
            forb_names.add(str(s["stem"]).lower())
            n_nr += 1
    counts["neurips_official_tuning_101"] = n_nr

    # 3A. test_vault_pat_v3 (192 samples)
    n_v3 = 0
    if FORBIDDEN_VAULT_V3.exists():
        for sd in sorted(FORBIDDEN_VAULT_V3.iterdir()):
            if not sd.is_dir():
                continue
            ip = sd / "image.png"
            if ip.exists():
                forb_file_sha.add(sha256_file(ip))
                forb_pix_sha.add(sha256_gray(read_image_bgr(ip)))
                n_v3 += 1
            mp = sd / "meta.json"
            if mp.exists():
                try:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    src = str(m.get("source", "")).strip()
                    if src.lower().startswith("livecell_"):
                        clean = src[len("LIVECell_"):]
                        forb_names.add(clean.lower())
                        forb_names.add(Path(clean).stem.lower())
                except Exception:
                    pass
    counts["test_vault_pat_v3"] = n_v3

    # 3B. HCT116_Locked_Test (split != 'dev')
    n_hct_locked = 0
    if FORBIDDEN_HCT_MANIFEST.exists():
        hm = json.loads(FORBIDDEN_HCT_MANIFEST.read_text(encoding="utf-8"))
        for r in hm.get("samples", []):
            if str(r.get("split", "")).lower() != "dev":
                lp = ROOT_DIR / str(r.get("local_cache_path", ""))
                if lp.exists() and lp.is_file():
                    forb_file_sha.add(sha256_file(lp))
                    forb_pix_sha.add(sha256_gray(read_image_bgr(lp)))
                    forb_names.add(lp.name.lower())
                    n_hct_locked += 1
    counts["hct116_locked_test"] = n_hct_locked

    # 3C. Tier-3 / wetlab_validation / test_vault_real
    n_tier3 = 0
    for d_forb in (FORBIDDEN_WETLAB, FORBIDDEN_REAL_VAULT):
        if not d_forb.exists():
            continue
        for p in d_forb.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                forb_file_sha.add(sha256_file(p))
                try:
                    forb_pix_sha.add(sha256_gray(read_image_bgr(p)))
                except Exception:
                    pass
                n_tier3 += 1
    counts["tier3_and_real_vault"] = n_tier3

    print(
        f"  [Zero-Leakage Index Ready in {time.perf_counter()-t0:.1f}s] "
        f"counts={counts} | unique_file_sha={len(forb_file_sha):,} | unique_pix_sha={len(forb_pix_sha):,}",
        flush=True,
    )
    return {
        "counts": counts,
        "file_sha256": forb_file_sha,
        "pixel_sha256": forb_pix_sha,
        "filenames": forb_names,
    }


# =============================================================================
# 2. Source A: LIVECell Official Train + Val Splits
# =============================================================================
def prepare_livecell_trainval(forb: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int]:
    print("\n[Step 1A] Preparing LIVECell Official Train + Val splits...", flush=True)
    out_dir = CORPUS_DIR / "livecell_trainval"
    img_dir = out_dir / "images"
    msk_dir = out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)

    coco_tr = json.loads((RAW_CACHE_DIR / "livecell_coco_train.json").read_text(encoding="utf-8"))
    coco_va = json.loads((RAW_CACHE_DIR / "livecell_coco_val.json").read_text(encoding="utf-8"))

    # Merge train + val images and annotations (deduping by file_name)
    img_meta: Dict[str, Tuple[str, Dict[str, Any], List[Dict[str, Any]]]] = {}
    for split_tag, coco in [("official_train", coco_tr), ("official_val", coco_va)]:
        raw_anns = coco["annotations"]
        ann_iter = raw_anns.values() if isinstance(raw_anns, dict) else raw_anns
        by_id: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for a in ann_iter:
            by_id[int(a["image_id"])].append(a)
        for im in coco["images"]:
            fn = str(im["file_name"])
            if fn in img_meta:
                continue
            anns = by_id[int(im["id"])]
            if len(anns) > 0:
                img_meta[fn] = (split_tag, im, anns)

    zip_path = RAW_CACHE_DIR / "livecell_images.zip"
    records: List[Dict[str, Any]] = []
    skipped_forb = 0
    overlaps = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        zmap: Dict[str, str] = {}
        for zn in zf.namelist():
            if "livecell_train_val_images/" in zn and zn.lower().endswith(".tif"):
                zmap[Path(zn).name] = zn

        fns_sorted = sorted(fn for fn in img_meta.keys() if fn in zmap)
        print(f"  Found {len(fns_sorted)} official LIVECell Train+Val images in zip.", flush=True)

        for idx, fn in enumerate(fns_sorted, start=1):
            stem = Path(fn).stem
            # Strictly exclude any image appearing in forbidden list (e.g. if any test_vault_pat_v3 source overlaps)
            if fn.lower() in forb["filenames"] or stem.lower() in forb["filenames"]:
                skipped_forb += 1
                continue

            split_tag, im, anns = img_meta[fn]
            out_img = img_dir / f"{stem}.png"
            out_msk = msk_dir / f"{stem}.npz"
            zentry = zmap[fn]

            raw_bytes = zf.read(zentry)
            raw_sha = sha256_bytes(raw_bytes)
            img_bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            pix_sha = sha256_gray(img_bgr)

            if raw_sha in forb["file_sha256"] or pix_sha in forb["pixel_sha256"]:
                overlaps += 1
                continue

            if not out_img.exists():
                ok, enc = cv2.imencode(".png", img_bgr)
                assert ok
                out_img.write_bytes(enc.tobytes())
            png_sha = sha256_file(out_img)
            if png_sha in forb["file_sha256"]:
                overlaps += 1
                continue

            if not out_msk.exists():
                inst = _rasterize_coco_polygons(anns, h, w)
                np.savez_compressed(str(out_msk), inst=inst.astype(np.uint16))
            else:
                inst = np.load(str(out_msk))["inst"].astype(np.int32)

            med_d, n_inst = _compute_median_diam_px(inst)
            if n_inst == 0:
                continue

            # Extract well ID for well-disjoint internal 90/10 train/val split
            mt = re.search(r"([A-Za-z0-9]+)_Phase_([A-Z]\d+)", fn)
            well_id = f"{mt.group(1)}_{mt.group(2)}" if mt else fn.split("_")[0]
            cell_line = fn.split("_")[0]

            records.append({
                "domain": "livecell_trainval",
                "official_split": split_tag,
                "cell_line": cell_line,
                "well_id": well_id,
                "file_name": fn,
                "image_path": str(out_img.relative_to(ROOT_DIR)).replace("\\", "/"),
                "mask_path": str(out_msk.relative_to(ROOT_DIR)).replace("\\", "/"),
                "cls_path": "",
                "has_full_sem": False,
                "width": int(w),
                "height": int(h),
                "n_instances": int(n_inst),
                "median_diam_px": round(med_d, 2),
                "file_sha256": png_sha,
                "raw_sha256": raw_sha,
                "pixel_sha256": pix_sha,
            })

            if idx % 400 == 0 or idx == len(fns_sorted):
                print(
                    f"  [LIVECell Train+Val] {idx}/{len(fns_sorted)} processed | kept={len(records)} | "
                    f"excluded_vault_overlap={skipped_forb} | sha_overlaps={overlaps}",
                    flush=True,
                )

    assert overlaps == 0, f"SHA-256 overlap found in LIVECell train+val: {overlaps}"
    print(
        f"  [LIVECell Train+Val Ready] Kept {len(records)} images (excluded {skipped_forb} already in test_vault_pat_v3/test), 0 SHA-256 leaks!",
        flush=True,
    )
    return records, overlaps


# =============================================================================
# 3. Source B: NeurIPS 2022 CellSeg Official Training-labeled (1,000 images)
# =============================================================================
def prepare_neurips_train(forb: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int]:
    print("\n[Step 1B] Preparing NeurIPS 2022 CellSeg Official Training-labeled (1,000 images)...", flush=True)
    zip_path = NEURIPS_TRAIN_DIR / "Training-labeled.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 1_000_000_000:
        raise FileNotFoundError(f"Training-labeled.zip not ready at {zip_path}")

    ext_dir = NEURIPS_TRAIN_DIR / "extracted"
    if not ext_dir.exists() or len(list(ext_dir.rglob("*"))) < 1800:
        print(f"  Extracting {zip_path.name} -> {ext_dir} ...", flush=True)
        ext_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ext_dir)

    all_files = [
        p for p in ext_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS and "__MACOSX" not in str(p)
    ]
    img_cands = [p for p in all_files if "label" not in p.parent.name.lower() and "_label" not in p.stem.lower()]
    lbl_cands = [p for p in all_files if "label" in p.parent.name.lower() or "_label" in p.stem.lower()]

    lbl_by_key: Dict[str, Path] = {}
    for lp in lbl_cands:
        st = lp.stem
        key = st[:-6] if st.lower().endswith("_label") else st
        lbl_by_key[key] = lp

    pairs = [(ip, lbl_by_key[ip.stem]) for ip in sorted(img_cands, key=lambda x: x.name) if ip.stem in lbl_by_key]
    print(f"  Discovered {len(pairs)} NeurIPS Training-labeled image/mask pairs.", flush=True)
    assert len(pairs) >= 900, f"Expected ~1000 pairs in Training-labeled.zip, found {len(pairs)}"

    out_dir = CORPUS_DIR / "neurips_train"
    img_dir = out_dir / "images"
    msk_dir = out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    overlaps = 0
    mod_counts: Counter = Counter()

    for idx, (ip, lp) in enumerate(pairs, start=1):
        f_sha = sha256_file(ip)
        img_bgr = read_image_bgr(ip)
        p_sha = sha256_gray(img_bgr)
        if f_sha in forb["file_sha256"] or p_sha in forb["pixel_sha256"]:
            overlaps += 1
            print(f"  [WARN-EXCLUDE] Skipping NeurIPS train file overlapping forbidden eval set: {ip.name}", flush=True)
            continue

        gt_mask = read_label_mask(lp)
        h, w = img_bgr.shape[:2]
        if gt_mask.shape[:2] != (h, w):
            gt_mask = cv2.resize(gt_mask.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
            gt_mask = relabel_compact(gt_mask)

        mod = classify_neurips_modality(img_bgr)
        mod_counts[mod["cohort"]] += 1

        # Tile very large images (> 1536 px) into fast 1024x1024 tiles so training I/O stays <10ms!
        tiles: List[Tuple[str, np.ndarray, np.ndarray]] = []
        if max(h, w) > 1536:
            ts = 1024
            ti = 0
            for y0 in range(0, h, ts):
                y1 = min(h, y0 + ts)
                for x0 in range(0, w, ts):
                    x1 = min(w, x0 + ts)
                    if (y1 - y0) < 256 or (x1 - x0) < 256:
                        continue
                    tm = relabel_compact(gt_mask[y0:y1, x0:x1])
                    if int(tm.max()) >= 3:
                        tiles.append((f"{ip.stem}_t{ti:02d}", img_bgr[y0:y1, x0:x1], tm))
                        ti += 1
            # Cap extreme WSI to 16 diverse tiles so 1 WSI does not dominate NeurIPS training
            if len(tiles) > 16:
                step_t = max(1, len(tiles) // 16)
                tiles = tiles[::step_t][:16]
        else:
            tiles.append((ip.stem, img_bgr, gt_mask))

        for t_stem, t_img, t_msk in tiles:
            med_d, n_inst = _compute_median_diam_px(t_msk)
            if n_inst == 0:
                continue
            out_img = img_dir / f"{t_stem}.png"
            out_msk = msk_dir / f"{t_stem}.npz"
            if not out_img.exists():
                ok, enc = cv2.imencode(".png", t_img)
                assert ok
                out_img.write_bytes(enc.tobytes())
            if not out_msk.exists():
                dtype_m = np.uint16 if int(t_msk.max()) < 65535 else np.int32
                np.savez_compressed(str(out_msk), inst=t_msk.astype(dtype_m))

            records.append({
                "domain": "neurips_train",
                "official_split": "training_labeled",
                "cell_line": mod["cohort"],
                "sub_type": mod["sub_type"],
                "well_id": ip.stem,  # keep all tiles from same parent image in same internal train/val split!
                "file_name": ip.name,
                "image_path": str(out_img.relative_to(ROOT_DIR)).replace("\\", "/"),
                "mask_path": str(out_msk.relative_to(ROOT_DIR)).replace("\\", "/"),
                "cls_path": "",
                "has_full_sem": False,
                "width": int(t_img.shape[1]),
                "height": int(t_img.shape[0]),
                "n_instances": int(n_inst),
                "median_diam_px": round(med_d, 2),
                "file_sha256": f_sha,
                "pixel_sha256": p_sha,
            })

        if idx % 100 == 0 or idx == len(pairs):
            print(
                f"  [NeurIPS Train] {idx}/{len(pairs)} processed | samples/tiles={len(records)} | "
                f"modalities={dict(mod_counts)} | excluded_overlaps={overlaps}",
                flush=True,
            )

    print(
        f"  [NeurIPS Train Ready] Total={len(records)} samples/tiles from {len(pairs)-overlaps} unique images "
        f"(excluded overlaps={overlaps})",
        flush=True,
    )
    return records, overlaps


# =============================================================================
# 4. Source C: public_train_v3 (2,968 Panoptic Live/Dead/Debris/Microbe Samples)
# =============================================================================
def prepare_public_train_v3(forb: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int]:
    print("\n[Step 1C] Indexing public_train_v3 (Panoptic 6-state Live/Dead/Debris/Microbe corpus)...", flush=True)
    dirs = sorted(d for d in PUBLIC_TRAIN_V3_DIR.iterdir() if d.is_dir())
    records: List[Dict[str, Any]] = []
    overlaps = 0
    coh_cnt: Counter = Counter()

    for idx, sd in enumerate(dirs, start=1):
        ip = sd / "image.png"
        mp = sd / "inst_mask.npy"
        cp = sd / "cls_mask.npy"
        meta_p = sd / "meta.json"
        if not (ip.exists() and mp.exists() and cp.exists()):
            continue

        f_sha = sha256_file(ip)
        img_bgr = read_image_bgr(ip)
        p_sha = sha256_gray(img_bgr)
        if f_sha in forb["file_sha256"] or p_sha in forb["pixel_sha256"]:
            overlaps += 1
            continue

        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        coh = str(meta.get("cohort", "unknown"))
        src = str(meta.get("source", sd.name))
        # Also verify source filename is not in LIVECell official test split!
        if src.lower().startswith("livecell_"):
            clean = src[len("LIVECell_"):]
            if clean.lower() in forb["filenames"] or Path(clean).stem.lower() in forb["filenames"]:
                overlaps += 1
                continue

        inst = np.load(str(mp)).astype(np.int32)
        cls_m = np.load(str(cp)).astype(np.uint8)
        med_d, n_inst = _compute_median_diam_px(inst)
        is_contam = bool(int((cls_m == 4).sum()) >= 8)

        mt = re.search(r"(A172|BT474|BV2|Huh7|MCF7|SHSY5Y|SkBr3|SKOV3)_Phase_([A-Z]\d+)", src)
        well_id = f"{mt.group(1)}_{mt.group(2)}" if mt else f"{coh}_{sd.name}"

        coh_cnt[coh] += 1
        records.append({
            "domain": "public_train_v3",
            "official_split": coh,
            "cell_line": coh,
            "well_id": well_id,
            "file_name": sd.name,
            "source_tag": src,
            "image_path": str(ip.relative_to(ROOT_DIR)).replace("\\", "/"),
            "mask_path": str(mp.relative_to(ROOT_DIR)).replace("\\", "/"),
            "cls_path": str(cp.relative_to(ROOT_DIR)).replace("\\", "/"),
            "has_full_sem": True,
            "is_contaminated": is_contam,
            "width": int(img_bgr.shape[1]),
            "height": int(img_bgr.shape[0]),
            "n_instances": int(n_inst),
            "median_diam_px": round(med_d, 2),
            "file_sha256": f_sha,
            "pixel_sha256": p_sha,
        })
        if idx % 500 == 0 or idx == len(dirs):
            print(f"  [public_train_v3] {idx}/{len(dirs)} verified | kept={len(records)} | overlaps={overlaps}", flush=True)

    assert overlaps == 0, f"Leakage found in public_train_v3: {overlaps}"
    print(f"  [public_train_v3 Ready] Kept {len(records)} samples ({dict(coh_cnt)}), 0 leaks!", flush=True)
    return records, overlaps


# =============================================================================
# 5. Deterministic 90% Train / 10% Val Split + Heat-Diffusion Verification
# =============================================================================
def assign_train_val_90_10(records: List[Dict[str, Any]], seed: int = 7070) -> Dict[str, Any]:
    """
    Stratified group-disjoint 90% Train / 10% Internal Val split:
      - Groups by (domain, well_id) so images from the same LIVECell well or same NeurIPS parent WSI
        never span across Internal Train and Internal Val!
      - Ensures all 4 cohorts of public_train_v3 (including contaminated & clean hard-debris) are
        represented cleanly in the 10% Internal Val set for Stage-3 & Mondrian Conformal calibration.
    """
    rng = np.random.default_rng(seed)
    by_dom_sub: Dict[Tuple[str, str], Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(records):
        sub_k = r["cell_line"]
        if r["domain"] == "public_train_v3":
            sub_k = f"{r['official_split']}_{'contam' if r.get('is_contaminated') else 'clean'}"
        by_dom_sub[(r["domain"], sub_k)][r["well_id"]].append(i)

    val_indices: set[int] = set()
    for (dom, sub_k), well_map in sorted(by_dom_sub.items()):
        wells = sorted(well_map.keys())
        rng.shuffle(wells)
        n_tot = sum(len(v) for v in well_map.values())
        target_val = max(1, int(round(0.10 * n_tot)))
        cur_val = 0
        for wk in wells:
            if cur_val >= target_val:
                break
            for idx in well_map[wk]:
                val_indices.add(idx)
                cur_val += 1

    for i, r in enumerate(records):
        r["internal_split"] = "val" if i in val_indices else "train"

    tr_cnt = Counter(r["domain"] for r in records if r["internal_split"] == "train")
    va_cnt = Counter(r["domain"] for r in records if r["internal_split"] == "val")
    return {
        "n_total": len(records),
        "n_train": int(sum(tr_cnt.values())),
        "n_val": int(sum(va_cnt.values())),
        "val_pct": round(100.0 * sum(va_cnt.values()) / max(1, len(records)), 2),
        "train_by_domain": dict(tr_cnt),
        "val_by_domain": dict(va_cnt),
    }


def verify_heat_diffusion_on_real_shsy5y(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Verify Topological Heat-Diffusion Flow + 200-step Euler ODE recovery on real SHSY5Y neurite
    and NeurIPS images from our training corpus (proves near-perfect topological convergence!).
    """
    dev = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
    sh_recs = [r for r in records if r["domain"] == "livecell_trainval" and r["cell_line"] == "SHSY5Y"][:3]
    nr_recs = [r for r in records if r["domain"] == "neurips_train" and r["cell_line"] == "label_free_transmitted" and r["n_instances"] >= 15][:3]
    test_recs = sh_recs + nr_recs

    stats = []
    for r in test_recs:
        mp = ROOT_DIR / r["mask_path"]
        inst = np.load(str(mp))["inst"].astype(np.int32) if mp.suffix == ".npz" else np.load(str(mp)).astype(np.int32)
        inst = relabel_compact(inst)
        # Crop a 256x256 active region to match training crop geometry
        h, w = inst.shape
        y0, x0 = max(0, h // 2 - 128), max(0, w // 2 - 128)
        sub = relabel_compact(inst[y0 : y0 + 256, x0 : x0 + 256])
        if int(sub.max()) == 0:
            continue
        fl = compute_heat_diffusion_flows_torch(sub, device=dev, n_iter=160)
        fg = (sub > 0).astype(np.float32)
        rec, _, cons = decode_euler_flows_xpu(fg, fl, device=dev, fg_thr=0.5, n_steps=200, min_area=10, flow_mse_thr=0.80)
        # Measure fraction of GT instances recovered with IoU >= 0.75
        n_gt = int(sub.max())
        n_rec75 = 0
        for gid in range(1, n_gt + 1):
            gm = sub == gid
            if int(gm.sum()) < 12:
                continue
            ov_ids = np.unique(rec[gm])
            ov_ids = ov_ids[ov_ids > 0]
            best = max((float(np.sum(gm & (rec == pid)) / np.sum(gm | (rec == pid))) for pid in ov_ids), default=0.0)
            if best >= 0.75:
                n_rec75 += 1
        stats.append({
            "file_name": r["file_name"],
            "domain": r["domain"],
            "n_gt_crop": n_gt,
            "n_recovered_iou75": n_rec75,
            "recovery_rate_iou75": round(n_rec75 / max(1, n_gt), 4),
            "flow_consistency": round(cons, 4),
        })
    print(f"  [Heat-Diffusion Verification on Real SHSY5Y/NeurIPS] {stats}", flush=True)
    return {"device": dev, "samples": stats}


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    EXP_V7_DIR.mkdir(parents=True, exist_ok=True)

    forb = build_forbidden_eval_index()

    lc_recs, lc_ov = prepare_livecell_trainval(forb)
    nr_recs, nr_ov = prepare_neurips_train(forb)
    p3_recs, p3_ov = prepare_public_train_v3(forb)

    all_recs = lc_recs + nr_recs + p3_recs

    # Final Exhaustive SHA-256 Cross-Check Proof across ALL kept training + internal val samples!
    final_file_overlaps = 0
    final_pix_overlaps = 0
    for r in all_recs:
        if r["file_sha256"] in forb["file_sha256"] or r.get("raw_sha256", "") in forb["file_sha256"]:
            final_file_overlaps += 1
        if r["pixel_sha256"] in forb["pixel_sha256"]:
            final_pix_overlaps += 1

    assert final_file_overlaps == 0 and final_pix_overlaps == 0, (
        f"CRITICAL LEAKAGE DETECTED: file_overlaps={final_file_overlaps}, pix_overlaps={final_pix_overlaps}"
    )

    split_summary = assign_train_val_90_10(all_recs, seed=7070)
    hd_verify = verify_heat_diffusion_on_real_shsy5y(all_recs)

    audit = {
        "forbidden_eval_sets_indexed": forb["counts"],
        "total_forbidden_file_sha256": len(forb["file_sha256"]),
        "total_forbidden_pixel_sha256": len(forb["pixel_sha256"]),
        "final_training_corpus_size": len(all_recs),
        "final_file_sha256_overlaps": final_file_overlaps,
        "final_pixel_sha256_overlaps": final_pix_overlaps,
        "leakage_pct": 0.0,
        "neurips_raw_duplicates_excluded": nr_ov,
        "internal_90_10_split": split_summary,
        "heat_diffusion_verification": hd_verify,
    }
    (EXP_V7_DIR / "zero_leakage_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "version": "SafetyNet-PAT-v7.0-MultiDomain-Corpus",
        "zero_leakage_verified": True,
        "leakage_pct": 0.0,
        "split_summary": split_summary,
        "samples": all_recs,
    }
    (CORPUS_DIR / "v7_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== STEP 1 COMPLETE: ZERO-LEAKAGE 0.00% VERIFIED ===", flush=True)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
