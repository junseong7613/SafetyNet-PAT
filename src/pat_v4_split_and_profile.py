"""
SafetyNet-PAT v4.0 Step 1: Strict 3-Tier HCT116 Split, Local Read-Only Cache & Optical Profiling.

STRICT DATA ISOLATION RULES:
  - ONLY reads C:\\Users\\eb595\\OneDrive\\바탕 화면\\세포 사진\\HCT116(연습용) (100% READ-ONLY).
  - NEVER touches sibling Tier-3 blind folders (HDF, P13, 2026.11.09..., 2026.11.18...).
  - Splits HCT116(연습용) strictly by passage/plate/experiment folder into:
      * Tier 1: ~60% HCT116_Dev         (optical profiling & domain-bridging training ONLY)
      * Tier 2: ~40% HCT116_Locked_Test (SHA-256 locked, NEVER opened until Step 5 single final eval)
  - Saves manifest -> experiments/pat_v4/HCT116_SPLIT_MANIFEST.json
  - Profiles optical physics STRICTLY on HCT116_Dev -> experiments/pat_v4/HCT116_DEV_OPTICAL_PROFILE.json
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import tifffile


ROOT_DIR = Path(__file__).resolve().parent.parent
SOURCE_HCT116_DIR = Path(r"<USER_HOME>\OneDrive\바탕 화면\세포 사진\HCT116(연습용)")
LOCAL_CACHE_DIR = ROOT_DIR / "data" / "hct116_v4_local_cache"
DEV_CACHE_DIR = LOCAL_CACHE_DIR / "dev"
LOCKED_CACHE_DIR = LOCAL_CACHE_DIR / "locked_test"
OUT_DIR = ROOT_DIR / "experiments" / "pat_v4"
MANIFEST_PATH = OUT_DIR / "HCT116_SPLIT_MANIFEST.json"
PROFILE_PATH = OUT_DIR / "HCT116_DEV_OPTICAL_PROFILE.json"

IMG_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"}

# Strictly disjoint experiment/passage group assignment (~60% Dev vs ~40% Locked_Test)
DEV_GROUPS = {
    "p1", "p2", "p3", "p4", "p5", "P6", "P7", "p8", "P9", "p10",
    "96 well plate 배양 결과",
}
LOCKED_GROUPS = {
    "p11", "P12", "P13",
    "4개의 플라스크 결과",
    "root",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _normalize_to_u8_bgr(arr: np.ndarray, is_rgb_order: bool = True) -> np.ndarray:
    if arr.dtype != np.uint8:
        af = arr.astype(np.float32)
        lo, hi = np.percentile(af, [0.1, 99.9])
        if hi <= lo + 1e-6:
            lo, hi = float(af.min()), float(af.max())
        arr = np.clip((af - lo) / max(1e-5, hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[2] == 1:
            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if is_rgb_order else cv2.COLOR_BGRA2BGR)
        if arr.shape[2] == 3:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if is_rgb_order else arr
    raise ValueError(f"Unsupported image array shape: {arr.shape}")


def decode_unicode_image_pages(path: Path) -> List[Tuple[str, np.ndarray, Dict[str, Any]]]:
    """
    Unicode-safe reader supporting 8/16-bit & multi-page TIF (겹tif) + JPG/PNG/BMP.
    Returns list of (page_suffix, bgr_u8, info_dict).
    """
    ext = path.suffix.lower()
    raw = path.read_bytes()
    pages: List[Tuple[str, np.ndarray, Dict[str, Any]]] = []

    if ext in (".tif", ".tiff"):
        try:
            with tifffile.TiffFile(path) as tf:
                n_pages = len(tf.pages)
                # Keep full-resolution microscopy frames (skip tiny embedded thumbnails < 256px)
                valid_pages = []
                for pi, page in enumerate(tf.pages):
                    arr = page.asarray()
                    # Check spatial dims
                    if arr.ndim == 2:
                        h, w = arr.shape
                    elif arr.ndim == 3:
                        if arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
                            h, w = arr.shape[1], arr.shape[2]
                        else:
                            h, w = arr.shape[0], arr.shape[1]
                    else:
                        continue
                    if min(h, w) < 256:
                        continue
                    valid_pages.append((pi, arr, str(arr.dtype), (h, w)))

                if valid_pages:
                    for idx_v, (pi, arr, dt_s, hw) in enumerate(valid_pages):
                        bgr = _normalize_to_u8_bgr(arr, is_rgb_order=True)
                        suf = "" if len(valid_pages) == 1 else f"_p{pi}"
                        pages.append((suf, bgr, {"orig_dtype": dt_s, "page_idx": pi, "total_tif_pages": n_pages}))
                    return pages
        except Exception:
            pass

    # Fallback: np.fromfile + cv2.imdecode or PIL
    try:
        arr_u8 = np.frombuffer(raw, dtype=np.uint8)
        im = cv2.imdecode(arr_u8, cv2.IMREAD_UNCHANGED)
        if im is not None and min(im.shape[:2]) >= 128:
            bgr = _normalize_to_u8_bgr(im, is_rgb_order=False)
            return [("", bgr, {"orig_dtype": str(im.dtype), "page_idx": 0, "total_tif_pages": 1})]
    except Exception:
        pass

    with Image.open(path) as pil_im:
        arr = np.array(pil_im.convert("RGB"))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return [("", bgr, {"orig_dtype": "uint8_pil", "page_idx": 0, "total_tif_pages": 1})]


def _top_group(rel_path: Path) -> str:
    parts = rel_path.parts
    if len(parts) <= 1:
        return "root"
    return parts[0]


def build_split_manifest_and_cache() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DEV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LOCKED_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not SOURCE_HCT116_DIR.exists():
        raise FileNotFoundError(f"Source HCT116 folder not found: {SOURCE_HCT116_DIR}")

    print(f"[Step 1A] Recursively scanning ONLY: {SOURCE_HCT116_DIR}", flush=True)
    discovered: List[Path] = []
    skipped_meta = 0
    for dp, _, fns in os.walk(SOURCE_HCT116_DIR):
        dp_p = Path(dp)
        if ".Metadata" in dp_p.parts:
            skipped_meta += len(fns)
            continue
        for fn in sorted(fns):
            p = dp_p / fn
            if p.suffix.lower() in IMG_EXTS:
                discovered.append(p)

    print(f"  Found {len(discovered)} image files (skipped {skipped_meta} .Metadata auxiliary files)", flush=True)

    # First pass: hash & decode every file (including multi-page TIFs) and deduplicate exact SHA-256
    records: List[Dict[str, Any]] = []
    seen_file_hashes: Dict[str, str] = {}
    dup_skipped = 0
    multipage_files = 0
    decode_errors = []

    for p in discovered:
        rel = p.relative_to(SOURCE_HCT116_DIR)
        grp = _top_group(rel)
        raw_bytes = p.read_bytes()
        f_sha = sha256_bytes(raw_bytes)
        if f_sha in seen_file_hashes:
            dup_skipped += 1
            continue
        seen_file_hashes[f_sha] = str(rel)

        try:
            pages = decode_unicode_image_pages(p)
        except Exception as exc:
            decode_errors.append({"rel_path": str(rel), "error": str(exc)})
            continue

        if len(pages) > 1:
            multipage_files += 1

        # Determine strict split by group (unknown groups deterministically go to dev/locked by hash)
        if grp in DEV_GROUPS:
            split = "dev"
        elif grp in LOCKED_GROUPS:
            split = "locked_test"
        else:
            split = "dev" if (int(hashlib.md5(grp.encode("utf-8")).hexdigest()[:4], 16) % 10) < 6 else "locked_test"

        for suf, bgr, pinfo in pages:
            h, w = bgr.shape[:2]
            ok, png_buf = cv2.imencode(".png", bgr)
            assert ok
            png_bytes = png_buf.tobytes()
            img_sha = sha256_bytes(png_bytes)

            # Save lossless local PNG cache strictly inside ./data\hct116_v4_local_cache\
            safe_id = f"{split}_{len(records):04d}_{img_sha[:10]}{suf}.png"
            dst_dir = DEV_CACHE_DIR if split == "dev" else LOCKED_CACHE_DIR
            dst_p = dst_dir / safe_id
            if not dst_p.exists():
                dst_p.write_bytes(png_bytes)

            records.append(
                {
                    "id": f"HCT_{len(records):04d}{suf}",
                    "split": split,
                    "group": grp,
                    "subfolder": str(rel.parent),
                    "rel_path": str(rel),
                    "local_cache_path": str(dst_p.relative_to(ROOT_DIR)),
                    "file_sha256": f_sha,
                    "decoded_png_sha256": img_sha,
                    "width": int(w),
                    "height": int(h),
                    **pinfo,
                }
            )

    dev_recs = [r for r in records if r["split"] == "dev"]
    locked_recs = [r for r in records if r["split"] == "locked_test"]

    # Enforce strict ZERO SHA-256 overlap & ZERO group overlap
    dev_shas = {r["decoded_png_sha256"] for r in dev_recs}
    locked_shas = {r["decoded_png_sha256"] for r in locked_recs}
    overlap_shas = dev_shas & locked_shas
    if overlap_shas:
        # Remove overlapping items from dev so locked_test remains 100% unseen!
        dev_recs = [r for r in dev_recs if r["decoded_png_sha256"] not in overlap_shas]
        records = dev_recs + locked_recs
        dev_shas = {r["decoded_png_sha256"] for r in dev_recs}

    dev_groups_used = sorted({r["group"] for r in dev_recs})
    locked_groups_used = sorted({r["group"] for r in locked_recs})
    assert len(set(dev_groups_used) & set(locked_groups_used)) == 0, "Group leakage detected!"
    assert len(dev_shas & locked_shas) == 0, "SHA-256 leakage detected!"

    manifest = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_root_readonly": str(SOURCE_HCT116_DIR),
        "isolation_policy": {
            "tier1_dev_purpose": "Optical profiling & domain-bridging training ONLY",
            "tier2_locked_test_purpose": "SHA-256 locked held-out wet-lab evaluation (evaluated ONCE at Step 5)",
            "tier3_blind_external_forbidden": [
                "HDF(실제 시험)",
                "P13 (sibling outside HCT116)",
                "2026.11.09(월14시 44분) p6 from 유*",
                "2026.11.18 HDF P0 배지교체*",
            ],
            "tier3_accessed_count": 0,
            "onedrive_writes_count": 0,
        },
        "summary": {
            "total_unique_images": len(records),
            "dev_count": len(dev_recs),
            "dev_ratio_pct": round(100.0 * len(dev_recs) / max(1, len(records)), 2),
            "locked_test_count": len(locked_recs),
            "locked_test_ratio_pct": round(100.0 * len(locked_recs) / max(1, len(records)), 2),
            "exact_duplicates_skipped": dup_skipped,
            "multipage_tifs_decoded": multipage_files,
            "decode_errors": decode_errors,
            "sha256_overlap_dev_vs_locked": 0,
            "group_overlap_dev_vs_locked": 0,
            "dev_groups": dev_groups_used,
            "locked_test_groups": locked_groups_used,
            "group_counts": dict(Counter(r["group"] for r in records)),
            "resolution_counts": dict(Counter(f"{r['width']}x{r['height']}" for r in records)),
        },
        "samples": records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [LOCKED] Manifest saved -> {MANIFEST_PATH}", flush=True)
    print(json.dumps(manifest["summary"], indent=2, ensure_ascii=False), flush=True)
    return manifest


def profile_hct116_dev_only(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """
    Step 1B: Measure exact optical physics STRICTLY on HCT116_Dev (60%) ONLY!
    NEVER opens or reads any locked_test image!
    """
    dev_recs = [r for r in manifest["samples"] if r["split"] == "dev"]
    assert len(dev_recs) > 0, "No dev samples found"
    print(f"\n[Step 1B] Optical Physics Profiling strictly on HCT116_Dev (n={len(dev_recs)})...", flush=True)

    resolutions = Counter()
    b_minus_r, g_minus_r, rgb_means = [], [], []
    mad_bgs, std_bgs = [], []
    sat250_fracs, p995_vals = [], []
    shade_off_ratios = []
    fine_deb_counts, fine_deb_areas, fine_deb_contrasts = [], [], []

    for r in dev_recs:
        img_p = ROOT_DIR / r["local_cache_path"]
        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        resolutions[f"{w}x{h}"] += 1

        # 1. Color temperature / channel tint (BGR)
        bf, gf, rf = img[:, :, 0].astype(np.float32), img[:, :, 1].astype(np.float32), img[:, :, 2].astype(np.float32)
        b_minus_r.append(float(np.mean(bf - rf)))
        g_minus_r.append(float(np.mean(gf - rf)))
        rgb_means.append([float(np.mean(rf)), float(np.mean(gf)), float(np.mean(bf))])

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray01 = gray / 255.0

        # 2. Empty media noise floor (MAD_bg on smooth low-gradient background regions)
        gx = cv2.Sobel(gray01, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray01, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        bg_mask = gmag < float(np.percentile(gmag, 45))
        if int(bg_mask.sum()) >= 100:
            bg_vals = gray01[bg_mask]
            bg_med = float(np.median(bg_vals))
            mad_bg = float(np.median(np.abs(bg_vals - bg_med))) * 1.4826
            mad_bgs.append(mad_bg)
            std_bgs.append(float(np.std(bg_vals)))

        # 3. White phase-halo saturation (I -> 255)
        sat250_fracs.append(float(np.mean(gray >= 250.0) * 100.0))
        p995_vals.append(float(np.percentile(gray, 99.5)))

        # 4. Colony interior contrast attenuation (Shade-off ratio):
        #    Estimate colony footprint via morphological close of high-gradient edges,
        #    compare eroded interior local contrast vs peripheral halo rim contrast
        fg_rough = (gmag > float(np.percentile(gmag, 72))).astype(np.uint8)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        colony_m = cv2.morphologyEx(fg_rough, cv2.MORPH_CLOSE, k_close)
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        interior_m = cv2.erode(colony_m, k_erode) > 0
        rim_m = (colony_m > 0) & (~interior_m)
        if int(interior_m.sum()) >= 200 and int(rim_m.sum()) >= 200:
            int_c = float(np.std(gray01[interior_m]))
            rim_c = float(np.std(gray01[rim_m]))
            if rim_c > 1e-4:
                shade_off_ratios.append(float(int_c / rim_c))

        # 5. Fine floating particulate debris (2..17px eq diameter -> ~4..230 px area in pure media)
        #    Pure background strictly away from colonies (dilate colony_m by 15px)
        pure_bg = cv2.dilate(colony_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) == 0
        bg_smooth = cv2.GaussianBlur(gray01, (0, 0), 13.0)
        dev_abs = np.abs(gray01 - bg_smooth)
        noise_thr = max(0.035, 4.5 * (mad_bgs[-1] if mad_bgs else 0.01))
        cand_deb = ((dev_abs > noise_thr) & pure_bg).astype(np.uint8)
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(cand_deb)
        c_fine = 0
        for cid in range(1, n_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            # 2..17px diameter -> ~4..227 px^2 (exclude 1-3px hot-pixel noise)
            if 4 <= area <= 230:
                c_fine += 1
                fine_deb_areas.append(area)
                bx, by, bw, bh = stats[cid, 0], stats[cid, 1], stats[cid, 2], stats[cid, 3]
                sub_m = lbls[by : by + bh, bx : bx + bw] == cid
                fine_deb_contrasts.append(float(np.mean(dev_abs[by : by + bh, bx : bx + bw][sub_m])))
        fine_deb_counts.append(c_fine)

    profile = {
        "profiled_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "split_used": "HCT116_Dev ONLY (zero locked_test access)",
        "n_dev_images": len(dev_recs),
        "resolutions": dict(resolutions),
        "color_temperature_bgr_tint": {
            "mean_RGB": [round(float(x), 2) for x in np.mean(rgb_means, axis=0)],
            "mean_B_minus_R": round(float(np.mean(b_minus_r)), 2),
            "p90_B_minus_R": round(float(np.percentile(b_minus_r, 90)), 2),
            "mean_G_minus_R": round(float(np.mean(g_minus_r)), 2),
        },
        "empty_media_noise_floor": {
            "median_MAD_bg": round(float(np.median(mad_bgs)), 5),
            "p10_p90_MAD_bg": [round(float(np.percentile(mad_bgs, 10)), 5), round(float(np.percentile(mad_bgs, 90)), 5)],
            "median_std_bg": round(float(np.median(std_bgs)), 5),
        },
        "phase_halo_saturation": {
            "mean_pct_ge_250": round(float(np.mean(sat250_fracs)), 3),
            "p90_pct_ge_250": round(float(np.percentile(sat250_fracs, 90)), 3),
            "max_pct_ge_250": round(float(np.max(sat250_fracs)), 3),
            "median_p995_intensity": round(float(np.median(p995_vals)), 1),
        },
        "colony_interior_shade_off": {
            "n_colony_fields": len(shade_off_ratios),
            "median_interior_to_rim_ratio": round(float(np.median(shade_off_ratios)), 3) if shade_off_ratios else None,
            "p25_p75_ratio": [
                round(float(np.percentile(shade_off_ratios, 25)), 3),
                round(float(np.percentile(shade_off_ratios, 75)), 3),
            ] if shade_off_ratios else None,
            "implied_contrast_attenuation_pct": round((1.0 - float(np.median(shade_off_ratios))) * 100.0, 1) if shade_off_ratios else None,
        },
        "fine_floating_debris_2_17px": {
            "mean_count_per_fov": round(float(np.mean(fine_deb_counts)), 1),
            "median_count_per_fov": round(float(np.median(fine_deb_counts)), 1),
            "p90_count_per_fov": round(float(np.percentile(fine_deb_counts, 90)), 1),
            "median_area_px": round(float(np.median(fine_deb_areas)), 1) if fine_deb_areas else 0.0,
            "median_eq_diameter_px": round(float(2.0 * np.sqrt(np.median(fine_deb_areas) / np.pi)), 2) if fine_deb_areas else 0.0,
            "median_contrast_delta": round(float(np.median(fine_deb_contrasts)), 4) if fine_deb_contrasts else 0.0,
        },
    }
    PROFILE_PATH.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [Saved] Optical profile -> {PROFILE_PATH}", flush=True)
    print(json.dumps(profile, indent=2, ensure_ascii=False), flush=True)
    return profile


def main() -> None:
    manifest = build_split_manifest_and_cache()
    profile_hct116_dev_only(manifest)


if __name__ == "__main__":
    main()
