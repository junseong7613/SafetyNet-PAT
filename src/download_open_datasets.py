"""
Open-Licensed Real Microscopy Corpus Builder (1.5GB - 3.5GB) for SafetyNetUniversal v2.0.

Downloads real CC-BY 4.0 / CC0 / UCI Open Academic microscopy datasets WITHOUT login:
  1. Adherent & Semi-Round Mammalian:
       - LIVECell S3 (CC-BY 4.0, official train_val vs test splits; BV2 separated to suspension)
       - Broad BBBC030 (CHO DIC, CC-BY) & BBBC019 (DIC confluent cells, CC-BY)
  2. Suspension Round Mammalian:
       - Broad BBBC045 Human White Blood Cells (Brightfield/Darkfield TIFF montages cropped to fields)
       - LIVECell BV2 round semi-suspension microglia (official train_val vs test)
  3. Bacteria (Brightfield / Phase / DIC):
       - DeepBacs Zenodo 5550935 (E. coli, CC-BY 4.0, official train vs test)
       - DeepBacs Zenodo 5550933 (S. aureus, CC-BY 4.0, official train vs test)
  4. Budding Yeast (S. cerevisiae):
       - YeaZ (EPFL LPBS phase-contrast & brightfield, CC-BY 4.0) + Zenodo 5553852 / 14191724 fallback
  5. Fungal Hyphae & Spores:
       - UCI DeFungi (#773, https://archive.ics.uci.edu/static/public/773/defungi.zip)

Populates:
  - data/public_train/{adherent_clean, suspension_clean, real_bacteria, real_yeast, real_fungi}
  - data/test_vault_real/{adherent_clean, suspension_clean, real_bacteria, real_yeast_fungi, multiscale_coculture}
  - data/LICENSE_MANIFEST.json (with exact URLs, licenses, counts, and verified SHA-256 overlap = 0)
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import tifffile


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_CACHE = DATA_DIR / "_open_raw_cache"
TRAIN_ROOT = DATA_DIR / "public_train"
TEST_ROOT = DATA_DIR / "test_vault_real"
MANIFEST_PATH = DATA_DIR / "LICENSE_MANIFEST.json"

HEADERS = {"User-Agent": "CellSafetyAI-OpenResearch/2.0 (Academic Microscopy Safety Net)"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(
    url: str,
    dst: Path,
    timeout: int = 45,
    max_retries: int = 3,
    max_bytes: Optional[int] = None,
) -> bool:
    """Resilient streaming HTTP download with timeout, retries, and resume check."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 4096:
        print(f"  [Cache] Using existing {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return True

    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", "0") or "0")
                if max_bytes is not None and total > max_bytes:
                    print(f"  [Skip] {dst.name} is {total / 1e6:.1f} MB (> {max_bytes / 1e6:.1f} MB cap)", flush=True)
                    return False
                print(
                    f"  [Download] {dst.name} ({total / 1e6:.1f} MB if known) from {url} (try {attempt}/{max_retries})",
                    flush=True,
                )
                tmp = dst.with_suffix(dst.suffix + ".part")
                written = 0
                t0 = time.perf_counter()
                last_log = t0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 19):
                        if not chunk:
                            continue
                        f.write(chunk)
                        written += len(chunk)
                        now = time.perf_counter()
                        if now - last_log > 15.0:
                            spd = written / max(1e-3, now - t0) / 1e6
                            pct = f"{100.0 * written / total:.1f}%" if total > 0 else f"{written / 1e6:.1f}MB"
                            print(f"    ... {dst.name}: {pct} ({spd:.1f} MB/s)", flush=True)
                            last_log = now
                tmp.replace(dst)
                print(f"  [OK] {dst.name} ({written / 1e6:.1f} MB)", flush=True)
                return True
        except Exception as exc:
            print(f"  [Warn] Attempt {attempt} failed for {url}: {exc}", flush=True)
            time.sleep(2.0 * attempt)
    return False


def read_microscopy_u8(path: Path) -> Optional[np.ndarray]:
    """Read 8-bit/16-bit/float TIFF, PNG, JPG microscopy image cleanly to 8-bit BGR."""
    img = None
    suf = path.suffix.lower()
    if suf in (".tif", ".tiff"):
        try:
            arr = tifffile.imread(str(path))
            if arr is not None:
                # Handle multi-page/stack TIFFs: pick middle 2D/RGB slice
                while arr.ndim > 3:
                    arr = arr[arr.shape[0] // 2]
                if arr.ndim == 3 and arr.shape[0] in (1, 2, 3, 4) and arr.shape[2] > 4:
                    # Channel-first (C, H, W)
                    arr = arr[0] if arr.shape[0] != 3 else np.transpose(arr, (1, 2, 0))
                if arr.ndim == 3 and arr.shape[2] not in (3, 4):
                    arr = arr[:, :, 0]
                img = arr
        except Exception:
            img = None
    if img is None:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return None

    if img.dtype != np.uint8:
        arr_f = img.astype(np.float32)
        lo, hi = np.percentile(arr_f, [0.5, 99.5])
        if hi <= lo:
            hi = lo + 1.0
        img = np.clip((arr_f - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 3 and suf in (".tif", ".tiff"):
        # tifffile reads RGB; convert to BGR for OpenCV consistency
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    if min(img.shape[:2]) < 64:
        return None
    # Reject near-blank/flat images AND binary segmentation masks (<= 24 unique intensity levels)
    gray_chk = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray_chk)) < 1.5 or int(len(np.unique(gray_chk))) < 24:
        return None
    return img


def save_u8_png(img: np.ndarray, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(dst), img))


def fetch_zenodo_files(record_id: int, timeout: int = 30) -> List[Dict[str, Any]]:
    """Query Zenodo REST API for direct file download links."""
    url = f"https://zenodo.org/api/records/{record_id}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        files = []
        for f in data.get("files", []):
            dl_url = f.get("links", {}).get("self") or f.get("links", {}).get("download")
            if dl_url:
                files.append(
                    {
                        "key": f.get("key", ""),
                        "size": int(f.get("size", 0)),
                        "url": dl_url,
                    }
                )
        return files
    except Exception as exc:
        print(f"  [Warn] Zenodo API {record_id} failed: {exc}", flush=True)
        return []


def is_mask_or_label_path(p: Path, rel_root: Optional[Path] = None) -> bool:
    """Filter out segmentation masks, ground truth labels, and macOS metadata files."""
    rel = p.relative_to(rel_root) if (rel_root is not None) else p
    parts_low = [part.lower() for part in rel.parts]
    fname_low = p.name.lower()
    if any(part == "__macosx" or part.startswith(".") for part in parts_low):
        return True
    bad_dir_tokens = ("mask", "masks", "label", "labels", "ground_truth", "groundtruth", "gt", "annotation", "overlay", "pred")
    for part in parts_low[:-1]:
        if part in bad_dir_tokens or "mask" in part or "label" in part or "ground_truth" in part:
            return True
    bad_file_tokens = ("_mask", "mask_", "_gt", "gt_", "_label", "label_", "binary")
    return any(tok in fname_low for tok in bad_file_tokens)


# ---------------------------------------------------------------------------
# 1. LIVECell S3 (Adherent + Semi-Round BV2 Suspension, Official Train/Test)
# ---------------------------------------------------------------------------
def ingest_livecell(manifest_entries: List[Dict[str, Any]]) -> Dict[str, int]:
    print("\n=== [1/5] LIVECell (S3 CC-BY 4.0) ===", flush=True)
    url = "http://livecell-dataset.s3.eu-central-1.amazonaws.com/LIVECell_dataset_2021/images.zip"
    zpath = RAW_CACHE / "livecell_images.zip"
    counts = {"train_adherent": 0, "test_adherent": 0, "train_suspension": 0, "test_suspension": 0}

    if not download_file(url, zpath, timeout=60, max_retries=3):
        return counts

    # Stream directly from ZipFile (no full 1.3GB double-extraction bloat!)
    with zipfile.ZipFile(zpath, "r") as zf:
        members = [
            m for m in zf.namelist()
            if m.lower().endswith((".tif", ".tiff", ".png")) and "__MACOSX" not in m
        ]
        # Separate official train_val vs official test, and BV2 (round semi-suspension) vs adherent
        tr_adh, te_adh, tr_bv2, te_bv2 = [], [], [], []
        for m in sorted(members):
            ml = m.lower()
            is_test = "test" in ml
            is_bv2 = "/bv2/" in ml or "bv2_" in Path(m).name.lower()
            if is_bv2:
                (te_bv2 if is_test else tr_bv2).append(m)
            else:
                (te_adh if is_test else tr_adh).append(m)

        print(
            f"  [LIVECell] Found in zip: tr_adh={len(tr_adh)}, te_adh={len(te_adh)}, "
            f"tr_bv2={len(tr_bv2)}, te_bv2={len(te_bv2)}",
            flush=True,
        )

        # Sample well-distributed subset across all 8 cell lines (keep total corpus rich & fast to load)
        def _evenly_pick(items: List[str], max_n: int) -> List[str]:
            if len(items) <= max_n:
                return items
            idxs = np.linspace(0, len(items) - 1, max_n, dtype=int)
            return [items[i] for i in idxs]

        picks = [
            (_evenly_pick(tr_adh, 420), TRAIN_ROOT / "adherent_clean", "livecell_tr_adh", "train_adherent"),
            (_evenly_pick(te_adh, 45), TEST_ROOT / "adherent_clean", "livecell_te_adh", "test_adherent"),
            (_evenly_pick(tr_bv2, 220), TRAIN_ROOT / "suspension_clean", "livecell_tr_bv2", "train_suspension"),
            (_evenly_pick(te_bv2, 50), TEST_ROOT / "suspension_clean", "livecell_te_bv2", "test_suspension"),
        ]

        tmp_extract = RAW_CACHE / "_tmp_lc"
        tmp_extract.mkdir(parents=True, exist_ok=True)
        for subset, out_dir, prefix, key in picks:
            for idx, member in enumerate(subset):
                dst_png = out_dir / f"{prefix}_{idx:04d}.png"
                if dst_png.exists():
                    counts[key] += 1
                    continue
                raw_bytes = zf.read(member)
                tmp_f = tmp_extract / Path(member).name
                tmp_f.write_bytes(raw_bytes)
                img = read_microscopy_u8(tmp_f)
                tmp_f.unlink(missing_ok=True)
                if img is not None and save_u8_png(img, dst_png):
                    counts[key] += 1
        shutil.rmtree(tmp_extract, ignore_errors=True)

    manifest_entries.append(
        {
            "dataset": "LIVECell (Nature Methods 2021)",
            "url": url,
            "license": "CC-BY 4.0",
            "archive_mb": round(zpath.stat().st_size / 1e6, 2),
            "counts": counts,
            "split_policy": "Official livecell_train_val_images -> public_train; livecell_test_images -> test_vault_real (BV2 -> suspension_clean)",
        }
    )
    print(f"  [LIVECell] Saved: {counts}", flush=True)
    return counts


# ---------------------------------------------------------------------------
# 2. Broad BBBC: BBBC030 (CHO DIC), BBBC019 (DIC), BBBC045 (WBC Suspension)
# ---------------------------------------------------------------------------
def ingest_bbbc(manifest_entries: List[Dict[str, Any]]) -> Dict[str, int]:
    print("\n=== [2/5] Broad BBBC (BBBC030, BBBC019, BBBC045 WBC Suspension) ===", flush=True)
    counts = {"train_adherent": 0, "test_adherent": 0, "train_suspension": 0, "test_suspension": 0}

    # 2a. BBBC030 (CHO DIC) + BBBC019 (DIC confluent cells)
    adh_sources = [
        ("BBBC030_CHO_DIC", "https://data.broadinstitute.org/bbbc/BBBC030/images.zip", 10),
        ("BBBC019_Init_DIC", "https://data.broadinstitute.org/bbbc/BBBC019/Init.zip", 12),
    ]
    for name, url, n_test in adh_sources:
        zpath = RAW_CACHE / f"{name}.zip"
        if not download_file(url, zpath, timeout=45, max_retries=3):
            continue
        ex_dir = RAW_CACHE / f"_ex_{name}"
        if ex_dir.exists():
            shutil.rmtree(ex_dir)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(ex_dir)
        imgs = sorted(
            p for p in ex_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (".png", ".tif", ".tiff", ".jpg", ".jpeg") and not is_mask_or_label_path(p)
        )
        # Strict disjoint tail split (last n_test files -> test_vault_real)
        n_te = min(n_test, max(2, len(imgs) // 6))
        tr_files = imgs[:-n_te]
        te_files = imgs[-n_te:]
        tr_c = te_c = 0
        for i, p in enumerate(tr_files):
            im = read_microscopy_u8(p)
            if im is not None and save_u8_png(im, TRAIN_ROOT / "adherent_clean" / f"{name}_tr_{i:04d}.png"):
                tr_c += 1
        for i, p in enumerate(te_files):
            im = read_microscopy_u8(p)
            if im is not None and save_u8_png(im, TEST_ROOT / "adherent_clean" / f"{name}_te_{i:04d}.png"):
                te_c += 1
        counts["train_adherent"] += tr_c
        counts["test_adherent"] += te_c
        manifest_entries.append(
            {
                "dataset": name,
                "url": url,
                "license": "CC-BY 4.0 / Broad BBBC Open Academic",
                "archive_mb": round(zpath.stat().st_size / 1e6, 2),
                "counts": {"train_adherent": tr_c, "test_adherent": te_c},
                "split_policy": "Disjoint file-level split (tail held out strictly for test_vault_real)",
            }
        )
        shutil.rmtree(ex_dir, ignore_errors=True)
        print(f"  [{name}] train={tr_c}, test={te_c}", flush=True)

    # 2b. BBBC045 Human White Blood Cells (Brightfield & Darkfield TIFF montages -> cropped multi-cell fields!)
    url_45 = "https://data.broadinstitute.org/bbbc/BBBC045/BBBC045_Stained_Montages.zip"
    zpath_45 = RAW_CACHE / "BBBC045_Stained_Montages.zip"
    if download_file(url_45, zpath_45, timeout=20, max_retries=1):
        with zipfile.ZipFile(zpath_45, "r") as zf:
            all_tifs = sorted(
                m for m in zf.namelist()
                if m.lower().endswith((".tif", ".tiff")) and "__MACOSX" not in m
            )
            # Filter Brightfield (Ch1 / Ch9) and Darkfield (Ch6 / Ch12) channels only (drop fluorescence!)
            bf_df = [
                m for m in all_tifs
                if re.search(r"(ch1|ch9|ch6|ch12|bf|bright|df|dark)(?:[^0-9]|$)", m.lower())
            ]
            if len(bf_df) < 4:
                bf_df = all_tifs

            print(f"  [BBBC045] Total tifs={len(all_tifs)}, BF/DF tifs={len(bf_df)}", flush=True)

            # Group by donor/patient prefix so train and test donors are 100% disjoint!
            groups: Dict[str, List[str]] = {}
            for m in bf_df:
                parts = Path(m).parts
                gkey = parts[1] if len(parts) > 2 else Path(m).stem.split("_")[0]
                groups.setdefault(gkey, []).append(m)

            gkeys = sorted(groups.keys())
            if len(gkeys) >= 2:
                n_te_g = max(1, len(gkeys) // 4)
                tr_members = [m for k in gkeys[:-n_te_g] for m in groups[k]]
                te_members = [m for k in gkeys[-n_te_g:] for m in groups[k]]
            else:
                cut = max(1, int(len(bf_df) * 0.8))
                tr_members = bf_df[:cut]
                te_members = bf_df[cut:]

            tmp_45 = RAW_CACHE / "_tmp_45"
            tmp_45.mkdir(parents=True, exist_ok=True)
            tr_c = te_c = 0

            def _crop_montage_fields(
                member_list: List[str],
                out_dir: Path,
                prefix: str,
                max_fields: int,
                crop_size: int = 384,
            ) -> int:
                saved = 0
                for mi, m in enumerate(member_list):
                    if saved >= max_fields:
                        break
                    tmp_f = tmp_45 / f"m_{mi}.tif"
                    tmp_f.write_bytes(zf.read(m))
                    im = read_microscopy_u8(tmp_f)
                    tmp_f.unlink(missing_ok=True)
                    if im is None:
                        continue
                    h, w = im.shape[:2]
                    if h < 192 or w < 192:
                        continue
                    # Extract non-overlapping 384x384 (or min-dim) fields from the montage
                    cs = min(crop_size, h, w)
                    step = cs
                    for y0 in range(0, h - cs + 1, step):
                        for x0 in range(0, w - cs + 1, step):
                            if saved >= max_fields:
                                break
                            patch = im[y0 : y0 + cs, x0 : x0 + cs]
                            # Keep fields with genuine visible white blood cells (non-empty variance)
                            if float(np.std(patch)) < 4.0:
                                continue
                            dst = out_dir / f"{prefix}_{saved:04d}.png"
                            if save_u8_png(patch, dst):
                                saved += 1
                return saved

            tr_c = _crop_montage_fields(tr_members, TRAIN_ROOT / "suspension_clean", "bbbc045_tr", max_fields=320)
            te_c = _crop_montage_fields(te_members, TEST_ROOT / "suspension_clean", "bbbc045_te", max_fields=32)
            shutil.rmtree(tmp_45, ignore_errors=True)

            counts["train_suspension"] += tr_c
            counts["test_suspension"] += te_c
            manifest_entries.append(
                {
                    "dataset": "BBBC045 Human White Blood Cells (Montages BF/DF)",
                    "url": url_45,
                    "license": "CC-BY 4.0",
                    "archive_mb": round(zpath_45.stat().st_size / 1e6, 2),
                    "counts": {"train_suspension": tr_c, "test_suspension": te_c},
                    "split_policy": "Disjoint subject/group split cropped into non-overlapping multi-cell BF/DF fields",
                }
            )
            print(f"  [BBBC045] Saved suspension WBC fields: train={tr_c}, test={te_c}", flush=True)

    # 2c. Open Suspension Leukocyte Mirror: Zenodo 10572200 (StarDist_BF_Monocytes_dataset, CC-BY 4.0)
    if counts["train_suspension"] < 200:
        z_mono = fetch_zenodo_files(10572200)
        for fmeta in z_mono:
            if not fmeta["key"].lower().endswith(".zip") or fmeta["size"] > 500_000_000:
                continue
            zpath = RAW_CACHE / f"zenodo10572200_{fmeta['key']}"
            if not download_file(fmeta["url"], zpath, timeout=60, max_retries=3, max_bytes=500_000_000):
                continue
            ex_dir = RAW_CACHE / "_ex_z10572200_monocytes"
            if ex_dir.exists():
                shutil.rmtree(ex_dir)
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(ex_dir)
            except Exception as exc:
                print(f"  [Warn] Unzip monocytes failed: {exc}", flush=True)
                continue
            imgs = sorted(
                p for p in ex_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in (".tif", ".tiff", ".png", ".jpg", ".jpeg")
                and not is_mask_or_label_path(p, rel_root=ex_dir)
            )
            te_list = [p for p in imgs if "test" in str(p.relative_to(ex_dir)).lower()]
            tr_list = [p for p in imgs if "test" not in str(p.relative_to(ex_dir)).lower()]
            if not te_list and len(imgs) >= 10:
                cut = min(30, max(4, len(imgs) // 7))
                tr_list, te_list = imgs[:-cut], imgs[-cut:]
            tr_c = te_c = 0
            step_tr = max(1, len(tr_list) // 260)
            for i, p in enumerate(tr_list[::step_tr][:260]):
                im = read_microscopy_u8(p)
                if im is not None and save_u8_png(im, TRAIN_ROOT / "suspension_clean" / f"monocyte_bf_tr_{i:04d}.png"):
                    tr_c += 1
            for i, p in enumerate(te_list[:28]):
                im = read_microscopy_u8(p)
                if im is not None and save_u8_png(im, TEST_ROOT / "suspension_clean" / f"monocyte_bf_te_{i:04d}.png"):
                    te_c += 1
            counts["train_suspension"] += tr_c
            counts["test_suspension"] += te_c
            manifest_entries.append(
                {
                    "dataset": "StarDist Brightfield Human Monocytes (Zenodo 10572200)",
                    "url": fmeta["url"],
                    "license": "CC-BY 4.0",
                    "archive_mb": round(zpath.stat().st_size / 1e6, 2),
                    "counts": {"train_suspension": tr_c, "test_suspension": te_c},
                    "split_policy": "Disjoint file/test split of unstained brightfield suspension monocytes",
                }
            )
            shutil.rmtree(ex_dir, ignore_errors=True)
            print(f"  [Zenodo 10572200 Monocytes BF] Saved suspension: train={tr_c}, test={te_c}", flush=True)

    return counts


# ---------------------------------------------------------------------------
# 3. DeepBacs Zenodo 5550935 (E. coli) & 5550933 (S. aureus)
# ---------------------------------------------------------------------------
def ingest_deepbacs(manifest_entries: List[Dict[str, Any]]) -> Dict[str, int]:
    print("\n=== [3/5] DeepBacs Bacteria (Zenodo 5550935 E. coli & 5550933 S. aureus) ===", flush=True)
    counts = {"train_bacteria": 0, "test_bacteria": 0}
    records = [
        (5550935, "DeepBacs_Ecoli"),
        (5550933, "DeepBacs_Saureus"),
    ]

    for rec_id, name in records:
        files = fetch_zenodo_files(rec_id)
        # Prefer brightfield/phase/segmentation zips (avoid huge fluorescence-only multi-GB zips if any)
        zips = [f for f in files if f["key"].lower().endswith(".zip") and f["size"] < 700_000_000]
        if not zips:
            zips = [f for f in files if f["key"].lower().endswith(".zip")]

        tr_c = te_c = 0
        used_urls = []
        total_mb = 0.0

        for fmeta in zips:
            kl = fmeta["key"].lower()
            # Skip pure fluorescence-only or model-weight zips
            if any(skip in kl for skip in ("model", "weight", "fluor", "sim_", "superres", "denois")):
                continue
            zpath = RAW_CACHE / f"{name}_{fmeta['key']}"
            if not download_file(fmeta["url"], zpath, timeout=45, max_retries=3, max_bytes=600_000_000):
                continue
            used_urls.append(fmeta["url"])
            total_mb += zpath.stat().st_size / 1e6

            ex_dir = RAW_CACHE / f"_ex_{name}_{Path(fmeta['key']).stem}"
            if ex_dir.exists():
                shutil.rmtree(ex_dir)
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(ex_dir)
            except Exception as exc:
                print(f"  [Warn] Could not unzip {zpath.name}: {exc}", flush=True)
                continue

            all_imgs = sorted(
                p for p in ex_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in (".tif", ".tiff", ".png", ".jpg", ".jpeg")
                and not is_mask_or_label_path(p, rel_root=ex_dir)
                and "scaled" not in str(p.relative_to(ex_dir)).lower()
            )
            # Separate official test folder vs train/val
            te_list = [p for p in all_imgs if "test" in str(p).lower()]
            tr_list = [p for p in all_imgs if "test" not in str(p).lower()]
            if not te_list and len(tr_list) >= 5:
                cut = max(2, len(tr_list) // 5)
                te_list = tr_list[-cut:]
                tr_list = tr_list[:-cut]

            # Save slices/images (if a TIFF is a multi-frame time-lapse stack, extract up to 4 frames!)
            def _save_bact_list(plist: List[Path], out_dir: Path, prefix: str, start_idx: int, cap: int) -> int:
                saved = 0
                for p in plist:
                    if saved >= cap:
                        break
                    # Check if multi-frame TIFF
                    frames_extracted: List[np.ndarray] = []
                    if p.suffix.lower() in (".tif", ".tiff"):
                        try:
                            arr = tifffile.imread(str(p))
                            if arr.ndim == 3 and arr.shape[0] > 1 and arr.shape[2] > 4:
                                idxs = np.linspace(0, arr.shape[0] - 1, min(4, arr.shape[0]), dtype=int)
                                for k in idxs:
                                    sl = arr[k].astype(np.float32)
                                    lo, hi = np.percentile(sl, [0.5, 99.5])
                                    u8 = np.clip((sl - lo) / max(1.0, hi - lo) * 255.0, 0, 255).astype(np.uint8)
                                    frames_extracted.append(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR))
                        except Exception:
                            pass
                    if not frames_extracted:
                        im = read_microscopy_u8(p)
                        if im is not None:
                            frames_extracted = [im]
                    for im in frames_extracted:
                        if saved >= cap:
                            break
                        if min(im.shape[:2]) < 64 or float(np.std(im)) < 1.5:
                            continue
                        dst = out_dir / f"{prefix}_{start_idx + saved:04d}.png"
                        if save_u8_png(im, dst):
                            saved += 1
                return saved

            tr_added = _save_bact_list(tr_list, TRAIN_ROOT / "real_bacteria", f"{name.lower()}_tr", tr_c, cap=220)
            te_added = _save_bact_list(te_list, TEST_ROOT / "real_bacteria", f"{name.lower()}_te", te_c, cap=25)
            # If official test image count is small and images are large (>=512px), add non-overlapping quadrant crops
            if te_added < 22:
                q_saved = 0
                for qi, p in enumerate(te_list):
                    im = read_microscopy_u8(p)
                    if im is None or min(im.shape[:2]) < 512:
                        continue
                    hh, ww = im.shape[:2]
                    mh, mw = hh // 2, ww // 2
                    for sub_i, sub in enumerate((im[:mh, :mw], im[:mh, mw:], im[mh:, :mw], im[mh:, mw:])):
                        if te_added + q_saved >= 24:
                            break
                        if float(np.std(sub)) < 2.0:
                            continue
                        dst = TEST_ROOT / "real_bacteria" / f"{name.lower()}_te_q_{qi:02d}_{sub_i}.png"
                        if save_u8_png(sub, dst):
                            q_saved += 1
                te_added += q_saved
            tr_c += tr_added
            te_c += te_added
            shutil.rmtree(ex_dir, ignore_errors=True)

        counts["train_bacteria"] += tr_c
        counts["test_bacteria"] += te_c
        manifest_entries.append(
            {
                "dataset": f"{name} (Zenodo {rec_id})",
                "url": f"https://zenodo.org/records/{rec_id}",
                "files_downloaded": used_urls,
                "license": "CC-BY 4.0",
                "archive_mb": round(total_mb, 2),
                "counts": {"train_bacteria": tr_c, "test_bacteria": te_c},
                "split_policy": "Official DeepBacs train vs test directories strictly separated",
            }
        )
        print(f"  [{name}] Saved: train={tr_c}, test={te_c}", flush=True)

    return counts


# ---------------------------------------------------------------------------
# 4. Budding Yeast: YeaZ (EPFL) + Zenodo 5553852 (DetecDiv) + Zenodo 14191724
# ---------------------------------------------------------------------------
def ingest_yeast(manifest_entries: List[Dict[str, Any]]) -> Dict[str, int]:
    print("\n=== [4/5] Budding Yeast (YeaZ / Zenodo S. cerevisiae CC-BY 4.0) ===", flush=True)
    counts = {"train_yeast": 0, "test_yeast": 0}

    # 4a. Try scraping official YeaZ training zip links from EPFL LPBS page
    yeaz_page = "https://www.epfl.ch/labs/lpbs/data-and-software/"
    yeaz_urls: List[str] = []
    try:
        r = requests.get(yeaz_page, headers=HEADERS, timeout=20)
        if r.ok:
            found = re.findall(r'https?://[^\s"\'<>]+?(?:\.zip|\.tar\.gz)', r.text, flags=re.IGNORECASE)
            for u in found:
                ul = u.lower()
                if any(k in ul for k in ("yeaz", "phase", "bright", "yeast", "training")):
                    if u not in yeaz_urls:
                        yeaz_urls.append(u)
    except Exception as exc:
        print(f"  [Warn] EPFL YeaZ page scrape skipped: {exc}", flush=True)

    # Process any discovered YeaZ zip links
    for yi, yurl in enumerate(yeaz_urls[:2]):
        zpath = RAW_CACHE / f"yeaz_{yi}.zip"
        if not download_file(yurl, zpath, timeout=45, max_retries=2, max_bytes=350_000_000):
            continue
        ex_dir = RAW_CACHE / f"_ex_yeaz_{yi}"
        if ex_dir.exists():
            shutil.rmtree(ex_dir)
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(ex_dir)
        except Exception:
            continue
        imgs = sorted(
            p for p in ex_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (".tif", ".tiff", ".png", ".jpg") and not is_mask_or_label_path(p)
        )
        if len(imgs) >= 4:
            n_te = min(15, max(2, len(imgs) // 6))
            tr_f, te_f = imgs[:-n_te], imgs[-n_te:]
            tr_c = te_c = 0
            for i, p in enumerate(tr_f[:200]):
                im = read_microscopy_u8(p)
                if im is not None and save_u8_png(im, TRAIN_ROOT / "real_yeast" / f"yeaz_{yi}_tr_{i:04d}.png"):
                    tr_c += 1
            for i, p in enumerate(te_f):
                im = read_microscopy_u8(p)
                if im is not None and save_u8_png(im, TEST_ROOT / "real_yeast_fungi" / f"yeaz_{yi}_te_{i:04d}.png"):
                    te_c += 1
            counts["train_yeast"] += tr_c
            counts["test_yeast"] += te_c
            manifest_entries.append(
                {
                    "dataset": f"YeaZ S. cerevisiae #{yi}",
                    "url": yurl,
                    "license": "CC-BY 4.0",
                    "archive_mb": round(zpath.stat().st_size / 1e6, 2),
                    "counts": {"train_yeast": tr_c, "test_yeast": te_c},
                    "split_policy": "Disjoint file-level split",
                }
            )
            print(f"  [YeaZ #{yi}] Saved: train={tr_c}, test={te_c}", flush=True)
        shutil.rmtree(ex_dir, ignore_errors=True)

    # 4b. Reliable Zenodo 5553852 (DetecDiv Brightfield Budding Yeast S. cerevisiae, official train & test)
    z555 = fetch_zenodo_files(5553852)
    for fmeta in z555:
        if not fmeta["key"].lower().endswith(".zip"):
            continue
        zpath = RAW_CACHE / f"zenodo5553852_{fmeta['key']}"
        if not download_file(fmeta["url"], zpath, timeout=45, max_retries=3, max_bytes=300_000_000):
            continue
        ex_dir = RAW_CACHE / "_ex_z5553852"
        if ex_dir.exists():
            shutil.rmtree(ex_dir)
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(ex_dir)
        except Exception:
            continue
        imgs = sorted(
            p for p in ex_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (".tif", ".tiff", ".png", ".jpg") and not is_mask_or_label_path(p)
        )
        te_list = [p for p in imgs if "test" in str(p).lower()]
        tr_list = [p for p in imgs if "test" not in str(p).lower()]
        if not te_list and len(imgs) >= 6:
            cut = max(2, len(imgs) // 5)
            tr_list, te_list = imgs[:-cut], imgs[-cut:]

        tr_c = te_c = 0
        for i, p in enumerate(tr_list[:220]):
            im = read_microscopy_u8(p)
            if im is not None and save_u8_png(im, TRAIN_ROOT / "real_yeast" / f"detecdiv_tr_{i:04d}.png"):
                tr_c += 1
        for i, p in enumerate(te_list[:20]):
            im = read_microscopy_u8(p)
            if im is not None and save_u8_png(im, TEST_ROOT / "real_yeast_fungi" / f"detecdiv_yeast_te_{i:04d}.png"):
                te_c += 1
        counts["train_yeast"] += tr_c
        counts["test_yeast"] += te_c
        manifest_entries.append(
            {
                "dataset": "DetecDiv Budding Yeast S. cerevisiae (Zenodo 5553852)",
                "url": fmeta["url"],
                "license": "CC-BY 4.0",
                "archive_mb": round(zpath.stat().st_size / 1e6, 2),
                "counts": {"train_yeast": tr_c, "test_yeast": te_c},
                "split_policy": "Official train vs test split",
            }
        )
        shutil.rmtree(ex_dir, ignore_errors=True)
        print(f"  [Zenodo 5553852 Yeast] Saved: train={tr_c}, test={te_c}", flush=True)

    # 4c. Supplement with Zenodo 14191724 (scCamAge Phase-Contrast Yeast) if needed for abundant phase-contrast yeast
    if counts["train_yeast"] < 120:
        z141 = fetch_zenodo_files(14191724)
        for fmeta in z141:
            kl = fmeta["key"].lower()
            if not kl.endswith(".zip") or fmeta["size"] > 450_000_000:
                continue
            if "master" in kl or "script" in kl or "seg" in kl:
                continue
            zpath = RAW_CACHE / f"zenodo14191724_{fmeta['key']}"
            if not download_file(fmeta["url"], zpath, timeout=45, max_retries=2, max_bytes=450_000_000):
                continue
            ex_dir = RAW_CACHE / f"_ex_z141_{Path(fmeta['key']).stem}"
            if ex_dir.exists():
                shutil.rmtree(ex_dir)
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(ex_dir)
            except Exception:
                continue
            imgs = sorted(
                p for p in ex_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in (".tif", ".tiff", ".png", ".jpg") and not is_mask_or_label_path(p)
            )
            if len(imgs) >= 10:
                cut = min(18, max(3, len(imgs) // 8))
                tr_list, te_list = imgs[:-cut], imgs[-cut:]
                tr_c = te_c = 0
                step_tr = max(1, len(tr_list) // 180)
                for i, p in enumerate(tr_list[::step_tr][:180]):
                    im = read_microscopy_u8(p)
                    if im is not None and save_u8_png(im, TRAIN_ROOT / "real_yeast" / f"sccamage_tr_{i:04d}.png"):
                        tr_c += 1
                for i, p in enumerate(te_list[:15]):
                    im = read_microscopy_u8(p)
                    if im is not None and save_u8_png(im, TEST_ROOT / "real_yeast_fungi" / f"sccamage_yeast_te_{i:04d}.png"):
                        te_c += 1
                counts["train_yeast"] += tr_c
                counts["test_yeast"] += te_c
                manifest_entries.append(
                    {
                        "dataset": f"scCamAge Phase-Contrast Budding Yeast ({fmeta['key']}, Zenodo 14191724)",
                        "url": fmeta["url"],
                        "license": "CC-BY 4.0",
                        "archive_mb": round(zpath.stat().st_size / 1e6, 2),
                        "counts": {"train_yeast": tr_c, "test_yeast": te_c},
                        "split_policy": "Disjoint file-level tail split",
                    }
                )
                print(f"  [Zenodo 14191724 Phase Yeast] Saved: train={tr_c}, test={te_c}", flush=True)
            shutil.rmtree(ex_dir, ignore_errors=True)
            if counts["train_yeast"] >= 160:
                break

    return counts


# ---------------------------------------------------------------------------
# 5. Fungal Hyphae & Spores: UCI DeFungi (#773)
# ---------------------------------------------------------------------------
def ingest_defungi(manifest_entries: List[Dict[str, Any]]) -> Dict[str, int]:
    print("\n=== [5/5] DeFungi Fungal Hyphae & Spores (UCI ML Repo #773) ===", flush=True)
    url = "https://archive.ics.uci.edu/static/public/773/defungi.zip"
    zpath = RAW_CACHE / "defungi.zip"
    counts = {"train_fungi": 0, "test_fungi": 0}

    if not download_file(url, zpath, timeout=60, max_retries=3):
        return counts

    ex_dir = RAW_CACHE / "_ex_defungi"
    if ex_dir.exists():
        shutil.rmtree(ex_dir)
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(ex_dir)

    # Group by species subfolder (H1, H2, H3, H5, H6) for balanced disjoint train/test split
    imgs = sorted(
        p for p in ex_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff") and "__MACOSX" not in str(p)
    )
    by_cls: Dict[str, List[Path]] = {}
    for p in imgs:
        by_cls.setdefault(p.parent.name, []).append(p)

    tr_c = te_c = 0
    for cname, clist in sorted(by_cls.items()):
        clist = sorted(clist)
        n_te = min(8, max(2, len(clist) // 10))
        te_part = clist[-n_te:]
        tr_part = clist[:-n_te]
        step_tr = max(1, len(tr_part) // 90)
        for i, p in enumerate(tr_part[::step_tr][:90]):
            im = read_microscopy_u8(p)
            if im is not None and save_u8_png(im, TRAIN_ROOT / "real_fungi" / f"defungi_{cname}_tr_{i:04d}.png"):
                tr_c += 1
        for i, p in enumerate(te_part):
            im = read_microscopy_u8(p)
            if im is not None and save_u8_png(im, TEST_ROOT / "real_yeast_fungi" / f"defungi_{cname}_te_{i:04d}.png"):
                te_c += 1

    counts["train_fungi"] = tr_c
    counts["test_fungi"] = te_c
    shutil.rmtree(ex_dir, ignore_errors=True)
    manifest_entries.append(
        {
            "dataset": "DeFungi Microscopic Fungi (UCI #773)",
            "url": url,
            "license": "CC-BY 4.0 / UCI Open Academic",
            "archive_mb": round(zpath.stat().st_size / 1e6, 2),
            "counts": counts,
            "split_policy": "Per-species (H1..H6) disjoint tail split strictly held out for test_vault_real",
        }
    )
    print(f"  [DeFungi] Saved: {counts}", flush=True)
    return counts


# ---------------------------------------------------------------------------
# 6. Beer-Lambert Physical Transmittance Multi-Scale Co-Culture Test Builder
#    (Uses ONLY held-out data/test_vault_real/ sources -> ZERO train leakage!)
# ---------------------------------------------------------------------------
def beer_lambert_composite(
    bg_bgr: np.ndarray,
    patch_bgr: np.ndarray,
    center_xy: Tuple[int, int],
    strength: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Composite a real microbe microscopy patch onto a real mammalian cell culture field
    using Beer-Lambert physical optical transmittance:
        T_microbe = clip(I_patch / local_bg(I_patch), 0.25, 1.65)
        I_out = I_bg * (1 + strength * mask * (T_microbe - 1))
    Returns (composited_bgr_u8, mask_float32_in_0_1).
    """
    bh, bw = bg_bgr.shape[:2]
    ph, pw = patch_bgr.shape[:2]
    if ph < 8 or pw < 8:
        return bg_bgr.copy(), np.zeros((bh, bw), dtype=np.float32)

    p_gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Estimate smooth background illumination of the donor microbe image
    bg_est = cv2.GaussianBlur(p_gray, (0, 0), max(5.0, min(ph, pw) * 0.25))
    # Also anchor to median background so large hyphae don't self-cancel
    med_val = float(np.median(p_gray))
    ref_bg = 0.55 * bg_est + 0.45 * med_val
    trans = np.clip((p_gray + 5.0) / (ref_bg + 5.0), 0.28, 1.55)

    # Extract microbe foreground weight (suppress donor background grain while keeping microbes crisp)
    dev = np.abs(trans - 1.0)
    thr = float(np.percentile(dev, 60))
    fg_weight = np.clip((dev - thr * 0.6) / max(0.05, float(np.percentile(dev, 98)) - thr * 0.6), 0.0, 1.0)
    fg_weight = cv2.GaussianBlur(fg_weight, (0, 0), 1.0)

    # Radial soft aperture so patch boundaries vanish seamlessly
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    r_norm = np.sqrt(((xx - pw * 0.5) / max(1.0, pw * 0.48)) ** 2 + ((yy - ph * 0.5) / max(1.0, ph * 0.48)) ** 2)
    aperture = np.clip(1.0 - np.clip((r_norm - 0.55) / 0.45, 0.0, 1.0) ** 2, 0.0, 1.0)
    blend_w = np.clip(fg_weight * aperture, 0.0, 1.0)

    # Place onto bg_bgr
    cx, cy = center_xy
    x0 = int(round(cx - pw / 2))
    y0 = int(round(cy - ph / 2))
    bx0, by0 = max(0, x0), max(0, y0)
    bx1, by1 = min(bw, x0 + pw), min(bh, y0 + ph)
    px0, py0 = bx0 - x0, by0 - y0
    px1, py1 = px0 + (bx1 - bx0), py0 + (by1 - by0)

    out = bg_bgr.astype(np.float32).copy()
    mask_full = np.zeros((bh, bw), dtype=np.float32)
    if bx1 > bx0 and by1 > by0:
        t_crop = trans[py0:py1, px0:px1]
        w_crop = blend_w[py0:py1, px0:px1]
        t_eff = 1.0 + strength * w_crop * (t_crop - 1.0)
        out[by0:by1, bx0:bx1] = np.clip(out[by0:by1, bx0:bx1] * t_eff[..., None], 0.0, 255.0)
        mask_full[by0:by1, bx0:bx1] = np.clip(w_crop * 1.5, 0.0, 1.0)

    return out.astype(np.uint8), mask_full


def build_multiscale_coculture_test_vault() -> int:
    """
    Build data/test_vault_real/multiscale_coculture/ strictly from held-out test_vault_real images
    across 4x, 10x, 20x, 40x magnifications with Beer-Lambert optical compositing.
    Filenames explicitly encode magnification (4x/10x/20x/40x) and class (clean/contam).
    """
    print("\n=== [6/6] Building Held-Out Multi-Scale Co-Culture Test Vault (4x/10x/20x/40x) ===", flush=True)
    out_dir = TEST_ROOT / "multiscale_coculture"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Rebuild if bacteria were previously missing; otherwise preserve locked vault
    existing = list(out_dir.glob("*.png"))
    has_real_bact = len(list((TEST_ROOT / "real_bacteria").glob("*.png"))) > 0
    if len(existing) >= 48 and not (has_real_bact and any("contam_bacteria" in p.name for p in existing) is False):
        # Always allow clean rebuild once before training if marker not present
        lock_file = out_dir / ".locked_with_real_bacteria"
        if lock_file.exists():
            print(f"  [Locked] multiscale_coculture already locked with {len(existing)} images.", flush=True)
            return len(existing)
    for old_p in existing:
        old_p.unlink(missing_ok=True)

    adh_paths = sorted((TEST_ROOT / "adherent_clean").glob("*.png"))
    susp_paths = sorted((TEST_ROOT / "suspension_clean").glob("*.png"))
    bact_paths = sorted((TEST_ROOT / "real_bacteria").glob("*.png"))
    yf_paths = sorted((TEST_ROOT / "real_yeast_fungi").glob("*.png"))
    yeast_paths = [p for p in yf_paths if "defungi" not in p.name.lower()]
    fungi_paths = [p for p in yf_paths if "defungi" in p.name.lower()]

    if not adh_paths or not susp_paths:
        print("  [Warn] Missing adherent/suspension test pools; cannot build multiscale_coculture.", flush=True)
        return 0

    rng = np.random.default_rng(20260401)
    # Physical scale factor applied to native ~10x mammalian cell background to emulate 4x/10x/20x/40x:
    #   4x  -> 0.45x zoom (more cells per FOV, smaller cells in px)
    #   10x -> 1.00x native
    #   20x -> 1.85x zoom
    #   40x -> 3.00x zoom
    mag_bg_scale = {"4x": 0.48, "10x": 1.0, "20x": 1.80, "40x": 2.85}
    # Physical microbe patch size (px) on 384x384 canvas at each magnification
    mag_microbe_px = {
        "bacteria": {"4x": 42, "10x": 72, "20x": 115, "40x": 170},
        "yeast": {"4x": 48, "10x": 85, "20x": 135, "40x": 195},
        "fungi": {"4x": 96, "10x": 150, "20x": 210, "40x": 270},
    }

    canvas_sz = 384
    saved = 0

    def _prep_scaled_bg(img_bgr: np.ndarray, scale: float) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        if scale < 1.0:
            # Zoom out (4x): tile smoothly if needed then downscale
            nh, nw = max(canvas_sz, int(round(canvas_sz / scale))), max(canvas_sz, int(round(canvas_sz / scale)))
            rep_y = (nh // h) + 2
            rep_x = (nw // w) + 2
            big = np.tile(img_bgr, (rep_y, rep_x, 1))[:nh, :nw]
            return cv2.resize(big, (canvas_sz, canvas_sz), interpolation=cv2.INTER_AREA)
        else:
            # Zoom in (10x/20x/40x): crop smaller physical FOV then upscale
            crop_s = max(96, min(h, w, int(round(canvas_sz / scale))))
            y0 = int(rng.integers(0, max(1, h - crop_s + 1)))
            x0 = int(rng.integers(0, max(1, w - crop_s + 1)))
            crop = img_bgr[y0 : y0 + crop_s, x0 : x0 + crop_s]
            return cv2.resize(crop, (canvas_sz, canvas_sz), interpolation=cv2.INTER_CUBIC)

    for mag in ("4x", "10x", "20x", "40x"):
        # 24 images per magnification (96 total >= 80): 6 adherent_clean, 6 suspension_clean, 12 contam
        # Clean adherent (6)
        for k in range(6):
            bg = cv2.imread(str(adh_paths[(saved + k) % len(adh_paths)]))
            if bg is None:
                continue
            out = _prep_scaled_bg(bg, mag_bg_scale[mag])
            save_u8_png(out, out_dir / f"coculture_{mag}_adherent_clean_{saved:03d}.png")
            saved += 1

        # Clean suspension (6)
        for k in range(6):
            bg = cv2.imread(str(susp_paths[(saved + k) % len(susp_paths)]))
            if bg is None:
                continue
            out = _prep_scaled_bg(bg, mag_bg_scale[mag])
            save_u8_png(out, out_dir / f"coculture_{mag}_suspension_clean_{saved:03d}.png")
            saved += 1

        # Contaminated (12): mix adherent & suspension backgrounds + bacteria / yeast / fungi
        contam_types = [
            "bacteria", "bacteria", "bacteria", "bacteria",
            "yeast", "yeast", "yeast", "yeast",
            "fungi", "fungi", "fungi", "fungi",
        ]
        for k, mtype in enumerate(contam_types):
            is_susp = (k % 3 == 1)
            bg_pool = susp_paths if is_susp else adh_paths
            bg_tag = "suspension" if is_susp else "adherent"
            bg = cv2.imread(str(bg_pool[(saved + k) % len(bg_pool)]))
            if bg is None:
                continue
            canvas = _prep_scaled_bg(bg, mag_bg_scale[mag])

            if mtype == "bacteria" and bact_paths:
                mpool = bact_paths
            elif mtype == "yeast" and yeast_paths:
                mpool = yeast_paths
            elif fungi_paths:
                mpool = fungi_paths
            else:
                mpool = yf_paths or bact_paths

            if not mpool:
                continue

            # Composite 2-3 real microbe patches via Beer-Lambert physical transmittance
            n_patches = 3 if mag in ("4x", "10x") else 2
            target_px = mag_microbe_px[mtype][mag]
            for pi in range(n_patches):
                m_img = cv2.imread(str(mpool[(saved + pi * 3) % len(mpool)]))
                if m_img is None:
                    continue
                mh, mw = m_img.shape[:2]
                # Take a focused microbe crop then scale to target physical pixel size
                cs = min(mh, mw, max(96, int(min(mh, mw) * 0.75)))
                my0 = int(rng.integers(0, max(1, mh - cs + 1)))
                mx0 = int(rng.integers(0, max(1, mw - cs + 1)))
                crop = m_img[my0 : my0 + cs, mx0 : mx0 + cs]
                patch = cv2.resize(crop, (target_px, target_px), interpolation=cv2.INTER_AREA if cs > target_px else cv2.INTER_CUBIC)
                cx = int(rng.integers(target_px // 2 + 12, canvas_sz - target_px // 2 - 12))
                cy = int(rng.integers(target_px // 2 + 12, canvas_sz - target_px // 2 - 12))
                canvas, _ = beer_lambert_composite(canvas, patch, (cx, cy), strength=1.15, rng=rng)

            save_u8_png(canvas, out_dir / f"coculture_{mag}_{bg_tag}_contam_{mtype}_{saved:03d}.png")
            saved += 1

    if len(bact_paths) > 0 and saved >= 48:
        (out_dir / ".locked_with_real_bacteria").write_text("locked\n", encoding="utf-8")
    print(f"  [Co-Culture] Generated {saved} held-out multi-scale images across 4x/10x/20x/40x.", flush=True)
    return saved


def verify_zero_sha256_leakage() -> Dict[str, Any]:
    """Compute SHA-256 hashes across data/public_train/ and data/test_vault_real/ and enforce 0 overlap."""
    print("\n=== Verifying Zero SHA-256 Leakage (public_train vs test_vault_real) ===", flush=True)
    train_hashes: Dict[str, Path] = {}
    for p in sorted(TRAIN_ROOT.rglob("*.png")):
        train_hashes[sha256_file(p)] = p

    test_hashes: Dict[str, Path] = {}
    removed_dupes = 0
    for p in sorted(TEST_ROOT.rglob("*.png")):
        h = sha256_file(p)
        if h in train_hashes:
            # Remove duplicate from train so test vault remains clean and overlap is strictly 0
            train_hashes[h].unlink(missing_ok=True)
            del train_hashes[h]
            removed_dupes += 1
        test_hashes[h] = p

    overlap = set(train_hashes.keys()) & set(test_hashes.keys())
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED: {len(overlap)} overlapping SHA-256 hashes!"

    train_bytes = sum(p.stat().st_size for p in TRAIN_ROOT.rglob("*") if p.is_file())
    test_bytes = sum(p.stat().st_size for p in TEST_ROOT.rglob("*") if p.is_file())
    cache_bytes = sum(p.stat().st_size for p in RAW_CACHE.rglob("*") if p.is_file()) if RAW_CACHE.exists() else 0

    summary = {
        "train_png_count": len(train_hashes),
        "test_png_count": len(test_hashes),
        "sha256_overlap_count": len(overlap),
        "removed_train_dupes": removed_dupes,
        "train_gb": round(train_bytes / 1e9, 3),
        "test_gb": round(test_bytes / 1e9, 3),
        "raw_archives_gb": round(cache_bytes / 1e9, 3),
        "total_corpus_gb": round((train_bytes + test_bytes + cache_bytes) / 1e9, 3),
    }
    print(f"  [Audit] {summary}", flush=True)
    return summary


def main() -> None:
    for d in (
        TRAIN_ROOT / "adherent_clean",
        TRAIN_ROOT / "suspension_clean",
        TRAIN_ROOT / "real_bacteria",
        TRAIN_ROOT / "real_yeast",
        TRAIN_ROOT / "real_fungi",
        TEST_ROOT / "adherent_clean",
        TEST_ROOT / "suspension_clean",
        TEST_ROOT / "real_bacteria",
        TEST_ROOT / "real_yeast_fungi",
        TEST_ROOT / "multiscale_coculture",
    ):
        d.mkdir(parents=True, exist_ok=True)

    manifest_entries: List[Dict[str, Any]] = []
    c_lc = ingest_livecell(manifest_entries)
    c_bbbc = ingest_bbbc(manifest_entries)
    c_bact = ingest_deepbacs(manifest_entries)
    c_yeast = ingest_yeast(manifest_entries)
    c_fungi = ingest_defungi(manifest_entries)
    c_cocult = build_multiscale_coculture_test_vault()
    audit = verify_zero_sha256_leakage()

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "policy": "Open-licensed real microscopy corpus (CC-BY 4.0 / CC0 / UCI Open Academic), strict SHA-256 zero-leakage between data/public_train/ and data/test_vault_real/.",
        "audit": audit,
        "summary_counts": {
            "livecell": c_lc,
            "bbbc": c_bbbc,
            "deepbacs": c_bact,
            "yeast": c_yeast,
            "defungi": c_fungi,
            "multiscale_coculture_test": c_cocult,
        },
        "datasets": manifest_entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] Wrote {MANIFEST_PATH} | Total real corpus: {audit['total_corpus_gb']} GB | Overlap: {audit['sha256_overlap_count']}", flush=True)


if __name__ == "__main__":
    main()
