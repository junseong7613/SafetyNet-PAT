"""
Resilient downloader for SafetyNet-PAT v7.0 official training splits ONLY (Zero-Leakage):
  1. LIVECell Official Validation COCO JSON (livecell_coco_val.json) -> data/_open_raw_cache/
  2. NeurIPS 2022 CellSeg Official Training-labeled.zip (1,000 labeled images)
     via Zenodo API https://zenodo.org/api/records/10719375 -> data/official_benchmarks/neurips_train/

Strictly NEVER downloads or modifies any test/tuning splits.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

os.environ["PYTHONUNBUFFERED"] = "1"
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CACHE_DIR = ROOT_DIR / "data" / "_open_raw_cache"
NEURIPS_TRAIN_DIR = ROOT_DIR / "data" / "official_benchmarks" / "neurips_train"

LIVECELL_VAL_URL = (
    "http://livecell-dataset.s3.eu-central-1.amazonaws.com/"
    "LIVECell_dataset_2021/annotations/LIVECell/livecell_coco_val.json"
)
ZENODO_API_URL = "https://zenodo.org/api/records/10719375"
ZENODO_FALLBACK_URL = "https://zenodo.org/records/10719375/files/Training-labeled.zip?download=1"
USER_AGENT = "SafetyNet-PAT-v7-ResearchDownloader/1.0"


def _download_with_resume(url: str, dst: Path, expected_size: Optional[int] = None, max_retries: int = 8) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")

    if dst.exists() and (expected_size is None or dst.stat().st_size == expected_size):
        print(f"  [Skip] Already complete: {dst} ({dst.stat().st_size:,} bytes)", flush=True)
        return dst

    for attempt in range(1, max_retries + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            if expected_size is not None and existing >= expected_size:
                part.replace(dst)
                print(f"  [Done] Finalized {dst} ({dst.stat().st_size:,} bytes)", flush=True)
                return dst

            headers = {"User-Agent": USER_AGENT}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
                print(f"  [Attempt {attempt}/{max_retries}] Resuming {dst.name} from {existing / (1024*1024):.1f} MB...", flush=True)
            else:
                print(f"  [Attempt {attempt}/{max_retries}] Downloading {url} -> {dst.name}...", flush=True)

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                cl = resp.headers.get("Content-Length")
                total = expected_size
                if cl is not None:
                    cl_i = int(cl)
                    if status == 206:
                        total = existing + cl_i
                    else:
                        total = cl_i
                        existing = 0
                mode = "ab" if (status == 206 and existing > 0) else "wb"
                downloaded = existing
                t0 = time.perf_counter()
                last_log = downloaded

                with part.open(mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)  # 1 MB chunks
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if downloaded - last_log >= 50 * (1 << 20):
                            elapsed = max(0.1, time.perf_counter() - t0)
                            mb_s = (downloaded - existing) / (1024 * 1024) / elapsed
                            pct = f" ({100.0 * downloaded / total:.1f}%)" if total else ""
                            print(
                                f"    [{dst.name}] {downloaded / (1024*1024):.1f}"
                                + (f" / {total / (1024*1024):.1f} MB{pct}" if total else " MB")
                                + f" @ {mb_s:.1f} MB/s",
                                flush=True,
                            )
                            last_log = downloaded

            if total is None or part.stat().st_size >= total:
                part.replace(dst)
                print(f"  [Complete] {dst} ({dst.stat().st_size / (1024*1024):.1f} MB)", flush=True)
                return dst
            else:
                print(f"  [Warn] Incomplete download ({part.stat().st_size} < {total}), retrying...", flush=True)
        except Exception as exc:
            print(f"  [Warn] Attempt {attempt} failed: {exc}", flush=True)
            time.sleep(min(15, 2 * attempt))

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts")


def query_zenodo_training_labeled() -> tuple[str, Optional[int], Optional[str]]:
    for attempt in range(1, 5):
        try:
            print(f"[Zenodo API] Querying {ZENODO_API_URL} (attempt {attempt}/4)...", flush=True)
            req = urllib.request.Request(ZENODO_API_URL, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            files = data.get("files", [])
            for fi in files:
                key = str(fi.get("key", ""))
                sz = int(fi.get("size", 0))
                link = str(fi.get("links", {}).get("self", ""))
                ck = str(fi.get("checksum", ""))
                print(f"  Zenodo file: {key} ({sz / (1024*1024):.1f} MB) -> {link}", flush=True)
                if key == "Training-labeled.zip" or ("training" in key.lower() and "labeled" in key.lower() and key.endswith(".zip")):
                    return link, sz, ck
        except Exception as exc:
            print(f"  [Zenodo API warn] {exc}", flush=True)
            time.sleep(3 * attempt)
    print(f"  [Fallback] Using direct Zenodo URL: {ZENODO_FALLBACK_URL}", flush=True)
    return ZENODO_FALLBACK_URL, None, None


def main() -> None:
    print("=== Step 1 Download: Official LIVECell Val JSON + NeurIPS 2022 Training-labeled.zip ===", flush=True)
    # 1. LIVECell Val COCO JSON
    val_json_dst = RAW_CACHE_DIR / "livecell_coco_val.json"
    _download_with_resume(LIVECELL_VAL_URL, val_json_dst, expected_size=None)

    # 2. NeurIPS 2022 CellSeg Training-labeled.zip
    tr_url, tr_size, tr_ck = query_zenodo_training_labeled()
    tr_zip_dst = NEURIPS_TRAIN_DIR / "Training-labeled.zip"
    _download_with_resume(tr_url, tr_zip_dst, expected_size=tr_size)

    meta = {
        "livecell_val_json": str(val_json_dst.relative_to(ROOT_DIR)).replace("\\", "/"),
        "livecell_val_bytes": val_json_dst.stat().st_size,
        "neurips_train_zip": str(tr_zip_dst.relative_to(ROOT_DIR)).replace("\\", "/"),
        "neurips_train_bytes": tr_zip_dst.stat().st_size,
        "neurips_train_url": tr_url,
        "zenodo_checksum": tr_ck,
    }
    (NEURIPS_TRAIN_DIR / "download_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[DONE] Official training datasets downloaded successfully.", flush=True)


if __name__ == "__main__":
    main()
