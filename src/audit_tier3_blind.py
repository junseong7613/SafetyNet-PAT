"""
Tier-3 Blind External Real-World Wet-Lab Zero-Shot Audit (src/audit_tier3_blind.py).

Strict Scientific Guardrails:
  - 100% READ-ONLY access to C:\\Users\\eb595\\OneDrive\\바탕 화면\\세포 사진 (ZERO writes to OneDrive).
  - Strictly excludes HCT116(연습용).
  - 100% Frozen PAT v4.2 model (src/weights/safety_net_pat_v4.pt, SHA-256 verified) with ZERO
    threshold tuning, ZERO weight updates, and ZERO code modifications to model/optics modules.
  - Verifies SHA-256 zero overlap against HCT116_SPLIT_MANIFEST.json.
  - Outputs:
      1) experiments/tier3_blind_audit/TIER3_MANIFEST.json
      2) experiments/tier3_blind_audit/TIER3_RESULTS.json
      3) experiments/tier3_blind_audit/gallery/*.png ([Original | PAT v4.2 Overlay & Telemetry] + Before/After sheet)
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageSequence

from src.eval_pat_v4_locked import _render_v4_overlay
from src.pat_v4_model import DEFAULT_PAT_V4_WEIGHTS, PATv4Predictor
from src.predictor import (
    DEFAULT_PAT_CANONICAL_WEIGHTS,
    DEFAULT_PAT_V3_WEIGHTS,
    SafetyNetPredictor,
)

SOURCE_ROOT = Path(r"<USER_HOME>\OneDrive\바탕 화면\세포 사진")
HCT_MANIFEST_PATH = Path("experiments/pat_v4/HCT116_SPLIT_MANIFEST.json")
OUT_DIR = Path("experiments/tier3_blind_audit")
GALLERY_DIR = OUT_DIR / "gallery"
IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _to_bgr_u8(arr: np.ndarray) -> Tuple[np.ndarray, str]:
    orig_dtype = str(arr.dtype)
    if arr.dtype == np.uint16:
        lo = float(np.percentile(arr, 0.2))
        hi = float(np.percentile(arr, 99.8))
        scale = max(1.0, hi - lo)
        arr = np.clip((arr.astype(np.float32) - lo) * (255.0 / scale), 0.0, 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        scale = max(1e-6, hi - lo)
        arr = np.clip((arr.astype(np.float32) - lo) * (255.0 / scale), 0.0, 255.0).astype(np.uint8)

    if arr.ndim == 2:
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        bgr = arr
    else:
        bgr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(bgr), orig_dtype


def load_korean_path_images_readonly(path: Path) -> Tuple[str, int, List[Tuple[np.ndarray, str, int, int]]]:
    """
    100% READ-ONLY Korean/Unicode-path safe loader.
    Supports 8-bit/16-bit PNG/JPG/BMP and single/multi-page TIFF without ever writing to source dir.
    Returns (file_sha256, file_size_bytes, list of (bgr_u8, orig_dtype, page_idx, total_pages)).
    """
    raw = path.read_bytes()
    fsha = _sha256_bytes(raw)
    fsize = len(raw)
    pages: List[Tuple[np.ndarray, str, int, int]] = []

    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            with Image.open(io.BytesIO(raw)) as pil_im:
                n_frames = getattr(pil_im, "n_frames", 1)
                if n_frames > 1:
                    for idx, frame in enumerate(ImageSequence.Iterator(pil_im)):
                        arr = np.array(frame)
                        if arr.ndim == 3 and arr.shape[2] >= 3:
                            arr_bgr = arr[:, :, :3][:, :, ::-1]
                            bgr, od = _to_bgr_u8(arr_bgr)
                        else:
                            bgr, od = _to_bgr_u8(arr)
                        pages.append((bgr, od, idx, n_frames))
                    return fsha, fsize, pages
        except Exception:
            pass

    dec = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if dec is not None:
        if dec.ndim == 3 and dec.shape[2] == 4:
            dec = cv2.cvtColor(dec, cv2.COLOR_BGRA2BGR)
        bgr, od = _to_bgr_u8(dec)
        pages.append((bgr, od, 0, 1))
        return fsha, fsize, pages

    # PIL fallback
    with Image.open(io.BytesIO(raw)) as pil_im:
        arr = np.array(pil_im)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[:, :, :3][:, :, ::-1]
        bgr, od = _to_bgr_u8(arr)
        pages.append((bgr, od, 0, 1))
    return fsha, fsize, pages


def discover_tier3_files() -> List[Tuple[str, str, Path]]:
    """
    Collect ONLY Tier-3 blind targets (strictly excluding HCT116(연습용)):
      1) HDF(실제 시험) recursive
      2) Root 2026.11.18 HDF P0 배지교체 전* & 배지교체*
      3) Root 2026.11.09(월14시 44분) p6 from 유* & sibling P13 recursive
    Returns list of (cohort, subfolder_tag, abs_path).
    """
    items: List[Tuple[str, str, Path]] = []

    # 1) HDF(실제 시험)
    hdf_dir = SOURCE_ROOT / "HDF(실제 시험)"
    if hdf_dir.is_dir():
        for p in sorted(hdf_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rel_sub = str(p.parent.relative_to(hdf_dir))
                items.append(("HDF_REAL_TRIAL", f"HDF/{rel_sub}", p))

    # 2) Root 2026.11.18 HDF P0 media change before / after & 2026.11.09 p6 from 유
    for p in sorted(SOURCE_ROOT.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        name = p.name
        if name.startswith("2026.11.18 HDF P0 배지교체 전"):
            items.append(("HDF_MEDIA_CHANGE_BEFORE", "root/media_change_before", p))
        elif name.startswith("2026.11.18 HDF P0 배지교체"):
            items.append(("HDF_MEDIA_CHANGE_AFTER", "root/media_change_after", p))
        elif name.startswith("2026.11.09") and "from 유" in name:
            items.append(("ROOT_P6_FROM_YU", "root/p6_from_yu", p))

    # 3) Sibling P13 (strictly outside HCT116(연습용))
    p13_dir = SOURCE_ROOT / "P13"
    if p13_dir.is_dir():
        for p in sorted(p13_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rel_sub = str(p.parent.relative_to(p13_dir))
                sub_lbl = "P13" if rel_sub == "." else f"P13/{rel_sub}"
                items.append(("SIBLING_P13", sub_lbl, p))

    return items


def _obj_morphology_stats(objects: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute spread/elongation morphology diagnostics for Question A (spindle HDF analysis)."""
    spread_areas: List[float] = []
    all_areas: List[float] = []
    aspects: List[float] = []
    elongated_cnt = 0

    for o in objects:
        cls_v4 = int(o.get("cls_v4", o.get("cls", 0)))
        area = float(o.get("area_px", 0.0))
        if cls_v4 in (1, 2, 3):
            all_areas.append(area)
        if cls_v4 == 1:
            spread_areas.append(area)
            poly = o.get("contour", [])
            if len(poly) >= 5:
                pts = np.array(poly, dtype=np.float32).reshape(-1, 1, 2)
                (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
                ar = float(max(rw, rh, 1.0) / max(1.0, min(rw, rh)))
                aspects.append(ar)
                if ar >= 2.2:
                    elongated_cnt += 1
            else:
                bb = o.get("bbox", [0, 0, 1, 1])
                bw = max(1.0, float(bb[2] - bb[0]))
                bh = max(1.0, float(bb[3] - bb[1]))
                ar = max(bw, bh) / min(bw, bh)
                aspects.append(ar)
                if ar >= 2.2:
                    elongated_cnt += 1

    return {
        "median_cell_area_px": round(float(np.median(all_areas)), 1) if all_areas else 0.0,
        "median_spread_area_px": round(float(np.median(spread_areas)), 1) if spread_areas else 0.0,
        "p90_spread_area_px": round(float(np.percentile(spread_areas, 90)), 1) if spread_areas else 0.0,
        "max_spread_area_px": round(float(np.max(spread_areas)), 1) if spread_areas else 0.0,
        "median_spread_aspect": round(float(np.median(aspects)), 2) if aspects else 0.0,
        "p90_spread_aspect": round(float(np.percentile(aspects, 90)), 2) if aspects else 0.0,
        "elongated_spread_count_ar2_2": int(elongated_cnt),
        "elongated_spread_pct": round(100.0 * elongated_cnt / max(1, len(aspects)), 1) if aspects else 0.0,
    }


def _make_diagnostic_sheet(
    img_bgr: np.ndarray,
    res: Dict[str, Any],
    sample_id: str,
    cohort: str,
    rel_ascii_label: str,
    out_path: Path,
) -> None:
    """Render high-resolution [Original | PAT v4.2 Overlay & Telemetry] 2-panel diagnostic sheet."""
    # Align strictly to preprocessed_bgr (letterbox-cropped coordinate space of res['objects'])
    disp_bgr = res.get("preprocessed_bgr", img_bgr)
    if disp_bgr is None:
        disp_bgr = img_bgr
    h, w = disp_bgr.shape[:2]
    orig_h, orig_w = img_bgr.shape[:2]
    max_side = 960
    if max(h, w) > max_side:
        sc = max_side / float(max(h, w))
        dw, dh = int(round(w * sc)), int(round(h * sc))
    else:
        dw, dh = w, h

    orig_vis = cv2.resize(disp_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
    ov_full = _render_v4_overlay(disp_bgr, res)
    ov_vis = cv2.resize(ov_full, (dw, dh), interpolation=cv2.INTER_AREA)

    # Also subtly mark fine debris micro-specks in magenta ring if present (max 150) for visual audit
    # Note: _render_v4_overlay already draws all 1..5 objects crisply in 1px contours + centroids.
    header_h = 82
    footer_h = 44
    gap = 10
    canvas = np.full((header_h + dh + footer_h, dw * 2 + gap, 3), (20, 22, 26), dtype=np.uint8)
    canvas[header_h : header_h + dh, :dw] = orig_vis
    canvas[header_h : header_h + dh, dw + gap :] = ov_vis

    mode = str(res.get("imaging_mode", "CULTURE_PLATE"))
    qstat = str(res.get("quality_status", "PASS"))
    gi = res.get("grid_info", {}) or {}
    mode_tag = (
        f"HEMOCYTOMETER (pitch={gi.get('grid_pitch_px', 0):.0f}px, ang={gi.get('angle_deg', 0):.1f}deg)"
        if mode == "HEMOCYTOMETER_GRID"
        else f"CULTURE_PLATE (FFT={gi.get('ortho_fft_score', 0):.2f})"
    )
    if qstat != "PASS":
        mode_tag = f"{qstat} | {mode_tag}"

    contam = bool(res.get("is_contaminated", False))
    contam_txt = f"CONTAM ALERT (risk={res.get('risk_score', 0):.3f}, p={res.get('conformal_p_value', 1):.3f})" if contam else f"CLEAN (risk={res.get('risk_score', 0):.3f}, p={res.get('conformal_p_value', 1):.3f})"
    contam_col = (80, 100, 255) if contam else (130, 235, 160)

    # Top banner
    cv2.putText(
        canvas,
        f"Tier-3 Frozen Zero-Shot Audit [{sample_id} | {cohort}] {rel_ascii_label}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (240, 240, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Original ({orig_w}x{orig_h} -> {w}x{h}) | FocusLapVar={res.get('focus_laplacian_var', 0):.1f} | Mag={res.get('estimated_magnification', '?')}",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (190, 198, 210),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"PAT v4.2 [{mode_tag}]",
        (dw + gap + 10, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (150, 225, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        (
            f"Cells:{res.get('cell_count_total', 0)} "
            f"(Sp:{res.get('spread_live_count', 0)} Rn:{res.get('rounded_live_count', 0)} D:{res.get('cell_count_dead', 0)}) | "
            f"Viab:{res.get('viability_pct', 0):.1f}% | Confl:{res.get('true_confluency_pct', 0):.2f}% | "
            f"CDeb:{res.get('coarse_debris_count', 0)} FDeb:{res.get('fine_debris_count', 0)} ({res.get('media_cleanliness_status', '')})"
        ),
        (dw + gap + 10, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (225, 245, 225),
        1,
        cv2.LINE_AA,
    )

    # Footer legend + Conformal status
    fy = header_h + dh + 28
    cv2.putText(
        canvas,
        "Legend: Emerald=Spread Live | Lime=Rounded Live | Orange=Dead | Cyan=Coarse Debris | Red=Microbe",
        (12, fy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (180, 185, 195),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Conformal Status: {contam_txt} | Lat={res.get('latency_ms', 0):.0f}ms",
        (dw + gap + 10, fy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        contam_col,
        1,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _make_before_after_sheet(
    bef_img: np.ndarray,
    bef_res: Dict[str, Any],
    aft_img: np.ndarray,
    aft_res: Dict[str, Any],
    out_path: Path,
) -> None:
    """Render 2x2 Before-vs-After Media Change comparison sheet for 2026.11.18 HDF P0."""
    dw, dh = 840, 630
    b_orig = cv2.resize(bef_img, (dw, dh), interpolation=cv2.INTER_AREA)
    b_ov = cv2.resize(_render_v4_overlay(bef_img, bef_res), (dw, dh), interpolation=cv2.INTER_AREA)
    a_orig = cv2.resize(aft_img, (dw, dh), interpolation=cv2.INTER_AREA)
    a_ov = cv2.resize(_render_v4_overlay(aft_img, aft_res), (dw, dh), interpolation=cv2.INTER_AREA)

    top_h = 92
    mid_h = 46
    bot_h = 54
    gap = 10
    total_w = dw * 2 + gap
    total_h = top_h + dh + mid_h + dh + bot_h
    canvas = np.full((total_h, total_w, 3), (18, 20, 24), dtype=np.uint8)

    # Title + Quantitative Delta Summary
    dc_deb = int(aft_res.get("coarse_debris_count", 0)) - int(bef_res.get("coarse_debris_count", 0))
    df_deb = int(aft_res.get("fine_debris_count", 0)) - int(bef_res.get("fine_debris_count", 0))
    dc_pct = 100.0 * dc_deb / max(1, int(bef_res.get("coarse_debris_count", 0)))
    df_pct = 100.0 * df_deb / max(1, int(bef_res.get("fine_debris_count", 0)))
    d_confl = float(aft_res.get("true_confluency_pct", 0.0)) - float(bef_res.get("true_confluency_pct", 0.0))
    d_rnd = float(aft_res.get("rounding_stress_index_pct", 0.0)) - float(bef_res.get("rounding_stress_index_pct", 0.0))

    cv2.putText(
        canvas,
        "Tier-3 Blind Process Audit: 2026.11.18 HDF P0 Before vs After Media Change (Frozen PAT v4.2 Zero-Shot)",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (245, 245, 250),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        (
            f"Process Delta (After - Before): CoarseDebris {dc_deb:+d} ({dc_pct:+.1f}%) | "
            f"FineDebris {df_deb:+d} ({df_pct:+.1f}%) | "
            f"Confluency {d_confl:+.2f}%p | RoundingStress {d_rnd:+.1f}%p"
        ),
        (14, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (135, 235, 255),
        1,
        cv2.LINE_AA,
    )
    # Row 1 headers (BEFORE)
    cv2.putText(
        canvas,
        f"[BEFORE Media Change] Original ({bef_img.shape[1]}x{bef_img.shape[0]})",
        (14, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 200, 140),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        (
            f"[BEFORE PAT v4.2] Cells:{bef_res['cell_count_total']} "
            f"(Sp:{bef_res['spread_live_count']} Rn:{bef_res['rounded_live_count']} D:{bef_res['cell_count_dead']}) | "
            f"CDeb:{bef_res['coarse_debris_count']} FDeb:{bef_res['fine_debris_count']} ({bef_res['media_cleanliness_status']}) | "
            f"Confl:{bef_res['true_confluency_pct']:.2f}% | {'CONTAM' if bef_res['is_contaminated'] else 'CLEAN'}"
        ),
        (dw + gap + 10, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 210, 150),
        1,
        cv2.LINE_AA,
    )
    canvas[top_h : top_h + dh, :dw] = b_orig
    canvas[top_h : top_h + dh, dw + gap :] = b_ov

    # Row 2 headers (AFTER)
    r2_hdr_y = top_h + dh + 32
    cv2.putText(
        canvas,
        f"[AFTER Media Change] Original ({aft_img.shape[1]}x{aft_img.shape[0]})",
        (14, r2_hdr_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (140, 255, 175),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        (
            f"[AFTER PAT v4.2] Cells:{aft_res['cell_count_total']} "
            f"(Sp:{aft_res['spread_live_count']} Rn:{aft_res['rounded_live_count']} D:{aft_res['cell_count_dead']}) | "
            f"CDeb:{aft_res['coarse_debris_count']} FDeb:{aft_res['fine_debris_count']} ({aft_res['media_cleanliness_status']}) | "
            f"Confl:{aft_res['true_confluency_pct']:.2f}% | {'CONTAM' if aft_res['is_contaminated'] else 'CLEAN'}"
        ),
        (dw + gap + 10, r2_hdr_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (150, 255, 185),
        1,
        cv2.LINE_AA,
    )
    r2_y = top_h + dh + mid_h
    canvas[r2_y : r2_y + dh, :dw] = a_orig
    canvas[r2_y : r2_y + dh, dw + gap :] = a_ov

    fy = r2_y + dh + 34
    cv2.putText(
        canvas,
        "Legend: Emerald=Spread Live | Lime=Rounded Live | Orange=Dead | Cyan=Coarse Debris | Red=Microbe | 100% Frozen PAT v4.2 Zero-Shot",
        (14, fy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (185, 192, 202),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _ascii_slug(rel_path: str) -> str:
    """Safe ASCII filename tag for gallery PNGs (keeps paths clean & clickable everywhere)."""
    mapping = {
        "HDF(실제 시험)": "HDF",
        "24h 이후 부착": "24h_attached",
        "배지교환 이후": "after_media_change",
        "배지교체 전": "media_change_BEFORE",
        "배지교체": "media_change_AFTER",
        "계대배양 전": "pre_passage",
        "계대배양후": "post_passage",
        "TE넣고 20%미만 남": "post_TE_under20pct",
        "from 유": "from_Yu",
        "(월14시 44분)": "Mon1444",
        "(화)": "Tue",
        "(월)": "Mon",
    }
    s = rel_path.replace("\\", "__").replace("/", "__")
    for k, v in mapping.items():
        s = s.replace(k, v)
    out = []
    for ch in s:
        if ch.isalnum() or ch in ("_", "-", "."):
            out.append(ch)
        else:
            out.append("_")
    slug = "".join(out)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")


def main() -> None:
    print("=========================================================================", flush=True)
    print("  Tier-3 Blind External Zero-Shot Audit (100% Frozen PAT v4.2)", flush=True)
    print("=========================================================================", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)

    # 0. Verify frozen model & weight integrity (ZERO modifications!)
    v3_sha = _sha256_file(DEFAULT_PAT_V3_WEIGHTS)
    can_sha = _sha256_file(DEFAULT_PAT_CANONICAL_WEIGHTS)
    v4_sha = _sha256_file(DEFAULT_PAT_V4_WEIGHTS)
    assert v3_sha == "d5a0d28345a9c80025fd8362da3ce341f40e63efb966be6c579a652e91df4113"
    assert can_sha == "be104dd347ebc80a2d34defc492a60962e0cdaf9fa9476a1f33eac901c492f12"
    assert v4_sha == "546eb490f684dfb8cb69bb2eeefc59f2cdb69945de166beb22f95c9d95205ef9"
    print(f"[Integrity] Frozen v3, Canonical, and PAT v4.2 ({v4_sha[:16]}...) verified 100% unchanged.", flush=True)

    # Load HCT116 manifest SHA-256s to verify zero overlap
    hct_shas: set[str] = set()
    if HCT_MANIFEST_PATH.exists():
        hm = json.loads(HCT_MANIFEST_PATH.read_text(encoding="utf-8"))
        for r in hm.get("samples", []):
            hct_shas.add(str(r.get("file_sha256", "")))

    # 1. Read-only recursive scan & SHA-256 manifest
    discovered = discover_tier3_files()
    print(f"[Step 1] Discovered {len(discovered)} Tier-3 source files (READ-ONLY).", flush=True)

    manifest_entries: List[Dict[str, Any]] = []
    loaded_pages: List[Tuple[Dict[str, Any], np.ndarray]] = []
    seen_file_shas: Dict[str, str] = {}
    folder_counts: Dict[str, int] = {}
    cohort_counts: Dict[str, int] = {}
    resolution_counts: Dict[str, int] = {}
    hct_overlap_count = 0
    internal_dup_count = 0

    sample_idx = 0
    for cohort, subfolder_tag, abs_path in discovered:
        rel_path = str(abs_path.relative_to(SOURCE_ROOT))
        fsha, fsize, pages = load_korean_path_images_readonly(abs_path)
        is_hct_overlap = fsha in hct_shas
        if is_hct_overlap:
            hct_overlap_count += 1
        dup_of = seen_file_shas.get(fsha)
        if dup_of is not None:
            internal_dup_count += 1
        else:
            seen_file_shas[fsha] = rel_path

        for bgr, orig_dtype, pg_idx, tot_pg in pages:
            sample_idx += 1
            sid = f"T3_{sample_idx:03d}"
            h, w = bgr.shape[:2]
            res_key = f"{w}x{h}"
            resolution_counts[res_key] = resolution_counts.get(res_key, 0) + 1
            folder_counts[subfolder_tag] = folder_counts.get(subfolder_tag, 0) + 1
            cohort_counts[cohort] = cohort_counts.get(cohort, 0) + 1

            ok_png, png_buf = cv2.imencode(".png", bgr)
            dec_sha = _sha256_bytes(png_buf.tobytes()) if ok_png else ""

            entry = {
                "sample_id": sid,
                "cohort": cohort,
                "subfolder": subfolder_tag,
                "rel_path": rel_path,
                "filename": abs_path.name,
                "file_size_bytes": fsize,
                "file_sha256": fsha,
                "decoded_png_sha256": dec_sha,
                "width": w,
                "height": h,
                "orig_dtype": orig_dtype,
                "page_idx": pg_idx,
                "total_pages": tot_pg,
                "duplicate_of_tier3_rel_path": dup_of,
                "overlap_with_hct116_manifest": is_hct_overlap,
            }
            manifest_entries.append(entry)
            loaded_pages.append((entry, bgr))
            print(
                f"  {sid} | {cohort:24s} | {w}x{h} ({orig_dtype}) | sha={fsha[:10]} | dup={dup_of or '-'} | {rel_path}",
                flush=True,
            )

    manifest_doc = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_root_readonly": str(SOURCE_ROOT),
        "onedrive_writes_count": 0,
        "excluded_folders": ["HCT116(연습용)"],
        "frozen_model_integrity": {
            "pat_v4_2_weights": str(DEFAULT_PAT_V4_WEIGHTS),
            "pat_v4_2_sha256": v4_sha,
            "pat_v3_sha256": v3_sha,
            "canonical_sha256": can_sha,
            "zero_shot_no_tuning": True,
        },
        "summary": {
            "total_files_discovered": len(discovered),
            "total_image_pages": len(manifest_entries),
            "unique_sha256_count": len(seen_file_shas),
            "internal_duplicate_files": internal_dup_count,
            "hct116_sha256_overlap": hct_overlap_count,
            "cohort_counts": cohort_counts,
            "subfolder_counts": folder_counts,
            "resolution_counts": resolution_counts,
        },
        "samples": manifest_entries,
    }
    (OUT_DIR / "TIER3_MANIFEST.json").write_text(
        json.dumps(manifest_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Step 1] Saved -> {OUT_DIR / 'TIER3_MANIFEST.json'}", flush=True)

    # 2. Run 100% Frozen PAT v4.2 Zero-Shot Evaluation
    print("\n[Step 2] Loading Frozen PAT v4.2 Predictor (ZERO modifications)...", flush=True)
    s1_shared = SafetyNetPredictor(pat_weights_path=DEFAULT_PAT_CANONICAL_WEIGHTS)
    pred = PATv4Predictor(v4_weights_path=DEFAULT_PAT_V4_WEIGHTS, stage1_predictor=s1_shared)
    n_params = pred.total_parameters()
    assert n_params <= 4_500_000
    print(f"[Step 2] Loaded on {pred.device} | Params={n_params:,} (<= 4.5M)", flush=True)

    results_list: List[Dict[str, Any]] = []
    cached_by_id: Dict[str, Tuple[Dict[str, Any], np.ndarray, Dict[str, Any]]] = {}

    for entry, bgr in loaded_pages:
        t0 = time.perf_counter()
        res = pred.analyze_v4([bgr])
        lat_ms = (time.perf_counter() - t0) * 1000.0
        ref_bgr = res.get("preprocessed_bgr", bgr)
        focus_var = float(cv2.Laplacian(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        res["latency_ms"] = round(lat_ms, 2)
        res["focus_laplacian_var"] = round(focus_var, 2)
        morph = _obj_morphology_stats(res.get("objects", []))

        rec = {
            **entry,
            "imaging_mode": res.get("imaging_mode", "CULTURE_PLATE"),
            "quality_status": str(res.get("qc_status", res.get("quality_status", "PASS"))),
            "focus_laplacian_var": round(focus_var, 2),
            "cropped_width": int(ref_bgr.shape[1]),
            "cropped_height": int(ref_bgr.shape[0]),
            "letterbox_cropped": bool(res.get("letterbox_cropped", False)),
            "vignette_cropped": bool(res.get("vignette_cropped", False)),
            "estimated_magnification": res.get("estimated_magnification", "auto"),
            "grid_info": res.get("grid_info", {}),
            "cell_count_total": int(res.get("cell_count_total", 0)),
            "cell_count_live": int(res.get("cell_count_live", 0)),
            "spread_live_count": int(res.get("spread_live_count", 0)),
            "rounded_live_count": int(res.get("rounded_live_count", 0)),
            "cell_count_dead": int(res.get("cell_count_dead", 0)),
            "coarse_debris_count": int(res.get("coarse_debris_count", 0)),
            "fine_debris_count": int(res.get("fine_debris_count", 0)),
            "fine_debris_density_per_mpix": round(float(res.get("fine_debris_density_per_mpix", 0.0)), 1),
            "media_cleanliness_status": str(res.get("media_cleanliness_status", "")),
            "microbe_count": int(res.get("microbe_count", 0)),
            "viability_pct": round(float(res.get("viability_pct", 0.0)), 2),
            "rounding_stress_index_pct": round(float(res.get("rounding_stress_index_pct", 0.0)), 2),
            "true_confluency_pct": round(float(res.get("true_confluency_pct", 0.0)), 2),
            "vacuolated_dead_islands_consolidated": int(res.get("vacuolated_dead_islands_consolidated", 0)),
            "is_contaminated": bool(res.get("is_contaminated", False)),
            "risk_score": round(float(res.get("risk_score", 0.0)), 4),
            "conformal_p_value": round(float(res.get("conformal_p_value", 1.0)), 4),
            "latency_ms": round(lat_ms, 2),
            "morphology": morph,
        }
        results_list.append(rec)
        cached_by_id[entry["sample_id"]] = (rec, bgr, res)
        print(
            f"  {rec['sample_id']} | {rec['imaging_mode']:18s} | {rec['quality_status']:4s} | "
            f"Cells={rec['cell_count_total']:3d} (Sp:{rec['spread_live_count']:3d} Rn:{rec['rounded_live_count']:3d} D:{rec['cell_count_dead']:2d}) | "
            f"CDeb={rec['coarse_debris_count']:2d} FDeb={rec['fine_debris_count']:3d} ({rec['media_cleanliness_status']:24s}) | "
            f"Confl={rec['true_confluency_pct']:5.2f}% | {'CONTAM' if rec['is_contaminated'] else 'CLEAN ':6s} (p={rec['conformal_p_value']:.3f}) | "
            f"AR_med={morph['median_spread_aspect']:.2f} | {rec['rel_path']}",
            flush=True,
        )

    # 3. Generate High-Resolution Diagnostic Gallery Sheets
    print("\n[Step 3] Rendering High-Resolution Diagnostic Gallery Sheets...", flush=True)
    gallery_files: List[Dict[str, str]] = []

    # 3A. Dedicated 2x2 Before vs After Media Change sheet (2026.11.18 HDF P0)
    bef_ids = [r["sample_id"] for r in results_list if r["cohort"] == "HDF_MEDIA_CHANGE_BEFORE"]
    aft_ids = [r["sample_id"] for r in results_list if r["cohort"] == "HDF_MEDIA_CHANGE_AFTER"]
    media_change_delta: Dict[str, Any] = {}
    if bef_ids and aft_ids:
        b_rec, b_img, b_res = cached_by_id[bef_ids[0]]
        a_rec, a_img, a_res = cached_by_id[aft_ids[0]]
        ba_path = GALLERY_DIR / "00_BEFORE_VS_AFTER_MEDIA_CHANGE_HDF_P0.png"
        _make_before_after_sheet(b_img, b_res, a_img, a_res, ba_path)
        gallery_files.append({"type": "before_after_comparison", "sample_id": f"{bef_ids[0]}_vs_{aft_ids[0]}", "path": str(ba_path)})
        media_change_delta = {
            "before_sample_id": bef_ids[0],
            "after_sample_id": aft_ids[0],
            "before": {
                "cells": b_rec["cell_count_total"],
                "spread": b_rec["spread_live_count"],
                "rounded": b_rec["rounded_live_count"],
                "dead": b_rec["cell_count_dead"],
                "coarse_debris": b_rec["coarse_debris_count"],
                "fine_debris": b_rec["fine_debris_count"],
                "fine_debris_density_per_mpix": b_rec["fine_debris_density_per_mpix"],
                "media_status": b_rec["media_cleanliness_status"],
                "confluency_pct": b_rec["true_confluency_pct"],
                "rounding_stress_pct": b_rec["rounding_stress_index_pct"],
                "is_contaminated": b_rec["is_contaminated"],
            },
            "after": {
                "cells": a_rec["cell_count_total"],
                "spread": a_rec["spread_live_count"],
                "rounded": a_rec["rounded_live_count"],
                "dead": a_rec["cell_count_dead"],
                "coarse_debris": a_rec["coarse_debris_count"],
                "fine_debris": a_rec["fine_debris_count"],
                "fine_debris_density_per_mpix": a_rec["fine_debris_density_per_mpix"],
                "media_status": a_rec["media_cleanliness_status"],
                "confluency_pct": a_rec["true_confluency_pct"],
                "rounding_stress_pct": a_rec["rounding_stress_index_pct"],
                "is_contaminated": a_rec["is_contaminated"],
            },
            "delta_after_minus_before": {
                "cells": a_rec["cell_count_total"] - b_rec["cell_count_total"],
                "spread": a_rec["spread_live_count"] - b_rec["spread_live_count"],
                "rounded": a_rec["rounded_live_count"] - b_rec["rounded_live_count"],
                "coarse_debris": a_rec["coarse_debris_count"] - b_rec["coarse_debris_count"],
                "coarse_debris_pct_change": round(100.0 * (a_rec["coarse_debris_count"] - b_rec["coarse_debris_count"]) / max(1, b_rec["coarse_debris_count"]), 1),
                "fine_debris": a_rec["fine_debris_count"] - b_rec["fine_debris_count"],
                "fine_debris_pct_change": round(100.0 * (a_rec["fine_debris_count"] - b_rec["fine_debris_count"]) / max(1, b_rec["fine_debris_count"]), 1),
                "confluency_pp": round(a_rec["true_confluency_pct"] - b_rec["true_confluency_pct"], 2),
                "rounding_stress_pp": round(a_rec["rounding_stress_index_pct"] - b_rec["rounding_stress_index_pct"], 2),
            },
        }
        print(f"  Rendered -> {ba_path}", flush=True)

    # 3B. Render individual high-res [Original | PAT v4.2] sheets for ALL unique non-duplicate Tier-3 images!
    sheet_idx = 0
    for rec in results_list:
        if rec["duplicate_of_tier3_rel_path"] is not None:
            continue
        sheet_idx += 1
        sid = rec["sample_id"]
        _, bgr, res = cached_by_id[sid]
        slug = _ascii_slug(rec["rel_path"].rsplit(".", 1)[0])
        out_png = GALLERY_DIR / f"{sheet_idx:02d}_{sid}_{slug}.png"
        _make_diagnostic_sheet(bgr, res, sid, rec["cohort"], slug, out_png)
        gallery_files.append({
            "type": "single_audit_sheet",
            "sample_id": sid,
            "cohort": rec["cohort"],
            "rel_path": rec["rel_path"],
            "path": str(out_png),
        })
        print(f"  Rendered -> {out_png.name}", flush=True)

    # Stratified cohort summaries
    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "n_hemocytometer_routed": sum(1 for r in sub if r["imaging_mode"] == "HEMOCYTOMETER_GRID"),
            "n_culture_plate_routed": sum(1 for r in sub if r["imaging_mode"] == "CULTURE_PLATE"),
            "n_quality_rejected": sum(1 for r in sub if r["quality_status"] != "PASS"),
            "cells_mean": round(float(np.mean([r["cell_count_total"] for r in sub])), 2),
            "spread_mean": round(float(np.mean([r["spread_live_count"] for r in sub])), 2),
            "rounded_mean": round(float(np.mean([r["rounded_live_count"] for r in sub])), 2),
            "dead_mean": round(float(np.mean([r["cell_count_dead"] for r in sub])), 2),
            "coarse_debris_mean": round(float(np.mean([r["coarse_debris_count"] for r in sub])), 2),
            "fine_debris_mean": round(float(np.mean([r["fine_debris_count"] for r in sub])), 2),
            "confluency_mean_pct": round(float(np.mean([r["true_confluency_pct"] for r in sub])), 2),
            "contam_alert_count": sum(1 for r in sub if r["is_contaminated"]),
            "contam_alert_rate_pct": round(100.0 * float(np.mean([r["is_contaminated"] for r in sub])), 2),
            "latency_p50_ms": round(float(np.percentile([r["latency_ms"] for r in sub], 50)), 1),
        }

    unique_recs = [r for r in results_list if r["duplicate_of_tier3_rel_path"] is None]
    hdf_all = [r for r in unique_recs if r["cohort"].startswith("HDF_")]
    hdf_culture = [r for r in hdf_all if r["imaging_mode"] == "CULTURE_PLATE" and r["quality_status"] == "PASS"]
    hdf_hemo = [r for r in hdf_all if r["imaging_mode"] == "HEMOCYTOMETER_GRID"]
    p13_recs = [r for r in unique_recs if r["cohort"] == "SIBLING_P13"]
    p6_recs = [r for r in unique_recs if r["cohort"] == "ROOT_P6_FROM_YU"]

    summary_doc = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine": "SafetyNet-PAT-v4.2-SeamlessFullFOV-AdaptiveGrid-6State",
        "device": pred.device,
        "total_parameters": n_params,
        "pat_v4_2_sha256": v4_sha,
        "zero_shot_unmodified": True,
        "overall_all_pages": _agg(results_list),
        "overall_unique_images": _agg(unique_recs),
        "cohorts_unique": {
            "HDF_ALL_UNIQUE": _agg(hdf_all),
            "HDF_CULTURE_PLATE_ONLY": _agg(hdf_culture),
            "HDF_HEMOCYTOMETER_ONLY": _agg(hdf_hemo),
            "SIBLING_P13": _agg(p13_recs),
            "ROOT_P6_FROM_YU": _agg(p6_recs),
        },
        "media_change_2026_11_18_comparison": media_change_delta,
        "gallery_files": gallery_files,
        "per_sample_results": results_list,
    }
    (OUT_DIR / "TIER3_RESULTS.json").write_text(
        json.dumps(summary_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[Done] Saved -> {OUT_DIR / 'TIER3_RESULTS.json'} ({len(gallery_files)} gallery sheets)", flush=True)


if __name__ == "__main__":
    main()
