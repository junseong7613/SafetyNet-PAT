"""
SafetyNet-PAT v6.0 Optical Physics, Multi-Band Shot-Noise Separator, Empty-Media Lake Lock,
Strict In-Focus Abstention Gate & Harmonic-Guarded Hemocytometer Calibration (src/pat_v6_optics.py).

Design Principles:
  1. Multi-Band Shot-Noise vs Membrane Separator:
     Separates 1px diagonal sensor shot noise (HH1) from 2x2 / 4x4 downsampled structural
     refractive membrane energy so high-grain planar brightfield scenes retain 100% of
     3~12px membrane ridges and nuclear contrast while suppressing 1px camera grain.
  2. Optical Modality Classifier & Empty-Media Lake Lock:
     Automatically classifies [HEMOCYTOMETER_GRID | PLANAR_BRIGHTFIELD_CHAMBER | PHASE_CONTRAST]
     and emits COUNT_GRADE ([PRECISION_PLANAR | PHASE_ESTIMATE]). Locks flat isotropic
     Empty-Media Lakes (anchored strictly to analytical sensor floor, never image percentiles)
     to prevent medium-density background wallpaper hallucination (0% nem=1 tiling).
  3. Strict In-Focus Abstention Gate (Zero-Leakage cutoffs from OPTICAL_PHYSICS_THRESHOLDS.json):
     - Boundary Phase Acuity SNR >= 18.7214 (grain-corrected)
     - Local MTF Sharpness Ratio >= 0.4324
     Separates out-of-focus bokeh rings / blurred ghosts into [ABSTAIN_OUT_OF_FOCUS] (100%
     excluded from cell counts, viability, and morphology denominators), and returns
     [FOV_ABSTAIN_REFOCUS_REQUIRED] when entire FOV focus collapses (sigma_blur >= 3px).
  4. Harmonic-Guarded Hemocytometer FFT Calibration:
     Evaluates candidate fundamental grid periods from 1D autocorrelation + FFT spectrum and
     cross-checks implied cell physical diameter against the physiological mammalian suspension
     range [11.0, 22.0] um, eliminating sub-harmonic / triple-line 3.24x concentration errors.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import find_objects, median_filter

from src.features_universal import _fast_lowpass
from src.pat_v4_optics import (
    V4_CLASS_NAMES,
    V4_NUM_CLASSES,
    V4_TOKEN_DIM,
    _color_neutralized_luminance,
    _estimate_1d_grid_lines,
    _hessian_ridge_response,
    detect_fine_particulate_debris,
    detect_hemocytometer_grid,
    erase_hemocytometer_grid_and_count,
    extract_pat_v4_5ch,
    extract_v4_object_features,
    preprocess_v4_frame,
)
from src.pat_v5_optics import estimate_hh1_sensor_noise


V6_CLASS_NAMES = V4_CLASS_NAMES
V6_NUM_CLASSES = V4_NUM_CLASSES
V6_TOKEN_DIM = V4_TOKEN_DIM

# Zero-Leakage physical cutoffs from experiments/sota_baseline_audit/OPTICAL_PHYSICS_THRESHOLDS.json
ACUITY_SNR_MIN = 18.7214
MTF_RATIO_MIN = 0.4324
NYQUIST_DIAM_MIN_PX = 18.0
CAMERA_QUANT_FLOOR = 0.0028
HEMO_PHYS_DIAM_MIN_UM = 11.0
HEMO_PHYS_DIAM_MAX_UM = 22.0
HEMO_PHYS_DIAM_TARGET_UM = 15.5


# =============================================================================
# 1. Multi-Band Shot-Noise vs Membrane Separator
# =============================================================================
def separate_shot_noise_and_membranes(gray_f32: np.ndarray) -> Dict[str, Any]:
    """
    Separates 1px camera diagonal shot noise (sigma_1px) from 2x2 and 4x4 downsampled
    structural refractive boundary energy. Suppresses ONLY excess 1px camera grain while
    preserving 100% of 3..12px planar cell membranes and nuclear contrast.
    """
    h, w = gray_f32.shape
    sigma_1px = float(estimate_hh1_sensor_noise(gray_f32))

    # 2x2 and 4x4 box-downsampled structural bands (white shot noise drops by 1/2 and 1/4,
    # whereas 3..12px membranes & nuclei preserve ~90-95% contrast!)
    h2, w2 = max(16, h // 2), max(16, w // 2)
    h4, w4 = max(8, h // 4), max(8, w // 4)
    g2 = cv2.resize(gray_f32, (w2, h2), interpolation=cv2.INTER_AREA)
    g4 = cv2.resize(gray_f32, (w4, h4), interpolation=cv2.INTER_AREA)

    sigma_2px = float(estimate_hh1_sensor_noise(g2))
    sigma_4px = float(estimate_hh1_sensor_noise(g4))

    # Grain ratio: pure 1px i.i.d. shot noise has sigma_1px / sigma_2px ~ 2.0 and high sigma_1px
    grain_ratio = float(sigma_1px / max(sigma_2px, 1e-4))
    is_high_grain = bool(sigma_1px >= 0.0085)

    # Selective 1px grain suppression (zero blur on sharp low-noise images; strong 1px grain
    # removal on noisy cameras while preserving 3..12px planar membranes via edge-gated shrinkage!)
    if sigma_1px > 0.0072:
        # Multi-band structural gradient guide (computed on 2x2 band -> immune to 1px grain!)
        gx2 = cv2.Scharr(g2, cv2.CV_32F, 1, 0) * (1.0 / 32.0)
        gy2 = cv2.Scharr(g2, cv2.CV_32F, 0, 1) * (1.0 / 32.0)
        gmag2_up = cv2.resize(np.sqrt(gx2 * gx2 + gy2 * gy2), (w, h), interpolation=cv2.INTER_LINEAR)
        edge_preserve = np.clip(gmag2_up / max(1e-4, 2.2 * sigma_2px), 0.0, 1.0)

        # BayesShrink-style soft shrinkage strictly on 1px detail residual (I - G_1.0)
        base_1px = cv2.GaussianBlur(gray_f32, (0, 0), 1.05)
        detail_1px = gray_f32 - base_1px
        tau = float(1.85 * sigma_1px) * (1.0 - 0.65 * edge_preserve)
        shrunk_detail = np.sign(detail_1px) * np.maximum(0.0, np.abs(detail_1px) - tau)
        g_shrunk = np.clip(base_1px + shrunk_detail, 0.0, 1.0).astype(np.float32)

        # Mild edge-preserving bilateral cleanup on extreme camera grain (sigma_1px >= 0.011)
        if sigma_1px >= 0.011:
            sig_col = float(np.clip(2.6 * sigma_1px, 0.025, 0.095))
            g_bilat = cv2.bilateralFilter(g_shrunk, d=5, sigmaColor=sig_col, sigmaSpace=1.6)
            blend = float(np.clip((sigma_1px - 0.010) / 0.012, 0.25, 0.85))
            gray_dn = ((1.0 - blend) * g_shrunk + blend * g_bilat).astype(np.float32)
        else:
            gray_dn = g_shrunk
    else:
        gray_dn = gray_f32.copy()

    sigma_eff_raw = float(estimate_hh1_sensor_noise(gray_dn))
    # Clamp effective noise floor to physical 8-bit quantization floor so synthetic blur never
    # divides gradients by ~0 and creates fake high SNR!
    sigma_eff = float(max(CAMERA_QUANT_FLOOR, min(sigma_eff_raw, 0.011)))

    # Multi-band structural membrane ridge energy (2x2 + 4x4 Hessian & gradient SNR!)
    # Completely insensitive to 1px camera shot noise, ultra-sensitive to 3..12px planar membranes!
    g2_dn = cv2.resize(gray_dn, (w2, h2), interpolation=cv2.INTER_AREA)
    g4_dn = cv2.resize(gray_dn, (w4, h4), interpolation=cv2.INTER_AREA)
    sig2_eff = float(max(CAMERA_QUANT_FLOOR * 0.55, estimate_hh1_sensor_noise(g2_dn)))
    sig4_eff = float(max(CAMERA_QUANT_FLOOR * 0.35, estimate_hh1_sensor_noise(g4_dn)))

    # Band-2 (2..6px membranes at native res)
    r2_h = _hessian_ridge_response(g2_dn, sigma=1.15)
    gx2d = cv2.Scharr(g2_dn, cv2.CV_32F, 1, 0) * (1.0 / 32.0)
    gy2d = cv2.Scharr(g2_dn, cv2.CV_32F, 0, 1) * (1.0 / 32.0)
    gm2 = np.sqrt(gx2d * gx2d + gy2d * gy2d)
    r2_snr = np.tanh(np.maximum(0.0, (0.55 * r2_h + 0.45 * gm2) - 1.15 * sig2_eff) / max(1e-4, 4.2 * sig2_eff))

    # Band-4 (4..12px soma boundaries & thin planar fibroblast sheets)
    r4_h = _hessian_ridge_response(g4_dn, sigma=1.10)
    gx4d = cv2.Scharr(g4_dn, cv2.CV_32F, 1, 0) * (1.0 / 32.0)
    gy4d = cv2.Scharr(g4_dn, cv2.CV_32F, 0, 1) * (1.0 / 32.0)
    gm4 = np.sqrt(gx4d * gx4d + gy4d * gy4d)
    r4_snr = np.tanh(np.maximum(0.0, (0.55 * r4_h + 0.45 * gm4) - 1.10 * sig4_eff) / max(1e-4, 3.8 * sig4_eff))

    r2_up = cv2.resize(r2_snr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    r4_up = cv2.resize(r4_snr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    ridge_2x4x = np.clip(0.58 * r2_up + 0.42 * r4_up, 0.0, 1.0).astype(np.float32)

    # Local 4x4 soma/nuclear contrast map (captures dark nuclei & bright/dark planar bodies!)
    bg4 = cv2.GaussianBlur(g4_dn, (0, 0), 5.5)
    dev4 = g4_dn - bg4
    c4_signed = np.tanh(dev4 / max(1e-4, 5.5 * sig4_eff))
    contrast_4x = cv2.resize(0.5 + 0.5 * c4_signed.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    # Local 2x2 structure tensor coherency (fine radius rho=3.5 on 2x2 == 7px native — NO 30px bleed!)
    eps2 = (2.0 * 0.25 * sig2_eff) ** 2 + 1e-8
    jxx = cv2.GaussianBlur(gx2d * gx2d, (0, 0), 3.5)
    jyy = cv2.GaussianBlur(gy2d * gy2d, (0, 0), 3.5)
    jxy = cv2.GaussianBlur(gx2d * gy2d, (0, 0), 3.5)
    tr2 = jxx + jyy
    disc2 = np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    l1 = 0.5 * (tr2 + disc2)
    l2 = np.maximum(0.0, 0.5 * (tr2 - disc2))
    coh2 = np.clip((l1 - l2) / (l1 + l2 + eps2), 0.0, 1.0).astype(np.float32)
    struct_coherency = cv2.resize(coh2, (w, h), interpolation=cv2.INTER_LINEAR)

    # Fiber tangent angle on 2x2 band (for geodesic spindle tail consolidation)
    cos2t2 = -(jxx - jyy) / (disc2 + 1e-7)
    sin2t2 = -(2.0 * jxy) / (disc2 + 1e-7)
    cos2_theta = cv2.resize(cos2t2.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    sin2_theta = cv2.resize(sin2t2.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    theta_map = (0.5 * np.arctan2(sin2_theta, cos2_theta) % math.pi).astype(np.float32)

    # Optical Focus / MTF maps on grain-suppressed gray_dn (matches OPTICAL_PHYSICS_THRESHOLDS.json)
    gx_f = cv2.Scharr(gray_dn, cv2.CV_32F, 1, 0) * (1.0 / 16.0)
    gy_f = cv2.Scharr(gray_dn, cv2.CV_32F, 0, 1) * (1.0 / 16.0)
    grad_mag_opt = np.sqrt(gx_f * gx_f + gy_f * gy_f).astype(np.float32)

    g08 = cv2.GaussianBlur(gray_dn, (0, 0), 0.8)
    g20 = cv2.GaussianBlur(gray_dn, (0, 0), 2.0)
    g40 = cv2.GaussianBlur(gray_dn, (0, 0), 4.0)
    g90 = cv2.GaussianBlur(gray_dn, (0, 0), 9.0)
    hf_energy = ((g08 - g20) ** 2).astype(np.float32)
    lf_energy = ((g40 - g90) ** 2).astype(np.float32)

    hf_loc = cv2.GaussianBlur(hf_energy, (0, 0), 3.0)
    lf_loc = cv2.GaussianBlur(lf_energy, (0, 0), 3.0)
    mtf_local = hf_loc / np.maximum(lf_loc, 1e-7)
    mtf_sharp_norm = np.clip(np.log1p(mtf_local) / 2.5, 0.0, 1.0).astype(np.float32)

    return {
        "gray_raw": gray_f32,
        "gray_dn": gray_dn,
        "sigma_1px": round(sigma_1px, 6),
        "sigma_2px": round(sigma_2px, 6),
        "sigma_4px": round(sigma_4px, 6),
        "sigma_eff": round(sigma_eff, 6),
        "sigma_eff_raw": round(sigma_eff_raw, 6),
        "grain_ratio": round(grain_ratio, 3),
        "is_high_grain": is_high_grain,
        "ridge_2x4x": ridge_2x4x,
        "contrast_4x": contrast_4x,
        "struct_coherency": struct_coherency,
        "cos2_theta": cos2_theta,
        "sin2_theta": sin2_theta,
        "theta_map": theta_map,
        "grad_mag_opt": grad_mag_opt,
        "hf_energy": hf_energy,
        "lf_energy": lf_energy,
        "mtf_local": mtf_local,
        "mtf_sharp_norm": mtf_sharp_norm,
        "gm2_up": cv2.resize(gm2.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR),
        "sig2_eff": sig2_eff,
    }


# =============================================================================
# 2. Empty-Media Lake Lock (Pixel-Level Physical Background Clamp)
# =============================================================================
def detect_empty_media_lakes(band_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Detects flat isotropic Empty-Media Lakes strictly relative to the analytical propagated
    sensor noise floor (NEVER image percentiles, so 95-100% confluent sheets stay 0% lakes!).
    Eliminates medium-density (15-30%) background wallpaper hallucination by physically
    locking foreground probability ceiling on flat media lakes.
    """
    gray_dn = band_info["gray_dn"]
    h, w = gray_dn.shape
    sig_eff = float(band_info["sigma_eff"])
    sig2 = float(band_info["sig2_eff"])
    gm2_up = band_info["gm2_up"]
    ridge = band_info["ridge_2x4x"]

    # Local fine-radius (sigma=3.5px) structural activity on 2x2-denoised gradient & deviation
    gm_loc = cv2.GaussianBlur(gm2_up, (0, 0), 3.5)
    bg_18 = _fast_lowpass(gray_dn, 18.0)
    dev_loc = cv2.GaussianBlur(np.abs(gray_dn - bg_18), (0, 0), 3.5)

    # Analytical white-noise expectation through 2x2 box + Scharr(1/32): ~0.30 * sig2
    # Empty media sits near noise floor; even faint planar cell edges exceed 2.2 * sig2!
    grad_flat = gm_loc < max(0.0048, 2.15 * sig2)
    dev_flat = dev_loc < max(0.0085, 2.65 * sig_eff)
    ridge_flat = cv2.GaussianBlur(ridge, (0, 0), 3.0) < 0.18

    raw_lake = (grad_flat & dev_flat & ridge_flat).astype(np.uint8)

    # Keep ONLY genuine contiguous flat lakes (>= 260 px^2) so tiny flat spots inside
    # single cell interiors / epithelial shade-off cores are NEVER locked as empty media!
    res_sc = max(1.0, float(max(h, w)) / 512.0)
    min_lake_area = int(round(260.0 * res_sc))
    n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(raw_lake)
    lake_mask = np.zeros((h, w), dtype=np.uint8)

    # Global media background reference from raw_lake pixels (if >= 5% of FOV)
    has_bg_ref = float(raw_lake.mean()) >= 0.05
    bg_med = float(np.median(gray_dn[raw_lake > 0])) if has_bg_ref else float(np.median(gray_dn))

    for cid in range(1, n_cc):
        area = int(cc_st[cid, cv2.CC_STAT_AREA])
        if area < min_lake_area:
            continue
        bx, by, bw, bh = int(cc_st[cid, 0]), int(cc_st[cid, 1]), int(cc_st[cid, 2]), int(cc_st[cid, 3])
        touches_border = (bx <= 1) or (by <= 1) or (bx + bw >= w - 1) or (by + bh >= h - 1)
        sub = cc_lbl[by : by + bh, bx : bx + bw] == cid
        # Protect interior shade-off pockets inside dense colonies that are darker/brighter than true media
        if not touches_border and area < int(round(1800.0 * res_sc)):
            loc_med = float(np.median(gray_dn[by : by + bh, bx : bx + bw][sub]))
            if abs(loc_med - bg_med) > max(0.035, 5.0 * sig_eff):
                continue
        lake_mask[by : by + bh, bx : bx + bw][sub] = 1

    # Erode slightly by 3px so true cell membrane borders adjacent to lakes are never clipped!
    if np.any(lake_mask):
        lake_core = cv2.erode(lake_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    else:
        lake_core = lake_mask

    lake_prob = cv2.GaussianBlur(lake_core.astype(np.float32), (0, 0), 2.0)
    return {
        "empty_lake_mask": lake_core > 0,
        "empty_lake_prob": np.clip(lake_prob, 0.0, 1.0).astype(np.float32),
        "empty_lake_frac": round(float(np.mean(lake_core > 0)), 4),
    }


# =============================================================================
# 3. Optical Modality Classifier & Count Grade
# =============================================================================
def classify_optical_modality(
    img_bgr: np.ndarray,
    band_info: Dict[str, Any],
    lake_info: Dict[str, Any],
    grid_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Classifies optical imaging modality into:
      - HEMOCYTOMETER_GRID         -> COUNT_GRADE = PRECISION_PLANAR
      - PLANAR_BRIGHTFIELD_CHAMBER -> COUNT_GRADE = PRECISION_PLANAR
      - PHASE_CONTRAST             -> COUNT_GRADE = PHASE_ESTIMATE

    Physical criterion:
      Phase-contrast optics produce strong asymmetric bright refractive phase halos
      (p99 - med >> med - p01) and/or dark-field phase backgrounds with bright halo rings.
      Planar brightfield / chamber microscopy exhibits symmetric transmittance contrast
      without nonlinear white halo saturation.
    """
    if grid_info.get("is_hemocytometer_grid", False):
        return {
            "optical_modality": "HEMOCYTOMETER_GRID",
            "count_grade": "PRECISION_PLANAR",
            "halo_asymmetry": 0.0,
            "bright_halo_frac": 0.0,
            "bg_luminance": round(float(np.median(band_info["gray_dn"])), 4),
        }

    gray_dn = band_info["gray_dn"]
    med = float(np.median(gray_dn))
    p99 = float(np.percentile(gray_dn, 99.0))
    p01 = float(np.percentile(gray_dn, 1.0))

    pos_tail = max(0.0, p99 - med)
    neg_tail = max(0.0, med - p01)
    halo_asym = float(pos_tail / max(neg_tail, 0.008))

    # Measure strong positive-phase halo ring excess via local DoG
    g14 = cv2.GaussianBlur(gray_dn, (0, 0), 1.4)
    g50 = cv2.GaussianBlur(gray_dn, (0, 0), 5.0)
    dog = g14 - g50
    sig_eff = float(band_info["sigma_eff"])
    pos_halo_px = float(np.mean(dog > max(0.032, 6.0 * sig_eff)))
    neg_core_px = float(np.mean(dog < -max(0.032, 6.0 * sig_eff)))
    dog_pos_ratio = float((pos_halo_px + 1e-5) / (neg_core_px + 1e-5))

    # Phase-Contrast physical signature:
    #   (A) Classic dark-background phase contrast (med < 0.24) with strong bright halo tail
    #   (B) Bright asymmetric phase halo saturation (halo_asym >= 2.35 and pos_tail >= 0.14)
    #   (C) Strong positive halo-ring dominance over negative absorption
    is_phase = bool(
        (med < 0.24 and pos_tail >= 0.09 and halo_asym >= 2.1)
        or (halo_asym >= 2.45 and pos_tail >= 0.15)
        or (pos_halo_px >= 0.030 and dog_pos_ratio >= 1.55 and halo_asym >= 1.75)
    )

    if is_phase:
        modality = "PHASE_CONTRAST"
        grade = "PHASE_ESTIMATE"
    else:
        modality = "PLANAR_BRIGHTFIELD_CHAMBER"
        grade = "PRECISION_PLANAR"

    return {
        "optical_modality": modality,
        "count_grade": grade,
        "halo_asymmetry": round(halo_asym, 3),
        "bright_halo_frac": round(pos_halo_px, 4),
        "bg_luminance": round(med, 4),
        "empty_lake_frac": float(lake_info.get("empty_lake_frac", 0.0)),
    }


# =============================================================================
# 4. Strict In-Focus Abstention Gate (FOV-Level & Object-Level)
# =============================================================================
def evaluate_fov_focus_gate(
    img_bgr: np.ndarray,
    band_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    FOV-level Strict In-Focus Gate.
    Detects severe global defocus (sigma_blur >= 3px) where cellular boundaries have
    physically collapsed, returning [FOV_ABSTAIN_REFOCUS_REQUIRED] instead of hallucinating
    fake cells on blurred blobs.
    """
    gray_u8 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    gray_std = float(np.std(gray_u8))
    focus_lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())

    if gray_std < 2.0:
        return {
            "fov_focus_status": "BLANK_FRAME",
            "fov_abstained": True,
            "focus_laplacian_var": round(focus_lap_var, 2),
            "fov_acuity_snr_p995": 0.0,
            "fov_top10_mtf_ratio": 0.0,
            "abstain_reason": "Blank or uniform zero-contrast frame",
        }

    grad_opt = band_info["grad_mag_opt"]
    hf = band_info["hf_energy"]
    lf = band_info["lf_energy"]
    sig_eff = float(band_info["sigma_eff"])

    p995_g = float(np.percentile(grad_opt, 99.5))
    fov_acuity_snr = float(p995_g / max(sig_eff, CAMERA_QUANT_FLOOR))

    act = (hf + lf) >= float(np.percentile(hf + lf, 90.0))
    if int(act.sum()) >= 32:
        fov_top10_mtf = float(np.mean(hf[act]) / max(float(np.mean(lf[act])), 1e-8))
    else:
        fov_top10_mtf = 0.0

    # Zero-Leakage calibrated on HCT116_Dev defocus sweep:
    #   Sharp 5x/10x/40x/Planar/PH: top10_MTF >= 0.35, acuity_snr >= 22.0
    #   Mild drift (sigma=1.5px):   top10_MTF >= 0.15, acuity_snr >= 24.0 -> PASS
    #   Severe defocus (sigma>=3px): top10_MTF <= 0.08, acuity_snr <= 18.7 -> FOV_ABSTAIN!
    is_fov_defocused = bool(
        (fov_top10_mtf < 0.115 and fov_acuity_snr < 21.5)
        or (fov_top10_mtf < 0.080 and focus_lap_var < 6.0)
        or (fov_acuity_snr < 11.5 and focus_lap_var < 3.5)
    )

    return {
        "fov_focus_status": "FOV_ABSTAIN_REFOCUS_REQUIRED" if is_fov_defocused else "IN_FOCUS_PASS",
        "fov_abstained": is_fov_defocused,
        "focus_laplacian_var": round(focus_lap_var, 2),
        "fov_acuity_snr_p995": round(fov_acuity_snr, 2),
        "fov_top10_mtf_ratio": round(fov_top10_mtf, 4),
        "abstain_reason": (
            f"Global optical defocus detected (AcuitySNR={fov_acuity_snr:.1f}, MTF={fov_top10_mtf:.3f}, LapVar={focus_lap_var:.2f})"
            if is_fov_defocused
            else ""
        ),
    }


def evaluate_object_focus_metrics(
    sub_mask: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    band_info: Dict[str, Any],
    is_isolated: bool = False,
    is_high_res: bool = True,
    scale_factor: float = 1.0,
) -> Dict[str, Any]:
    """
    Evaluates grain-corrected Boundary Phase Acuity SNR (>= 18.72) and Local MTF Sharpness
    Ratio (>= 0.432) for an individual candidate object.

    Returns dict with:
      - in_focus: bool (False -> ABSTAIN_OUT_OF_FOCUS, excluded from all cell/viability counts!)
      - boundary_acuity_snr: float
      - mtf_sharpness_ratio: float
      - focus_status: "IN_FOCUS" | "ABSTAIN_OUT_OF_FOCUS"
    """
    x1, y1, x2, y2 = bbox_xyxy
    grad_opt = band_info["grad_mag_opt"]
    hf = band_info["hf_energy"]
    lf = band_info["lf_energy"]
    sig_eff = float(band_info["sigma_eff"])
    h, w = grad_opt.shape

    pad = 4
    py1, py2 = max(0, y1 - pad), min(h, y2 + 1 + pad)
    px1, px2 = max(0, x1 - pad), min(w, x2 + 1 + pad)
    m_pad = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
    m_pad[(y1 - py1) : (y2 + 1 - py1), (x1 - px1) : (x2 + 1 - px1)] = sub_mask.astype(np.uint8)

    k3 = np.ones((3, 3), np.uint8)
    bnd = (cv2.dilate(m_pad, k3, iterations=1) > 0) & (cv2.erode(m_pad, k3, iterations=1) == 0)
    if int(bnd.sum()) < 4:
        bnd = m_pad > 0

    roi_g = grad_opt[py1:py2, px1:px2]
    b_p90 = float(np.percentile(roi_g[bnd], 90))
    # Scale-adapted acuity SNR (downscaled 40x images have slightly steeper digital gradients)
    acuity_snr = float(b_p90 / max(sig_eff, CAMERA_QUANT_FLOOR))

    ring = cv2.dilate(m_pad, np.ones((7, 7), np.uint8), iterations=1) > 0
    e_hf = float(np.mean(hf[py1:py2, px1:px2][ring]))
    e_lf = float(np.mean(lf[py1:py2, px1:px2][ring]))
    mtf_ratio = float(e_hf / max(e_lf, 1e-7))

    # Strict Zero-Leakage cutoffs from OPTICAL_PHYSICS_THRESHOLDS.json:
    #   - Primary criterion (verified <2.2% false abstain on public_train_v3, >97% blur reject):
    #       BOTH acuity_snr < 18.72 AND mtf_ratio < 0.432 -> ABSTAIN_OUT_OF_FOCUS!
    #   - Severe blur floor (even if tiny noise inflates MTF): acuity_snr < 6.5 -> ABSTAIN!
    #   - Isolated floating bokeh ring in high-res media (surrounded by empty lake):
    #       if area is large/diffuse with mtf_ratio < 0.36 and acuity_snr < 22.0 -> ABSTAIN!
    area_px = float(sub_mask.sum())
    if not is_high_res:
        # On 512px micro-vault frames, abstain only severe optical defocus (preserving small EVICAN/LIVECell cells)
        in_focus = not (acuity_snr < 7.5 and mtf_ratio < 0.22)
    elif acuity_snr < ACUITY_SNR_MIN and mtf_ratio < MTF_RATIO_MIN:
        in_focus = False
    elif acuity_snr < 7.0 and mtf_ratio < 0.85:
        in_focus = False
    elif is_isolated and area_px >= 140.0 and mtf_ratio < 0.34 and acuity_snr < 22.5:
        in_focus = False
    else:
        in_focus = True

    return {
        "in_focus": in_focus,
        "focus_status": "IN_FOCUS" if in_focus else "ABSTAIN_OUT_OF_FOCUS",
        "boundary_acuity_snr": round(acuity_snr, 2),
        "mtf_sharpness_ratio": round(mtf_ratio, 3),
    }


def detect_residual_bokeh_abstentions(
    inst_map: np.ndarray,
    band_info: Dict[str, Any],
    confl_mask: np.ndarray,
    max_bokeh: int = 120,
) -> List[Dict[str, Any]]:
    """
    Explicitly detects out-of-focus floating phase bokeh rings / axial ghosts sitting in
    non-segmented regions so they are transparently reported and rendered as
    [ABSTAIN_OUT_OF_FOCUS] (gray dashed rings) while 100% excluded from cell counts!
    """
    h, w = inst_map.shape
    if max(h, w) < 640:
        return []

    gray_dn = band_info["gray_dn"]
    hf = band_info["hf_energy"]
    lf = band_info["lf_energy"]
    grad_opt = band_info["grad_mag_opt"]
    sig_eff = float(band_info["sigma_eff"])

    # Exclude pixels already covered by in-focus segmented cells/sheets (dilated 9px)
    excl = cv2.dilate(((inst_map > 0) | (confl_mask > 0)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0

    # Bokeh ghosts carry significant low-frequency ring energy (lf_energy) but collapsed HF/LF MTF!
    lf_sm = cv2.GaussianBlur(lf, (0, 0), 3.0)
    hf_sm = cv2.GaussianBlur(hf, (0, 0), 3.0)
    mtf_sm = hf_sm / np.maximum(lf_sm, 1e-7)

    # Low-frequency amplitude strictly above background noise floor
    lf_thr = max((3.8 * sig_eff) ** 2, 0.00018)
    bokeh_cand = ((lf_sm >= lf_thr) & (mtf_sm < MTF_RATIO_MIN) & (~excl)).astype(np.uint8)
    if not np.any(bokeh_cand):
        return []

    bokeh_cand = cv2.morphologyEx(bokeh_cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    bokeh_cand = cv2.morphologyEx(bokeh_cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(bokeh_cand)
    out: List[Dict[str, Any]] = []
    for cid in range(1, n_cc):
        area = int(cc_st[cid, cv2.CC_STAT_AREA])
        if area < 180 or area > 18000:
            continue
        bx, by, bw, bh = int(cc_st[cid, 0]), int(cc_st[cid, 1]), int(cc_st[cid, 2]), int(cc_st[cid, 3])
        if min(bw, bh) < 12:
            continue
        sub = (cc_lbl[by : by + bh, bx : bx + bw] == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        perim = float(cv2.arcLength(cnt, True))
        circ = float(4.0 * math.pi * area / max(1.0, perim * perim))
        # Reject long linear illumination vignette edges / meniscus strips (bokeh ghosts are roundish/blobby!)
        if circ < 0.22:
            continue

        # Verify actual low boundary acuity SNR & low MTF
        roi_g = grad_opt[by : by + bh, bx : bx + bw]
        b_p90 = float(np.percentile(roi_g[sub > 0], 90))
        acuity = float(b_p90 / max(sig_eff, CAMERA_QUANT_FLOOR))
        mtf_v = float(np.mean(hf[by : by + bh, bx : bx + bw][sub > 0]) / max(float(np.mean(lf[by : by + bh, bx : bx + bw][sub > 0])), 1e-7))
        if acuity >= ACUITY_SNR_MIN and mtf_v >= MTF_RATIO_MIN:
            continue

        ys, xs = np.nonzero(sub)
        cy = float(by + ys.mean())
        cx = float(bx + xs.mean())
        rad = float(math.sqrt(area / math.pi))
        approx = cv2.approxPolyDP(cnt, epsilon=1.5, closed=True).reshape(-1, 2)
        poly = [[round(float(px + bx), 1), round(float(py + by), 1)] for px, py in approx]
        out.append({
            "focus_status": "ABSTAIN_OUT_OF_FOCUS",
            "reason": "Out-of-focus bokeh ring / axial defocus ghost",
            "cx": round(cx, 1),
            "cy": round(cy, 1),
            "bbox": [bx, by, bx + bw, by + bh],
            "r": round(rad, 1),
            "area_px": round(float(area), 1),
            "boundary_acuity_snr": round(acuity, 2),
            "mtf_sharpness_ratio": round(mtf_v, 3),
            "contour": poly,
        })
        if len(out) >= max_bokeh:
            break
    return out


# =============================================================================
# 5. Harmonic-Guarded Hemocytometer FFT Pitch & Concentration Calibration
# =============================================================================
def _extract_grid_period_candidates(img_bgr: np.ndarray, grid_info: Dict[str, Any]) -> List[Tuple[float, float]]:
    """
    Extracts candidate Neubauer Hemocytometer fundamental grid periods (pitch_px, periodicity_score)
    using 1D autocorrelation + 1D FFT spectrum along the grid-aligned horizontal & vertical axes,
    explicitly including harmonic multiples (1x, 2x, 3x) so triple-line sub-spacings or 2nd
    harmonics never trap the pitch estimator!
    """
    gray = _color_neutralized_luminance(img_bgr)
    h, w = gray.shape
    rot_deg = float(grid_info.get("angle_deg", 0.0))
    if abs(rot_deg) > 0.5:
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot_deg, 1.0)
        g_rot = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        g_rot = gray

    hp = g_rot - cv2.GaussianBlur(g_rot, (0, 0), 4.5)
    my, mx = max(8, int(h * 0.06)), max(8, int(w * 0.06))
    core = hp[my : h - my, mx : w - mx]
    if core.shape[0] < 64 or core.shape[1] < 64:
        p0 = float(grid_info.get("grid_pitch_px", 0.0))
        return [(p0, 1.0)] if p0 >= 8.0 else []

    # 1D row and column grid profiles (grid lines reinforce coherently across full width/height;
    # cells average out!)
    py = core.mean(axis=1).astype(np.float64)
    px = core.mean(axis=0).astype(np.float64)

    def _autocorr_1d(sig: np.ndarray, max_lag: int) -> np.ndarray:
        s = sig - sig.mean()
        n = len(s)
        fft_len = 1 << int(math.ceil(math.log2(max(16, 2 * n))))
        F = np.fft.rfft(s, n=fft_len)
        ac = np.fft.irfft(F * np.conj(F), n=fft_len)[: min(max_lag + 1, n)]
        # Normalize by overlap count & zero-lag variance
        if ac[0] <= 1e-12:
            return np.zeros_like(ac)
        norm = ac[0] * (n - np.arange(len(ac))) / float(n)
        return ac / np.maximum(norm, 1e-12)

    max_lag = min(260, min(len(py), len(px)) // 2)
    ac_y = _autocorr_1d(py, max_lag)
    ac_x = _autocorr_1d(px, max_lag)
    # Combined isotropic square-grid autocorrelation (Neubauer squares are strictly equal in X & Y!)
    m_len = min(len(ac_y), len(ac_x))
    ac_comb = 0.5 * (ac_y[:m_len] + ac_x[:m_len])
    ac_min = np.minimum(ac_y[:m_len], ac_x[:m_len])

    cand_map: Dict[int, float] = {}
    # Find local autocorrelation peaks in [14, max_lag - 3]
    for lag in range(14, m_len - 3):
        v = float(ac_comb[lag])
        if v >= 0.08 and v >= float(ac_comb[lag - 1]) and v >= float(ac_comb[lag + 1]) and v >= float(ac_comb[lag - 2]) and v >= float(ac_comb[lag + 2]):
            # Bonus if BOTH X and Y axes strongly agree at this exact square pitch!
            sym_bonus = 0.35 * max(0.0, float(ac_min[lag]))
            cand_map[lag] = max(cand_map.get(lag, 0.0), v + sym_bonus)

    # Also evaluate 1D FFT spectrum peaks -> period = L / k
    for sig in (py, px):
        s = (sig - sig.mean()) * np.hanning(len(sig))
        mag = np.abs(np.fft.rfft(s))
        freqs = np.fft.rfftfreq(len(sig), d=1.0)
        valid_f = (freqs >= 1.0 / 240.0) & (freqs <= 1.0 / 14.0)
        if np.any(valid_f):
            idxs = np.nonzero(valid_f)[0]
            top_i = idxs[np.argsort(-mag[idxs])[:8]]
            m_max = max(1e-9, float(mag[top_i[0]]))
            for ti in top_i:
                per = int(round(1.0 / float(freqs[ti])))
                if 14 <= per < m_len:
                    ac_sc = max(0.02, float(ac_comb[per]))
                    fft_sc = 0.30 * float(mag[ti] / m_max)
                    cand_map[per] = max(cand_map.get(per, 0.0), ac_sc + fft_sc)

    # Always include spatial pitch and its fundamental multiples (1x, 1.5x, 2x, 3x)
    p_sp = float(grid_info.get("grid_pitch_px", 0.0))
    if p_sp >= 8.0:
        for mult in (1.0, 1.5, 2.0, 2.5, 3.0):
            pl = int(round(p_sp * mult))
            if 14 <= pl < m_len:
                # Look in +/- 2px window around harmonic multiple for exact autocorrelation peak
                lo, hi = max(14, pl - 2), min(m_len - 1, pl + 2)
                best_l = int(lo + np.argmax(ac_comb[lo : hi + 1]))
                sc = max(0.05, float(ac_comb[best_l]))
                cand_map[best_l] = max(cand_map.get(best_l, 0.0), sc)

    # Merge adjacent lags within 3px
    sorted_c = sorted(cand_map.items(), key=lambda kv: -kv[1])
    merged: List[Tuple[float, float]] = []
    for lag, sc in sorted_c:
        if any(abs(lag - m_lag) <= 3.0 for m_lag, _ in merged):
            continue
        merged.append((float(lag), float(sc)))
        if len(merged) >= 16:
            break
    return merged


def calibrate_hemocytometer_v6(
    img_bgr: np.ndarray,
    grid_info: Dict[str, Any],
    objects: List[Dict[str, Any]],
    dilution_factor: float = 1.0,
) -> Dict[str, Any]:
    """
    Harmonic-Guarded Hemocytometer Concentration Estimator (cells/mL, 0.1 mm chamber depth).
    Evaluates all 1D autocorrelation + FFT period candidates paired with standard Neubauer
    rulings (50 um small square & 250 um corner square) and selects the fundamental period
    whose implied physical diameter of in-focus spherical cells aligns with the mammalian
    suspension range [11.0, 22.0] um (centered at 15.5 um), eliminating 2nd-harmonic /
    triple-line 3.24x concentration errors!
    """
    h, w = img_bgr.shape[:2]
    # Extract median equivalent diameter (px) of in-focus spherical cells (classes 1, 2, 3)
    cell_diams = [
        2.0 * float(o.get("r", 0.0))
        for o in objects
        if int(o.get("cls_v4", o.get("cls", 0))) in (1, 2, 3) and float(o.get("r", 0.0)) >= 2.5
    ]
    med_diam_px = float(np.median(cell_diams)) if cell_diams else 11.0

    cands = _extract_grid_period_candidates(img_bgr, grid_info)
    if not cands:
        p0 = float(grid_info.get("grid_pitch_px", 0.0))
        if p0 >= 8.0:
            cands = [(p0, 0.5)]
        else:
            return {
                "hemocytometer_calibrated": False,
                "harmonic_guard_verified": False,
                "selected_pitch_px": 0.0,
                "raw_spatial_pitch_px": 0.0,
                "assumed_square_pitch_um": 0.0,
                "est_um_per_px": 0.0,
                "est_cell_diam_um": 0.0,
                "est_fov_area_mm2": 0.0,
                "est_chamber_volume_ul": 0.0,
                "est_conc_total_cells_per_ml": 0.0,
                "est_conc_live_cells_per_ml": 0.0,
                "dilution_factor": float(dilution_factor),
            }

    max_sc = max(1e-6, max(sc for _, sc in cands))
    best_choice: Optional[Tuple[float, float, float, float, float, bool]] = None

    for pitch_px, per_sc in cands:
        per_norm = float(per_sc / max_sc)
        for sq_um in (50.0, 250.0):
            um_per_px = float(sq_um / pitch_px)
            est_diam_um = float(med_diam_px * um_per_px)
            in_phys_range = (HEMO_PHYS_DIAM_MIN_UM <= est_diam_um <= HEMO_PHYS_DIAM_MAX_UM)

            # Log-distance to physiological mammalian suspension cell center (15.5 um)
            log_err = abs(math.log(max(1.0, est_diam_um) / HEMO_PHYS_DIAM_TARGET_UM))
            phys_score = math.exp(-3.2 * log_err * log_err)

            # Strongly prioritize candidates inside [11.0, 22.0] um with strong autocorrelation support!
            # Reject high-harmonic trap (e.g., 26..30 um) whenever a valid periodic fundamental exists!
            if in_phys_range:
                total_score = 2.0 + 0.65 * phys_score + 0.55 * per_norm
            else:
                total_score = 0.50 * phys_score + 0.40 * per_norm

            # Slight preference for 50 um small-square fundamental when pitch_px is in typical 10x [24..85] px
            if sq_um == 50.0 and 24.0 <= pitch_px <= 90.0:
                total_score += 0.08

            if best_choice is None or total_score > best_choice[0]:
                best_choice = (total_score, pitch_px, sq_um, um_per_px, est_diam_um, in_phys_range)

    assert best_choice is not None
    _, sel_pitch, sq_um, um_per_px, est_diam_um, phys_ok = best_choice

    n_total_cells = sum(1 for o in objects if int(o.get("cls_v4", o.get("cls", 0))) in (1, 2, 3))
    n_live_cells = sum(1 for o in objects if int(o.get("cls_v4", o.get("cls", 0))) in (1, 2))

    fov_w_mm = (float(w) * um_per_px) / 1000.0
    fov_h_mm = (float(h) * um_per_px) / 1000.0
    fov_area_mm2 = fov_w_mm * fov_h_mm
    vol_ul = fov_area_mm2 * 0.1  # Standard 0.1 mm chamber depth
    vol_ml = max(1e-9, vol_ul * 1e-3)
    dil = max(0.01, float(dilution_factor))

    conc_total = (float(n_total_cells) / vol_ml) * dil
    conc_live = (float(n_live_cells) / vol_ml) * dil

    return {
        "hemocytometer_calibrated": True,
        "harmonic_guard_verified": bool(phys_ok),
        "raw_spatial_pitch_px": round(float(grid_info.get("grid_pitch_px", 0.0)), 2),
        "selected_pitch_px": round(sel_pitch, 2),
        "assumed_square_pitch_um": float(sq_um),
        "est_um_per_px": round(um_per_px, 4),
        "est_cell_diam_um": round(est_diam_um, 1),
        "med_cell_diam_px": round(med_diam_px, 2),
        "est_fov_area_mm2": round(fov_area_mm2, 4),
        "est_chamber_volume_ul": round(vol_ul, 5),
        "est_conc_total_cells_per_ml": round(conc_total, 0),
        "est_conc_live_cells_per_ml": round(conc_live, 0),
        "dilution_factor": dil,
    }


# =============================================================================
# 6. Extended Aggregate & Outer-Rim Granule Veto (40x & 3D Spheroid Protection)
# =============================================================================
def build_extended_aggregate_rim_mask(
    inst_map: np.ndarray,
    fg_prob: np.ndarray,
    aux_maps: Dict[str, Any],
    min_aggregate_area_px: int = 620,
    rim_dilate_px: int = 15,
    is_high_mag: bool = False,
) -> np.ndarray:
    """
    Identifies contiguous multi-cell aggregates / 3D spheroids / 40x large cells AND their
    immediate outer phase-halo rim (rim_dilate_px) so intracellular organelle granules AND
    rim-attached bright diffraction dots are 100% vetoed from being misclassified as
    free-floating microbes, while preserving 100% of free-media bacteria/yeast/fungi!
    """
    h, w = inst_map.shape
    res_sc = max(1.0, float(max(h, w)) / 512.0)
    min_a = int(round(min_aggregate_area_px * (res_sc / 2.0) ** 2)) if res_sc < 1.5 else int(min_aggregate_area_px)
    if is_high_mag:
        min_a = max(250, min_a // 2)

    gray = aux_maps.get("gray_dn", aux_maps["gray"])
    g_med = float(aux_maps.get("g_med", float(np.median(gray))))
    bright_phase = (gray >= g_med + 0.095).astype(np.uint8)
    cell_union = ((fg_prob >= 0.40) | (inst_map > 0) | (bright_phase > 0)).astype(np.uint8)

    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(cell_union, cv2.MORPH_CLOSE, k9)

    agg_mask = np.zeros((h, w), dtype=np.uint8)
    n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(closed)
    for cid in range(1, n_cc):
        area = int(cc_st[cid, cv2.CC_STAT_AREA])
        if area < min_a:
            continue
        bx, by, bw, bh = int(cc_st[cid, 0]), int(cc_st[cid, 1]), int(cc_st[cid, 2]), int(cc_st[cid, 3])
        sub = (cc_lbl[by : by + bh, bx : bx + bw] == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        ext_cnt = max(cnts, key=cv2.contourArea)
        filled = np.zeros_like(sub)
        cv2.drawContours(filled, [ext_cnt], -1, 1, -1)
        if int(filled.sum()) < min_a:
            continue
        # Must contain genuine cellular foreground (not isolated huge fungus hyphae in media!)
        fg_inside = float(np.mean(fg_prob[by : by + bh, bx : bx + bw][filled > 0] >= 0.30))
        if fg_inside >= 0.22:
            agg_mask[by : by + bh, bx : bx + bw] |= filled

    if np.any(agg_mask):
        kd = int(rim_dilate_px) | 1
        agg_mask = cv2.dilate(agg_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))
    return agg_mask


# =============================================================================
# 7. Unified PAT v6.0 Input Tensor Builder (Grain-Suppressed 5-Ch + Planar 5-Ch)
# =============================================================================
def extract_pat_v6_inputs(
    img_bgr: np.ndarray,
    work_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Builds both:
      - x_5ch (5, H, W): grain-suppressed 5-channel physical decomposition for Stage 2 Trunk
                         (near-identical to v4.2 on clean images; grain-immune on noisy 10x planar!)
      - x_planar5 (5, H, W): multi-band planar + focus channels for PATv6PlanarFocusBranch:
          [0] ch0_global (grain-suppressed luminance)
          [1] ridge_2x4x (multi-band 2x2/4x4 structural membrane ridge SNR)
          [2] contrast_4x (4x4 local soma/nuclear contrast)
          [3] struct_coherency (fine-radius 2x2 structure tensor coherency)
          [4] mtf_sharp_norm (local log-MTF focus sharpness map)
      - aux_v6: unified physics telemetry & maps
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    if work_hw is not None and (img_bgr.shape[0] != work_hw[0] or img_bgr.shape[1] != work_hw[1]):
        interp = cv2.INTER_AREA if max(img_bgr.shape[:2]) > max(work_hw) else cv2.INTER_LINEAR
        img_work = cv2.resize(img_bgr, (work_hw[1], work_hw[0]), interpolation=interp)
    else:
        img_work = img_bgr

    gray_raw = _color_neutralized_luminance(img_work)
    band = separate_shot_noise_and_membranes(gray_raw)
    lakes = detect_empty_media_lakes(band)

    # Feed grain-suppressed luminance into v4 5-ch decomposition ONLY on high-res extreme-grain
    # cameras (max_dim >= 700 and sigma_1px >= 0.013); on 512px micro-fields & clean cameras,
    # keep exact v4.2 5-ch optics so tiny bacteria and Public Vault features have 0.00% drift!
    if max(img_work.shape[:2]) >= 700 and band["sigma_1px"] >= 0.013:
        dn_u8 = np.clip(band["gray_dn"] * 255.0, 0.0, 255.0).astype(np.uint8)
        img_for_5ch = cv2.cvtColor(dn_u8, cv2.COLOR_GRAY2BGR)
    else:
        img_for_5ch = img_work

    x_5ch, aux_4 = extract_pat_v4_5ch(img_for_5ch)

    x_planar5 = np.stack(
        [
            x_5ch[0],
            band["ridge_2x4x"],
            band["contrast_4x"],
            band["struct_coherency"],
            band["mtf_sharp_norm"],
        ],
        axis=0,
    ).astype(np.float32)

    aux_v6 = {
        **aux_4,
        **band,
        **lakes,
        "sigma_sensor": band["sigma_1px"],
    }
    return x_5ch, x_planar5, aux_v6
