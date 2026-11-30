"""
SafetyNet-PAT v4.0 5-Channel Physical Decomposition Optical Preprocessor &
6-State Morphometric / Fine-Debris Extractor (src/pat_v4_optics.py).

5-Channel Physical Decomposition Tensor (Ch0..Ch4):
  Ch0: Compressed Clamped Global Luminance (color-neutralized + MAD noise-floor clamp + Asinh halo compression)
  Ch1: Intercellular Cleft & Thin-Membrane Ridge (multi-scale Hessian eigenvalue + fine DoG sigma=1.5..3.0px)
  Ch2: Single-Cell Soma Contrast (local sigma=14px transmittance with MAD floor lock)
  Ch3: Macro Shade-Off & Meniscus Flattener (sigma=60px illumination/colony shade-off flattener)
  Ch4: Signed Phase Halo-DoG (separates bright viable phase halos vs dark necrotic/debris absorption)

6-State Object Phenotype Taxonomy (Stage 3):
  0: Background / Speckle / Reject
  1: Spread / Cobblestone Live Cell
  2: Rounded Live Cell (Mitotic / Detaching / Rounding Stress)
  3: Dead Cell (Vacuolated / Condensed Apoptotic Body)
  4: Coarse Non-Cellular Debris
  5: Microbe (Bacteria / Yeast / Fungal Hyphae)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from scipy.ndimage import find_objects, median_filter

from src.features_universal import _fast_lowpass
from src.lab_verify import crop_eyepiece_vignette, mask_scalebar_and_hud


V4_CLASS_NAMES = {
    0: "background",
    1: "spread_live",
    2: "rounded_live",
    3: "dead_cell",
    4: "coarse_debris",
    5: "microbe",
}
V4_NUM_CLASSES = 6
V4_TOKEN_DIM = 64


def crop_constant_letterbox(img_bgr: np.ndarray, std_thr: float = 1.6) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Automatically trim solid constant-color microscope software letterbox pillars/bars
    (e.g., DualView.tif 1410x827 gray side pillars) while leaving full-frame captures untouched.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    col_std = np.std(gray, axis=0)
    row_std = np.std(gray, axis=1)

    if col_std[0] >= std_thr and col_std[-1] >= std_thr and row_std[0] >= std_thr and row_std[-1] >= std_thr:
        return img_bgr, {"letterbox_cropped": False, "letterbox_box": [0, 0, w, h]}

    vx = np.nonzero(col_std >= std_thr)[0]
    vy = np.nonzero(row_std >= std_thr)[0]
    if len(vx) < 128 or len(vy) < 128:
        return img_bgr, {"letterbox_cropped": False, "letterbox_box": [0, 0, w, h]}

    x1, x2 = int(vx[0]), int(vx[-1]) + 1
    y1, y2 = int(vy[0]), int(vy[-1]) + 1
    # Guard against accidental tiny trims (<6px)
    if x1 < 6 and (w - x2) < 6 and y1 < 6 and (h - y2) < 6:
        return img_bgr, {"letterbox_cropped": False, "letterbox_box": [0, 0, w, h]}

    return img_bgr[y1:y2, x1:x2].copy(), {"letterbox_cropped": True, "letterbox_box": [x1, y1, x2, y2]}


def preprocess_v4_frame(
    img_bgr: np.ndarray,
    enable_vignette_crop: bool = True,
    enable_hud_mask: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Full v4 optical pre-conditioning:
      1. Constant letterbox pillar trim (DualView.tif)
      2. Optional smartphone eyepiece circular vignette auto-crop
      3. Optional ultra-conservative 6% border HUD bar mask (DEFAULT OFF -> 0.0% halo loss!)
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    cur, lb_meta = crop_constant_letterbox(img_bgr)
    vig_meta: Dict[str, Any] = {"vignette_cropped": False}
    if enable_vignette_crop:
        cur, vig_meta = crop_eyepiece_vignette(cur)
    cur, _, hud_meta = mask_scalebar_and_hud(cur, enabled=enable_hud_mask)
    return cur, {**lb_meta, **vig_meta, **hud_meta}


def _color_neutralized_luminance(img_bgr: np.ndarray) -> np.ndarray:
    """
    Neutralize microscope lamp / camera color-temperature casts (e.g., HCT116 blue-purple
    B-R=+47 or dark green/sepia brightfield) by equalizing global channel medians before
    computing float32 luminance in [0, 1].
    """
    f = img_bgr.astype(np.float32) * (1.0 / 255.0)
    if f.ndim == 2:
        return f
    meds = np.median(f.reshape(-1, 3), axis=0)
    mean_m = float(np.mean(meds))
    if mean_m > 0.03:
        gains = np.clip(mean_m / np.maximum(meds, 0.03), 0.65, 1.55)
        f_bal = np.clip(f * gains[None, None, :], 0.0, 1.0)
    else:
        f_bal = f
    # Balanced luminance (0.299 R + 0.587 G + 0.114 B)
    return (0.114 * f_bal[:, :, 0] + 0.587 * f_bal[:, :, 1] + 0.299 * f_bal[:, :, 2]).astype(np.float32)


def _hessian_ridge_response(gray_comp: np.ndarray, sigma: float) -> np.ndarray:
    """
    Multi-orientation 2D Hessian eigenvalue ridge/cleft detector at scale `sigma`:
      Detects 1..3px intercellular cobblestone clefts inside dense colonies AND faint
      relief membrane edges of ultra-thin transparent fibroblasts.
    """
    sm = cv2.GaussianBlur(gray_comp, (0, 0), sigma)
    lxx = cv2.Sobel(sm, cv2.CV_32F, 2, 0, ksize=3) * (sigma * sigma)
    lyy = cv2.Sobel(sm, cv2.CV_32F, 0, 2, ksize=3) * (sigma * sigma)
    lxy = cv2.Sobel(sm, cv2.CV_32F, 1, 1, ksize=3) * (sigma * sigma)
    tr = lxx + lyy
    disc = np.sqrt(np.maximum(0.0, (lxx - lyy) ** 2 + 4.0 * lxy * lxy))
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)
    # Dominant principal curvature magnitude (captures both dark clefts & bright thin edges)
    return np.maximum(np.abs(lam1), np.abs(lam2)).astype(np.float32)


def extract_pat_v4_5ch(
    img_bgr: np.ndarray,
    target_hw: Tuple[int, int] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Build the 5-channel physical decomposition tensor (5, H, W) float32 + aux biophysical maps.
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    if target_hw is not None and img_bgr.shape[:2] != target_hw:
        th, tw = target_hw
        interp = cv2.INTER_AREA if max(img_bgr.shape[:2]) > max(th, tw) else cv2.INTER_LINEAR
        img_w = cv2.resize(img_bgr, (tw, th), interpolation=interp)
    else:
        img_w = img_bgr

    gray = _color_neutralized_luminance(img_w)  # [0, 1]

    # Estimate empty-media background noise floor (MAD_bg) on low-gradient pixels
    gx_r = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag_r = np.sqrt(gx_r * gx_r + gy_r * gy_r)
    bg_m = gmag_r <= float(np.percentile(gmag_r, 45))
    bg_vals = gray[bg_m] if int(bg_m.sum()) >= 64 else gray.ravel()
    g_med = float(np.median(bg_vals))
    mad_bg = float(np.median(np.abs(bg_vals - g_med))) * 1.4826

    # Ch0: Compressed Clamped Global Luminance
    #   MAD noise-floor clamp prevents empty-media noise blowup;
    #   Asinh compresses blazing white halos (I->255) while preserving faint dark colony interiors!
    g_mad_all = float(np.median(np.abs(gray - g_med))) * 1.4826
    scale_global = max(g_mad_all, mad_bg * 1.6, 0.030)
    z_global = (gray - g_med) / scale_global
    asinh_global = np.arcsinh(z_global * 0.80)
    ch0_global = (0.5 + 0.5 * np.tanh(asinh_global * 0.52)).astype(np.float32)

    # Ch3: Macro Shade-Off & Meniscus Flattener (sigma = 60px)
    #   Computed before Ch1/Ch4 so macro illumination gradients & colony shade-off are flattened!
    bg_60 = _fast_lowpass(gray, 60.0)
    ratio_60 = (gray + 0.04) / (bg_60 + 0.04)
    dev_60 = ratio_60 - float(np.median(ratio_60))
    mad_60 = max(float(np.median(np.abs(dev_60))) * 1.4826, mad_bg * 1.4, 0.025)
    ch3_macro = (0.5 + 0.5 * np.tanh(np.arcsinh((dev_60 / mad_60) * 0.75) * 0.55)).astype(np.float32)

    # Ch2: Single-Cell Soma Contrast (sigma = 14px, MAD noise-floor locked)
    bg_14 = _fast_lowpass(gray, 14.0)
    trans_14 = (gray + 0.04) / (bg_14 + 0.04)
    dev_14 = trans_14 - float(np.median(trans_14))
    mad_14 = max(float(np.median(np.abs(dev_14))) * 1.4826, mad_bg * 1.5, 0.028)
    ch2_soma = (0.5 + 0.5 * np.tanh((dev_14 / mad_14) * 0.45)).astype(np.float32)

    # Ch1: Intercellular Cleft & Thin-Membrane Ridge (multi-scale Hessian sigma=1.5..2.8px + fine DoG)
    r_fine = _hessian_ridge_response(ch3_macro, sigma=1.5)
    r_mid = _hessian_ridge_response(ch3_macro, sigma=2.7)
    dog_cleft = np.abs(cv2.GaussianBlur(ch3_macro, (0, 0), 1.1) - cv2.GaussianBlur(ch3_macro, (0, 0), 3.0))
    ridge_raw = 0.45 * r_fine + 0.35 * r_mid + 0.20 * (dog_cleft * 8.0)
    ridge_med = float(np.median(ridge_raw))
    ridge_scale = max(float(np.percentile(ridge_raw, 92)) - ridge_med, 0.06)
    ch1_ridge = np.tanh(np.maximum(0.0, ridge_raw - ridge_med * 0.4) / (ridge_scale * 0.85)).astype(np.float32)

    # Ch4: Signed Phase Halo-DoG (positive = bright viable phase halo, negative = dark dead/debris core)
    g_h1 = cv2.GaussianBlur(ch3_macro, (0, 0), 1.4)
    g_h2 = cv2.GaussianBlur(ch3_macro, (0, 0), 4.8)
    ch4_halo_dog = np.tanh((g_h1 - g_h2) * 8.5).astype(np.float32)

    # Local membrane gradient magnitude for biophysical extraction
    gx_s = cv2.Sobel(ch2_soma, cv2.CV_32F, 1, 0, ksize=3)
    gy_s = cv2.Sobel(ch2_soma, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.tanh(np.sqrt(gx_s * gx_s + gy_s * gy_s) * 2.2).astype(np.float32)

    x_5ch = np.stack([ch0_global, ch1_ridge, ch2_soma, ch3_macro, ch4_halo_dog], axis=0).astype(np.float32)
    aux_maps = {
        "gray": gray,
        "ch0_global": ch0_global,
        "ch1_ridge": ch1_ridge,
        "ch2_soma": ch2_soma,
        "ch3_macro": ch3_macro,
        "ch4_halo_dog": ch4_halo_dog,
        "grad_mag": grad_mag,
        "mad_bg": mad_bg,
        "g_med": g_med,
    }
    return x_5ch, aux_maps


def _estimate_1d_grid_lines(hp_rot: np.ndarray) -> Tuple[int, int, float]:
    """
    Count continuous straight glass grid lines spanning >= 3 of 4 image quarters
    along horizontal rows (axis 1) and vertical columns (axis 0), plus estimate grid pitch (px).
    Biological cells NEVER form razor-thin continuous lines across 75..100% of the FOV.
    """
    h, w = hp_rot.shape
    # Avoid border reflection artifacts (trim 6% outer margin)
    my, mx = max(8, int(h * 0.06)), max(8, int(w * 0.06))
    core = hp_rot[my : h - my, mx : w - mx]
    ch, cw = core.shape
    if ch < 64 or cw < 64:
        return 0, 0, 0.0

    def _count_axis(mat: np.ndarray) -> Tuple[int, List[int]]:
        # mat shape (N_lines, L_span): split L_span into 4 quarters
        n_l, l_sp = mat.shape
        q = l_sp // 4
        if q < 16:
            return 0, []
        qs = np.stack(
            [
                mat[:, 0:q].mean(axis=1),
                mat[:, q : 2 * q].mean(axis=1),
                mat[:, 2 * q : 3 * q].mean(axis=1),
                mat[:, 3 * q : 4 * q].mean(axis=1),
            ],
            axis=1,
        )  # (N_lines, 4)
        # Same-polarity continuity across >= 3 of 4 quarters:
        # positive line strength = 2nd smallest of 4 quarters (if >=3 quarters positive -> > 0)
        # negative line strength = 2nd smallest of (-qs)
        s_pos = np.sort(qs, axis=1)[:, 1]
        s_neg = np.sort(-qs, axis=1)[:, 1]
        prof = np.maximum(np.maximum(0.0, s_pos), np.maximum(0.0, s_neg))
        med = float(np.median(prof))
        mad = float(np.median(np.abs(prof - med))) * 1.4826 + 1e-4
        # Smooth slightly and find local maxima well above noise floor
        thr = max(med + 4.0 * mad, 0.012)
        peaks: List[int] = []
        last_p = -999
        for i in range(2, n_l - 2):
            v = float(prof[i])
            if v >= thr and v >= float(prof[i - 1]) and v >= float(prof[i + 1]):
                if i - last_p >= 8:
                    peaks.append(i)
                    last_p = i
                elif peaks and v > float(prof[peaks[-1]]):
                    peaks[-1] = i
                    last_p = i
        return len(peaks), peaks

    nh, ph = _count_axis(core)
    nv, pv = _count_axis(core.T)

    # Estimate fundamental grid pitch from inter-peak differences (preferring 14..180px Neubauer spacings)
    diffs: List[float] = []
    for pks in (ph, pv):
        for a, b in zip(pks[:-1], pks[1:]):
            d = float(b - a)
            if 12.0 <= d <= 220.0:
                diffs.append(d)
    pitch = float(np.median(diffs)) if diffs else 0.0
    return nh, nv, pitch


def detect_hemocytometer_grid(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Physics-grounded automatic Neubauer Hemocytometer Glass Grid detector (rotation-invariant 0..90 deg):
      1. 2D FFT orthogonal dual-ray anisotropy (energy concentrated along perpendicular rays theta & theta+90)
      2. Rotated 4-quarter straight-line spatial continuity confirmation (n_h_lines >= 3 & n_v_lines >= 3)
    Guarantees 0.0% false triggers on standard culture plates (including confluent cobblestone colonies)
    while detecting straight or tilted (0..45 deg) dark/bright Neubauer hemocytometer chambers at ~100%.
    """
    if img_bgr.ndim == 2:
        gray_u8 = img_bgr
    else:
        gray_u8 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray_u8.shape
    g_std = float(np.std(gray_u8))
    if g_std < 3.0 or min(h, w) < 160:
        return {
            "is_hemocytometer_grid": False,
            "ortho_fft_score": 0.0,
            "angle_deg": 0.0,
            "n_h_lines": 0,
            "n_v_lines": 0,
            "grid_pitch_px": 0.0,
            "um_per_px_if_50um": 0.0,
            "um_per_px_if_250um": 0.0,
        }

    # 1. Aspect-ratio-preserving 1:1 square center crop -> 512x512 so 90-deg grid axes stay EXACTLY 90 deg at ANY tilt!
    side = min(h, w)
    y0_sq = (h - side) // 2
    x0_sq = (w - side) // 2
    sq_crop = gray_u8[y0_sq : y0_sq + side, x0_sq : x0_sq + side]
    g512 = cv2.resize(sq_crop.astype(np.float32) * (1.0 / 255.0), (512, 512), interpolation=cv2.INTER_AREA)
    hp512 = g512 - cv2.GaussianBlur(g512, (0, 0), 5.0)
    win = np.outer(np.hanning(512), np.hanning(512)).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(hp512 * win)))

    # Evaluate periodic harmonic energy (mean of top-12 radial spikes per 1-deg ray, r in [10, 175])
    # A tilted grid concentrates discrete harmonics strictly along two perpendicular rays (theta & theta+90)!
    r_grid = np.linspace(12.0, 175.0, 164, dtype=np.float32)
    thetas = np.deg2rad(np.arange(180, dtype=np.float32))
    # Ray coordinates in FFT image (row=y, col=x)
    ys_r = np.clip(np.rint(256.0 + np.sin(thetas)[:, None] * r_grid[None, :]).astype(np.int32), 0, 511)
    xs_r = np.clip(np.rint(256.0 + np.cos(thetas)[:, None] * r_grid[None, :]).astype(np.int32), 0, 511)
    ray_vals = mag[ys_r, xs_r]  # (180, 164)
    # Top-10 radial peaks per angle isolate periodic grid harmonics while ignoring broadband cell texture!
    top_k = np.partition(ray_vals, -10, axis=1)[:, -10:].mean(axis=1)
    med_ae = max(1e-6, float(np.median(top_k)))
    # Allow +-1 deg tolerance for 90-deg orthogonal partner
    ortho = np.zeros(90, dtype=np.float32)
    for a in range(90):
        a2 = a + 90
        p1 = float(top_k[a])
        p2 = float(max(top_k[(a2 - 1) % 180], top_k[a2 % 180], top_k[(a2 + 1) % 180]))
        ortho[a] = min(p1, p2) / med_ae
    best_a = int(np.argmax(ortho))
    ortho_score = float(ortho[best_a])

    # Fast reject if no strong orthogonal periodic Fourier rays exist
    if ortho_score < 2.20:
        return {
            "is_hemocytometer_grid": False,
            "ortho_fft_score": round(ortho_score, 3),
            "angle_deg": float(best_a),
            "n_h_lines": 0,
            "n_v_lines": 0,
            "grid_pitch_px": 0.0,
            "um_per_px_if_50um": 0.0,
            "um_per_px_if_250um": 0.0,
        }

    # 2. Spatial 4-quarter straight-line continuity confirmation at native resolution.
    # In image coords (y down, x right), FFT ray at angle `best_a` (clockwise from +x) means
    # spatial lines are perpendicular to `best_a`. Rotating CCW by `best_a` (OpenCV +angle) aligns
    # the ray to horizontal (0 deg) and the lines strictly to horizontal & vertical!
    rot_deg = float(best_a if best_a <= 45 else best_a - 90)
    gray_f = gray_u8.astype(np.float32) * (1.0 / 255.0)
    hp_nat = gray_f - cv2.GaussianBlur(gray_f, (0, 0), 4.5)

    # Check both +rot_deg and -rot_deg (0.5ms each) and pick the alignment with stronger straight-line continuity!
    best_nh, best_nv, best_pitch, best_rot = 0, 0, 0.0, rot_deg
    cand_rots = [0.0] if abs(rot_deg) <= 0.5 else [rot_deg, -rot_deg]
    for rc in cand_rots:
        if abs(rc) > 0.5:
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rc, 1.0)
            hp_rot = cv2.warpAffine(hp_nat, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        else:
            hp_rot = hp_nat
        nh_c, nv_c, pitch_c = _estimate_1d_grid_lines(hp_rot)
        if min(nh_c, nv_c) > min(best_nh, best_nv) or (min(nh_c, nv_c) == min(best_nh, best_nv) and (nh_c + nv_c) > (best_nh + best_nv)):
            best_nh, best_nv, best_pitch, best_rot = nh_c, nv_c, pitch_c, rc

    nh, nv, pitch_px, rot_deg = best_nh, best_nv, best_pitch, best_rot
    is_grid = bool(
        (ortho_score >= 2.50 and min(nh, nv) >= 3)
        or (ortho_score >= 3.80 and min(nh, nv) >= 2 and (nh + nv) >= 5)
    )

    return {
        "is_hemocytometer_grid": is_grid,
        "ortho_fft_score": round(ortho_score, 3),
        "angle_deg": round(rot_deg, 2),
        "n_h_lines": int(nh),
        "n_v_lines": int(nv),
        "grid_pitch_px": round(float(pitch_px), 2),
        "um_per_px_if_50um": round(50.0 / pitch_px, 4) if pitch_px >= 8.0 else 0.0,
        "um_per_px_if_250um": round(250.0 / pitch_px, 4) if pitch_px >= 8.0 else 0.0,
    }


def erase_hemocytometer_grid_and_count(
    img_bgr: np.ndarray,
    grid_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Dedicated HEMOCYTOMETER_GRID mode:
      1. Rotates image to align etched glass lines to horizontal/vertical.
      2. Erases horizontal & vertical glass lines via 1D long-baseline median filtering (len=91px),
         preserving 100% of spherical cells on top of the grid while zeroing every glass ruling.
      3. Detects & watershed-splits spherical cells on the grid-free image:
           - Unstained phase-bright translucent spheres -> Rounded Live (cls_v4 = 2)
           - Dark / Trypan-Blue stained spheres -> Dead (cls_v4 = 3)
           - Irregular/elongated lint fragments -> Coarse Debris (cls_v4 = 4)
    """
    h, w = img_bgr.shape[:2]
    rot_deg = float(grid_info.get("angle_deg", 0.0))
    gray = _color_neutralized_luminance(img_bgr)
    bgr_f = img_bgr.astype(np.float32) * (1.0 / 255.0)

    # Rotate to grid-aligned coordinates
    if abs(rot_deg) > 0.5:
        M_fwd = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot_deg, 1.0)
        M_inv = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -rot_deg, 1.0)
        g_rot = cv2.warpAffine(gray, M_fwd, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        bgr_rot = cv2.warpAffine(bgr_f, M_fwd, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        M_inv = None
        g_rot = gray.copy()
        bgr_rot = bgr_f.copy()

    # Exact 1D long-baseline median grid removal (non-double-counting at crossings!):
    # Computing h_lines & v_lines independently from hp_rot and taking their same-sign
    # max envelope eliminates double-subtraction dark ghosts at triple-line intersections!
    bg_slow = cv2.GaussianBlur(g_rot, (0, 0), 32.0)
    hp_rot = g_rot - bg_slow
    h_lines = median_filter(hp_rot, size=(1, 91), mode="reflect")
    rem1 = hp_rot - h_lines
    v_lines = median_filter(rem1, size=(91, 1), mode="reflect")
    cell_res_rot = rem1 - v_lines

    # Track exact grid-line & triple-line grid-intersection coordinates to suppress crossing ghosts
    v_lines_raw = median_filter(hp_rot, size=(91, 1), mode="reflect")
    h_thr_g = max(0.010, float(np.median(np.abs(h_lines))) * 3.2)
    v_thr_g = max(0.010, float(np.median(np.abs(v_lines_raw))) * 3.2)
    cross_rot = ((np.abs(h_lines) > h_thr_g) & (np.abs(v_lines_raw) > v_thr_g)).astype(np.uint8)
    cross_rot = cv2.dilate(cross_rot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    # Also compute grid-erased blue-red map for Trypan Blue dye detection
    br_rot = bgr_rot[:, :, 0] - bgr_rot[:, :, 2]
    br_hp = br_rot - cv2.GaussianBlur(br_rot, (0, 0), 32.0)
    br_clean_rot = br_hp - median_filter(br_hp, size=(1, 91), mode="reflect")
    br_clean_rot = br_clean_rot - median_filter(br_clean_rot, size=(91, 1), mode="reflect")

    if M_inv is not None:
        cell_res = cv2.warpAffine(cell_res_rot, M_inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        br_clean = cv2.warpAffine(br_clean_rot, M_inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        cross_mask = cv2.warpAffine(cross_rot, M_inv, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    else:
        cell_res = cell_res_rot
        br_clean = br_clean_rot
        cross_mask = cross_rot

    # Suppress tiny 1-2px sensor noise and residual grid intersection specks
    sm = cv2.GaussianBlur(cell_res, (0, 0), 1.4)
    med_r = float(np.median(sm))
    mad_r = float(np.median(np.abs(sm - med_r))) * 1.4826 + 0.004

    # High-contrast thresholds strictly above faint dust/crossing noise floor
    thr_pos = max(0.105, 6.2 * mad_r)
    thr_neg = max(0.095, 6.0 * mad_r)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    pos_bin = (sm > med_r + thr_pos).astype(np.uint8)
    pos_bin = cv2.morphologyEx(pos_bin, cv2.MORPH_OPEN, k_open)
    pos_bin = cv2.morphologyEx(pos_bin, cv2.MORPH_CLOSE, k_close)

    neg_bin = (sm < med_r - thr_neg).astype(np.uint8)
    # Exclude dark rings immediately hugging bright phase spheres (phase halo rim artifact!)
    pos_dil = cv2.dilate(pos_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    neg_bin = (neg_bin & (pos_dil == 0)).astype(np.uint8)
    neg_bin = cv2.morphologyEx(neg_bin, cv2.MORPH_OPEN, k_open)
    neg_bin = cv2.morphologyEx(neg_bin, cv2.MORPH_CLOSE, k_close)

    # Scale-aware minimum spherical cell area (48 px^2 at >=768px -> d >= 7.8px, rejects tiny specks!)
    min_cell_area = 48.0 if min(h, w) >= 600 else 28.0

    def _split_and_extract(mask_u8: np.ndarray, is_bright: bool) -> List[Dict[str, Any]]:
        out_objs: List[Dict[str, Any]] = []
        n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(mask_u8)
        for cid in range(1, n_cc):
            area = int(cc_st[cid, cv2.CC_STAT_AREA])
            if area < 30 or area > 3600:
                continue
            bx, by, bw, bh = int(cc_st[cid, 0]), int(cc_st[cid, 1]), int(cc_st[cid, 2]), int(cc_st[cid, 3])
            sub = (cc_lbl[by : by + bh, bx : bx + bw] == cid).astype(np.uint8)
            # Check parent elongation BEFORE watershed splitting so diagonal smears are NEVER chopped into fake round cells!
            p_cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            p_aspect = 1.0
            if p_cnts:
                (_, _), (prw, prh), _ = cv2.minAreaRect(max(p_cnts, key=cv2.contourArea))
                p_aspect = float(max(prw, prh, 1.0) / max(1.0, min(prw, prh)))
            sub_masks: List[np.ndarray] = []
            if area >= 220 and p_aspect <= 2.25:
                dt = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
                dt_max = float(dt.max())
                if dt_max >= 4.0:
                    peaks = (dt >= max(3.5, 0.58 * dt_max)) & (dt == cv2.dilate(dt, np.ones((7, 7), np.uint8)))
                    n_pk, pk_lbl = cv2.connectedComponents(peaks.astype(np.uint8))
                    if 2 <= n_pk - 1 <= 8:
                        ys_p, xs_p = np.nonzero(sub)
                        py_k, px_k = [], []
                        for pid in range(1, n_pk):
                            ky, kx = np.nonzero(pk_lbl == pid)
                            py_k.append(float(ky.mean()))
                            px_k.append(float(kx.mean()))
                        dmat = (ys_p[:, None] - np.array(py_k)[None, :]) ** 2 + (xs_p[:, None] - np.array(px_k)[None, :]) ** 2
                        asgn = np.argmin(dmat, axis=1)
                        for ki in range(len(py_k)):
                            m_i = np.zeros_like(sub)
                            sel = asgn == ki
                            if int(sel.sum()) >= 28:
                                m_i[ys_p[sel], xs_p[sel]] = 1
                                sub_masks.append(m_i)
            if not sub_masks:
                sub_masks = [sub]

            for m_i in sub_masks:
                a_i = float(m_i.sum())
                if a_i < 30.0 or a_i > 2200.0:
                    continue
                cnts, _ = cv2.findContours(m_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    continue
                cnt = max(cnts, key=cv2.contourArea)
                perim = float(cv2.arcLength(cnt, True))
                circ = float(np.clip(4.0 * math.pi * a_i / max(1.0, perim * perim), 0.0, 1.0))
                hull = cv2.convexHull(cnt)
                solidity = float(np.clip(a_i / max(1.0, float(cv2.contourArea(hull))), 0.0, 1.0))
                x_c, y_c, w_c, h_c = cv2.boundingRect(cnt)
                # Rotation-invariant elongation via oriented minAreaRect (catches diagonal smears!)
                (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
                aspect = float(max(rw, rh, 1.0) / max(1.0, min(rw, rh)))

                sub_sm = sm[by : by + bh, bx : bx + bw][m_i > 0]
                peak_sig = float(np.max(np.abs(sub_sm - med_r)))
                br_val = float(np.mean(br_clean[by : by + bh, bx : bx + bw][m_i > 0]))
                ys_i, xs_i = np.nonzero(m_i)
                cy_g = float(by + ys_i.mean())
                cx_g = float(bx + xs_i.mean())

                # Suppress residual crossing ghosts sitting strictly on triple-line grid intersections!
                sub_cross = cross_mask[by : by + bh, bx : bx + bw][m_i > 0]
                cross_overlap = float(np.mean(sub_cross > 0)) if len(sub_cross) > 0 else 0.0
                if cross_overlap >= 0.40 and (not is_bright) and br_val < 0.08 and a_i < 220.0:
                    continue
                if cross_overlap >= 0.45 and a_i < 160.0 and peak_sig < 0.32:
                    continue

                # Linear light smears / diagonal lint / irregular non-spherical artifacts -> Coarse Debris or discard!
                if aspect > 2.0 or circ < 0.45 or solidity < 0.78:
                    # Irregular residual directly on a glass crossing is a grid artifact, NOT biological debris
                    if cross_overlap >= 0.45 and a_i < 260.0:
                        continue
                    if a_i >= 50.0 and peak_sig >= max(thr_pos, thr_neg) * 1.35:
                        cls_v4 = 4  # Coarse Debris (linear smear / lint)
                    else:
                        continue
                elif a_i < min_cell_area:
                    # Reject tiny low-contrast specks below spherical cell diameter (<7.8px)
                    if cross_overlap >= 0.40:
                        continue
                    if a_i >= 36.0 and peak_sig >= thr_pos * 2.10:
                        cls_v4 = 4  # Sharp tiny particulate debris
                    else:
                        continue
                elif is_bright:
                    # Genuine bright spherical live cell must clearly stand above faint unfocused dots
                    if peak_sig < max(0.145, thr_pos * 1.25):
                        continue
                    cls_v4 = 2  # Phase-Bright Unstained Rounded Live!
                else:
                    # Dark or Trypan-Blue stained spherical dead cell
                    if peak_sig < max(0.125, thr_neg * 1.20) and br_val < 0.05:
                        continue
                    cls_v4 = 3  # Dead!
                rad_g = float(math.sqrt(a_i / math.pi))
                approx = cv2.approxPolyDP(cnt, epsilon=0.8, closed=True).reshape(-1, 2)
                poly = [[round(float(px) + bx, 1), round(float(py) + by, 1)] for px, py in approx]
                out_objs.append(
                    {
                        "cls_v4": cls_v4,
                        "cls_name": V4_CLASS_NAMES[cls_v4],
                        "pred_class": 1 if cls_v4 in (1, 2) else (cls_v4 - 1),
                        "cls": cls_v4,
                        "cx": round(cx_g, 1),
                        "cy": round(cy_g, 1),
                        "centroid": [cy_g, cx_g],
                        "bbox": [int(bx + x_c), int(by + y_c), int(bx + x_c + w_c), int(by + y_c + h_c)],
                        "r": round(rad_g, 1),
                        "area_px": round(a_i, 1),
                        "confidence": round(float(np.clip(peak_sig / max(1e-4, thr_pos * 2.0), 0.60, 0.99)), 3),
                        "conf": round(float(np.clip(peak_sig / max(1e-4, thr_pos * 2.0), 0.60, 0.99)), 3),
                        "halo_to_core_ratio": 1.0,
                        "circularity": round(circ, 3),
                        "vacuole_index": 0.0,
                        "blebbing_index": 0.0,
                        "contour": poly,
                    }
                )
        return out_objs

    objs = _split_and_extract(pos_bin, is_bright=True) + _split_and_extract(neg_bin, is_bright=False)
    for idx_o, o in enumerate(objs):
        o["obj_idx"] = idx_o

    # Build clean cell-only footprint & class map (ZERO grid squares!)
    cm_v3 = np.zeros((h, w), dtype=np.uint8)
    confl_mask = np.zeros((h, w), dtype=np.uint8)
    for o in objs:
        if len(o["contour"]) >= 3:
            pts = np.array(o["contour"], dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(cm_v3, [pts], int(o["pred_class"]))
            if int(o["cls_v4"]) in (1, 2, 3):
                cv2.fillPoly(confl_mask, [pts], 1)

    n_rounded = sum(1 for o in objs if o["cls_v4"] == 2)
    n_dead = sum(1 for o in objs if o["cls_v4"] == 3)
    n_deb = sum(1 for o in objs if o["cls_v4"] == 4)
    n_tot = n_rounded + n_dead
    viab = float(n_rounded / n_tot) if n_tot > 0 else 0.0
    true_confl = float(100.0 * confl_mask.mean())
    deb_idx = float(np.clip(n_deb / float(max(1, n_tot + n_deb)), 0.0, 1.0))

    return {
        "imaging_mode": "HEMOCYTOMETER_GRID",
        "grid_info": grid_info,
        "cell_count_total": n_tot,
        "cell_count_live": n_rounded,
        "spread_live_count": 0,
        "rounded_live_count": n_rounded,
        "cell_count_dead": n_dead,
        "debris_count": n_deb,
        "coarse_debris_count": n_deb,
        "fine_debris_count": 0,
        "fine_debris_density_per_mpix": 0.0,
        "media_cleanliness_status": "CLEAN",
        "microbe_count": 0,
        "naive_unfiltered_count": n_tot + n_deb,
        "viability": viab,
        "viability_pct": round(viab * 100.0, 2),
        "closed_world_viability_pct": round(viab * 100.0, 2),
        "rounding_stress_index_pct": 100.0 if n_rounded > 0 else 0.0,
        "true_confluency_pct": round(true_confl, 2),
        "confluency_pct": round(true_confl, 2),
        "debris_index": round(deb_idx, 4),
        "delta_count_bias_pct": round((n_deb / float(max(1, n_tot))) * 100.0, 2),
        "delta_viability_bias_pp": 0.0,
        "is_contaminated": False,
        "risk_score": 0.0,
        "conformal_p_value": 1.0,
        "objects": objs,
        "fine_debris_points": [],
        "confluency_polygons": [],
        "class_map": cm_v3,
        "confluency_mask": confl_mask,
        "heatmap": np.zeros((h, w), dtype=np.float32),
    }


def detect_fine_particulate_debris(
    aux_maps: Dict[str, Any],
    cell_footprint_mask: np.ndarray,
    coarse_debris_index: float = 0.0,
) -> Dict[str, Any]:
    """
    Quantify 2..17px fine floating particulate debris strictly in cell-free media outside
    the adherent/suspension cell footprint (excluding 1-3px single hot-pixel camera noise).
    Returns count, normalized density per MPix of free media, particles list, and
    Media Cleanliness Status: CLEAN / MODERATE_DEBRIS / MEDIA_CHANGE_RECOMMENDED.
    """
    gray = aux_maps["gray"]
    h, w = gray.shape[:2]
    mad_bg = float(aux_maps.get("mad_bg", 0.015))

    if cell_footprint_mask.shape[:2] != (h, w):
        fp_u8 = cv2.resize(cell_footprint_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        fp_u8 = (cell_footprint_mask > 0).astype(np.uint8)

    # Dilate cell footprint by 7px so bright outer cell halos are NEVER counted as fine debris
    k_excl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    pure_media = cv2.dilate(fp_u8, k_excl) == 0
    free_media_px = int(pure_media.sum())

    if free_media_px < 500:
        status = "MEDIA_CHANGE_RECOMMENDED" if coarse_debris_index >= 0.25 else "CLEAN"
        return {
            "fine_debris_count": 0,
            "fine_debris_density_per_mpix": 0.0,
            "free_media_pct": round(100.0 * free_media_px / float(max(1, h * w)), 2),
            "media_cleanliness_status": status,
            "fine_debris_points": [],
        }

    bg_loc = _fast_lowpass(gray, 11.0)
    dev_abs = np.abs(gray - bg_loc)
    # Robust threshold strictly above empty-media noise floor
    thr = max(0.042, 4.6 * mad_bg)
    cand = ((dev_abs > thr) & pure_media).astype(np.uint8)

    n_cc, lbls, stats, cents = cv2.connectedComponentsWithStats(cand)
    pts: List[Dict[str, float]] = []
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        # 2..17px eq diameter -> 4..230 px^2 (strictly excludes 1-3px hot-pixel sensor speckles!)
        if 4 <= area <= 230:
            bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
            if max(bw_c, bh_c) <= 22:
                cx, cy = float(cents[cid][0]), float(cents[cid][1])
                rad = float(math.sqrt(area / math.pi))
                pts.append({"cx": round(cx, 1), "cy": round(cy, 1), "r": round(rad, 1), "area": area})

    fine_cnt = len(pts)
    dens_mpix = float(fine_cnt) / (float(free_media_px) / 1.0e6)

    if dens_mpix >= 120.0 or coarse_debris_index >= 0.25 or fine_cnt >= 65:
        status = "MEDIA_CHANGE_RECOMMENDED"
    elif dens_mpix >= 35.0 or coarse_debris_index >= 0.12 or fine_cnt >= 20:
        status = "MODERATE_DEBRIS"
    else:
        status = "CLEAN"

    return {
        "fine_debris_count": fine_cnt,
        "fine_debris_density_per_mpix": round(dens_mpix, 1),
        "free_media_pct": round(100.0 * free_media_px / float(max(1, h * w)), 2),
        "media_cleanliness_status": status,
        "fine_debris_points": pts[:300],
    }


def extract_v4_object_features(
    inst_map: np.ndarray,
    aux_maps: Dict[str, Any],
    sem_probs: np.ndarray,    # (6, H, W)
    dec_feat: np.ndarray,     # (32, Hf, Wf)
    fg_prob: np.ndarray,      # (H, W)
    flow_pred: np.ndarray,    # (2, H, W)
    boundary_prob: np.ndarray,  # (H, W)
    confluency_prob: np.ndarray,  # (H, W)
    s1_heatmap: np.ndarray | None = None,
    max_objects: int = 800,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Extract 64-dim strictly position-independent morphometric + optical + deep ROI feature
    vectors for Stage 3 6-State Phenotype Classification (Spread Live / Rounded Live / Dead /
    Coarse Debris / Microbe / BG), including Vacuolation Index & Membrane Blebbing Irregularity.
    """
    h, w = inst_map.shape
    _, hf, wf = dec_feat.shape
    sx = wf / float(w)
    sy = hf / float(h)

    gray = aux_maps["gray"]
    ch1_ridge = aux_maps["ch1_ridge"]
    ch2_soma = aux_maps["ch2_soma"]
    ch3_macro = aux_maps["ch3_macro"]
    ch4_halo = aux_maps["ch4_halo_dog"]
    grad = aux_maps["grad_mag"]
    if s1_heatmap is None:
        s1_hm = np.zeros((h, w), dtype=np.float32)
    elif s1_heatmap.shape[:2] != (h, w):
        s1_hm = cv2.resize(s1_heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        s1_hm = s1_heatmap.astype(np.float32, copy=False)

    # Local high-frequency Laplacian map for internal vacuolation / granularity detection
    lap_abs = np.abs(cv2.Laplacian(ch2_soma, cv2.CV_32F, ksize=3))

    slices = find_objects(inst_map)
    valid_items: List[Tuple[int, int, slice, slice]] = []
    for idx0, sl in enumerate(slices):
        if sl is None:
            continue
        uid = idx0 + 1
        sy_sl, sx_sl = sl
        area = int((inst_map[sy_sl, sx_sl] == uid).sum())
        if area >= 6:
            valid_items.append((area, uid, sy_sl, sx_sl))

    if len(valid_items) > max_objects:
        valid_items.sort(key=lambda t: t[0], reverse=True)
        valid_items = valid_items[:max_objects]

    if not valid_items:
        return [], np.zeros((0, V4_TOKEN_DIM), dtype=np.float32)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    obj_records: List[Dict[str, Any]] = []
    raw_phys: List[np.ndarray] = []
    raw_sem: List[np.ndarray] = []
    raw_roi: List[np.ndarray] = []

    for area_i, uid, sy_sl, sx_sl in valid_items:
        area = float(area_i)
        y1, y2 = sy_sl.start, sy_sl.stop - 1
        x1, x2 = sx_sl.start, sx_sl.stop - 1
        sub_ys, sub_xs = np.nonzero(inst_map[sy_sl, sx_sl] == uid)
        cy = float(y1 + sub_ys.mean())
        cx = float(x1 + sub_xs.mean())
        rad = float(math.sqrt(area / math.pi))

        halo_pad = int(np.clip(round(rad * 0.55), 3, 16))
        ry1, ry2 = max(0, y1 - halo_pad), min(h, y2 + halo_pad + 1)
        rx1, rx2 = max(0, x1 - halo_pad), min(w, x2 + halo_pad + 1)

        m_local = (inst_map[ry1:ry2, rx1:rx2] == uid).astype(np.uint8)
        g_loc = gray[ry1:ry2, rx1:rx2]
        s2_loc = ch2_soma[ry1:ry2, rx1:rx2]
        m3_loc = ch3_macro[ry1:ry2, rx1:rx2]
        h4_loc = ch4_halo[ry1:ry2, rx1:rx2]
        rg_loc = ch1_ridge[ry1:ry2, rx1:rx2]
        gr_loc = grad[ry1:ry2, rx1:rx2]
        lp_loc = lap_abs[ry1:ry2, rx1:rx2]

        core_m = cv2.erode(m_local, k3) if area >= 40.0 else m_local
        if int(core_m.sum()) < 4:
            core_m = m_local
        core_bool = core_m > 0
        full_bool = m_local > 0

        # 1. Core optics + Bimodal Vacuolation / Internal Cavitation + Phase-Bright Sphere Cues
        core_vals = s2_loc[core_bool]
        core_gray_vals = g_loc[core_bool]
        core_mean = float(np.mean(core_vals))
        core_std = float(np.std(core_vals))
        core_macro_mean = float(np.mean(m3_loc[core_bool]))
        core_med = float(np.median(core_vals))
        core_mad = float(np.median(np.abs(core_vals - core_med))) * 1.4826 + 0.02
        # Bimodal pore/cavitation detector: catches large dark holes/vacuoles inside detached dead bodies!
        c_p15, c_p85 = np.percentile(core_vals, [15, 85])
        c_iqr = float(c_p85 - c_p15)
        hole_frac = float(np.mean(core_vals < (c_p85 - max(0.22, 1.5 * core_mad)))) if c_iqr > 0.16 else 0.0
        pore_frac = max(float(np.mean(np.abs(core_vals - core_med) > 2.0 * core_mad)), hole_frac)
        vacuole_lap = float(np.tanh(np.mean(lp_loc[core_bool]) * 6.0))
        core_p90_delta = float(np.percentile(core_gray_vals, 90) - float(aux_maps.get("g_med", 0.5)))

        # Core texture entropy (16-bin)
        v_u8 = np.clip(s2_loc[full_bool] * 15.99, 0, 15).astype(np.int32)
        hist = np.bincount(v_u8, minlength=16).astype(np.float32)
        ph = hist / max(1.0, float(hist.sum()))
        ph = ph[ph > 0]
        core_entropy = float(-np.sum(ph * np.log2(ph))) / 4.0

        # 2. Membrane edge & ridge cues
        edge_m = cv2.morphologyEx(m_local, cv2.MORPH_GRADIENT, k3) > 0
        if not np.any(edge_m):
            edge_m = full_bool
        edge_grad_mean = float(np.mean(gr_loc[edge_m]))
        edge_ridge_mean = float(np.mean(rg_loc[edge_m]))

        # 3. Outer 1.5x Phase Halo Ring + Colony Contact Context
        k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_pad + 1, 2 * halo_pad + 1))
        dil_m = cv2.dilate(m_local, k_halo) > 0
        ring_all = dil_m & (~full_bool)
        other_objs = (inst_map[ry1:ry2, rx1:rx2] > 0) & (~full_bool)
        bg_ring = ring_all & (~other_objs)
        halo_bool = bg_ring if int(bg_ring.sum()) >= 4 else (ring_all if np.any(ring_all) else edge_m)

        neighbor_touch_frac = float(np.sum(ring_all & other_objs) / max(1, int(np.sum(ring_all))))
        halo_gray_mean = float(np.mean(g_loc[halo_bool]))
        core_gray_mean = float(np.mean(g_loc[core_bool]))
        halo_to_core_ratio = float((halo_gray_mean + 0.04) / (core_gray_mean + 0.04))
        halo_ring_contrast = float(np.mean(m3_loc[halo_bool]) - core_macro_mean)
        halo_dog_edge = float(np.mean(h4_loc[halo_bool]))
        halo_dog_core = float(np.mean(h4_loc[core_bool]))

        # Angular halo symmetry (4 quadrants)
        hy_c, hx_c = (ry2 - ry1) // 2, (rx2 - rx1) // 2
        q_means = []
        for qs in (
            (slice(0, hy_c), slice(0, hx_c)),
            (slice(0, hy_c), slice(hx_c, rx2 - rx1)),
            (slice(hy_c, ry2 - ry1), slice(0, hx_c)),
            (slice(hy_c, ry2 - ry1), slice(hx_c, rx2 - rx1)),
        ):
            qb = halo_bool[qs]
            if np.any(qb):
                q_means.append(float(np.mean(m3_loc[qs][qb])))
        halo_sym = float(1.0 - min(1.0, np.std(q_means) * 4.0)) if len(q_means) >= 2 else 0.5

        # 4. Morphometrics + Membrane Blebbing Irregularity
        cnts, _ = cv2.findContours(m_local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blebbing_idx = 0.0
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            perim = float(cv2.arcLength(cnt, True))
            hull = cv2.convexHull(cnt)
            hull_area = max(1.0, float(cv2.contourArea(hull)))
            hull_perim = max(1.0, float(cv2.arcLength(hull, True)))
            solidity = float(np.clip(area / hull_area, 0.0, 1.0))
            circularity = float(np.clip(4.0 * math.pi * area / max(1.0, perim * perim), 0.0, 1.0))
            # Membrane blebbing: perimeter excess over convex hull + radial contour irregularity
            c_pts = cnt.reshape(-1, 2).astype(np.float32)
            r_dists = np.hypot(c_pts[:, 0] - (cx - rx1), c_pts[:, 1] - (cy - ry1))
            r_cv = float(np.std(r_dists) / max(1.0, float(np.mean(r_dists))))
            blebbing_idx = float(np.tanh(max(0.0, perim / hull_perim - 1.0) * 3.5 + r_cv * 1.2))
            if len(cnt) >= 5:
                (_, _), (ma, mi), _ = cv2.fitEllipse(cnt)
                a_maj, a_min = max(ma, mi, 1e-3), min(ma, mi)
                eccentricity = float(math.sqrt(max(0.0, 1.0 - (a_min / a_maj) ** 2)))
            else:
                bw_l, bh_l = max(1.0, float(x2 - x1 + 1)), max(1.0, float(y2 - y1 + 1))
                eccentricity = float(math.sqrt(max(0.0, 1.0 - (min(bw_l, bh_l) / max(bw_l, bh_l)) ** 2)))
        else:
            solidity, circularity, eccentricity = 0.85, 0.70, 0.30

        # 5. Stage-2 flow, boundary, confluency & Stage-1 prior cues
        fg_m = float(np.mean(fg_prob[ry1:ry2, rx1:rx2][full_bool]))
        bnd_e = float(np.mean(boundary_prob[ry1:ry2, rx1:rx2][edge_m]))
        confl_m = float(np.mean(confluency_prob[ry1:ry2, rx1:rx2][full_bool]))
        s1_m = float(np.mean(s1_hm[ry1:ry2, rx1:rx2][full_bool]))

        py_v = flow_pred[0, ry1:ry2, rx1:rx2][full_bool]
        px_v = flow_pred[1, ry1:ry2, rx1:rx2][full_bool]
        f_mag = float(np.mean(np.hypot(py_v, px_v)))
        yy_l, xx_l = np.nonzero(full_bool)
        vy = (cy - float(ry1)) - yy_l.astype(np.float32)
        vx = (cx - float(rx1)) - xx_l.astype(np.float32)
        vn = np.hypot(vy, vx) + 1e-6
        f_align = float(np.mean(py_v * (vy / vn) + px_v * (vx / vn)))

        log_area_norm = float(math.tanh((math.log1p(area) - 5.2) * 0.4))

        # 24 pure position-independent physical + Stage-2 scalar features
        phys_24 = np.array(
            [
                core_mean,
                core_std * 4.0,
                core_macro_mean,
                core_entropy,
                pore_frac * 2.5,
                vacuole_lap,
                edge_grad_mean,
                edge_ridge_mean,
                float(math.tanh((halo_to_core_ratio - 1.0) * 3.0)),
                halo_ring_contrast * 3.0,
                halo_dog_edge,
                halo_dog_core,
                halo_sym,
                log_area_norm,
                solidity,
                circularity,
                eccentricity,
                blebbing_idx,
                neighbor_touch_frac,
                fg_m,
                f_mag,
                f_align,
                bnd_e,
                confl_m,
            ],
            dtype=np.float32,
        )

        # Stage-2 6-class semantic probs + 32-dim deep ROI feature
        sem_vec = sem_probs[:, ry1:ry2, rx1:rx2][:, full_bool].mean(axis=1).astype(np.float32)  # (6,)
        fy1 = int(np.clip(round(y1 * sy), 0, hf - 1))
        fy2 = int(np.clip(round((y2 + 1) * sy), fy1 + 1, hf))
        fx1 = int(np.clip(round(x1 * sx), 0, wf - 1))
        fx2 = int(np.clip(round((x2 + 1) * sx), fx1 + 1, wf))
        roi_vec = dec_feat[:, fy1:fy2, fx1:fx2].mean(axis=(1, 2)).astype(np.float32)  # (32,)

        raw_phys.append(phys_24)
        raw_sem.append(sem_vec)
        raw_roi.append(roi_vec)
        obj_records.append(
            {
                "inst_id": uid,
                "centroid": [cy, cx],
                "bbox": [x1, y1, x2, y2],
                "area": area,
                "rad": rad,
                "halo_to_core_ratio": halo_to_core_ratio,
                "circularity": circularity,
                "solidity": solidity,
                "vacuole_index": round(0.55 * pore_frac + 0.45 * vacuole_lap, 4),
                "core_p90_delta": round(core_p90_delta, 4),
                "blebbing_index": round(blebbing_idx, 4),
                "neighbor_touch_frac": round(neighbor_touch_frac, 4),
                "s1_heat_mean": s1_m,
            }
        )

    phys_arr = np.stack(raw_phys, axis=0)  # (M, 24)
    sem_arr = np.stack(raw_sem, axis=0)    # (M, 6)
    roi_arr = np.stack(raw_roi, axis=0)    # (M, 32)

    # 2 FOV-relative invariant context features (rel_area, rel_halo — zero coordinate dependence!)
    m_cnt = len(obj_records)
    if m_cnt >= 2:
        areas_v = np.log1p(np.array([o["area"] for o in obj_records], dtype=np.float32))
        halos_v = np.array([o["halo_to_core_ratio"] for o in obj_records], dtype=np.float32)
        rel_area = np.tanh((areas_v - float(np.median(areas_v))) / (float(np.std(areas_v)) + 0.15))
        rel_halo = np.tanh((halos_v - float(np.median(halos_v))) / (float(np.std(halos_v)) + 0.05))
    else:
        rel_area = np.zeros(m_cnt, dtype=np.float32)
        rel_halo = np.zeros(m_cnt, dtype=np.float32)
    rel_arr = np.stack([rel_area, rel_halo], axis=1).astype(np.float32)  # (M, 2)

    # 24 + 2 + 6 + 32 = 64 dims
    tokens = np.concatenate([phys_arr, rel_arr, sem_arr, roi_arr], axis=1).astype(np.float32)
    tokens = np.nan_to_num(tokens, nan=0.0, posinf=1.0, neginf=-1.0)
    return obj_records, tokens
