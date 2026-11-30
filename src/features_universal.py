"""
Universal Brand/Modality/Magnification-Invariant Optical Feature Extractor (v2.0).

Key capabilities:
  - Local Transmittance Normalization (LTN): unifies Brightfield, Phase-Contrast, DIC,
    and Darkfield across arbitrary microscope brands & lamp exposures.
  - Auto-Cell-Ruler Scale Spectrum: measures native-pixel multi-scale LoG blob energy &
    characteristic cell diameter (without resizing distortion) for "auto" magnification estimation.
  - Seamless 1-frame static & N-frame (6-frame) burst support:
      * len(frames) == 1 -> Route B strictly zeroed, has_motion = 0.0
      * len(frames) >= 2 -> Sub-pixel illumination-flattened phaseCorrelate stage alignment
                            + Brownian motion residuals, has_motion = 1.0
  - Both single-patch (<=512px) and native-pixel tiled (>512px) extraction.
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


WORK_SIZE = 256
MAG_NAMES = ["4x", "10x", "20x", "40x"]
MAG_TO_IDX = {m: i for i, m in enumerate(MAG_NAMES)}


def _fast_lowpass(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast large-sigma Gaussian lowpass via 4x downscale-blur-upscale (<1 ms)."""
    h, w = img.shape[:2]
    if sigma < 4.0 or min(h, w) < 64:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    sw, sh = max(16, w // 4), max(16, h // 4)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), sigma * 0.25)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def _trimmed_mean(stack: np.ndarray) -> np.ndarray:
    """Outlier-rejecting static temporal average (drops min & max across T>=4 frames)."""
    t_len = stack.shape[0]
    if t_len == 1:
        return stack[0].astype(np.float32, copy=False)
    if t_len >= 4:
        s = stack.sum(axis=0) - stack.min(axis=0) - stack.max(axis=0)
        return (s * (1.0 / float(t_len - 2))).astype(np.float32)
    return np.median(stack, axis=0).astype(np.float32)


def _resize_peak_preserving(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Downscale unsigned maps while preserving 1-2px micro-peaks."""
    h, w = arr.shape[:2]
    tw, th = size
    if h == th and w == tw:
        return arr.astype(np.float32, copy=False)
    if h > th or w > tw:
        scale = max(h / float(th), w / float(tw))
        k = max(3, int(round(scale)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated = cv2.dilate(arr, kernel)
        peak_down = cv2.resize(dilated, (tw, th), interpolation=cv2.INTER_AREA)
        area_down = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
        return (0.6 * peak_down + 0.4 * area_down).astype(np.float32)
    return cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _resize_signed_peak_preserving(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Downscale signed maps while preserving strong positive/negative ridges and dipoles."""
    h, w = arr.shape[:2]
    tw, th = size
    if h == th and w == tw:
        return arr.astype(np.float32, copy=False)
    if h > th or w > tw:
        pos = np.maximum(arr, 0.0)
        neg = np.maximum(-arr, 0.0)
        pos_d = _resize_peak_preserving(pos, size)
        neg_d = _resize_peak_preserving(neg, size)
        area = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
        return (0.5 * (pos_d - neg_d) + 0.5 * area).astype(np.float32)
    return cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def compute_local_transmittance(gray_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Brand/Modality-Invariant Local Transmittance Normalization (LTN).
    Unifies Brightfield, Phase-Contrast, DIC, and Darkfield illumination.

    Returns:
        ltn_ratio: float32 in [0, 1], centered at 0.5 (true local optical transmittance)
        ltn_z:     float32 in [0, 1], centered at 0.5 (robust MAD contrast-standardized)
    """
    h, w = gray_f.shape
    bg_sigma = max(13.0, min(h, w) * 0.075)
    local_illum = _fast_lowpass(gray_f, bg_sigma)

    # Physical transmittance T = I / I_0 (with epsilon floor for darkfield stability)
    trans = (gray_f + 0.05) / (local_illum + 0.05)
    ltn_ratio = np.clip(0.5 + 1.15 * (trans - 1.0), 0.0, 1.0).astype(np.float32)

    # Robust contrast standardization via MAD (makes low-contrast DIC match high-contrast phase)
    dev = trans - float(np.median(trans))
    mad = float(np.median(np.abs(dev))) * 1.4826
    z = dev / (mad + 0.025)
    ltn_z = (0.5 + 0.5 * np.tanh(z * 0.42)).astype(np.float32)
    return ltn_ratio, ltn_z


def compute_auto_cell_ruler(gray_native: np.ndarray) -> np.ndarray:
    """
    Auto-Cell-Ruler: Native-pixel multi-scale blob/texture scale descriptor (8-dim float32).
    Operates strictly on native (unresized) pixels (center crop up to 512x512 for speed)
    so physical pixel diameters remain faithful for estimating 4x/10x/20x/40x magnification.

    Returns 8-dim vector:
      [0..5]: normalized scale-space LoG energy at sigmas [1.0, 2.2, 4.5, 9.0, 17.0, 30.0] px
      [6]:    normalized median dominant blob diameter log2(d_px / 16) squashed via tanh
      [7]:    normalized high-to-low frequency power ratio
    """
    h, w = gray_native.shape[:2]
    # Center native crop up to 384x384 (preserves exact native um/px scale!)
    cs = min(384, h, w)
    y0 = (h - cs) // 2
    x0 = (w - cs) // 2
    crop = gray_native[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32)
    if crop.max() > 1.5:
        crop = crop * (1.0 / 255.0)

    _, ltn_z = compute_local_transmittance(crop)
    centered = (ltn_z - 0.5) * 2.0  # in [-1, 1]

    sigmas = (1.0, 2.2, 4.5, 9.0, 17.0, 30.0)
    energies = np.zeros(len(sigmas), dtype=np.float32)
    prev_b = cv2.GaussianBlur(centered, (0, 0), 0.7)
    for i, sig in enumerate(sigmas):
        cur_b = _fast_lowpass(centered, sig) if sig >= 8.0 else cv2.GaussianBlur(centered, (0, 0), sig)
        dog = prev_b - cur_b
        # Scale-normalized energy (Lindeberg scale-space normalization)
        energies[i] = float(np.sqrt(np.mean(dog * dog) + 1e-8))
        prev_b = cur_b

    e_sum = float(np.sum(energies)) + 1e-6
    norm_e = energies / e_sum

    # Estimate dominant characteristic diameter (weighted geometric mean of scale sigmas * 2.8)
    log_sig = np.log2(np.array(sigmas, dtype=np.float32) * 2.8)
    dom_log_d = float(np.sum(norm_e * log_sig))
    # Normalize around 16px (log2(16) = 4.0)
    d_feat = float(np.tanh((dom_log_d - 4.0) * 0.5))

    hi_lo = float(np.tanh(((energies[0] + energies[1]) / (energies[3] + energies[4] + 1e-5) - 1.0) * 0.5))
    return np.concatenate([norm_e, np.array([d_feat, hi_lo], dtype=np.float32)]).astype(np.float32)


def _align_frames_universal(
    frames: List[np.ndarray],
    max_proc_dim: Optional[int] = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Align 1 or T>=2 frames via illumination-flattened sub-pixel phaseCorrelate.
    Returns: aligned_bgr (T, H, W, 3), aligned_gray (T, H, W), valid_mask (H, W).
    """
    t_len = len(frames)
    h, w = frames[0].shape[:2]

    proc_h, proc_w = h, w
    if max_proc_dim is not None and max(h, w) > max_proc_dim:
        scale = float(max_proc_dim) / float(max(h, w))
        proc_h = max(64, int(round(h * scale)))
        proc_w = max(64, int(round(w * scale)))

    bgr_list = []
    gray_list = []
    for f in frames:
        if f.shape[0] != proc_h or f.shape[1] != proc_w:
            f = cv2.resize(f, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        if f.ndim == 2:
            f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        bgr_f = f.astype(np.float32) * (1.0 / 255.0)
        gray_f = cv2.cvtColor(bgr_f, cv2.COLOR_BGR2GRAY)
        bgr_list.append(bgr_f)
        gray_list.append(gray_f)

    if t_len == 1:
        return (
            bgr_list[0][None, ...],
            gray_list[0][None, ...],
            np.ones((proc_h, proc_w), dtype=np.float32),
        )

    # Fast proxy registration when native resolution is large (>384)
    reg_scale = min(1.0, 384.0 / float(max(proc_h, proc_w)))
    reg_w = max(64, int(round(proc_w * reg_scale)))
    reg_h = max(64, int(round(proc_h * reg_scale)))
    bg_sigma = max(7.0, min(reg_h, reg_w) * 0.06)
    hann = cv2.createHanningWindow((reg_w, reg_h), cv2.CV_32F)

    ref_idx = t_len // 2
    reg_hp = []
    for g in gray_list:
        gs = cv2.resize(g, (reg_w, reg_h), interpolation=cv2.INTER_AREA) if reg_scale < 1.0 else g
        reg_hp.append((gs - _fast_lowpass(gs, bg_sigma)) * hann)

    ref_reg = reg_hp[ref_idx]
    shifts_x = [0.0] * t_len
    shifts_y = [0.0] * t_len
    max_allowed = min(reg_h, reg_w) * 0.15

    aligned_bgr = np.empty((t_len, proc_h, proc_w, 3), dtype=np.float32)
    aligned_gray = np.empty((t_len, proc_h, proc_w), dtype=np.float32)

    for idx in range(t_len):
        if idx == ref_idx:
            aligned_bgr[idx] = bgr_list[idx]
            aligned_gray[idx] = gray_list[idx]
            continue
        (dx_r, dy_r), resp = cv2.phaseCorrelate(ref_reg, reg_hp[idx])
        if (
            not np.isfinite(dx_r)
            or not np.isfinite(dy_r)
            or abs(dx_r) > max_allowed
            or abs(dy_r) > max_allowed
            or resp < 0.05
        ):
            dx_r, dy_r = 0.0, 0.0
        dx = dx_r / reg_scale
        dy = dy_r / reg_scale
        shifts_x[idx] = dx
        shifts_y[idx] = dy
        m = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        aligned_bgr[idx] = cv2.warpAffine(
            bgr_list[idx], m, (proc_w, proc_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        aligned_gray[idx] = cv2.warpAffine(
            gray_list[idx], m, (proc_w, proc_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )

    ref_mean = float(np.mean(aligned_gray[ref_idx]))
    for idx in range(t_len):
        if idx != ref_idx:
            delta = float(np.mean(aligned_gray[idx])) - ref_mean
            aligned_gray[idx] = np.clip(aligned_gray[idx] - delta, 0.0, 1.0)

    pad_x = min(int(np.ceil(max(abs(x) for x in shifts_x))) + 2, proc_w // 6)
    pad_y = min(int(np.ceil(max(abs(y) for y in shifts_y))) + 2, proc_h // 6)
    valid_mask = np.zeros((proc_h, proc_w), dtype=np.float32)
    valid_mask[pad_y : proc_h - pad_y, pad_x : proc_w - pad_x] = 1.0
    if pad_x > 2 or pad_y > 2:
        valid_mask = cv2.GaussianBlur(valid_mask, (5, 5), 1.0)

    return aligned_bgr, aligned_gray, valid_mask


def _build_abc_maps_from_aligned(
    aligned_bgr: np.ndarray,
    aligned_gray: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build native-res Route A (4ch), Route B (8ch), Route C (4ch), and has_motion flag."""
    t_len, h, w = aligned_gray.shape
    has_motion = 1.0 if t_len >= 2 else 0.0

    # --- Route A: Brand-Invariant Local Transmittance Static Morphology (4ch) ---
    med_bgr = _trimmed_mean(aligned_bgr)
    med_gray = _trimmed_mean(aligned_gray)
    ltn_ratio, ltn_z = compute_local_transmittance(med_gray)
    chroma_rb = np.clip(0.5 + 2.0 * (med_bgr[..., 2] - med_bgr[..., 0]), 0.0, 1.0).astype(np.float32)

    route_a_full = np.stack([med_gray, ltn_ratio, ltn_z, chroma_rb], axis=0).astype(np.float32)

    # --- Route B: Drift-Compensated Spatiotemporal Motion (8ch; zero if 1-frame) ---
    if has_motion > 0.5:
        gx = cv2.Sobel(med_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(med_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx * gx + gy * gy) * 0.25

        diffs = [(aligned_gray[k + 1] - aligned_gray[k]) * valid_mask for k in range(t_len - 1)]
        diffs_arr = np.stack(diffs, axis=0)
        if diffs_arr.shape[0] < 5:
            diffs_arr = np.concatenate(
                [diffs_arr, np.zeros((5 - diffs_arr.shape[0], h, w), dtype=np.float32)], axis=0
            )
        elif diffs_arr.shape[0] > 5:
            diffs_arr = diffs_arr[:5]

        temporal_std = np.std(aligned_gray, axis=0).astype(np.float32) * valid_mask
        max_abs_diff = np.max(np.abs(diffs_arr), axis=0).astype(np.float32)
        edge_norm_motion = np.tanh((temporal_std / (grad_mag + 0.04)) * 1.5).astype(np.float32)

        route_b_full = np.empty((8, h, w), dtype=np.float32)
        route_b_full[:5] = np.tanh(diffs_arr * 8.0)
        route_b_full[5] = np.tanh(temporal_std * 10.0)
        route_b_full[6] = np.tanh(max_abs_diff * 6.0)
        route_b_full[7] = edge_norm_motion
    else:
        route_b_full = np.zeros((8, h, w), dtype=np.float32)

    # --- Route C: Multi-Scale Polarity-Aware Optical Scattering High-Pass (4ch) ---
    # Compute on contrast-standardized LTN_z so scattering amplitude is microscope-brand invariant!
    # Also compute fine high-pass on aligned frames when T>=2 for motile scattering flicker.
    if has_motion > 0.5:
        fine_hp_frames = [
            cv2.GaussianBlur(aligned_gray[idx], (0, 0), 0.7) - cv2.GaussianBlur(aligned_gray[idx], (0, 0), 2.2)
            for idx in range(t_len)
        ]
        fine_hp_stack = np.stack(fine_hp_frames, axis=0)
        fine_dog_max = np.tanh(np.max(np.abs(fine_hp_stack), axis=0) * 10.0)
        temporal_hp_std = np.tanh(np.std(fine_hp_stack, axis=0).astype(np.float32) * valid_mask * 14.0)
    else:
        g_f1 = cv2.GaussianBlur(ltn_z, (0, 0), 0.7)
        g_f2 = cv2.GaussianBlur(ltn_z, (0, 0), 2.2)
        fine_dog_max = np.tanh(np.abs(g_f1 - g_f2) * 8.0)
        # For static 1-frame images, channel 3 carries coarse-to-medium halo contrast (separates 12um cells vs 4um yeast)
        g_c1 = cv2.GaussianBlur(ltn_z, (0, 0), 3.5)
        g_c2 = cv2.GaussianBlur(ltn_z, (0, 0), 9.0)
        temporal_hp_std = np.tanh(np.abs(g_c1 - g_c2) * 6.0)

    g_m1 = cv2.GaussianBlur(ltn_z, (0, 0), 1.4)
    g_m2 = cv2.GaussianBlur(ltn_z, (0, 0), 4.5)
    med_dog_static = np.tanh((g_m1 - g_m2) * 8.0)

    lap = cv2.Laplacian(cv2.GaussianBlur(ltn_z, (0, 0), 0.9), cv2.CV_32F, ksize=3)
    ridge_lap = np.tanh(lap * 6.5)

    route_c_full = np.stack([fine_dog_max, med_dog_static, ridge_lap, temporal_hp_std], axis=0).astype(np.float32)
    return route_a_full, route_b_full, route_c_full, has_motion


def extract_universal_single_patch(
    frames: List[np.ndarray],
    work_size: int = WORK_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Extract single-patch Universal Route A+B+C tensors + Auto-Cell-Ruler vector + has_motion flag.
    """
    ref_raw = frames[len(frames) // 2]
    ref_gray_native = cv2.cvtColor(ref_raw, cv2.COLOR_BGR2GRAY) if ref_raw.ndim == 3 else ref_raw
    ruler_vec = compute_auto_cell_ruler(ref_gray_native)

    aligned_bgr, aligned_gray, valid_mask = _align_frames_universal(frames, max_proc_dim=512)
    ra_f, rb_f, rc_f, has_motion = _build_abc_maps_from_aligned(aligned_bgr, aligned_gray, valid_mask)

    out_sz = (work_size, work_size)
    _, h, w = ra_f.shape
    if h == work_size and w == work_size:
        return ra_f, rb_f, rc_f, ruler_vec, has_motion

    ra = np.stack([cv2.resize(ra_f[c], out_sz, interpolation=cv2.INTER_AREA) for c in range(4)], axis=0).astype(np.float32)
    if has_motion > 0.5:
        rb = np.stack(
            [_resize_signed_peak_preserving(rb_f[c], out_sz) for c in range(5)]
            + [_resize_peak_preserving(rb_f[c], out_sz) for c in range(5, 8)],
            axis=0,
        ).astype(np.float32)
    else:
        rb = np.zeros((8, work_size, work_size), dtype=np.float32)

    rc = np.stack(
        [
            _resize_peak_preserving(rc_f[0], out_sz),
            _resize_signed_peak_preserving(rc_f[1], out_sz),
            _resize_signed_peak_preserving(rc_f[2], out_sz),
            _resize_peak_preserving(rc_f[3], out_sz),
        ],
        axis=0,
    ).astype(np.float32)
    return ra, rb, rc, ruler_vec, has_motion


def _compute_tile_grid(h: int, w: int, tile_size: int, stride: int) -> List[Tuple[int, int]]:
    ys = [0] if h <= tile_size else list(range(0, h - tile_size + 1, stride))
    if h > tile_size and ys[-1] != h - tile_size:
        ys.append(h - tile_size)
    xs = [0] if w <= tile_size else list(range(0, w - tile_size + 1, stride))
    if w > tile_size and xs[-1] != w - tile_size:
        xs.append(w - tile_size)
    return [(y, x) for y in ys for x in xs]


def extract_universal_tiled_maps(
    frames: List[np.ndarray],
    tile_size: int = WORK_SIZE,
    stride: int = 224,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]], np.ndarray, float]:
    """
    Extract native-resolution Route A+B+C maps (zero downscaling loss) + tile coords + Auto-Cell-Ruler.
    """
    ref_raw = frames[len(frames) // 2]
    ref_gray_native = cv2.cvtColor(ref_raw, cv2.COLOR_BGR2GRAY) if ref_raw.ndim == 3 else ref_raw
    ruler_vec = compute_auto_cell_ruler(ref_gray_native)

    aligned_bgr, aligned_gray, valid_mask = _align_frames_universal(frames, max_proc_dim=None)
    ra_f, rb_f, rc_f, has_motion = _build_abc_maps_from_aligned(aligned_bgr, aligned_gray, valid_mask)
    h, w = ra_f.shape[1], ra_f.shape[2]
    coords = _compute_tile_grid(h, w, tile_size=tile_size, stride=stride)
    return ra_f, rb_f, rc_f, coords, ruler_vec, has_motion
