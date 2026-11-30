"""Route A (Static Morphology) + Route B (Drift-Compensated Motion) + Route C (Optical Scattering High-Pass)."""

from __future__ import annotations

from typing import Tuple
import cv2
import numpy as np


WORK_SIZE = 256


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
    """Fast outlier-rejecting temporal static estimate (drops min & max across T frames)."""
    t_len = stack.shape[0]
    if t_len >= 4:
        s = stack.sum(axis=0) - stack.min(axis=0) - stack.max(axis=0)
        return (s * (1.0 / float(t_len - 2))).astype(np.float32)
    return np.median(stack, axis=0).astype(np.float32)


def _resize_peak_preserving(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Downscale unsigned activation/energy maps while preserving fine 1-2px peaks."""
    h, w = arr.shape[:2]
    tw, th = size
    if h == th and w == tw:
        return arr.astype(np.float32, copy=False)
    if h > th or w > tw:
        # Preserve small 1-2px bacteria peaks via slight dilation blended with area downsampling
        scale = max(h / float(th), w / float(tw))
        k = max(3, int(round(scale)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated = cv2.dilate(arr, kernel)
        peak_down = cv2.resize(dilated, (tw, th), interpolation=cv2.INTER_AREA)
        area_down = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
        return (0.6 * peak_down + 0.4 * area_down).astype(np.float32)
    return cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _resize_signed_peak_preserving(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Downscale signed temporal difference maps while keeping strong +/- dipoles."""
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


def align_clip_frames(
    frames: list[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Estimate global stage drift via illumination-flattened phase correlation
    and warp all 6 frames to the middle reference frame.

    Returns:
        aligned_bgr: (T, H, W, 3) float32 in [0, 1]
        aligned_gray: (T, H, W) float32 in [0, 1]
        valid_mask: (H, W) float32 mask excluding warped borders
        max_shift: float maximum estimated drift magnitude in pixels
    """
    t_len = len(frames)
    h, w = frames[0].shape[:2]

    # Cap processing resolution at 512 for speed while preserving sub-micron detail
    proc_h, proc_w = h, w
    max_dim = max(h, w)
    if max_dim > 512:
        scale = 512.0 / float(max_dim)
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

    ref_idx = t_len // 2
    ref_gray = gray_list[ref_idx]

    # Illumination-flattened high-pass image for stage drift lock (ignores static sensor vignetting)
    bg_sigma = max(7.0, min(proc_h, proc_w) * 0.06)
    hann = cv2.createHanningWindow((proc_w, proc_h), cv2.CV_32F)

    def _prep_reg(g: np.ndarray) -> np.ndarray:
        hp = g - _fast_lowpass(g, bg_sigma)
        return hp * hann

    ref_reg = _prep_reg(ref_gray)

    aligned_bgr = np.empty((t_len, proc_h, proc_w, 3), dtype=np.float32)
    aligned_gray = np.empty((t_len, proc_h, proc_w), dtype=np.float32)

    shifts_x = [0.0] * t_len
    shifts_y = [0.0] * t_len
    max_allowed_shift = min(proc_h, proc_w) * 0.15

    for idx in range(t_len):
        if idx == ref_idx:
            aligned_bgr[idx] = bgr_list[idx]
            aligned_gray[idx] = gray_list[idx]
            continue

        cur_reg = _prep_reg(gray_list[idx])
        (dx, dy), response = cv2.phaseCorrelate(ref_reg, cur_reg)

        # Reject wild/unreliable phase-correlate jumps
        if (
            not np.isfinite(dx)
            or not np.isfinite(dy)
            or abs(dx) > max_allowed_shift
            or abs(dy) > max_allowed_shift
            or response < 0.05
        ):
            dx, dy = 0.0, 0.0

        shifts_x[idx] = dx
        shifts_y[idx] = dy

        # phaseCorrelate(ref, cur) gives shift of cur relative to ref:
        # cur(x, y) ~ ref(x - dx, y - dy), so shift cur by (-dx, -dy) to align to ref
        m = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        aligned_bgr[idx] = cv2.warpAffine(
            bgr_list[idx],
            m,
            (proc_w, proc_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        aligned_gray[idx] = cv2.warpAffine(
            gray_list[idx],
            m,
            (proc_w, proc_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    # Remove per-frame global illumination flicker (additive + slight gain)
    ref_mean = float(np.mean(aligned_gray[ref_idx]))
    for idx in range(t_len):
        if idx != ref_idx:
            delta = float(np.mean(aligned_gray[idx])) - ref_mean
            aligned_gray[idx] = np.clip(aligned_gray[idx] - delta, 0.0, 1.0)

    # Border mask excluding reflect-padded regions caused by stage drift
    pad_x = int(np.ceil(max(abs(x) for x in shifts_x))) + 2
    pad_y = int(np.ceil(max(abs(y) for y in shifts_y))) + 2
    pad_x = min(pad_x, proc_w // 6)
    pad_y = min(pad_y, proc_h // 6)

    valid_mask = np.zeros((proc_h, proc_w), dtype=np.float32)
    valid_mask[pad_y : proc_h - pad_y, pad_x : proc_w - pad_x] = 1.0
    # Smooth border transition slightly
    if pad_x > 2 or pad_y > 2:
        valid_mask = cv2.GaussianBlur(valid_mask, (5, 5), 1.0)

    max_shift = float(max(np.hypot(x, y) for x, y in zip(shifts_x, shifts_y)))
    return aligned_bgr, aligned_gray, valid_mask, max_shift


def extract_route_abc_features(
    frames: list[np.ndarray],
    work_size: int = WORK_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the 3-route tensor inputs from a 6-frame BGR uint8 clip.

    Returns:
        route_a: (4, work_size, work_size) float32 - Static Morphology
                 [med_R, med_G, med_B, illumination_flattened_gray]
        route_b: (8, work_size, work_size) float32 - Spatiotemporal Motion
                 [5 signed consecutive diffs, temporal_std, max_abs_diff, edge_normalized_motion]
        route_c: (4, work_size, work_size) float32 - Optical Scattering High-Pass
                 [fine_dog_max, med_dog_static, ridge_laplacian, temporal_hp_std]
    """
    aligned_bgr, aligned_gray, valid_mask, _ = align_clip_frames(frames)
    t_len, h, w = aligned_gray.shape
    out_size = (work_size, work_size)

    # ------------------------------------------------------------------
    # Route A: Static Morphology (trimmed mean suppresses moving dust/bacteria)
    # ------------------------------------------------------------------
    med_bgr = _trimmed_mean(aligned_bgr)  # (H, W, 3)
    med_gray = _trimmed_mean(aligned_gray)  # (H, W)

    # Illumination-flattened static image
    bg_sigma = max(9.0, min(h, w) * 0.06)
    med_bg = _fast_lowpass(med_gray, bg_sigma)
    flat_gray = np.clip(0.5 + 2.5 * (med_gray - med_bg), 0.0, 1.0)

    # Spatial gradient magnitude of static scene (used in Route B for edge-jitter suppression)
    gx = cv2.Sobel(med_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(med_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy) * 0.25  # normalized roughly to [0, 1]

    med_rgb = med_bgr[..., ::-1]  # BGR -> RGB
    route_a_hwc = np.concatenate([med_rgb, flat_gray[..., None]], axis=-1)
    if h != work_size or w != work_size:
        route_a_hwc = cv2.resize(route_a_hwc, out_size, interpolation=cv2.INTER_AREA)
    route_a = np.transpose(route_a_hwc, (2, 0, 1)).astype(np.float32)

    # ------------------------------------------------------------------
    # Route B: 6-Frame Drift-Compensated Local Spatiotemporal Motion
    # ------------------------------------------------------------------
    # Lightly denoise each aligned frame (sigma=0.5) to tame single-pixel camera noise
    # while keeping 1-3px motile bacteria crisp
    diffs = []
    for k in range(t_len - 1):
        d = (aligned_gray[k + 1] - aligned_gray[k]) * valid_mask
        diffs.append(d)
    diffs_arr = np.stack(diffs, axis=0)  # (5, H, W)

    # Ensure exactly 5 diff channels even if clip length differs slightly
    if diffs_arr.shape[0] < 5:
        pad_n = 5 - diffs_arr.shape[0]
        diffs_arr = np.concatenate(
            [diffs_arr, np.zeros((pad_n, h, w), dtype=np.float32)], axis=0
        )
    elif diffs_arr.shape[0] > 5:
        diffs_arr = diffs_arr[:5]

    temporal_std = np.std(aligned_gray, axis=0).astype(np.float32) * valid_mask
    max_abs_diff = np.max(np.abs(diffs_arr), axis=0).astype(np.float32)

    # Edge-compensated motion: genuine Brownian bacteria move into low-gradient background
    # or create temporal change exceeding what sub-pixel registration error on static edges produces.
    # Normalize temporal_std against local static gradient magnitude.
    edge_norm_motion = temporal_std / (grad_mag + 0.04)
    edge_norm_motion = np.tanh(edge_norm_motion * 1.5).astype(np.float32)

    # Scale signed diffs and energy maps into well-conditioned neural network range
    scaled_diffs = np.tanh(diffs_arr * 8.0)  # in [-1, 1]
    scaled_std = np.tanh(temporal_std * 10.0)  # in [0, 1]
    scaled_max_diff = np.tanh(max_abs_diff * 6.0)  # in [0, 1]

    route_b_list = []
    for k in range(5):
        route_b_list.append(_resize_signed_peak_preserving(scaled_diffs[k], out_size))
    route_b_list.append(_resize_peak_preserving(scaled_std, out_size))
    route_b_list.append(_resize_peak_preserving(scaled_max_diff, out_size))
    route_b_list.append(_resize_peak_preserving(edge_norm_motion, out_size))
    route_b = np.stack(route_b_list, axis=0).astype(np.float32)  # (8, S, S)

    # ------------------------------------------------------------------
    # Route C: Multi-Scale Optical Scattering High-Pass
    # ------------------------------------------------------------------
    # Fine-scale DoG across all frames (captures both static & motile fine scattering)
    fine_hp_frames = []
    for idx in range(t_len):
        g = aligned_gray[idx]
        g_fine = cv2.GaussianBlur(g, (0, 0), 0.7)
        g_mid = cv2.GaussianBlur(g, (0, 0), 2.2)
        fine_hp_frames.append(g_fine - g_mid)
    fine_hp_stack = np.stack(fine_hp_frames, axis=0)  # (T, H, W)

    # Ch 0: Peak fine-scale scattering amplitude across frames (motile & static specks)
    fine_dog_max = np.tanh(np.max(np.abs(fine_hp_stack), axis=0) * 10.0)

    # Ch 1: SIGNED medium-scale DoG on static median
    # Separates dark absorption bodies (budding yeast, dark hyphae < 0) from bright cell phase halos (> 0)
    g_m1 = cv2.GaussianBlur(med_gray, (0, 0), 1.4)
    g_m2 = cv2.GaussianBlur(med_gray, (0, 0), 4.5)
    med_dog_static = np.tanh((g_m1 - g_m2) * 10.0)

    # Ch 2: SIGNED Laplacian high-pass on static median
    # Dark thin fungal hyphae produce strong positive Laplacian ridges; bright cell outlines produce negative
    blur_lap = cv2.GaussianBlur(med_gray, (0, 0), 0.9)
    lap = cv2.Laplacian(blur_lap, cv2.CV_32F, ksize=3)
    ridge_lap = np.tanh(lap * 8.0)

    # Ch 3: Temporal high-pass scattering std (flickering sub-micron scattering = motile bacteria!)
    temporal_hp_std = np.std(fine_hp_stack, axis=0).astype(np.float32) * valid_mask
    temporal_hp_std = np.tanh(temporal_hp_std * 14.0)

    route_c = np.stack(
        [
            _resize_peak_preserving(fine_dog_max, out_size),
            _resize_signed_peak_preserving(med_dog_static, out_size),
            _resize_signed_peak_preserving(ridge_lap, out_size),
            _resize_peak_preserving(temporal_hp_std, out_size),
        ],
        axis=0,
    ).astype(np.float32)  # (4, S, S)

    return route_a, route_b, route_c
