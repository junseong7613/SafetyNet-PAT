"""
Universal Multi-Domain Real Microscopy Dataset for SafetyNetUniversal v2.0 (Cycle 2).

Key Cycle 2 upgrades:
  - Source-stratified sampling within adherent_clean (50% LIVECell, 30% BBBC030, 20% BBBC019),
    suspension_clean (55% LIVECell BV2, 45% Zenodo Monocytes), and real_bacteria (50% E. coli, 50% S. aureus)
  - Native 1:1 256x256 tile-crop training for large (>512px) images matching tiled test-time inference
  - Increased multi-scale Beer-Lambert co-culture share (36%) across 4x/10x/20x/40x
  - Increased Lv.1 6-frame spatiotemporal replay share (32%) for zero Lv.1 regression
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.download_open_datasets import beer_lambert_composite
from src.features_universal import (
    MAG_NAMES,
    MAG_TO_IDX,
    WORK_SIZE,
    compute_local_transmittance,
    extract_universal_single_patch,
)
from src.synth_data import generate_synthetic_clip


PUBLIC_TRAIN_ROOT = Path(__file__).resolve().parent.parent / "data" / "public_train"


def _apply_mjpeg_compression(frame_u8: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", frame_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return frame_u8
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return dec if dec is not None else frame_u8


def _draw_out_of_focus_donuts(
    h: int,
    w: int,
    rng: np.random.Generator,
    count_range: Tuple[int, int] = (2, 7),
) -> Tuple[np.ndarray, list]:
    """Generate realistic out-of-focus donut floaters and subtle optical dust smudges."""
    static_layer = np.zeros((h, w), dtype=np.float32)
    n_total = int(rng.integers(count_range[0], count_range[1] + 1))
    for _ in range(n_total):
        cx, cy = int(rng.uniform(16, w - 16)), int(rng.uniform(16, h - 16))
        r_out = rng.uniform(5.0, 16.0)
        tmp = np.zeros((h, w), dtype=np.float32)
        if rng.random() < 0.35:
            # Blurry dark sensor/coverslip dust smudge (common in BBBC030 DIC)
            cv2.circle(tmp, (cx, cy), int(round(r_out)), float(rng.uniform(-45.0, -18.0)), -1, cv2.LINE_AA)
            static_layer += cv2.GaussianBlur(tmp, (0, 0), float(rng.uniform(3.5, 7.5)))
        else:
            r_in = r_out * rng.uniform(0.42, 0.68)
            sign = 1.0 if rng.random() < 0.65 else -1.0
            cv2.circle(tmp, (cx, cy), int(round(r_out + 2.5)), float(sign * rng.uniform(12, 30)), 2, cv2.LINE_AA)
            cv2.circle(tmp, (cx, cy), int(round(r_out)), float(-sign * rng.uniform(22, 54)), max(2, int(round(r_out - r_in))), cv2.LINE_AA)
            cv2.circle(tmp, (cx, cy), max(2, int(round(r_in * 0.85))), float(sign * rng.uniform(15, 42)), -1, cv2.LINE_AA)
            static_layer += cv2.GaussianBlur(tmp, (0, 0), float(rng.uniform(1.6, 3.6)))
    return static_layer, []


def load_public_train_pools(root: Path = PUBLIC_TRAIN_ROOT) -> Dict[str, List[Path]]:
    pools = {}
    for name in ("adherent_clean", "suspension_clean", "real_bacteria", "real_yeast", "real_fungi"):
        d = root / name
        pools[name] = sorted(d.glob("*.png")) if d.exists() else []
    return pools


def _group_by_source(paths: List[Path]) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = {}
    for p in paths:
        low = p.name.lower()
        if low.startswith("livecell"):
            k = "livecell"
        elif low.startswith("bbbc030"):
            k = "bbbc030"
        elif low.startswith("bbbc019"):
            k = "bbbc019"
        elif low.startswith("monocyte"):
            k = "monocyte"
        elif "ecoli" in low:
            k = "ecoli"
        elif "saureus" in low:
            # Separate full-field 512x512 S. aureus (first 14 files) from zoomed 256x256 patches
            im_chk = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            k = "saureus_full" if (im_chk is not None and im_chk.shape[0] >= 400) else "saureus_patch"
        else:
            k = "other"
        groups.setdefault(k, []).append(p)
    return groups


def _read_stratified_img(
    groups: Dict[str, List[Path]],
    weights: Dict[str, float],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, str]:
    avail = [k for k, v in groups.items() if len(v) > 0]
    probs = np.array([weights.get(k, 1.0) for k in avail], dtype=np.float64)
    probs /= probs.sum()
    src_key = str(rng.choice(avail, p=probs))
    plist = groups[src_key]
    for _ in range(5):
        p = plist[int(rng.integers(0, len(plist)))]
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is not None and min(im.shape[:2]) >= 64:
            return im, src_key
    raise RuntimeError(f"Failed reading image from source {src_key}")


def _optical_brand_augment(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    f = img_bgr.astype(np.float32)
    gain = rng.uniform(0.82, 1.20)
    bias = rng.uniform(-14.0, 14.0)
    f = (f - f.mean()) * gain + np.clip(f.mean() + bias, 45.0, 220.0)

    if rng.random() < 0.40:
        cast = np.array(
            [rng.uniform(-10, 10), rng.uniform(-14, 12), rng.uniform(-8, 16)],
            dtype=np.float32,
        )
        f += cast[None, None, :]

    if rng.random() < 0.30:
        h, w = f.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
        r2 = ((xx - cx) / (0.7 * w)) ** 2 + ((yy - cy) / (0.7 * h)) ** 2
        f *= (1.0 - rng.uniform(0.03, 0.15) * r2)[..., None]

    if rng.random() < 0.45:
        f += rng.normal(0.0, rng.uniform(0.8, 3.5), size=f.shape).astype(np.float32)

    out = np.clip(f, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.28:
        out = _apply_mjpeg_compression(out, int(rng.integers(64, 95)))
    return out


def _crop_or_scale_for_mag(
    img_bgr: np.ndarray,
    scale_factor: float,
    out_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if scale_factor < 0.95:
        nh = max(out_size, int(round(out_size / scale_factor)))
        nw = max(out_size, int(round(out_size / scale_factor)))
        if h < nh or w < nw:
            rep_y = (nh // h) + 2
            rep_x = (nw // w) + 2
            big = np.tile(img_bgr, (rep_y, rep_x, 1))
            y0 = int(rng.integers(0, max(1, big.shape[0] - nh + 1)))
            x0 = int(rng.integers(0, max(1, big.shape[1] - nw + 1)))
            crop = big[y0 : y0 + nh, x0 : x0 + nw]
        else:
            y0 = int(rng.integers(0, max(1, h - nh + 1)))
            x0 = int(rng.integers(0, max(1, w - nw + 1)))
            crop = img_bgr[y0 : y0 + nh, x0 : x0 + nw]
        return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    else:
        cs = max(80, min(h, w, int(round(out_size / scale_factor))))
        y0 = int(rng.integers(0, max(1, h - cs + 1)))
        x0 = int(rng.integers(0, max(1, w - cs + 1)))
        crop = img_bgr[y0 : y0 + cs, x0 : x0 + cs]
        interp = cv2.INTER_CUBIC if cs < out_size else cv2.INTER_AREA
        return cv2.resize(crop, (out_size, out_size), interpolation=interp)


def _auto_foreground_mask(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    _, ltn_z = compute_local_transmittance(gray)
    dev = np.abs(ltn_z - 0.5) * 2.0
    thr = float(np.percentile(dev, 55))
    mask = np.clip((dev - thr) / max(0.08, float(np.percentile(dev, 98)) - thr), 0.0, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), 2.5)
    return np.clip(mask * 1.4, 0.0, 1.0).astype(np.float32)


class UniversalMicroscopyDataset(Dataset):
    """
    Universal Multi-Domain Dataset for SafetyNetUniversal v2.0 (Cycle 2, num_workers=0 safe).
    Classes:
      0: adherent_clean
      1: suspension_clean
      2: debris
      3: bacteria
      4: yeast
      5: fungi
    """

    def __init__(
        self,
        num_samples: int,
        pools: Dict[str, List[Path]],
        seed: int = 2026,
        work_size: int = WORK_SIZE,
        val_mode: bool = False,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.pools = pools
        self.base_seed = seed
        self.epoch = 0
        self.work_size = work_size
        self.val_mode = val_mode

        # Source-stratified groups so BBBC030 & BBBC019 & Monocytes are NEVER starved by LIVECell
        self.adh_groups = _group_by_source(pools["adherent_clean"])
        self.susp_groups = _group_by_source(pools["suspension_clean"])
        self.bact_groups = _group_by_source(pools["real_bacteria"])
        self.yeast_groups = _group_by_source(pools["real_yeast"])
        self.fungi_groups = _group_by_source(pools["real_fungi"])

        self.adh_weights = {"livecell": 0.48, "bbbc030": 0.26, "bbbc019": 0.26}
        self.susp_weights = {"livecell": 0.52, "monocyte": 0.48}
        self.bact_weights = {"ecoli": 0.28, "saureus_full": 0.47, "saureus_patch": 0.25}

        self.mag_bg_scale = {"4x": 0.48, "10x": 1.0, "20x": 1.80, "40x": 2.85}
        self.mag_microbe_px = {
            "bacteria": {"4x": 42, "10x": 72, "20x": 115, "40x": 170},
            "yeast": {"4x": 48, "10x": 85, "20x": 135, "40x": 195},
            "fungi": {"4x": 96, "10x": 150, "20x": 210, "40x": 270},
        }

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_samples

    def _sample_pure_real(self, rng: np.random.Generator):
        """Regime 1 (28%): Pure real single-frame microscopy (1:1 native tiles + multi-scale)."""
        cls_choice = int(rng.choice([0, 1, 3, 4, 5], p=[0.34, 0.22, 0.16, 0.14, 0.14]))

        if cls_choice == 0 and self.pools["adherent_clean"]:
            raw, src_k = _read_stratified_img(
                self.adh_groups, {"livecell": 0.38, "bbbc030": 0.27, "bbbc019": 0.35}, rng
            )
            # 65% native 1:1 256x256 tile crop (exact match to tiled inference on BBBC019/BBBC030/LIVECell!)
            if min(raw.shape[:2]) >= 256 and rng.random() < 0.65:
                h, w = raw.shape[:2]
                y0 = int(rng.integers(0, h - 256 + 1))
                x0 = int(rng.integers(0, w - 256 + 1))
                img = raw[y0 : y0 + 256, x0 : x0 + 256].copy()
                # Native magnification prior: LIVECell/BBBC019 ~10x, BBBC030 ~10x-20x
                mag = "10x" if src_k in ("livecell", "bbbc019") else str(rng.choice(["10x", "20x"]))
            else:
                canvas_sz = int(rng.choice([256, 320, 384]))
                mag = str(rng.choice(MAG_NAMES, p=[0.20, 0.40, 0.25, 0.15]))
                img = _crop_or_scale_for_mag(raw, self.mag_bg_scale[mag] * rng.uniform(0.85, 1.15), canvas_sz, rng)

            # Occasionally add blurry dust smudges to clean adherent fields (like BBBC030 optical dust)
            if rng.random() < 0.25:
                dust, _ = _draw_out_of_focus_donuts(img.shape[0], img.shape[1], rng, count_range=(1, 3))
                img = np.clip(img.astype(np.float32) + dust[..., None], 0, 255).astype(np.uint8)
            img = _optical_brand_augment(img, rng)
            mask = np.zeros(img.shape[:2], dtype=np.float32)
            return [img], mask, 0, 0.0, MAG_TO_IDX[mag]

        elif cls_choice == 1 and self.pools["suspension_clean"]:
            raw, src_k = _read_stratified_img(self.susp_groups, self.susp_weights, rng)
            if min(raw.shape[:2]) >= 256 and rng.random() < 0.50:
                h, w = raw.shape[:2]
                y0 = int(rng.integers(0, h - 256 + 1))
                x0 = int(rng.integers(0, w - 256 + 1))
                img = raw[y0 : y0 + 256, x0 : x0 + 256].copy()
                mag = "10x" if src_k == "livecell" else str(rng.choice(["20x", "40x"]))
            else:
                canvas_sz = int(rng.choice([256, 320, 384]))
                mag = str(rng.choice(MAG_NAMES, p=[0.20, 0.35, 0.25, 0.20]))
                img = _crop_or_scale_for_mag(raw, self.mag_bg_scale[mag] * rng.uniform(0.80, 1.20), canvas_sz, rng)
            img = _optical_brand_augment(img, rng)
            mask = np.zeros(img.shape[:2], dtype=np.float32)
            return [img], mask, 1, 0.0, MAG_TO_IDX[mag]

        elif cls_choice == 3 and self.pools["real_bacteria"]:
            raw, b_src = _read_stratified_img(self.bact_groups, self.bact_weights, rng)
            canvas_sz = int(rng.choice([256, 320, 384]))
            mag = str(rng.choice(["20x", "40x"], p=[0.30, 0.70]))
            # 256x256 S. aureus patches are 2x zoomed vs 512x512 full fields; randomly tile+zoom-out 0.5x
            if b_src == "saureus_patch" and raw.shape[0] <= 256 and rng.random() < 0.70:
                raw = np.tile(raw, (2, 2, 1))
                scale_b = rng.uniform(0.50, 0.85)
            else:
                scale_b = rng.uniform(0.65, 1.20)
            img = _crop_or_scale_for_mag(raw, scale_b, canvas_sz, rng)
            if rng.random() < 0.65:
                img = _optical_brand_augment(img, rng)
            mask = _auto_foreground_mask(img)
            return [img], mask, 3, 1.0, MAG_TO_IDX[mag]

        elif cls_choice == 4 and self.pools["real_yeast"]:
            raw, _ = _read_stratified_img(self.yeast_groups, {}, rng)
            canvas_sz = int(rng.choice([256, 320, 384]))
            mag = str(rng.choice(["10x", "20x", "40x"], p=[0.20, 0.45, 0.35]))
            img = _crop_or_scale_for_mag(raw, rng.uniform(0.75, 1.25), canvas_sz, rng)
            img = _optical_brand_augment(img, rng)
            mask = _auto_foreground_mask(img)
            return [img], mask, 4, 1.0, MAG_TO_IDX[mag]

        else:
            raw, _ = _read_stratified_img(self.fungi_groups, {}, rng)
            canvas_sz = int(rng.choice([256, 320, 384]))
            mag = str(rng.choice(["10x", "20x", "40x"], p=[0.25, 0.45, 0.30]))
            img = _crop_or_scale_for_mag(raw, rng.uniform(0.75, 1.25), canvas_sz, rng)
            img = _optical_brand_augment(img, rng)
            mask = _auto_foreground_mask(img)
            return [img], mask, 5, 1.0, MAG_TO_IDX[mag]

    def _sample_multiscale_coculture(self, rng: np.random.Generator):
        """Regime 2 (44%): Real-on-Real Beer-Lambert Co-Culture across 4x/10x/20x/40x."""
        # Heavy emphasis on 10x/20x/40x subtle co-cultures on confluent adherent & suspension cells
        mag = str(rng.choice(MAG_NAMES, p=[0.10, 0.36, 0.28, 0.26]))
        canvas_sz = 384
        is_susp = rng.random() < 0.36
        if is_susp and self.pools["suspension_clean"]:
            raw_bg, _ = _read_stratified_img(self.susp_groups, self.susp_weights, rng)
        else:
            raw_bg, _ = _read_stratified_img(self.adh_groups, self.adh_weights, rng)

        canvas = _crop_or_scale_for_mag(raw_bg, self.mag_bg_scale[mag] * rng.uniform(0.90, 1.12), canvas_sz, rng)
        if rng.random() < 0.55:
            canvas = _optical_brand_augment(canvas, rng)

        # 32% clean multi-scale background, 68% Beer-Lambert contaminated co-culture
        if rng.random() < 0.32:
            cls_id = 1 if is_susp else 0
            if rng.random() < 0.25:
                donut, _ = _draw_out_of_focus_donuts(canvas_sz, canvas_sz, rng, count_range=(1, 5))
                canvas = np.clip(canvas.astype(np.float32) + donut[..., None], 0, 255).astype(np.uint8)
            mask = np.zeros((canvas_sz, canvas_sz), dtype=np.float32)
            return [canvas], mask, cls_id, 0.0, MAG_TO_IDX[mag]

        mtype = str(rng.choice(["bacteria", "yeast", "fungi"], p=[0.52, 0.26, 0.22]))
        cls_id = {"bacteria": 3, "yeast": 4, "fungi": 5}[mtype]
        if mtype == "bacteria":
            m_groups, m_w = self.bact_groups, self.bact_weights
        elif mtype == "yeast":
            m_groups, m_w = self.yeast_groups, {}
        else:
            m_groups, m_w = self.fungi_groups, {}

        n_patches = int(rng.integers(1, 4)) if mag in ("10x", "20x") else int(rng.integers(2, 4))
        base_px = self.mag_microbe_px[mtype][mag]
        mask_total = np.zeros((canvas_sz, canvas_sz), dtype=np.float32)

        for _ in range(n_patches):
            m_img, m_src = _read_stratified_img(m_groups, m_w, rng)
            # Match full-field 512x512 S. aureus cocci scale when sampling from 256x256 patches
            if mtype == "bacteria" and m_src == "saureus_patch" and m_img.shape[0] <= 256 and rng.random() < 0.75:
                m_img = np.tile(m_img, (2, 2, 1))
            mh, mw = m_img.shape[:2]
            cs = min(mh, mw, max(80, int(min(mh, mw) * rng.uniform(0.55, 0.88))))
            my0 = int(rng.integers(0, max(1, mh - cs + 1)))
            mx0 = int(rng.integers(0, max(1, mw - cs + 1)))
            t_px = int(np.clip(base_px * rng.uniform(0.75, 1.20), 32, canvas_sz - 32))
            patch = cv2.resize(
                m_img[my0 : my0 + cs, mx0 : mx0 + cs],
                (t_px, t_px),
                interpolation=cv2.INTER_AREA if cs > t_px else cv2.INTER_CUBIC,
            )
            cx = int(rng.integers(t_px // 2 + 12, canvas_sz - t_px // 2 - 12))
            cy = int(rng.integers(t_px // 2 + 12, canvas_sz - t_px // 2 - 12))
            canvas, m_cur = beer_lambert_composite(
                canvas, patch, (cx, cy), strength=rng.uniform(0.85, 1.35), rng=rng
            )
            mask_total = np.maximum(mask_total, m_cur)

        return [canvas], mask_total, cls_id, 1.0, MAG_TO_IDX[mag]

    def _sample_lv1_replay(self, rng: np.random.Generator):
        """Regime 3 (32%): 6-frame Lv.1 spatiotemporal replay (strong debris suppression + early bacteria + yeast)."""
        synth_cls = int(rng.choice([0, 1, 2, 3, 4], p=[0.12, 0.32, 0.24, 0.18, 0.14]))
        frames, mask, _, is_contam = generate_synthetic_clip(synth_cls, rng, t_len=6)
        cls_map = {0: 0, 1: 2, 2: 3, 3: 4, 4: 5}
        mag_label = 1 if rng.random() < 0.65 else 2
        return frames, mask, cls_map[synth_cls], is_contam, mag_label

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + self.epoch * 200000 + idx)
        r = rng.random()
        has_real = bool(self.pools["adherent_clean"] and self.pools["real_bacteria"])

        if not has_real or r >= 0.70:
            frames, mask, cls_id, is_contam, mag_label = self._sample_lv1_replay(rng)
        elif r < 0.26:
            frames, mask, cls_id, is_contam, mag_label = self._sample_pure_real(rng)
        else:
            frames, mask, cls_id, is_contam, mag_label = self._sample_multiscale_coculture(rng)

        ra, rb, rc, ruler_vec, has_motion = extract_universal_single_patch(frames, work_size=self.work_size)

        hm_size = self.work_size // 4
        mask_small = cv2.resize(mask, (hm_size, hm_size), interpolation=cv2.INTER_AREA)
        mask_small = np.clip(mask_small, 0.0, 1.0).astype(np.float32)

        if not self.val_mode:
            if rng.random() < 0.5:
                ra = np.ascontiguousarray(ra[:, :, ::-1])
                rb = np.ascontiguousarray(rb[:, :, ::-1])
                rc = np.ascontiguousarray(rc[:, :, ::-1])
                mask_small = np.ascontiguousarray(mask_small[:, ::-1])
            if rng.random() < 0.5:
                ra = np.ascontiguousarray(ra[:, ::-1, :])
                rb = np.ascontiguousarray(rb[:, ::-1, :])
                rc = np.ascontiguousarray(rc[:, ::-1, :])
                mask_small = np.ascontiguousarray(mask_small[::-1, :])
            k_rot = int(rng.integers(0, 4))
            if k_rot > 0:
                ra = np.ascontiguousarray(np.rot90(ra, k_rot, axes=(1, 2)))
                rb = np.ascontiguousarray(np.rot90(rb, k_rot, axes=(1, 2)))
                rc = np.ascontiguousarray(np.rot90(rc, k_rot, axes=(1, 2)))
                mask_small = np.ascontiguousarray(np.rot90(mask_small, k_rot, axes=(0, 1)))

        # 50% explicit magnification, 50% "auto" mode during training
        mag_input = mag_label if (rng.random() < 0.50) else -1

        return {
            "route_a": torch.from_numpy(ra),
            "route_b": torch.from_numpy(rb),
            "route_c": torch.from_numpy(rc),
            "ruler_vec": torch.from_numpy(ruler_vec),
            "has_motion": torch.tensor(has_motion, dtype=torch.float32),
            "mag_input": torch.tensor(mag_input, dtype=torch.long),
            "mag_label": torch.tensor(mag_label, dtype=torch.long),
            "mask": torch.from_numpy(mask_small[None, ...]),
            "binary_label": torch.tensor(is_contam, dtype=torch.float32),
            "class_label": torch.tensor(cls_id, dtype=torch.long),
        }
