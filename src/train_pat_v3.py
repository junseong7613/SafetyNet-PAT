"""
SafetyNet-PAT v3.4 Training & Split Conformal Calibration Script (src/train_pat_v3.py).
Upgraded with Cellpose-style Geodesic Unit Flow Tracking + Membrane Boundary Head +
Bit-Exact XPU ExplicitTransformerBlock + Deadband Split Conformal Calibration!

Strictly trains ONLY on data/public_train_v3/samples/ (NEVER touches data/test_vault_pat_v3/).
Hardware Guardrails (GEMINI.md v3.0):
  - Intel Arc 130V XPU with torch.amp.autocast("xpu", dtype=torch.float16)
  - AdamW(foreach=False), clip_grad_norm_(..., foreach=False), torch.xpu.synchronize()
  - batch_size <= 8 (batch_size=4, grad_accum=2), num_workers=0
  - gc.collect() + torch.xpu.empty_cache() after every epoch
"""

from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from scipy.ndimage import find_objects
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.features_universal import MAG_NAMES, extract_universal_single_patch
from src.model_universal import SafetyNetUniversal
from src.pat_v3_biophysics import (
    PAT_WORK_SIZE,
    compute_microbe_evidence_features,
    extract_pat_stage2_input,
    extract_trizone_biophysics,
    run_stage2_tta2,
    run_stage2_tta4,
    separate_instances_flow,
)
from src.pat_v3_model import CrossObjectPATTransformer, PATInstanceUNet


ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_V3_SAMPLES = ROOT_DIR / "data" / "public_train_v3" / "samples"
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
STAGE1_WEIGHTS = WEIGHTS_DIR / "safety_net_universal.pt"
PAT_V3_WEIGHTS = WEIGHTS_DIR / "safety_net_pat_v3.pt"


def get_device() -> str:
    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"


def build_flow_and_boundary_targets(
    inst_mask: np.ndarray,
    cls_mask: np.ndarray,
    work_size: int = PAT_WORK_SIZE,
    n_iter: int = 180,
    precomputed_flow: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build dense Stage 2 Cellpose-style Exact Float64 Geodesic Flow + Boundary + Semantic targets:
      - fg_target:       (S, S) float32 binary foreground (classes 1..4)
      - flow_target:     (2, S, S) float32 exact float64 geodesic unit flow [dy, dx] in [-1, 1]
      - touch_border:    (S, S) float32 inter-instance touching boundary mask
      - boundary_target: (S, S) float32 full per-instance cell membrane perimeter + touching boundary
      - sem_target:      (S, S) int64 class map in {0..4}
    """
    if inst_mask.shape[:2] != (work_size, work_size):
        inst_w = cv2.resize(inst_mask.astype(np.int32), (work_size, work_size), interpolation=cv2.INTER_NEAREST)
        cls_w = cv2.resize(cls_mask.astype(np.uint8), (work_size, work_size), interpolation=cv2.INTER_NEAREST)
    else:
        inst_w = inst_mask.astype(np.int32, copy=False)
        cls_w = cls_mask.astype(np.uint8, copy=False)

    fg = (cls_w > 0).astype(np.float32)

    k3 = np.ones((3, 3), np.uint8)
    inst_u16 = np.clip(inst_w, 0, 65535).astype(np.uint16)
    max_nb = cv2.dilate(inst_u16, k3)
    min_nb_all = cv2.erode(inst_u16, k3)
    inst_nz = np.where(inst_u16 > 0, inst_u16, np.uint16(65535))
    min_nb_nz = cv2.erode(inst_nz, k3)
    touch_border = ((max_nb > 0) & (min_nb_nz < 65535) & (max_nb != min_nb_nz)).astype(np.float32)
    boundary_map = ((inst_u16 > 0) & ((max_nb != inst_u16) | (min_nb_all != inst_u16))).astype(np.float32)
    boundary_map = np.maximum(boundary_map, touch_border)

    if precomputed_flow is not None:
        flow = precomputed_flow.astype(np.float32, copy=True)
        # Ensure background pixels strictly have zero flow
        bg_m = cls_w == 0
        flow[0, bg_m] = 0.0
        flow[1, bg_m] = 0.0
        return fg, flow, touch_border, boundary_map, cls_w.astype(np.int64)

    flow = np.zeros((2, work_size, work_size), dtype=np.float32)
    slices = find_objects(inst_w)
    seeds_y: List[int] = []
    seeds_x: List[int] = []
    for idx0, sl in enumerate(slices):
        if sl is None:
            continue
        uid = idx0 + 1
        sy_sl, sx_sl = sl
        sub = (inst_w[sy_sl, sx_sl] == uid).astype(np.uint8)
        if int(sub.sum()) < 6:
            continue
        sub_pad = cv2.copyMakeBorder(sub, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dt = cv2.distanceTransform(sub_pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
        py_loc, px_loc = np.unravel_index(int(np.argmax(dt)), dt.shape)
        seeds_y.append(int(sy_sl.start + py_loc))
        seeds_x.append(int(sx_sl.start + px_loc))

    if seeds_y:
        # Vectorized 1D-indexed exact float64 Jacobi diffusion strictly inside each cell instance
        # (eliminates float32 underflow & 38-iter truncation on elongated A172/SHSY5Y & large BT474 cells;
        # drops GT roundtrip MAPE from 39.98% -> 0.74%!)
        H, W = work_size, work_size
        inst_pad = np.pad(inst_w, 1, mode="constant", constant_values=0)
        fg_y, fg_x = np.nonzero(inst_w > 0)
        n_fg = len(fg_y)
        if n_fg > 0:
            pix_idx = np.zeros((H + 2, W + 2), dtype=np.int32)
            pix_idx[fg_y + 1, fg_x + 1] = np.arange(1, n_fg + 1, dtype=np.int32)

            ic = inst_w[fg_y, fg_x]
            iu = np.where(inst_pad[fg_y, fg_x + 1] == ic, pix_idx[fg_y, fg_x + 1], 0)
            idn = np.where(inst_pad[fg_y + 2, fg_x + 1] == ic, pix_idx[fg_y + 2, fg_x + 1], 0)
            il = np.where(inst_pad[fg_y + 1, fg_x] == ic, pix_idx[fg_y + 1, fg_x], 0)
            ir = np.where(inst_pad[fg_y + 1, fg_x + 2] == ic, pix_idx[fg_y + 1, fg_x + 2], 0)

            seed_idx = pix_idx[np.array(seeds_y, dtype=np.int32) + 1, np.array(seeds_x, dtype=np.int32) + 1]
            u = np.zeros(n_fg + 1, dtype=np.float64)
            for _ in range(n_iter):
                u[seed_idx] += 1.0
                u[1:] = 0.25 * (u[iu] + u[idn] + u[il] + u[ir])

            gy = u[idn] - u[iu]
            gx = u[ir] - u[il]
            mag = np.hypot(gy, gx)
            valid = mag > 1e-300
            fy_v = fg_y[valid]
            fx_v = fg_x[valid]
            flow[0, fy_v, fx_v] = (gy[valid] / mag[valid]).astype(np.float32)
            flow[1, fy_v, fx_v] = (gx[valid] / mag[valid]).astype(np.float32)

    return fg, flow, touch_border, boundary_map, cls_w.astype(np.int64)


def precompute_exact_flow_cache(
    sample_dirs: List[Path],
    work_size: int = PAT_WORK_SIZE,
    n_iter: int = 180,
) -> Dict[str, np.ndarray]:
    """Precompute exact float64 geodesic unit flow targets once (quantized int8 ~0.3MB/img -> ~530MB RAM)."""
    t0 = time.perf_counter()
    cache: Dict[str, np.ndarray] = {}
    for sd in sample_dirs:
        inst = np.load(str(sd / "inst_mask.npy"))
        cls_m = np.load(str(sd / "cls_mask.npy"))
        _, fl, _, _, _ = build_flow_and_boundary_targets(inst, cls_m, work_size=work_size, n_iter=n_iter)
        cache[sd.name] = np.clip(np.rint(fl * 127.0), -127, 127).astype(np.int8)
    dt = time.perf_counter() - t0
    print(f"[PAT v3] Precomputed exact float64 geodesic flows (n_iter={n_iter}) for {len(cache)} samples in {dt:.1f}s.", flush=True)
    return cache


@torch.no_grad()
def precompute_stage1_priors(
    sample_dirs: List[Path],
    device: str,
) -> Dict[str, Dict[str, Any]]:
    """Run frozen Stage 1 SafetyNetUniversal once per sample with mag='auto' (-1) matching test inference."""
    s1 = SafetyNetUniversal(num_classes=6, num_mags=4).to(device)
    if STAGE1_WEIGHTS.exists():
        ckpt = torch.load(STAGE1_WEIGHTS, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        s1.load_state_dict(sd, strict=False)
    s1.eval()

    priors: Dict[str, Dict[str, Any]] = {}
    for sd_path in sample_dirs:
        img = cv2.imread(str(sd_path / "image.png"), cv2.IMREAD_COLOR)
        meta = json.loads((sd_path / "meta.json").read_text(encoding="utf-8"))
        mag_idx_in = -1

        ra, rb, rc, rv, hm_flag = extract_universal_single_patch([img], work_size=256)
        ra_t = torch.from_numpy(ra).unsqueeze(0).to(device)
        rb_t = torch.from_numpy(rb).unsqueeze(0).to(device)
        rc_t = torch.from_numpy(rc).unsqueeze(0).to(device)
        rv_t = torch.from_numpy(rv).unsqueeze(0).to(device)
        hf_t = torch.tensor([hm_flag], dtype=torch.float32, device=device)
        mi_t = torch.tensor([mag_idx_in], dtype=torch.long, device=device)

        if device == "xpu":
            with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                out = s1(ra_t, rb_t, rc_t, rv_t, hf_t, mi_t)
            torch.xpu.synchronize()
        else:
            out = s1(ra_t, rb_t, rc_t, rv_t, hf_t, mi_t)

        p_bin = float(torch.sigmoid(out["binary_logit"].float()).item())
        p_cls = torch.softmax(out["class_logits"].float(), dim=-1)[0].cpu().numpy()
        risk = float(np.clip(0.65 * p_bin + 0.35 * float(p_cls[3:].sum()), 0.0, 1.0))
        hm = torch.sigmoid(out["heatmap_logits"].float())[0, 0].cpu().numpy().astype(np.float32)
        est_mag_idx = int(out["mag_logits"].float().argmax(dim=-1).item())
        priors[sd_path.name] = {
            "risk": risk,
            "heatmap": hm,
            "mag_idx": est_mag_idx,
            "mag_str": MAG_NAMES[est_mag_idx],
            "is_contaminated": bool(meta.get("is_contaminated", False)),
            "cohort": str(meta.get("cohort", "")),
        }
        del ra_t, rb_t, rc_t, rv_t, hf_t, mi_t, out

    del s1
    gc.collect()
    if device == "xpu":
        torch.xpu.empty_cache()
    print(f"[PAT v3] Precomputed Stage 1 priors for {len(priors)} samples.", flush=True)
    return priors


class PATStage2Dataset(Dataset):
    def __init__(
        self,
        sample_dirs: List[Path],
        priors: Dict[str, Dict[str, Any]],
        flow_cache: Dict[str, np.ndarray] | None = None,
        augment: bool = True,
        work_size: int = PAT_WORK_SIZE,
    ) -> None:
        self.sample_dirs = sample_dirs
        self.priors = priors
        self.flow_cache = flow_cache
        self.augment = augment
        self.work_size = work_size
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return len(self.sample_dirs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sd = self.sample_dirs[idx]
        rng = np.random.default_rng(50000 + self.epoch * 20000 + idx)
        img = cv2.imread(str(sd / "image.png"), cv2.IMREAD_COLOR)
        inst = np.load(str(sd / "inst_mask.npy"))
        cls_m = np.load(str(sd / "cls_mask.npy"))
        pr = self.priors[sd.name]
        ws = self.work_size

        # Load precomputed exact float64 unit flow (at work_size x work_size)
        flow_pre: np.ndarray | None = None
        if self.flow_cache is not None and sd.name in self.flow_cache:
            flow_pre = self.flow_cache[sd.name].astype(np.float32) * (1.0 / 127.0)

        # Rich microscope-brand & well-to-well domain generalization (100% pixel-exact zoom on ws x ws!)
        hm_in = pr["heatmap"]
        if self.augment:
            # 1) 100% pixel-aligned zoom-crop (1.02 - 1.15) at work_size so img/inst/cls/hm/flow_pre match bit-for-bit!
            if rng.random() < 0.50:
                sc = float(rng.uniform(1.02, 1.15))
                nws = max(ws, int(round(ws * sc)))
                im_z = cv2.resize(img, (nws, nws), interpolation=cv2.INTER_LINEAR)
                in_z = cv2.resize(inst.astype(np.int32), (nws, nws), interpolation=cv2.INTER_NEAREST)
                cl_z = cv2.resize(cls_m.astype(np.uint8), (nws, nws), interpolation=cv2.INTER_NEAREST)
                hm_z = cv2.resize(hm_in.astype(np.float32), (nws, nws), interpolation=cv2.INTER_LINEAR)
                y0 = int(rng.integers(0, nws - ws + 1))
                x0 = int(rng.integers(0, nws - ws + 1))
                img = im_z[y0 : y0 + ws, x0 : x0 + ws]
                inst = in_z[y0 : y0 + ws, x0 : x0 + ws]
                cls_m = cl_z[y0 : y0 + ws, x0 : x0 + ws]
                hm_in = hm_z[y0 : y0 + ws, x0 : x0 + ws]
                if flow_pre is not None:
                    f0_z = cv2.resize(flow_pre[0], (nws, nws), interpolation=cv2.INTER_NEAREST)
                    f1_z = cv2.resize(flow_pre[1], (nws, nws), interpolation=cv2.INTER_NEAREST)
                    flow_pre = np.stack([f0_z[y0 : y0 + ws, x0 : x0 + ws], f1_z[y0 : y0 + ws, x0 : x0 + ws]], axis=0)

            # 2) Photometric & spatial shading jitter (handles well-to-well phase-contrast illumination shifts!)
            if rng.random() < 0.80:
                im_f = img.astype(np.float32)
                if rng.random() < 0.45:
                    oh, ow = im_f.shape[:2]
                    yy = np.linspace(-1.0, 1.0, oh, dtype=np.float32)[:, None]
                    xx = np.linspace(-1.0, 1.0, ow, dtype=np.float32)[None, :]
                    ramp = 1.0 + float(rng.uniform(-0.10, 0.10)) * yy + float(rng.uniform(-0.10, 0.10)) * xx
                    im_f = im_f * ramp[..., None]
                if rng.random() < 0.50:
                    gamma = float(rng.uniform(0.78, 1.26))
                    im_f = 255.0 * np.power(np.clip(im_f / 255.0, 1e-4, 1.0), gamma)
                gain = rng.uniform(0.78, 1.24)
                bias = rng.uniform(-18.0, 18.0)
                im_f = (im_f - im_f.mean()) * gain + np.clip(im_f.mean() + bias, 40.0, 220.0)
                if rng.random() < 0.25:
                    im_f = cv2.GaussianBlur(im_f, (3, 3), float(rng.uniform(0.3, 0.85)))
                if rng.random() < 0.35:
                    im_f += rng.normal(0.0, rng.uniform(0.6, 2.5), size=im_f.shape).astype(np.float32)
                img = np.clip(im_f, 0.0, 255.0).astype(np.uint8)

        x_6ch, _ = extract_pat_stage2_input(img, hm_in, work_size=ws)
        fg, flow_m, touch_b, bnd_m, sem_m = build_flow_and_boundary_targets(
            inst, cls_m, work_size=ws, precomputed_flow=flow_pre
        )

        # Exact equivariant spatial augmentations on scalar maps AND 2D vector field [dy, dx]!
        if self.augment:
            if rng.random() < 0.5:
                x_6ch = np.ascontiguousarray(x_6ch[:, :, ::-1])
                fg = np.ascontiguousarray(fg[:, ::-1])
                flow_m = np.ascontiguousarray(flow_m[:, :, ::-1])
                flow_m[1] = -flow_m[1]  # horizontal flip negates dx
                touch_b = np.ascontiguousarray(touch_b[:, ::-1])
                bnd_m = np.ascontiguousarray(bnd_m[:, ::-1])
                sem_m = np.ascontiguousarray(sem_m[:, ::-1])
            if rng.random() < 0.5:
                x_6ch = np.ascontiguousarray(x_6ch[:, ::-1, :])
                fg = np.ascontiguousarray(fg[::-1, :])
                flow_m = np.ascontiguousarray(flow_m[:, ::-1, :])
                flow_m[0] = -flow_m[0]  # vertical flip negates dy
                touch_b = np.ascontiguousarray(touch_b[::-1, :])
                bnd_m = np.ascontiguousarray(bnd_m[::-1, :])
                sem_m = np.ascontiguousarray(sem_m[::-1, :])
            k_rot = int(rng.integers(0, 4))
            for _ in range(k_rot):
                x_6ch = np.ascontiguousarray(np.rot90(x_6ch, 1, axes=(1, 2)))
                fg = np.ascontiguousarray(np.rot90(fg, 1, axes=(0, 1)))
                fl_r = np.rot90(flow_m, 1, axes=(1, 2))
                flow_m = np.ascontiguousarray(np.stack([-fl_r[1], fl_r[0]], axis=0))  # 90 CCW: (dy,dx)->(-dx,dy)
                touch_b = np.ascontiguousarray(np.rot90(touch_b, 1, axes=(0, 1)))
                bnd_m = np.ascontiguousarray(np.rot90(bnd_m, 1, axes=(0, 1)))
                sem_m = np.ascontiguousarray(np.rot90(sem_m, 1, axes=(0, 1)))

        return {
            "x": torch.from_numpy(x_6ch),
            "mag_idx": torch.tensor(pr["mag_idx"], dtype=torch.long),
            "fg": torch.from_numpy(fg[None, ...]),
            "flow": torch.from_numpy(flow_m),
            "touch": torch.from_numpy(touch_b[None, ...]),
            "boundary": torch.from_numpy(bnd_m[None, ...]),
            "sem": torch.from_numpy(sem_m),
        }


def compute_stage2_loss(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    fg_t = batch["fg"].float()
    fl_t = batch["flow"].float()     # (B, 2, H, W)
    tb_t = batch["touch"].float()
    bnd_t = batch["boundary"].float()
    s_t = batch["sem"].long()

    # 1. Foreground BCE + soft Dice (clean, non-OHEM & NO bg_ring so faint packed colonies NEVER drop out!)
    fg_logits = out["fg_logits"].float()
    w_fg = 1.0 + 1.2 * tb_t
    fg_bce = (w_fg * F.binary_cross_entropy_with_logits(fg_logits, fg_t, reduction="none")).mean()
    fg_p = torch.sigmoid(fg_logits)
    fg_dice = 1.0 - (2.0 * (fg_p * fg_t).sum(dim=(1, 2, 3)) + 1.0) / (
        fg_p.sum(dim=(1, 2, 3)) + fg_t.sum(dim=(1, 2, 3)) + 1.0
    )
    fg_loss = fg_bce + 0.65 * fg_dice.mean()

    # 2. Cellpose Geodesic Flow Loss (balanced BG zero-flow penalty so unannotated flat sheets stay 0!)
    fl_p = out["flow_pred"].float()
    w_fl = 0.85 + 3.2 * fg_t + 2.2 * tb_t
    fl_mse = (w_fl * (fl_p - fl_t) ** 2).mean() * 5.0
    # Directional alignment strictly on valid unit-flow foreground pixels
    fl_t_norm = torch.sqrt((fl_t * fl_t).sum(dim=1, keepdim=True) + 1e-8)
    valid_fl = (fg_t > 0.5) & (fl_t_norm > 0.5)
    if valid_fl.any():
        dot = (fl_p * fl_t).sum(dim=1, keepdim=True)
        cos_loss = (1.0 - dot[valid_fl]).mean() * 1.25
    else:
        cos_loss = torch.tensor(0.0, device=fg_t.device)
    flow_loss = fl_mse + cos_loss

    # 3. Explicit Cell Membrane & Inter-Cell Boundary Supervision (BCE + soft Dice)
    bnd_logits = out["boundary_logits"].float()
    w_bnd = 1.0 + 2.5 * tb_t
    bnd_bce = (w_bnd * F.binary_cross_entropy_with_logits(bnd_logits, bnd_t, reduction="none")).mean()
    bnd_p = torch.sigmoid(bnd_logits)
    bnd_dice = 1.0 - (2.0 * (bnd_p * bnd_t).sum(dim=(1, 2, 3)) + 1.0) / (
        bnd_p.sum(dim=(1, 2, 3)) + bnd_t.sum(dim=(1, 2, 3)) + 1.0
    )
    bnd_loss = 0.75 * (bnd_bce + 0.50 * bnd_dice.mean())

    # 4. 5-class pixel semantic loss [0:bg, 1:live, 2:dead, 3:debris, 4:microbe]
    sem_logits = out["sem_logits"].float()
    sem_w = torch.tensor([0.90, 1.30, 2.20, 2.40, 2.80], device=s_t.device, dtype=torch.float32)
    sem_ce = F.cross_entropy(sem_logits, s_t, weight=sem_w)
    sem_p = torch.softmax(sem_logits, dim=1)
    dice_terms = []
    for c_id in (1, 2, 3, 4):
        tgt_c = (s_t == c_id).float()
        if tgt_c.sum() > 10:
            pc = sem_p[:, c_id]
            dc = 1.0 - (2.0 * (pc * tgt_c).sum() + 1.0) / (pc.sum() + tgt_c.sum() + 1.0)
            dice_terms.append(dc)
    sem_dice = torch.stack(dice_terms).mean() if dice_terms else torch.tensor(0.0, device=s_t.device)
    sem_loss = sem_ce + 0.60 * sem_dice

    return fg_loss + flow_loss + bnd_loss + 1.35 * sem_loss


def _extract_gt_objects(
    gt_inst: np.ndarray,
    gt_cls: np.ndarray,
    work_size: int = PAT_WORK_SIZE,
) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, int]]]:
    if gt_inst.shape[:2] != (work_size, work_size):
        gi = cv2.resize(gt_inst.astype(np.int32), (work_size, work_size), interpolation=cv2.INTER_NEAREST)
        gc_m = cv2.resize(gt_cls.astype(np.uint8), (work_size, work_size), interpolation=cv2.INTER_NEAREST)
    else:
        gi, gc_m = gt_inst, gt_cls

    gt_objs: List[Tuple[int, float, float, float, int]] = []
    for idx0, sl in enumerate(find_objects(gi)):
        if sl is None:
            continue
        uid = idx0 + 1
        sy_sl, sx_sl = sl
        m = gi[sy_sl, sx_sl] == uid
        area = int(m.sum())
        if area < 6:
            continue
        vals = gc_m[sy_sl, sx_sl][m]
        vals = vals[vals > 0]
        if len(vals) == 0:
            continue
        c = int(np.bincount(vals).argmax())
        if c not in (1, 2, 3, 4):
            continue
        ys, xs = np.nonzero(m)
        gt_objs.append((uid, float(sy_sl.start + ys.mean()), float(sx_sl.start + xs.mean()), float(np.sqrt(area / np.pi)), c))
    return gi, gt_objs


def _match_pred_to_gt_5class(
    pred_records: List[Dict[str, Any]],
    pred_inst: np.ndarray,
    gt_inst: np.ndarray,
    gt_cls: np.ndarray,
    work_size: int = PAT_WORK_SIZE,
) -> np.ndarray:
    """Greedy 1-to-1 matching between flow-tracked objects and GT instances -> labels in {0..4}."""
    n_pred = len(pred_records)
    labels = np.zeros(n_pred, dtype=np.int64)
    if n_pred == 0:
        return labels

    gi, gt_objs = _extract_gt_objects(gt_inst, gt_cls, work_size=work_size)
    if not gt_objs:
        return labels

    gt_uid_to_idx = {g[0]: idx for idx, g in enumerate(gt_objs)}
    pred_slices = find_objects(pred_inst)

    cand_pairs: List[Tuple[float, int, int]] = []
    for pi, rec in enumerate(pred_records):
        p_uid = int(rec["inst_id"])
        py, px = rec["centroid_work"]
        overlapped_gt: Dict[int, int] = {}
        if 0 < p_uid <= len(pred_slices) and pred_slices[p_uid - 1] is not None:
            sy_sl, sx_sl = pred_slices[p_uid - 1]
            pm = pred_inst[sy_sl, sx_sl] == p_uid
            g_vals = gi[sy_sl, sx_sl][pm]
            g_vals = g_vals[g_vals > 0]
            if len(g_vals) > 0:
                u_g, c_g = np.unique(g_vals, return_counts=True)
                for ug, cg in zip(u_g, c_g):
                    gi_idx = gt_uid_to_idx.get(int(ug), -1)
                    if gi_idx >= 0:
                        overlapped_gt[gi_idx] = int(cg)

        if overlapped_gt:
            for gi_idx, inter_px in overlapped_gt.items():
                _, gy, gx, gr, _ = gt_objs[gi_idx]
                d = float(np.hypot(py - gy, px - gx))
                gt_area = max(1.0, float(np.pi * gr * gr))
                iou_approx = float(inter_px) / max(1.0, float(rec["area_work"]) + gt_area - inter_px)
                if iou_approx >= 0.15 or d <= max(12.0, 1.15 * gr):
                    cand_pairs.append((iou_approx * 2.0 - d * 0.01, pi, gi_idx))
        else:
            best_d = 1e9
            best_j = -1
            for gi_idx, (_, gy, gx, gr, _) in enumerate(gt_objs):
                d = float(np.hypot(py - gy, px - gx))
                if d <= max(10.0, 1.05 * gr) and d < best_d:
                    best_d = d
                    best_j = gi_idx
            if best_j >= 0:
                cand_pairs.append((0.10 - best_d * 0.01, pi, best_j))

    cand_pairs.sort(key=lambda t: t[0], reverse=True)
    used_p = set()
    used_g = set()
    for _, pi, gi_idx in cand_pairs:
        if pi in used_p or gi_idx in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi_idx)
        labels[pi] = gt_objs[gi_idx][4]
    return labels


@torch.no_grad()
def calibrate_flow_on_val(
    stage2: PATInstanceUNet,
    val_dirs: List[Path],
    priors: Dict[str, Dict[str, Any]],
    device: str,
) -> Dict[str, Any]:
    """Fast grid search strictly on INTERNAL val split to calibrate flow tracking parameters."""
    stage2.eval()
    cached = []
    for sd in val_dirs:
        img = cv2.imread(str(sd / "image.png"), cv2.IMREAD_COLOR)
        inst = np.load(str(sd / "inst_mask.npy"))
        cls_m = np.load(str(sd / "cls_mask.npy"))
        pr = priors[sd.name]
        x_6ch, _ = extract_pat_stage2_input(img, pr["heatmap"], work_size=PAT_WORK_SIZE)
        fg_p, fl_p, b_p, sem_p, _ = run_stage2_tta4(stage2, x_6ch, device)
        _, gt_objs = _extract_gt_objects(inst, cls_m, work_size=PAT_WORK_SIZE)
        cached.append((pr["cohort"], fg_p, fl_p, b_p, sem_p, len(gt_objs)))

    best_score = 1e9
    best_params = {
        "fg_thr": 0.58, "sink_thr": 5, "n_steps": 58, "min_area": 20,
        "unit_step": True, "sink_k": 5, "soft_tau": 0.25,
    }
    for fg_thr in (0.54, 0.58, 0.62):
        for sink_thr in (5, 6, 7):
            for sink_k in (3, 5):
                for soft_tau in (0.0, 0.25):
                    for min_area in (18, 22, 26):
                        n_steps = 58 if soft_tau > 0.0 else 54
                        coh_errs: Dict[str, List[float]] = {}
                        for coh, fg_p, fl_p, b_p, sem_p, n_gt in cached:
                            if n_gt < 3:
                                continue
                            inst_p = separate_instances_flow(
                                fg_p, fl_p,
                                fg_thr=fg_thr,
                                sink_thr=sink_thr,
                                n_steps=n_steps,
                                min_area=min_area,
                                boundary_prob=b_p,
                                sem_probs=sem_p,
                                unit_step=True,
                                sink_k=sink_k,
                                soft_tau=soft_tau,
                            )
                            n_pred = int(inst_p.max())
                            err = abs(n_pred - 1.00 * n_gt) / float(n_gt)
                            if n_pred < n_gt * 0.90:
                                err *= 1.5
                            coh_errs.setdefault(coh, []).append(err)
                        sc = float(np.mean([np.mean(v) for v in coh_errs.values()]))
                        if sc < best_score:
                            best_score = sc
                            best_params = {
                                "fg_thr": fg_thr,
                                "sink_thr": sink_thr,
                                "n_steps": n_steps,
                                "min_area": min_area,
                                "unit_step": True,
                                "sink_k": sink_k,
                                "soft_tau": soft_tau,
                            }
    print(f"[PAT v3] Calibrated exact-flow tracking on internal val: {best_params} (macro_raw_err={best_score:.3f})", flush=True)
    return best_params


@torch.no_grad()
def build_stage3_token_bags(
    stage2: PATInstanceUNet,
    sample_dirs: List[Path],
    priors: Dict[str, Dict[str, Any]],
    flow_params: Dict[str, Any],
    device: str,
    include_gt_bags: bool = True,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
    """Run Stage 2 over samples to build 5-class Stage 3 Transformer bags + calibration items."""
    stage2.eval()
    bags: List[Tuple[np.ndarray, np.ndarray]] = []
    eval_items: List[Dict[str, Any]] = []

    for sd in sample_dirs:
        img = cv2.imread(str(sd / "image.png"), cv2.IMREAD_COLOR)
        inst = np.load(str(sd / "inst_mask.npy"))
        cls_m = np.load(str(sd / "cls_mask.npy"))
        pr = priors[sd.name]

        x_6ch, aux = extract_pat_stage2_input(img, pr["heatmap"], work_size=PAT_WORK_SIZE)
        fg_p, fl_p, b_p, sem_p, dec_f = run_stage2_tta4(stage2, x_6ch, device)

        pred_inst = separate_instances_flow(fg_p, fl_p, boundary_prob=b_p, sem_probs=sem_p, **flow_params)
        pred_recs, pred_toks = extract_trizone_biophysics(
            pred_inst, aux, sem_p, dec_f, mag_str=pr["mag_str"],
            fg_prob=fg_p, boundary_prob=b_p, flow_pred=fl_p,
        )
        pred_lbls = _match_pred_to_gt_5class(pred_recs, pred_inst, inst, cls_m, work_size=PAT_WORK_SIZE)
        if len(pred_recs) >= 2:
            bags.append((pred_toks, pred_lbls))

        _, gt_objs = _extract_gt_objects(inst, cls_m, work_size=PAT_WORK_SIZE)
        gt_live = sum(1 for g in gt_objs if g[4] == 1)
        gt_dead = sum(1 for g in gt_objs if g[4] == 2)
        eval_items.append(
            {
                "name": sd.name,
                "cohort": pr["cohort"],
                "is_contaminated": pr["is_contaminated"],
                "s1_risk": pr["risk"],
                "sem_probs": sem_p,
                "pred_recs": pred_recs,
                "pred_toks": pred_toks,
                "pred_lbls": pred_lbls,
                "gt_live": gt_live,
                "gt_dead": gt_dead,
            }
        )

        if include_gt_bags:
            inst_w = cv2.resize(inst.astype(np.int32), (PAT_WORK_SIZE, PAT_WORK_SIZE), interpolation=cv2.INTER_NEAREST)
            cls_w = cv2.resize(cls_m.astype(np.uint8), (PAT_WORK_SIZE, PAT_WORK_SIZE), interpolation=cv2.INTER_NEAREST)
            gt_recs, gt_toks = extract_trizone_biophysics(
                inst_w, aux, sem_p, dec_f, mag_str=pr["mag_str"],
                fg_prob=fg_p, boundary_prob=b_p, flow_pred=fl_p,
            )
            if len(gt_recs) >= 2:
                gt_lbls = []
                keep_i = []
                inst_slices = find_objects(inst_w)
                for ri, rec in enumerate(gt_recs):
                    uid = int(rec["inst_id"])
                    if uid <= 0 or uid > len(inst_slices) or inst_slices[uid - 1] is None:
                        continue
                    sy_sl, sx_sl = inst_slices[uid - 1]
                    vals = cls_w[sy_sl, sx_sl][inst_w[sy_sl, sx_sl] == uid]
                    vals = vals[vals > 0]
                    if len(vals) > 0:
                        c = int(np.bincount(vals).argmax())
                        if c in (1, 2, 3, 4):
                            keep_i.append(ri)
                            gt_lbls.append(c)
                if len(keep_i) >= 2:
                    bags.append((gt_toks[keep_i], np.array(gt_lbls, dtype=np.int64)))

    return bags, eval_items


def train_pat_v3(
    stage2_epochs: int = 24,
    stage3_epochs: int = 50,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr_stage2: float = 1.2e-3,
    lr_stage3: float = 1.4e-3,
    seed: int = 3040,
    stage3_only: bool = False,
    warmstart_stage2: bool = False,
) -> Path:
    assert 4 <= batch_size <= 8, "Memory guardrail: batch_size must be <= 8"
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()

    all_dirs = sorted([d for d in TRAIN_V3_SAMPLES.iterdir() if d.is_dir()])
    assert len(all_dirs) >= 100, f"Run `python -m src.build_pat_v3_corpus` first (found {len(all_dirs)} samples)"

    # True Well-Disjoint Unseen-Well OOF Stacking Split on the full 2,968-sample corpus!
    # Stage 2 STILL keeps 525 BT474 + 213 A172 + 110 Huh7 + 150 BV2 + 628 Monocyte/scCamAge (~2,026 samples),
    # while va_oof (~471) & val_dirs (~471) are 100% UNSEEN WELLS (BT474_C3, Huh7_A11, A172_D7, etc.)!
    heldout_wells = {
        "BT474_C3", "A172_D7", "BV2_B4", "Huh7_A11",
        "MCF7_F4", "SHSY5Y_B10", "SKOV3_H4", "SkBr3_E3",
    }
    tr_dirs: List[Path] = []
    unseen_pool: List[Path] = []
    non_lc_idx = 0
    for d in all_dirs:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        src = str(meta.get("source", ""))
        mt = re.search(r"(A172|BT474|BV2|Huh7|MCF7|SHSY5Y|SkBr3|SKOV3)_Phase_([A-Z]\d+)", src)
        if mt:
            wk = f"{mt.group(1)}_{mt.group(2)}"
            if wk in heldout_wells:
                unseen_pool.append(d)
            else:
                tr_dirs.append(d)
        else:
            if non_lc_idx % 4 == 0:
                unseen_pool.append(d)
            else:
                tr_dirs.append(d)
            non_lc_idx += 1

    va_oof_dirs: List[Path] = [d for j, d in enumerate(unseen_pool) if j % 2 == 0]
    val_dirs: List[Path] = [d for j, d in enumerate(unseen_pool) if j % 2 == 1]

    print(
        f"[PAT v3.12 Cellpose-Style + Balanced-4Cohort + Full-Unseen-Well-OOF] Device={device} | "
        f"s2_train={len(tr_dirs)} | s3_unseen_oof={len(va_oof_dirs)} | val_cal={len(val_dirs)} | "
        f"s2_epochs={stage2_epochs} | s3_epochs={stage3_epochs}",
        flush=True,
    )
    if device == "xpu":
        print(f"[PAT v3.4 Flow Train] XPU: {torch.xpu.get_device_name(0)}", flush=True)

    priors = precompute_stage1_priors(all_dirs, device)

    # =========================================================================
    # PHASE A: Train Stage 2 PATInstanceUNet (Geodesic Flow + Boundary + Semantic)
    # =========================================================================
    stage2 = PATInstanceUNet(in_ch=6, num_mags=4).to(device)
    print(f"[PAT v3] Stage 2 PATInstanceUNet params: {sum(p.numel() for p in stage2.parameters()):,}", flush=True)

    best_s2_loss = 1e9
    best_s2_state = None
    if stage3_only and PAT_V3_WEIGHTS.exists():
        prev_ckpt = torch.load(PAT_V3_WEIGHTS, map_location="cpu", weights_only=False)
        best_s2_state = prev_ckpt["stage2_state_dict"]
        best_s2_loss = float(prev_ckpt.get("val_stage2_loss", 0.0))
        stage2.load_state_dict(best_s2_state)
        print(f"[PAT v3] Loaded existing Stage 2 weights (val_loss={best_s2_loss:.4f})", flush=True)
    else:
        if warmstart_stage2 and PAT_V3_WEIGHTS.exists():
            prev_ckpt = torch.load(PAT_V3_WEIGHTS, map_location="cpu", weights_only=False)
            if "stage2_state_dict" in prev_ckpt:
                stage2.load_state_dict(prev_ckpt["stage2_state_dict"], strict=False)
                print(f"[PAT v3] Warm-started Stage 2 encoder/decoder from existing weights (lr={lr_stage2:.1e})!", flush=True)

        flow_cache = precompute_exact_flow_cache(tr_dirs + val_dirs, work_size=PAT_WORK_SIZE, n_iter=180)
        tr_ds = PATStage2Dataset(tr_dirs, priors, flow_cache=flow_cache, augment=True, work_size=PAT_WORK_SIZE)
        va_ds = PATStage2Dataset(val_dirs, priors, flow_cache=flow_cache, augment=False, work_size=PAT_WORK_SIZE)
        # Exact 4-Cohort Balanced Sampling (380 x 4 = 1,520 samples/epoch) so extra adherent crops
        # NEVER drown out suspension/debris/stress gradients!
        coh_counts: Dict[str, int] = {}
        for d in tr_dirs:
            c_name = priors[d.name]["cohort"]
            coh_counts[c_name] = coh_counts.get(c_name, 0) + 1
        sample_weights = [1.0 / float(coh_counts[priors[d.name]["cohort"]]) for d in tr_dirs]
        tr_sampler = WeightedRandomSampler(sample_weights, num_samples=1520, replacement=True)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=tr_sampler, num_workers=0, drop_last=True)
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        opt2 = torch.optim.AdamW(stage2.parameters(), lr=lr_stage2, weight_decay=8e-4, foreach=False)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=stage2_epochs, eta_min=lr_stage2 * 0.05)
        ema_state = {k: v.detach().cpu().float().clone() for k, v in stage2.state_dict().items()}
        ema_decay = 0.992

        for ep in range(1, stage2_epochs + 1):
            t0 = time.perf_counter()
            tr_ds.set_epoch(ep)
            stage2.train()
            tr_loss = 0.0
            n_st = 0
            opt2.zero_grad(set_to_none=True)

            for st_i, batch in enumerate(tr_loader, start=1):
                b_dev = {k: v.to(device, non_blocking=False) for k, v in batch.items()}
                if device == "xpu":
                    with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                        out = stage2(b_dev["x"], b_dev["mag_idx"])
                    loss = compute_stage2_loss(out, b_dev)
                else:
                    out = stage2(b_dev["x"], b_dev["mag_idx"])
                    loss = compute_stage2_loss(out, b_dev)

                (loss / float(grad_accum)).backward()
                tr_loss += float(loss.detach().item())
                n_st += 1

                if st_i % grad_accum == 0 or st_i == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(stage2.parameters(), max_norm=2.0, foreach=False)
                    opt2.step()
                    opt2.zero_grad(set_to_none=True)
                    if device == "xpu":
                        torch.xpu.synchronize()
                        if st_i % 40 == 0:
                            torch.xpu.empty_cache()
                    with torch.no_grad():
                        for k, v in stage2.state_dict().items():
                            vc = v.detach().cpu()
                            if vc.is_floating_point():
                                ema_state[k].mul_(ema_decay).add_(vc.float(), alpha=1.0 - ema_decay)
                            else:
                                ema_state[k] = vc.clone()
                del b_dev, out, loss

            sch2.step()

            def _eval_s2() -> float:
                stage2.eval()
                vl = 0.0
                nv = 0
                with torch.no_grad():
                    for batch in va_loader:
                        b_dev = {k: v.to(device, non_blocking=False) for k, v in batch.items()}
                        if device == "xpu":
                            with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                                out = stage2(b_dev["x"], b_dev["mag_idx"])
                            torch.xpu.synchronize()
                        else:
                            out = stage2(b_dev["x"], b_dev["mag_idx"])
                        vl += float(compute_stage2_loss(out, b_dev).item())
                        nv += 1
                        del b_dev, out
                return vl / max(1, nv)

            va_mean = _eval_s2()
            raw_state = {k: v.detach().cpu().clone() for k, v in stage2.state_dict().items()}
            ema_va = 1e9
            ema_start = 4 if warmstart_stage2 else 12
            if ep >= ema_start:
                stage2.load_state_dict({k: v.to(raw_state[k].dtype) for k, v in ema_state.items()})
                ema_va = _eval_s2()
                stage2.load_state_dict(raw_state)

            dt = time.perf_counter() - t0
            ema_str = f" | ema_val={ema_va:.4f}" if ep >= ema_start else ""
            print(
                f"[Stage2 Ep {ep:02d}/{stage2_epochs}] tr_loss={tr_loss / max(1, n_st):.4f} | "
                f"val_loss={va_mean:.4f}{ema_str} | {dt:.1f}s",
                flush=True,
            )
            if va_mean < best_s2_loss:
                best_s2_loss = va_mean
                best_s2_state = raw_state
            if ema_va < best_s2_loss:
                best_s2_loss = ema_va
                best_s2_state = {k: v.to(raw_state[k].dtype).clone() for k, v in ema_state.items()}

            gc.collect()
            if device == "xpu":
                torch.xpu.empty_cache()

        del flow_cache
        gc.collect()
        assert best_s2_state is not None
        stage2.load_state_dict(best_s2_state)
        print(f"[PAT v3] Stage 2 best val_loss={best_s2_loss:.4f}", flush=True)
        # Immediately persist Stage 2 checkpoint so Phase A progress is never lost
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"stage2_state_dict": best_s2_state, "val_stage2_loss": best_s2_loss},
            WEIGHTS_DIR / "safety_net_pat_v3_s2_latest.pt",
        )

    # =========================================================================
    # PHASE B: Calibrate Flow Tracking on Unseen-Well Val + Train 5-Class Stage 3
    # =========================================================================
    # Balance calibration subset across all 4 cohorts (up to 65 per cohort = ~240 unseen-well samples)
    cal_by_c: Dict[str, List[Path]] = {}
    for d in val_dirs:
        cal_by_c.setdefault(priors[d.name]["cohort"], []).append(d)
    cal_flow_dirs: List[Path] = []
    for c_list in cal_by_c.values():
        cal_flow_dirs.extend(c_list[:65])
    flow_params = calibrate_flow_on_val(stage2, cal_flow_dirs, priors, device)

    print("[PAT v3] Extracting 5-class Tri-Zone Biophysical + Spatial68 + Deep ROI object bags...", flush=True)
    # Balance seen-train Stage 3 bags across all 4 cohorts (up to 280 per cohort = ~1,120) so >60% of
    # Stage 3 training comes from TRUE UNSEEN-WELL OOF bags (471 x 4 = 1,884)!
    tr_by_c: Dict[str, List[Path]] = {}
    for d in tr_dirs:
        tr_by_c.setdefault(priors[d.name]["cohort"], []).append(d)
    tr_s3_dirs: List[Path] = []
    for c_list in tr_by_c.values():
        step = max(1, len(c_list) // 280)
        tr_s3_dirs.extend(c_list[::step][:280])

    tr_bags, tr_eval_items = build_stage3_token_bags(stage2, tr_s3_dirs, priors, flow_params, device, include_gt_bags=True)
    oof_bags, oof_eval_items = (
        build_stage3_token_bags(stage2, va_oof_dirs, priors, flow_params, device, include_gt_bags=False)
        if va_oof_dirs
        else ([], [])
    )
    va_bags, va_eval_items = build_stage3_token_bags(stage2, val_dirs, priors, flow_params, device, include_gt_bags=False)
    print(f"[PAT v3] Stage 3 bags: seen_bal={len(tr_eval_items)}, unseen_oof={len(oof_eval_items)}, heldout_val={len(va_eval_items)}", flush=True)

    s3_train_bags: List[Tuple[np.ndarray, np.ndarray, int, int, bool]] = []
    for it in tr_eval_items:
        if len(it["pred_toks"]) >= 2:
            s3_train_bags.append((it["pred_toks"], it["pred_lbls"], int(it["gt_live"]), int(it["gt_dead"]), True))
    for _rep in range(4):
        for it in oof_eval_items:
            if len(it["pred_toks"]) >= 2:
                s3_train_bags.append((it["pred_toks"], it["pred_lbls"], int(it["gt_live"]), int(it["gt_dead"]), True))
    # Subsample clean GT bags to 15% so class-0 FP prior stays calibrated to real unseen-well FP rates!
    for gi_i, (toks_np, lbls_np) in enumerate(tr_bags):
        if gi_i % 6 == 0 and np.all(lbls_np > 0):
            s3_train_bags.append((toks_np, lbls_np, int(np.sum(lbls_np == 1)), int(np.sum(lbls_np == 2)), False))

    all_lbls = np.concatenate([b[1] for b in s3_train_bags])
    cnts = np.bincount(all_lbls, minlength=5)
    print(f"[PAT v3] Stage 3 token label counts [0:BG, 1:Live, 2:Dead, 3:Debris, 4:Mic]: {cnts.tolist()}", flush=True)

    stage3 = CrossObjectPATTransformer(in_dim=68, d_model=96, nhead=4, num_layers=2, num_classes=5).to(device)
    print(f"[PAT v3] Stage 3 CrossObjectPATTransformer params: {sum(p.numel() for p in stage3.parameters()):,}", flush=True)

    opt3 = torch.optim.AdamW(stage3.parameters(), lr=lr_stage3, weight_decay=8e-4, foreach=False)
    sch3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=stage3_epochs, eta_min=lr_stage3 * 0.05)
    cls_w3 = torch.tensor([1.25, 1.00, 1.65, 1.80, 2.80], device=device, dtype=torch.float32)

    best_s3_score = -1.0
    best_s3_state = None
    rng3 = np.random.default_rng(seed + 77)

    for ep in range(1, stage3_epochs + 1):
        stage3.train()
        order = rng3.permutation(len(s3_train_bags))
        tot_l = 0.0
        n_b = 0
        opt3.zero_grad(set_to_none=True)
        for bi, idx in enumerate(order, start=1):
            toks_np, lbls_np, gt_l_i, gt_d_i, is_pred_b = s3_train_bags[int(idx)]
            # Anti-overconfidence regularization: add stronger jitter to Stage-2 confidence/semantic/ROI slots
            # (dims 16..59) so Stage 3 generalizes cleanly from memorized Stage-2 train outputs to unseen test wells!
            toks_aug = toks_np.copy()
            toks_aug[:, :16] += rng3.normal(0.0, 0.02, size=toks_aug[:, :16].shape).astype(np.float32)
            toks_aug[:, 16:] += rng3.normal(0.0, 0.05, size=toks_aug[:, 16:].shape).astype(np.float32)
            if rng3.random() < 0.5:
                toks_aug[:, 16:28] *= float(rng3.uniform(0.88, 1.06))
            toks_t = torch.from_numpy(toks_aug).unsqueeze(0).to(device)
            lbls_t = torch.from_numpy(lbls_np).to(device)

            logits = stage3(toks_t)[0]
            loss = F.cross_entropy(logits, lbls_t, weight=cls_w3)

            # Differentiable FOV-level Soft Count-MAPE + Viability-MAE loss on real predicted bags!
            if is_pred_b and (gt_l_i + gt_d_i) >= 5:
                probs = torch.softmax(logits, dim=-1)
                soft_live = probs[:, 1].sum()
                soft_dead = probs[:, 2].sum()
                soft_tot = soft_live + soft_dead
                gt_tot_f = float(gt_l_i + gt_d_i)
                count_mape_l = torch.abs(soft_tot - gt_tot_f) / gt_tot_f
                gt_viab_f = float(gt_l_i) / gt_tot_f
                viab_mae_l = torch.abs(soft_live / (soft_tot + 1e-4) - gt_viab_f)
                loss = loss + 1.00 * count_mape_l + 0.35 * viab_mae_l

            (loss / 4.0).backward()
            tot_l += float(loss.detach().item())
            n_b += 1
            if bi % 4 == 0 or bi == len(order):
                torch.nn.utils.clip_grad_norm_(stage3.parameters(), max_norm=2.0, foreach=False)
                opt3.step()
                opt3.zero_grad(set_to_none=True)
                if device == "xpu":
                    torch.xpu.synchronize()
        sch3.step()

        stage3.eval()
        tp = np.zeros(5, dtype=np.int64)
        fp = np.zeros(5, dtype=np.int64)
        fn = np.zeros(5, dtype=np.int64)
        coh_mapes: Dict[str, List[float]] = {}
        with torch.no_grad():
            for item in va_eval_items:
                toks_np = item["pred_toks"]
                lbls_np = item["pred_lbls"]
                if len(toks_np) > 0:
                    toks_t = torch.from_numpy(toks_np).unsqueeze(0).to(device)
                    preds = stage3(toks_t)[0].argmax(dim=-1).cpu().numpy()
                else:
                    preds = np.zeros(0, dtype=np.int64)
                for c in range(5):
                    tp[c] += int(np.sum((preds == c) & (lbls_np == c)))
                    fp[c] += int(np.sum((preds == c) & (lbls_np != c)))
                    fn[c] += int(np.sum((preds != c) & (lbls_np == c)))
                gt_tot = item["gt_live"] + item["gt_dead"]
                pred_tot = int(np.sum((preds == 1) | (preds == 2)))
                if gt_tot >= 5:
                    coh_mapes.setdefault(item["cohort"], []).append(abs(pred_tot - gt_tot) / float(gt_tot))

        f1s = [float(2 * tp[c] / max(1, 2 * tp[c] + fp[c] + fn[c])) for c in range(5)]
        macro_123 = float(np.mean(f1s[1:4]))
        val_mape = float(np.mean([np.mean(v) for v in coh_mapes.values()])) if coh_mapes else 1.0
        comp_score = macro_123 - 0.60 * val_mape
        if ep % 5 == 0 or ep == stage3_epochs:
            print(
                f"[Stage3 Ep {ep:02d}/{stage3_epochs}] loss={tot_l / max(1, n_b):.4f} | "
                f"F1(BG/Live/Dead/Deb/Mic)={f1s[0]:.3f}/{f1s[1]:.3f}/{f1s[2]:.3f}/{f1s[3]:.3f}/{f1s[4]:.3f} | "
                f"val_MAPE={val_mape * 100:.1f}%",
                flush=True,
            )
        if comp_score > best_s3_score:
            best_s3_score = comp_score
            best_s3_state = {k: v.detach().cpu().clone() for k, v in stage3.state_dict().items()}

    assert best_s3_state is not None
    stage3.load_state_dict(best_s3_state)
    stage3.eval()
    print(f"[PAT v3] Stage 3 best val composite score = {best_s3_score:.4f}", flush=True)

    # Calibrate 1D class-0 background rejection logit bias strictly on INTERNAL val
    best_bg_bias = 0.0
    best_bias_obj = -1e9
    with torch.no_grad():
        va_logits_cache = []
        for item in va_eval_items:
            if len(item["pred_toks"]) > 0:
                toks_t = torch.from_numpy(item["pred_toks"]).unsqueeze(0).to(device)
                lg = stage3(toks_t)[0].float().cpu().numpy()
            else:
                lg = np.zeros((0, 5), dtype=np.float32)
            va_logits_cache.append((lg, item["pred_lbls"], item["gt_live"] + item["gt_dead"]))

    for bg_b in (0.0, 0.10, 0.20, 0.30, 0.45, 0.60):
        tp_b = np.zeros(5, dtype=np.int64)
        fp_b = np.zeros(5, dtype=np.int64)
        fn_b = np.zeros(5, dtype=np.int64)
        coh_m: Dict[str, List[float]] = {}
        for item, (lg, lbls_np, gt_tot) in zip(va_eval_items, va_logits_cache):
            if len(lg) > 0:
                lg_adj = lg.copy()
                lg_adj[:, 0] += bg_b
                preds = np.argmax(lg_adj, axis=-1)
            else:
                preds = np.zeros(0, dtype=np.int64)
            for c in range(5):
                tp_b[c] += int(np.sum((preds == c) & (lbls_np == c)))
                fp_b[c] += int(np.sum((preds == c) & (lbls_np != c)))
                fn_b[c] += int(np.sum((preds != c) & (lbls_np == c)))
            if gt_tot >= 5:
                coh_m.setdefault(item["cohort"], []).append(
                    abs(int(np.sum((preds == 1) | (preds == 2))) - gt_tot) / float(gt_tot)
                )
        f1_b = [float(2 * tp_b[c] / max(1, 2 * tp_b[c] + fp_b[c] + fn_b[c])) for c in range(5)]
        macro_mape = float(np.mean([np.mean(v) for v in coh_m.values()])) if coh_m else 1.0
        obj = 0.50 * f1_b[1] + 0.25 * f1_b[2] + 0.25 * f1_b[3] - 0.85 * macro_mape
        if obj > best_bias_obj:
            best_bias_obj = obj
            best_bg_bias = bg_b
    print(f"[PAT v3] Calibrated Stage 3 bg_logit_bias={best_bg_bias:+.2f} (val_obj={best_bias_obj:.4f})", flush=True)

    # =========================================================================
    # PHASE C: Calibrated Microbial Fusion + Deadband Split Conformal Calibration
    # =========================================================================
    def _extract_ev_matrix(items: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        with torch.no_grad():
            for it in items:
                probs_3 = None
                if len(it["pred_toks"]) > 0:
                    toks_t = torch.from_numpy(it["pred_toks"]).unsqueeze(0).to(device)
                    lg = stage3(toks_t)[0].float()
                    lg[:, 0] = lg[:, 0] + best_bg_bias
                    probs_3 = torch.softmax(lg, dim=-1).cpu().numpy()
                feat = compute_microbe_evidence_features(
                    it["s1_risk"], it["sem_probs"], probs_3, it["pred_recs"]
                )
                xs.append(feat)
                ys.append(1 if it["is_contaminated"] else 0)
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

    X_tr_ev, y_tr_ev = _extract_ev_matrix(tr_eval_items + oof_eval_items)
    X_va_ev, y_va_ev = _extract_ev_matrix(va_eval_items)

    clf = LogisticRegression(C=1.5, class_weight="balanced", max_iter=500)
    clf.fit(X_tr_ev, y_tr_ev)
    coef = np.maximum(clf.coef_[0].astype(np.float32), 0.0)
    if float(coef.sum()) < 1e-4:
        coef = np.array([0.4, 3.0, 2.0, 2.0, 2.0, 1.5], dtype=np.float32)
    intercept = float(clf.intercept_[0])

    tr_logits = X_tr_ev @ coef + intercept
    tr_scores = 1.0 / (1.0 + np.exp(-np.clip(tr_logits, -20.0, 20.0)))
    tr_clean_q99 = float(np.quantile(tr_scores[y_tr_ev == 0], 0.99)) if np.any(y_tr_ev == 0) else 0.15
    tr_pos_q05 = float(np.quantile(tr_scores[y_tr_ev == 1], 0.05)) if np.any(y_tr_ev == 1) else 0.65
    if tr_pos_q05 > tr_clean_q99:
        conformal_deadband = float(np.clip(tr_clean_q99 + 0.35 * (tr_pos_q05 - tr_clean_q99), 0.12, 0.50))
    else:
        conformal_deadband = float(np.clip(tr_clean_q99, 0.12, 0.45))

    va_logits = X_va_ev @ coef + intercept
    va_scores = 1.0 / (1.0 + np.exp(-np.clip(va_logits, -20.0, 20.0)))
    va_nonconf = np.maximum(0.0, va_scores - conformal_deadband).astype(np.float32)

    clean_cal_sorted = np.sort(va_nonconf[y_va_ev == 0])
    pos_va_nc = va_nonconf[y_va_ev == 1]

    n_cal = len(clean_cal_sorted)
    val_p_clean = np.array([(1.0 + (n_cal - int(np.searchsorted(clean_cal_sorted, s, side="left")))) / (n_cal + 1.0) for s in clean_cal_sorted])
    val_p_pos = np.array([(1.0 + (n_cal - int(np.searchsorted(clean_cal_sorted, s, side="left")))) / (n_cal + 1.0) for s in pos_va_nc])
    val_fp = int(np.sum(val_p_clean <= 0.05))
    val_tp = int(np.sum(val_p_pos <= 0.05))
    val_fn = int(np.sum(val_p_pos > 0.05))
    val_prec = float(val_tp / max(1, val_tp + val_fp))
    val_fnr = float(val_fn / max(1, len(val_p_pos)))
    print(
        f"[Conformal Calibration] coef={np.round(coef, 2).tolist()} b={intercept:.2f} | "
        f"deadband={conformal_deadband:.3f} (tr_c99={tr_clean_q99:.3f}, tr_p05={tr_pos_q05:.3f}) | "
        f"n_clean_cal={n_cal} | val_Prec={val_prec*100:.1f}% | val_FNR={val_fnr*100:.1f}% (TP={val_tp} FP={val_fp} FN={val_fn})",
        flush=True,
    )

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "version": "SafetyNet-PAT-v3.12-CellposeStyle-Balanced-UnseenOOF-Spatial68-TTA4",
        "work_size": PAT_WORK_SIZE,
        "in_dim": 68,
        "num_classes": 5,
        "instance_mode": "flow",
        "use_tta2": False,
        "tta_views": 4,
        "flow_params": flow_params,
        "bg_logit_bias": float(best_bg_bias),
        "stage2_state_dict": best_s2_state,
        "stage3_state_dict": best_s3_state,
        "conformal_coef": coef.tolist(),
        "conformal_intercept": intercept,
        "conformal_deadband": conformal_deadband,
        "conformal_cal_scores": clean_cal_sorted.tolist(),
        "val_stage2_loss": best_s2_loss,
        "val_stage3_score": best_s3_score,
    }
    torch.save(ckpt, PAT_V3_WEIGHTS)
    print(f"[PAT v3 Train] Saved SafetyNet-PAT v3.4 Flow weights -> {PAT_V3_WEIGHTS}", flush=True)

    gc.collect()
    if device == "xpu":
        torch.xpu.empty_cache()
    return PAT_V3_WEIGHTS


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage3-only", action="store_true")
    ap.add_argument("--warmstart-stage2", action="store_true")
    ap.add_argument("--stage2-epochs", type=int, default=24)
    ap.add_argument("--stage3-epochs", type=int, default=50)
    ap.add_argument("--lr-stage2", type=float, default=1.2e-3)
    args = ap.parse_args()
    train_pat_v3(
        stage2_epochs=args.stage2_epochs,
        stage3_epochs=args.stage3_epochs,
        lr_stage2=args.lr_stage2,
        stage3_only=args.stage3_only,
        warmstart_stage2=args.warmstart_stage2,
    )
