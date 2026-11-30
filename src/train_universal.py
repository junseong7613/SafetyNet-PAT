"""
Training script for SafetyNetUniversal (v2.0) on Intel Arc 130V XPU.

Hardware Guardrails (GEMINI.md v2.0):
  - PyTorch xpu with torch.amp.autocast("xpu", dtype=torch.float16)
  - AdamW(foreach=False) + torch.xpu.synchronize()
  - batch_size <= 8 (batch_size=4, grad_accum=2), num_workers=0
  - gc.collect() + torch.xpu.empty_cache() after every epoch
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.features_universal import WORK_SIZE
from src.model_universal import MAG_CLASSES, SafetyNetUniversal, UNIVERSAL_CLASSES
from src.universal_dataset import UniversalMicroscopyDataset, load_public_train_pools


WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
UNIVERSAL_WEIGHTS_PATH = WEIGHTS_DIR / "safety_net_universal.pt"
LV1_WEIGHTS_PATH = WEIGHTS_DIR / "safety_net_abc.pt"


def get_device() -> str:
    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"


def split_train_val_pools(pools: Dict[str, List[Path]], val_frac: float = 0.12):
    """Stratified stride split across sorted filenames so all sources appear in both tr and val."""
    tr_pools, va_pools = {}, {}
    stride = max(2, int(round(1.0 / max(1e-3, val_frac))))
    for k, plist in pools.items():
        if len(plist) <= 5:
            tr_pools[k] = plist
            va_pools[k] = plist
        else:
            va = [p for i, p in enumerate(plist) if i % stride == 0]
            tr = [p for i, p in enumerate(plist) if i % stride != 0]
            tr_pools[k] = tr
            va_pools[k] = va
    return tr_pools, va_pools


def compute_universal_loss(
    out: Dict[str, torch.Tensor],
    binary_label: torch.Tensor,
    class_label: torch.Tensor,
    mag_label: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: float = 1.85,
) -> Dict[str, torch.Tensor]:
    # 1. Binary contamination loss
    pw = torch.tensor([pos_weight], device=binary_label.device, dtype=torch.float32)
    bin_loss = F.binary_cross_entropy_with_logits(
        out["binary_logit"].float(), binary_label.float(), pos_weight=pw
    )

    # 2. 6-class semantic loss: [adherent_clean, suspension_clean, debris, bacteria, yeast, fungi]
    cls_weights = torch.tensor(
        [1.45, 1.60, 1.60, 1.80, 1.75, 1.60],
        device=class_label.device,
        dtype=torch.float32,
    )
    cls_loss = F.cross_entropy(out["class_logits"].float(), class_label, weight=cls_weights)

    # 3. Magnification estimation loss (4x, 10x, 20x, 40x)
    mag_loss = F.cross_entropy(out["mag_logits"].float(), mag_label)

    # 4. Spatial heatmap loss (weighted BCE + positive Dice + negative peak suppression)
    hm_logits = out["heatmap_logits"].float()
    hm_target = mask.float()
    hm_pw = torch.tensor([3.5], device=hm_logits.device, dtype=torch.float32)
    hm_bce = F.binary_cross_entropy_with_logits(hm_logits, hm_target, pos_weight=hm_pw)

    hm_prob = torch.sigmoid(hm_logits)
    inter = (hm_prob * hm_target).sum(dim=(1, 2, 3))
    denom = hm_prob.sum(dim=(1, 2, 3)) + hm_target.sum(dim=(1, 2, 3)) + 1.0
    pos_mask = (binary_label > 0.5).float()
    dice_per = 1.0 - (2.0 * inter + 1.0) / denom
    pos_dice = (dice_per * pos_mask).sum() / (pos_mask.sum() + 1e-6)

    neg_peak = hm_prob.flatten(1).max(dim=1).values
    neg_loss = (neg_peak * (1.0 - pos_mask)).sum() / ((1.0 - pos_mask).sum() + 1e-6)

    hm_loss = hm_bce + 0.45 * pos_dice + 0.40 * neg_loss
    total = bin_loss + 0.50 * cls_loss + 0.25 * mag_loss + 0.55 * hm_loss
    return {
        "total": total,
        "bin": bin_loss,
        "cls": cls_loss,
        "mag": mag_loss,
        "hm": hm_loss,
    }


@torch.no_grad()
def evaluate_universal_val(
    model: SafetyNetUniversal,
    loader: DataLoader,
    device: str,
    calibrate_threshold: bool = False,
) -> Dict[str, float]:
    model.eval()
    all_scores, all_bin, all_cls, all_mag_pred, all_mag_true = [], [], [], [], []
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        ra = batch["route_a"].to(device, non_blocking=False)
        rb = batch["route_b"].to(device, non_blocking=False)
        rc = batch["route_c"].to(device, non_blocking=False)
        rv = batch["ruler_vec"].to(device, non_blocking=False)
        hm_flag = batch["has_motion"].to(device, non_blocking=False)
        mi = batch["mag_input"].to(device, non_blocking=False)
        ml = batch["mag_label"].to(device, non_blocking=False)
        bl = batch["binary_label"].to(device, non_blocking=False)
        cl = batch["class_label"].to(device, non_blocking=False)
        mk = batch["mask"].to(device, non_blocking=False)

        if device == "xpu":
            with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                out = model(ra, rb, rc, rv, hm_flag, mi)
            torch.xpu.synchronize()
        else:
            out = model(ra, rb, rc, rv, hm_flag, mi)

        losses = compute_universal_loss(out, bl, cl, ml, mk)
        total_loss += float(losses["total"].item())
        n_batches += 1

        p_bin = torch.sigmoid(out["binary_logit"].float())
        p_cls = torch.softmax(out["class_logits"].float(), dim=-1)
        p_contam = p_cls[:, 3:].sum(dim=-1)
        score = 0.65 * p_bin + 0.35 * p_contam

        all_scores.append(score.cpu().numpy())
        all_bin.append(bl.cpu().numpy())
        all_cls.append(cl.cpu().numpy())
        all_mag_pred.append(out["mag_logits"].float().argmax(dim=-1).cpu().numpy())
        all_mag_true.append(ml.cpu().numpy())

    scores = np.concatenate(all_scores)
    y_bin = np.concatenate(all_bin)
    y_cls = np.concatenate(all_cls)
    mag_p = np.concatenate(all_mag_pred)
    mag_t = np.concatenate(all_mag_true)

    pos_m = y_bin > 0.5
    adh_m = y_cls == 0
    susp_m = y_cls == 1
    deb_m = y_cls == 2

    best_thr = 0.50
    if calibrate_threshold:
        best_cost = 1e9
        for cand_thr in (0.40, 0.42, 0.44, 0.46, 0.48, 0.50):
            pr = (scores >= cand_thr).astype(np.float32)
            fn_c = float(np.mean(pr[pos_m] < 0.5)) if np.any(pos_m) else 0.0
            afp_c = float(np.mean(pr[adh_m] >= 0.5)) if np.any(adh_m) else 0.0
            sfp_c = float(np.mean(pr[susp_m] >= 0.5)) if np.any(susp_m) else 0.0
            dfp_c = float(np.mean(pr[deb_m] >= 0.5)) if np.any(deb_m) else 0.0
            # Safety-net cost strictly on internal public_train val split
            cost = 3.5 * fn_c + 1.3 * afp_c + 1.5 * sfp_c + 1.2 * dfp_c
            if cost < best_cost:
                best_cost = cost
                best_thr = cand_thr

    preds = (scores >= best_thr).astype(np.float32)
    fn_rate = float(np.mean(preds[pos_m] < 0.5)) if np.any(pos_m) else 0.0
    adh_fp = float(np.mean(preds[adh_m] >= 0.5)) if np.any(adh_m) else 0.0
    susp_fp = float(np.mean(preds[susp_m] >= 0.5)) if np.any(susp_m) else 0.0
    deb_fp = float(np.mean(preds[deb_m] >= 0.5)) if np.any(deb_m) else 0.0
    mag_acc = float(np.mean(mag_p == mag_t))
    acc = float(np.mean(preds == y_bin))

    rec = {}
    for c_idx, cname in ((3, "bacteria"), (4, "yeast"), (5, "fungi")):
        cm = y_cls == c_idx
        rec[cname] = float(np.mean(preds[cm] >= 0.5)) if np.any(cm) else 1.0

    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_acc": acc,
        "fn_rate": fn_rate,
        "adh_fp": adh_fp,
        "susp_fp": susp_fp,
        "deb_fp": deb_fp,
        "mag_acc": mag_acc,
        "rec_b": rec["bacteria"],
        "rec_y": rec["yeast"],
        "rec_f": rec["fungi"],
        "threshold": best_thr,
    }


def train_universal(
    epochs: int = 12,
    train_samples: int = 640,
    val_samples: int = 200,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 1.2e-3,
    seed: int = 2026,
    init_weights: Path | None = None,
) -> Path:
    assert 4 <= batch_size <= 8, "Memory guardrail: batch_size must be <= 8"
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = get_device()
    all_pools = load_public_train_pools()
    tr_pools, va_pools = split_train_val_pools(all_pools, val_frac=0.12)
    pool_summary = {k: f"{len(tr_pools[k])}/{len(va_pools[k])}" for k in all_pools}

    print(
        f"[Universal Train v2.0] Device={device} | batch={batch_size} (accum={grad_accum}) | "
        f"epochs={epochs} | samples/ep={train_samples} | lr={lr}",
        flush=True,
    )
    print(f"[Universal Train v2.0] Public Train Pools (tr/va): {pool_summary}", flush=True)
    if device == "xpu":
        print(f"[Universal Train v2.0] XPU: {torch.xpu.get_device_name(0)}", flush=True)

    train_ds = UniversalMicroscopyDataset(
        num_samples=train_samples, pools=tr_pools, seed=seed, work_size=WORK_SIZE, val_mode=False
    )
    val_ds = UniversalMicroscopyDataset(
        num_samples=val_samples, pools=va_pools, seed=seed + 8888, work_size=WORK_SIZE, val_mode=True
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = SafetyNetUniversal(num_classes=6, num_mags=4).to(device)
    if init_weights is not None and Path(init_weights).exists():
        ckpt_in = torch.load(init_weights, map_location="cpu", weights_only=False)
        sd = ckpt_in["state_dict"] if isinstance(ckpt_in, dict) and "state_dict" in ckpt_in else ckpt_in
        # Load only matching shape keys (allows smooth transfer from v1 or v2 checkpoints)
        cur_sd = model.state_dict()
        matched = {k: v for k, v in sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
        model.load_state_dict(matched, strict=False)
        print(
            f"[Universal Train v2.0] Warm-started {len(matched)}/{len(cur_sd)} tensors from {init_weights.name}",
            flush=True,
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Universal Train v2.0] SafetyNetUniversal parameters: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-4, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    best_metric = -1e9

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_ds.set_epoch(epoch)
        model.train()

        running_loss = 0.0
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            ra = batch["route_a"].to(device, non_blocking=False)
            rb = batch["route_b"].to(device, non_blocking=False)
            rc = batch["route_c"].to(device, non_blocking=False)
            rv = batch["ruler_vec"].to(device, non_blocking=False)
            hm_flag = batch["has_motion"].to(device, non_blocking=False)
            mi = batch["mag_input"].to(device, non_blocking=False)
            ml = batch["mag_label"].to(device, non_blocking=False)
            bl = batch["binary_label"].to(device, non_blocking=False)
            cl = batch["class_label"].to(device, non_blocking=False)
            mk = batch["mask"].to(device, non_blocking=False)

            if device == "xpu":
                with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                    out = model(ra, rb, rc, rv, hm_flag, mi)
                losses = compute_universal_loss(out, bl, cl, ml, mk)
            else:
                out = model(ra, rb, rc, rv, hm_flag, mi)
                losses = compute_universal_loss(out, bl, cl, ml, mk)

            (losses["total"] / float(grad_accum)).backward()
            running_loss += float(losses["total"].detach().item())
            n_steps += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0, foreach=False)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if device == "xpu":
                    torch.xpu.synchronize()
                    if step_idx % 40 == 0:
                        torch.xpu.empty_cache()

            del ra, rb, rc, rv, hm_flag, mi, ml, bl, cl, mk, out, losses

        scheduler.step()
        vs = evaluate_universal_val(model, val_loader, device, calibrate_threshold=True)
        elapsed = time.perf_counter() - t0

        sel_score = (
            vs["val_acc"]
            - 2.8 * vs["fn_rate"]
            - 1.5 * vs["susp_fp"]
            - 1.5 * vs["adh_fp"]
            - 1.0 * vs["deb_fp"]
            + 0.20 * vs["mag_acc"]
            - 0.15 * vs["val_loss"]
        )

        print(
            f"[Univ Ep {epoch:02d}/{epochs}] "
            f"tr={running_loss / max(1, n_steps):.3f} | vl={vs['val_loss']:.3f} | "
            f"acc={vs['val_acc']:.3f} (thr={vs['threshold']:.2f}) | FN={vs['fn_rate']:.3f} | "
            f"FP(Adh/Susp/Deb)={vs['adh_fp']:.2f}/{vs['susp_fp']:.2f}/{vs['deb_fp']:.2f} | "
            f"rec(B/Y/F)={vs['rec_b']:.2f}/{vs['rec_y']:.2f}/{vs['rec_f']:.2f} | "
            f"mag={vs['mag_acc']:.2f} | {elapsed:.1f}s",
            flush=True,
        )

        if sel_score > best_metric:
            best_metric = sel_score
            ckpt = {
                "arch": "SafetyNetUniversal_v2",
                "state_dict": model.state_dict(),
                "work_size": WORK_SIZE,
                "threshold": float(vs["threshold"]),
                "val_stats": vs,
                "epoch": epoch,
                "classes": UNIVERSAL_CLASSES,
                "mag_classes": MAG_CLASSES,
            }
            torch.save(ckpt, UNIVERSAL_WEIGHTS_PATH)
            print(f"  -> Saved best v2.0 weights to {UNIVERSAL_WEIGHTS_PATH} (sel={sel_score:.4f}, thr={vs['threshold']:.2f})", flush=True)

        gc.collect()
        if device == "xpu":
            torch.xpu.empty_cache()

    print(f"[Universal Train v2.0] Complete. Best weights: {UNIVERSAL_WEIGHTS_PATH}", flush=True)
    return UNIVERSAL_WEIGHTS_PATH


if __name__ == "__main__":
    init = UNIVERSAL_WEIGHTS_PATH if UNIVERSAL_WEIGHTS_PATH.exists() else LV1_WEIGHTS_PATH
    train_universal(init_weights=init if init.exists() else None)
