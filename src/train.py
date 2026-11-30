"""Training script for Cell Culture Contamination Safety Net (Route A+B+C) on Intel XPU."""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.features import WORK_SIZE
from src.model import SafetyNetABC
from src.synth_data import CLASS_NAMES, SyntheticMicroscopyDataset


WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
WEIGHTS_PATH = WEIGHTS_DIR / "safety_net_abc.pt"


def get_device() -> str:
    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"


def compute_loss(
    out: Dict[str, torch.Tensor],
    binary_label: torch.Tensor,
    class_label: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: float = 1.85,
) -> Dict[str, torch.Tensor]:
    # 1. Binary contamination loss (safety-weighted to strongly penalize FN)
    pw = torch.tensor([pos_weight], device=binary_label.device, dtype=torch.float32)
    bin_loss = F.binary_cross_entropy_with_logits(
        out["binary_logit"].float(), binary_label.float(), pos_weight=pw
    )

    # 2. 5-class auxiliary loss (clean, debris, bacteria, yeast, fungi)
    cls_weights = torch.tensor(
        [1.0, 1.35, 1.50, 1.50, 1.45], device=class_label.device, dtype=torch.float32
    )
    cls_loss = F.cross_entropy(out["class_logits"].float(), class_label, weight=cls_weights)

    # 3. Spatial heatmap loss (weighted BCE + soft Dice on positive clips, suppression on negative clips)
    hm_logits = out["heatmap_logits"].float()
    hm_target = mask.float()
    hm_pw = torch.tensor([4.0], device=hm_logits.device, dtype=torch.float32)
    hm_bce = F.binary_cross_entropy_with_logits(hm_logits, hm_target, pos_weight=hm_pw)

    hm_prob = torch.sigmoid(hm_logits)
    inter = (hm_prob * hm_target).sum(dim=(1, 2, 3))
    denom = hm_prob.sum(dim=(1, 2, 3)) + hm_target.sum(dim=(1, 2, 3)) + 1.0
    pos_mask = (binary_label > 0.5).float()
    dice_per = 1.0 - (2.0 * inter + 1.0) / denom
    # Also penalize max spurious activation on negative clips
    neg_peak = hm_prob.flatten(1).max(dim=1).values
    neg_loss = (neg_peak * (1.0 - pos_mask)).sum() / ((1.0 - pos_mask).sum() + 1e-6)
    pos_dice = (dice_per * pos_mask).sum() / (pos_mask.sum() + 1e-6)

    hm_loss = hm_bce + 0.5 * pos_dice + 0.35 * neg_loss
    total = bin_loss + 0.45 * cls_loss + 0.65 * hm_loss
    return {
        "total": total,
        "bin": bin_loss,
        "cls": cls_loss,
        "hm": hm_loss,
    }


@torch.no_grad()
def evaluate_val(
    model: SafetyNetABC,
    loader: DataLoader,
    device: str,
) -> Dict[str, float]:
    model.eval()
    all_scores = []
    all_bin = []
    all_cls = []
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        ra = batch["route_a"].to(device, non_blocking=False)
        rb = batch["route_b"].to(device, non_blocking=False)
        rc = batch["route_c"].to(device, non_blocking=False)
        bl = batch["binary_label"].to(device, non_blocking=False)
        cl = batch["class_label"].to(device, non_blocking=False)
        mk = batch["mask"].to(device, non_blocking=False)

        if device == "xpu":
            with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                out = model(ra, rb, rc)
            torch.xpu.synchronize()
        else:
            out = model(ra, rb, rc)

        losses = compute_loss(out, bl, cl, mk)
        total_loss += float(losses["total"].item())
        n_batches += 1

        p_bin = torch.sigmoid(out["binary_logit"].float())
        p_cls = torch.softmax(out["class_logits"].float(), dim=-1)
        p_contam_cls = p_cls[:, 2:].sum(dim=-1)
        score = 0.65 * p_bin + 0.35 * p_contam_cls

        all_scores.append(score.cpu().numpy())
        all_bin.append(bl.cpu().numpy())
        all_cls.append(cl.cpu().numpy())

    scores = np.concatenate(all_scores)
    y_bin = np.concatenate(all_bin)
    y_cls = np.concatenate(all_cls)

    # Evaluate at default 0.50 threshold
    preds = (scores >= 0.50).astype(np.float32)
    pos_idx = y_bin > 0.5
    neg_idx = y_bin < 0.5
    debris_idx = y_cls == 1

    fn_rate = float(np.mean(preds[pos_idx] < 0.5)) if np.any(pos_idx) else 0.0
    fp_rate = float(np.mean(preds[neg_idx] >= 0.5)) if np.any(neg_idx) else 0.0
    debris_fp = float(np.mean(preds[debris_idx] >= 0.5)) if np.any(debris_idx) else 0.0
    acc = float(np.mean(preds == y_bin))

    # Per-contaminant recall
    recalls = {}
    for c_idx in (2, 3, 4):
        c_mask = y_cls == c_idx
        recalls[CLASS_NAMES[c_idx]] = (
            float(np.mean(preds[c_mask] >= 0.5)) if np.any(c_mask) else 1.0
        )

    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_acc": acc,
        "fn_rate": fn_rate,
        "fp_rate": fp_rate,
        "debris_fp": debris_fp,
        "rec_bacteria": recalls["bacteria"],
        "rec_yeast": recalls["yeast"],
        "rec_fungi": recalls["fungi"],
    }


def train_model(
    epochs: int = 10,
    train_samples: int = 480,
    val_samples: int = 160,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 1.5e-3,
    seed: int = 42,
    init_weights: Path | None = None,
) -> Path:
    assert 4 <= batch_size <= 8, "Memory guardrail: batch_size must be in [4, 8]"
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = get_device()
    print(
        f"[Train] Device: {device} | batch_size={batch_size} (accum={grad_accum}) | "
        f"epochs={epochs} | samples/ep={train_samples} | lr={lr}",
        flush=True,
    )
    if device == "xpu":
        print(f"[Train] XPU Device Name: {torch.xpu.get_device_name(0)}", flush=True)

    train_ds = SyntheticMicroscopyDataset(num_samples=train_samples, seed=seed, work_size=WORK_SIZE)
    val_ds = SyntheticMicroscopyDataset(num_samples=val_samples, seed=seed + 9999, work_size=WORK_SIZE)

    # num_workers=0 strictly enforced on Windows per GEMINI.md
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = SafetyNetABC(num_classes=5).to(device)
    if init_weights is not None and Path(init_weights).exists():
        ckpt_in = torch.load(init_weights, map_location="cpu", weights_only=False)
        sd = ckpt_in["state_dict"] if isinstance(ckpt_in, dict) and "state_dict" in ckpt_in else ckpt_in
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[Train] Warm-started from {init_weights} | missing={missing} | unexpected={unexpected}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Train] SafetyNetABC parameters: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4, foreach=False)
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
            bl = batch["binary_label"].to(device, non_blocking=False)
            cl = batch["class_label"].to(device, non_blocking=False)
            mk = batch["mask"].to(device, non_blocking=False)

            if device == "xpu":
                with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                    out = model(ra, rb, rc)
                losses = compute_loss(out, bl, cl, mk)
            else:
                out = model(ra, rb, rc)
                losses = compute_loss(out, bl, cl, mk)

            loss_scaled = losses["total"] / float(grad_accum)
            loss_scaled.backward()

            running_loss += float(losses["total"].detach().item())
            n_steps += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if device == "xpu":
                    torch.xpu.synchronize()

            del ra, rb, rc, bl, cl, mk, out, losses, loss_scaled

        scheduler.step()
        val_stats = evaluate_val(model, val_loader, device)
        elapsed = time.perf_counter() - t0

        # Composite selection metric prioritizing low FN, low Debris FP, and low val_loss
        sel_score = (
            val_stats["val_acc"]
            - 2.0 * val_stats["fn_rate"]
            - 1.0 * val_stats["debris_fp"]
            - 0.15 * val_stats["val_loss"]
        )

        print(
            f"[Ep {epoch:02d}/{epochs}] "
            f"tr_loss={running_loss / max(1, n_steps):.4f} | "
            f"val_loss={val_stats['val_loss']:.4f} | "
            f"acc={val_stats['val_acc']:.3f} | "
            f"FN={val_stats['fn_rate']:.3f} | "
            f"DebrisFP={val_stats['debris_fp']:.3f} | "
            f"rec(B/Y/F)={val_stats['rec_bacteria']:.2f}/{val_stats['rec_yeast']:.2f}/{val_stats['rec_fungi']:.2f} | "
            f"{elapsed:.1f}s",
            flush=True,
        )

        if sel_score > best_metric:
            best_metric = sel_score
            ckpt = {
                "state_dict": model.state_dict(),
                "work_size": WORK_SIZE,
                "threshold": 0.50,
                "val_stats": val_stats,
                "epoch": epoch,
            }
            torch.save(ckpt, WEIGHTS_PATH)
            print(f"  -> Saved best weights to {WEIGHTS_PATH} (sel_score={sel_score:.4f})", flush=True)

        # Memory guardrails after every epoch per GEMINI.md
        gc.collect()
        if device == "xpu":
            torch.xpu.empty_cache()

    print(f"[Train] Complete. Best weights: {WEIGHTS_PATH}", flush=True)
    return WEIGHTS_PATH


if __name__ == "__main__":
    train_model()
