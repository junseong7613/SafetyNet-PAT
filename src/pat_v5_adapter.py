"""
SafetyNet-PAT v5.0 Continual Lab Adapter (Active Calibration) Module (src/pat_v5_adapter.py).

Supports:
  1. Workbench Active Calibration (disk-persisted 3.7K-param residual adapter
     src/weights/safety_net_pat_v5_lab_adapter.pt with Replay Regularization from
     experiments/pat_v5/v5_replay_buffer.pt so base PAT v5.0 knowledge is preserved).
  2. Pure In-Memory Isolated Few-Shot Evaluation (`train_in_memory_v5_adapter`):
     trains a temporary residual adapter strictly in RAM without touching ANY disk weights!
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.pat_v5_model import (
    DEFAULT_PAT_V5_ADAPTER_WEIGHTS,
    PATv5LabAdapter,
    PATv5Stage3MLP,
)
from src.pat_v5_optics import V5_NUM_CLASSES, V5_TOKEN_DIM


ROOT_DIR = Path(__file__).resolve().parent.parent
REPLAY_V5_BUFFER_PATH = ROOT_DIR / "experiments" / "pat_v5" / "v5_replay_buffer.pt"
ADAPTER_V5_CORRECTIONS_LOG = ROOT_DIR / "data" / "wetlab_validation" / "lab_adapter_v5_corrections.pt"


def train_in_memory_v5_adapter(
    new_tokens: np.ndarray,
    new_labels: np.ndarray,
    base_stage3: PATv5Stage3MLP,
    device: str = "cpu",
    steps: int = 120,
    lr: float = 4e-3,
    replay_lambda: float = 1.5,
    l2_anchor_lambda: float = 0.08,
    replay_buffer_path: Path = REPLAY_V5_BUFFER_PATH,
) -> Tuple[PATv5LabAdapter, Dict[str, Any]]:
    """
    Train a 3.7K-param PATv5LabAdapter strictly in memory (ZERO disk writes to v5 base weights!).
    Returns (trained_adapter, telemetry_stats).
    """
    t0 = time.perf_counter()
    nt = np.asarray(new_tokens, dtype=np.float32)
    nl = np.asarray(new_labels, dtype=np.int64)
    if nt.ndim == 1:
        nt = nt[None, :]
    if len(nt) == 0:
        raise ValueError("At least 1 correction token is required.")

    rep_t = rep_l = None
    if replay_buffer_path.exists():
        rep = torch.load(replay_buffer_path, map_location="cpu", weights_only=False)
        rep_t = torch.from_numpy(rep["tokens"]).to(device)
        rep_l = torch.from_numpy(rep["labels"]).to(device)

    base_stage3.eval()
    for p in base_stage3.parameters():
        p.requires_grad_(False)

    adapter = PATv5LabAdapter(in_dim=nt.shape[1], bottleneck=48, num_classes=V5_NUM_CLASSES).to(device)
    usr_t = torch.from_numpy(nt).to(device)
    usr_l = torch.from_numpy(nl).to(device)

    with torch.no_grad():
        base_usr_lg = base_stage3(usr_t).float()
        before_usr_acc = float((base_usr_lg.argmax(dim=-1) == usr_l).float().mean().item() * 100.0)
        if rep_t is not None:
            base_rep_lg = base_stage3(rep_t).float()
            base_rep_probs = torch.softmax(base_rep_lg, dim=-1)
            before_rep_acc = float((base_rep_lg.argmax(dim=-1) == rep_l).float().mean().item() * 100.0)
        else:
            base_rep_lg = base_rep_probs = None
            before_rep_acc = 100.0

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=2e-3, foreach=False)
    adapter.train()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        d_usr = adapter(usr_t)
        loss_usr = F.cross_entropy(base_usr_lg + d_usr, usr_l)

        loss_rep = torch.tensor(0.0, device=device)
        if rep_t is not None and base_rep_lg is not None and base_rep_probs is not None:
            idx_r = torch.randint(0, len(rep_t), (min(256, len(rep_t)),), device=device)
            d_rep = adapter(rep_t[idx_r])
            comb_rep = base_rep_lg[idx_r] + d_rep
            loss_kl = F.kl_div(F.log_softmax(comb_rep, dim=-1), base_rep_probs[idx_r], reduction="batchmean")
            loss_ce_rep = F.cross_entropy(comb_rep, rep_l[idx_r])
            loss_rep = 0.65 * loss_kl + 0.35 * loss_ce_rep + 0.05 * (d_rep * d_rep).mean()

        loss_l2 = sum((p * p).mean() for p in adapter.parameters())
        loss = loss_usr + float(replay_lambda) * loss_rep + float(l2_anchor_lambda) * loss_l2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0, foreach=False)
        opt.step()
        if device == "xpu":
            torch.xpu.synchronize()

    adapter.eval()
    with torch.no_grad():
        after_usr_acc = float(((base_usr_lg + adapter(usr_t).float()).argmax(dim=-1) == usr_l).float().mean().item() * 100.0)
        if rep_t is not None and base_rep_lg is not None:
            after_rep_acc = float(((base_rep_lg + adapter(rep_t).float()).argmax(dim=-1) == rep_l).float().mean().item() * 100.0)
        else:
            after_rep_acc = 100.0

    stats = {
        "n_corrections_total": int(len(nt)),
        "user_acc_before_pct": round(before_usr_acc, 2),
        "user_acc_after_pct": round(after_usr_acc, 2),
        "replay_retention_before_pct": round(before_rep_acc, 2),
        "replay_retention_after_pct": round(after_rep_acc, 2),
        "before_user_acc_pct": round(before_usr_acc, 2),
        "after_user_acc_pct": round(after_usr_acc, 2),
        "before_replay_retention_pct": round(before_rep_acc, 2),
        "after_replay_retention_pct": round(after_rep_acc, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "adapter_params": int(sum(p.numel() for p in adapter.parameters())),
        "in_memory_only": True,
    }
    return adapter, stats


def train_continual_v5_lab_adapter(
    new_tokens: np.ndarray,
    new_labels: np.ndarray,
    base_stage3: PATv5Stage3MLP,
    device: str = "cpu",
    steps: int = 120,
    lr: float = 4e-3,
    replay_lambda: float = 1.5,
    l2_anchor_lambda: float = 0.08,
    accumulate_history: bool = True,
) -> Dict[str, Any]:
    """Disk-persisted Workbench Continual Lab Adapter training for PAT v5.0."""
    nt = np.asarray(new_tokens, dtype=np.float32)
    nl = np.asarray(new_labels, dtype=np.int64)
    if nt.ndim == 1:
        nt = nt[None, :]
    ADAPTER_V5_CORRECTIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    if accumulate_history and ADAPTER_V5_CORRECTIONS_LOG.exists():
        prev = torch.load(ADAPTER_V5_CORRECTIONS_LOG, map_location="cpu", weights_only=False)
        if prev["tokens"].shape[1] == nt.shape[1]:
            all_t = np.concatenate([prev["tokens"], nt], axis=0)
            all_l = np.concatenate([prev["labels"], nl], axis=0)
        else:
            all_t, all_l = nt, nl
    else:
        all_t, all_l = nt, nl
    torch.save({"tokens": all_t.astype(np.float32), "labels": all_l.astype(np.int64)}, ADAPTER_V5_CORRECTIONS_LOG)

    adapter, stats = train_in_memory_v5_adapter(
        new_tokens=all_t,
        new_labels=all_l,
        base_stage3=base_stage3,
        device=device,
        steps=steps,
        lr=lr,
        replay_lambda=replay_lambda,
        l2_anchor_lambda=l2_anchor_lambda,
    )
    DEFAULT_PAT_V5_ADAPTER_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "5.0_lab_adapter",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "in_dim": int(all_t.shape[1]),
            "bottleneck": 48,
            "num_classes": V5_NUM_CLASSES,
            "adapter_state_dict": {k: v.cpu() for k, v in adapter.state_dict().items()},
            "stats": stats,
        },
        DEFAULT_PAT_V5_ADAPTER_WEIGHTS,
    )
    stats["in_memory_only"] = False
    stats["adapter_path"] = str(DEFAULT_PAT_V5_ADAPTER_WEIGHTS)
    return stats


def reset_v5_lab_adapter() -> bool:
    removed = False
    for p in (DEFAULT_PAT_V5_ADAPTER_WEIGHTS, ADAPTER_V5_CORRECTIONS_LOG):
        if p.exists():
            p.unlink()
            removed = True
    return removed
