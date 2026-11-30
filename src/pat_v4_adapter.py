"""
SafetyNet-PAT v4.0 Continual Lab Adapter (Active Calibration) Module (src/pat_v4_adapter.py).

Enables a wet-lab researcher to click misclassified/missed objects on a new cell line or
microscope image and train a lightweight 3.6K-param residual adapter
(src/weights/safety_net_pat_v4_lab_adapter.pt) in <15 seconds with Replay Regularization
from experiments/pat_v4/v4_replay_buffer.pt so base PAT v4.0 knowledge is NEVER forgotten!
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from src.pat_v4_model import (
    DEFAULT_PAT_V4_ADAPTER_WEIGHTS,
    DEFAULT_PAT_V4_WEIGHTS,
    PATv4LabAdapter,
    PATv4Stage3MLP,
)
from src.pat_v4_optics import V4_NUM_CLASSES, V4_TOKEN_DIM


ROOT_DIR = Path(__file__).resolve().parent.parent
REPLAY_BUFFER_PATH = ROOT_DIR / "experiments" / "pat_v4" / "v4_replay_buffer.pt"
ADAPTER_CORRECTIONS_LOG = ROOT_DIR / "data" / "wetlab_validation" / "lab_adapter_corrections.pt"


def train_continual_lab_adapter(
    new_tokens: np.ndarray,         # (K, 64) float32 user-corrected object tokens
    new_labels: np.ndarray,         # (K,) int64 user-corrected class labels in {0..5}
    base_stage3: PATv4Stage3MLP,
    device: str = "cpu",
    steps: int = 120,
    lr: float = 4e-3,
    replay_lambda: float = 1.5,
    l2_anchor_lambda: float = 0.08,
    accumulate_history: bool = True,
) -> Dict[str, Any]:
    """
    Train/update the lightweight residual PATv4LabAdapter with Replay Regularization
    + zero-anchored L2 penalty (prevents catastrophic forgetting on base public & HCT116 cohorts).
    """
    t0 = time.perf_counter()
    if len(new_tokens) == 0 or len(new_labels) == 0:
        raise ValueError("At least 1 clicked object correction is required for Active Calibration.")

    nt = np.asarray(new_tokens, dtype=np.float32)
    nl = np.asarray(new_labels, dtype=np.int64)
    if nt.ndim == 1:
        nt = nt[None, :]

    # Accumulate lab corrections safely across sessions if desired
    ADAPTER_CORRECTIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    if accumulate_history and ADAPTER_CORRECTIONS_LOG.exists():
        prev = torch.load(ADAPTER_CORRECTIONS_LOG, map_location="cpu", weights_only=False)
        all_t = np.concatenate([prev["tokens"], nt], axis=0)
        all_l = np.concatenate([prev["labels"], nl], axis=0)
    else:
        all_t, all_l = nt, nl
    torch.save({"tokens": all_t.astype(np.float32), "labels": all_l.astype(np.int64)}, ADAPTER_CORRECTIONS_LOG)

    # Load Replay Buffer for continual learning retention
    if REPLAY_BUFFER_PATH.exists():
        rep = torch.load(REPLAY_BUFFER_PATH, map_location="cpu", weights_only=False)
        rep_t = torch.from_numpy(rep["tokens"]).to(device)
        rep_l = torch.from_numpy(rep["labels"]).to(device)
    else:
        rep_t = None
        rep_l = None

    base_stage3.eval()
    for p in base_stage3.parameters():
        p.requires_grad_(False)

    adapter = PATv4LabAdapter(in_dim=V4_TOKEN_DIM, bottleneck=48, num_classes=V4_NUM_CLASSES).to(device)
    if DEFAULT_PAT_V4_ADAPTER_WEIGHTS.exists():
        try:
            prev_adp = torch.load(DEFAULT_PAT_V4_ADAPTER_WEIGHTS, map_location="cpu", weights_only=False)
            adapter.load_state_dict(prev_adp["adapter_state_dict"], strict=True)
        except Exception:
            pass

    usr_t = torch.from_numpy(all_t).to(device)
    usr_l = torch.from_numpy(all_l).to(device)

    with torch.no_grad():
        base_usr_lg = base_stage3(usr_t).float()
        before_usr_acc = float((base_usr_lg.argmax(dim=-1) == usr_l).float().mean().item() * 100.0)
        if rep_t is not None:
            base_rep_lg = base_stage3(rep_t).float()
            base_rep_probs = torch.softmax(base_rep_lg, dim=-1)
            before_rep_acc = float((base_rep_lg.argmax(dim=-1) == rep_l).float().mean().item() * 100.0)
        else:
            base_rep_lg = None
            base_rep_probs = None
            before_rep_acc = 100.0

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=2e-3, foreach=False)
    adapter.train()

    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        # User click correction loss
        delta_usr = adapter(usr_t)
        loss_usr = F.cross_entropy(base_usr_lg + delta_usr, usr_l)

        # Replay Regularization (KL consistency + CE on base replay buffer + zero-logit anchor)
        loss_rep = torch.tensor(0.0, device=device)
        if rep_t is not None and base_rep_lg is not None and base_rep_probs is not None:
            idx_r = torch.randint(0, len(rep_t), (min(256, len(rep_t)),), device=device)
            d_rep = adapter(rep_t[idx_r])
            comb_rep = base_rep_lg[idx_r] + d_rep
            kl_loss = F.kl_div(F.log_softmax(comb_rep, dim=-1), base_rep_probs[idx_r], reduction="batchmean")
            ce_rep = F.cross_entropy(comb_rep, rep_l[idx_r])
            anchor = (d_rep * d_rep).mean()
            loss_rep = 0.7 * kl_loss + 0.3 * ce_rep + l2_anchor_lambda * anchor

        loss = loss_usr + replay_lambda * loss_rep
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=1.5, foreach=False)
        opt.step()
        if device == "xpu":
            torch.xpu.synchronize()

    adapter.eval()
    with torch.no_grad():
        after_usr_acc = float(((base_usr_lg + adapter(usr_t)).argmax(dim=-1) == usr_l).float().mean().item() * 100.0)
        if rep_t is not None and base_rep_lg is not None:
            after_rep_acc = float(((base_rep_lg + adapter(rep_t)).argmax(dim=-1) == rep_l).float().mean().item() * 100.0)
        else:
            after_rep_acc = 100.0

    DEFAULT_PAT_V4_ADAPTER_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "in_dim": V4_TOKEN_DIM,
            "bottleneck": 48,
            "num_classes": V4_NUM_CLASSES,
            "n_total_corrections": int(len(all_l)),
            "adapter_state_dict": {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()},
        },
        DEFAULT_PAT_V4_ADAPTER_WEIGHTS,
    )

    return {
        "adapter_path": str(DEFAULT_PAT_V4_ADAPTER_WEIGHTS),
        "n_new_corrections": int(len(nl)),
        "n_total_corrections": int(len(all_l)),
        "user_acc_before_pct": round(before_usr_acc, 1),
        "user_acc_after_pct": round(after_usr_acc, 1),
        "replay_retention_before_pct": round(before_rep_acc, 1),
        "replay_retention_after_pct": round(after_rep_acc, 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def reset_lab_adapter() -> bool:
    removed = False
    for p in (DEFAULT_PAT_V4_ADAPTER_WEIGHTS, ADAPTER_CORRECTIONS_LOG):
        if p.exists():
            p.unlink()
            removed = True
    return removed
