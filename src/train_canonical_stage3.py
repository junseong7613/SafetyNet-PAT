"""
Fast Stage-3-Only Canonical Model Builder (src/train_canonical_stage3.py).

Strictly preserves frozen Stage 1 + Stage 2 weights from src/weights/safety_net_pat_v3.pt
(ZERO Stage 2 retraining!) and trains ONLY the Canonical lightweight Stage 3:
  - Input: Base-59 position-independent physical + deep ROI features
           (drops coordinate/aux dims [20..24, 27..30] proven non-significant in Step 2)
  - Architecture: O(M) SingleObjectPATMLP (hidden=232, ~179K params, zero O(M^2) attention)
  - Loss: Class-weighted CE + Differentiable Soft Count-MAPE + Viability-MAE global loss
  - Inference mode: 1-View (No-TTA, ~150 ms on Intel Arc 130V XPU)
  - Calibration: Well-Disjoint OOF bg_logit_bias + Deadband Split Conformal (alpha=0.05)

Saves -> src/weights/safety_net_pat_canonical.pt (leaves safety_net_pat_v3.pt untouched!).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn.functional as F

from evaluate_pat_v3 import _extract_pred_objects, _match_f1_123
from src.pat_v3_model import SingleObjectPATMLP
from src.predictor import DEFAULT_PAT_CANONICAL_WEIGHTS, DEFAULT_PAT_V3_WEIGHTS, SafetyNetPredictor
from src.run_journal_audit import CACHE_PATH, _compute_ev_from_compact, load_vault_readonly


BASE_59_DIMS = [i for i in range(68) if i not in {20, 21, 22, 23, 24, 27, 28, 29, 30}]
assert len(BASE_59_DIMS) == 59


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def train_and_save_canonical(seed: int = 2026, epochs: int = 48, batch_size: int = 24) -> Path:
    assert CACHE_PATH.exists(), f"Missing Stage-2 token cache: {CACHE_PATH}"
    assert DEFAULT_PAT_V3_WEIGHTS.exists(), f"Missing frozen v3.11 weights: {DEFAULT_PAT_V3_WEIGHTS}"

    device = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
    print(f"[Canonical Stage 3] Device={device} | Base-59 dims (no norm_cy/norm_cx/aux) | SingleObjectPATMLP | 1-View", flush=True)

    t0 = time.perf_counter()
    v3_ckpt = torch.load(DEFAULT_PAT_V3_WEIGHTS, map_location="cpu", weights_only=False)
    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 77)

    dims = BASE_59_DIMS
    in_dim = len(dims)

    bags = []
    for it in cache["tr_items"]:
        if len(it["pred_toks"]) >= 2:
            bags.append((it["pred_toks"][:, dims], it["pred_lbls"], it["gt_live"], it["gt_dead"], True))
    for _ in range(4):
        for it in cache["oof_items"]:
            if len(it["pred_toks"]) >= 2:
                bags.append((it["pred_toks"][:, dims], it["pred_lbls"], it["gt_live"], it["gt_dead"], True))
    for gi, (t_np, l_np) in enumerate(cache["tr_gt_bags"]):
        if gi % 6 == 0 and np.all(l_np > 0):
            bags.append((t_np[:, dims], l_np, int(np.sum(l_np == 1)), int(np.sum(l_np == 2)), False))

    model = SingleObjectPATMLP(in_dim=in_dim, hidden=232, num_classes=5).to(device)
    print(f"[Canonical Stage 3] MLP params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=8e-4, foreach=False)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=7e-5)
    cls_w = torch.tensor([1.25, 1.00, 1.65, 1.80, 2.80], device=device, dtype=torch.float32)

    val_items = cache["val_items"]
    best_score = -1e9
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(bags))
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            b_list = [bags[int(i)] for i in idxs]
            bsz = len(b_list)
            max_m = max(len(b[0]) for b in b_list)
            tok_b = np.zeros((bsz, max_m, in_dim), dtype=np.float32)
            lbl_b = np.full((bsz, max_m), -100, dtype=np.int64)
            pad_b = np.ones((bsz, max_m), dtype=bool)
            for bi, (t_np, l_np, _, _, _) in enumerate(b_list):
                m = len(t_np)
                tok_b[bi, :m] = t_np + rng.normal(0.0, 0.03, size=t_np.shape).astype(np.float32)
                lbl_b[bi, :m] = l_np
                pad_b[bi, :m] = False

            tok_t = torch.from_numpy(tok_b).to(device)
            lbl_t = torch.from_numpy(lbl_b).to(device)
            pad_t = torch.from_numpy(pad_b).to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(tok_t, pad_mask=pad_t)
            loss = F.cross_entropy(logits.reshape(-1, 5), lbl_t.reshape(-1), weight=cls_w, ignore_index=-100)

            probs = torch.softmax(logits, dim=-1)
            valid_f = (~pad_t).float()
            soft_live = (probs[:, :, 1] * valid_f).sum(dim=1)
            soft_dead = (probs[:, :, 2] * valid_f).sum(dim=1)
            soft_tot = soft_live + soft_dead
            aux_terms = []
            for bi, (_, _, gl, gd, is_pb) in enumerate(b_list):
                if is_pb and (gl + gd) >= 5:
                    gt_f = float(gl + gd)
                    cm = torch.abs(soft_tot[bi] - gt_f) / gt_f
                    vm = torch.abs(soft_live[bi] / (soft_tot[bi] + 1e-4) - float(gl) / gt_f)
                    aux_terms.append(1.00 * cm + 0.35 * vm)
            if aux_terms:
                loss = loss + torch.stack(aux_terms).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0, foreach=False)
            opt.step()
            if device == "xpu":
                torch.xpu.synchronize()
        sch.step()

        if ep % 3 == 0 or ep == epochs:
            model.eval()
            tp = np.zeros(5, dtype=np.int64)
            fp = np.zeros(5, dtype=np.int64)
            fn = np.zeros(5, dtype=np.int64)
            coh_m: Dict[str, List[float]] = {}
            with torch.no_grad():
                for it in val_items:
                    if len(it["pred_toks"]) == 0:
                        preds = np.zeros(0, dtype=np.int64)
                    else:
                        t_t = torch.from_numpy(it["pred_toks"][:, dims]).unsqueeze(0).to(device)
                        preds = model(t_t)[0].argmax(dim=-1).cpu().numpy()
                    lbls = it["pred_lbls"]
                    for c in range(5):
                        tp[c] += int(np.sum((preds == c) & (lbls == c)))
                        fp[c] += int(np.sum((preds == c) & (lbls != c)))
                        fn[c] += int(np.sum((preds != c) & (lbls == c)))
                    gt_tot = it["gt_live"] + it["gt_dead"]
                    if gt_tot >= 5:
                        coh_m.setdefault(it["cohort"], []).append(
                            abs(int(np.sum((preds == 1) | (preds == 2))) - gt_tot) / float(gt_tot)
                        )
            f1s = [float(2 * tp[c] / max(1, 2 * tp[c] + fp[c] + fn[c])) for c in range(5)]
            val_mape = float(np.mean([np.mean(v) for v in coh_m.values()])) if coh_m else 1.0
            comp = float(np.mean(f1s[1:4])) - 0.60 * val_mape
            if ep % 12 == 0 or ep == epochs:
                print(f"  [Ep {ep:02d}/{epochs}] val_F1(L/D/Db)={f1s[1]:.3f}/{f1s[2]:.3f}/{f1s[3]:.3f} | val_MAPE={val_mape*100:.2f}% | comp={comp:.4f}", flush=True)
            if comp > best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Calibrate bg_logit_bias strictly on internal Well-Disjoint OOF val_items
    best_bias = 0.0
    best_obj = -1e9
    with torch.no_grad():
        val_lgs = [
            model(torch.from_numpy(it["pred_toks"][:, dims]).unsqueeze(0).to(device))[0].float().cpu().numpy()
            if len(it["pred_toks"]) > 0 else np.zeros((0, 5), dtype=np.float32)
            for it in val_items
        ]
    for bg_b in (0.0, 0.10, 0.20, 0.30, 0.45):
        tp_b = np.zeros(5, dtype=np.int64)
        fp_b = np.zeros(5, dtype=np.int64)
        fn_b = np.zeros(5, dtype=np.int64)
        coh_m2: Dict[str, List[float]] = {}
        for it, lg in zip(val_items, val_lgs):
            if len(lg) > 0:
                la = lg.copy()
                la[:, 0] += bg_b
                pr = np.argmax(la, axis=-1)
            else:
                pr = np.zeros(0, dtype=np.int64)
            lbls = it["pred_lbls"]
            for c in range(5):
                tp_b[c] += int(np.sum((pr == c) & (lbls == c)))
                fp_b[c] += int(np.sum((pr == c) & (lbls != c)))
                fn_b[c] += int(np.sum((pr != c) & (lbls == c)))
            gt_tot = it["gt_live"] + it["gt_dead"]
            if gt_tot >= 5:
                coh_m2.setdefault(it["cohort"], []).append(
                    abs(int(np.sum((pr == 1) | (pr == 2))) - gt_tot) / float(gt_tot)
                )
        f1_b = [float(2 * tp_b[c] / max(1, 2 * tp_b[c] + fp_b[c] + fn_b[c])) for c in range(5)]
        mm = float(np.mean([np.mean(v) for v in coh_m2.values()])) if coh_m2 else 1.0
        obj = 0.50 * f1_b[1] + 0.25 * f1_b[2] + 0.25 * f1_b[3] - 0.85 * mm
        if obj > best_obj:
            best_obj = obj
            best_bias = bg_b

    # Calibrate Deadband Split Conformal strictly on internal Well-Disjoint OOF val_items
    def _ev_mat(items):
        xs, ys = [], []
        with torch.no_grad():
            for it in items:
                probs_3 = None
                if len(it["pred_toks"]) > 0:
                    lg = model(torch.from_numpy(it["pred_toks"][:, dims]).unsqueeze(0).to(device))[0].float()
                    lg[:, 0] += best_bias
                    probs_3 = torch.softmax(lg, dim=-1).cpu().numpy()
                xs.append(_compute_ev_from_compact(it, probs_3))
                ys.append(1 if it["is_contaminated"] else 0)
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

    X_tr, y_tr = _ev_mat(cache["tr_items"] + cache["oof_items"])
    X_va, y_va = _ev_mat(val_items)
    clf = LogisticRegression(C=1.5, class_weight="balanced", max_iter=500).fit(X_tr, y_tr)
    coef = np.maximum(clf.coef_[0].astype(np.float32), 0.0)
    intercept = float(clf.intercept_[0])
    tr_s = 1.0 / (1.0 + np.exp(-np.clip(X_tr @ coef + intercept, -20.0, 20.0)))
    tr_c99 = float(np.quantile(tr_s[y_tr == 0], 0.99))
    tr_p05 = float(np.quantile(tr_s[y_tr == 1], 0.05))
    deadband = float(np.clip(tr_c99 + 0.35 * max(0.0, tr_p05 - tr_c99), 0.12, 0.50))
    va_s = 1.0 / (1.0 + np.exp(-np.clip(X_va @ coef + intercept, -20.0, 20.0)))
    cal_scores = np.sort(np.maximum(0.0, va_s[y_va == 0] - deadband).astype(np.float32))

    # Save Canonical Checkpoint (Stage 2 copied verbatim from frozen v3.11!)
    canon_ckpt = {
        "version": "SafetyNet-PAT-v3.11-Canonical-Base59-MLP-1View",
        "work_size": int(v3_ckpt.get("work_size", 384)),
        "in_dim": 59,
        "num_classes": 5,
        "stage3_arch": "mlp",
        "stage3_hidden": 232,
        "stage3_keep_dims": BASE_59_DIMS,
        "instance_mode": "flow",
        "use_tta2": False,
        "tta_views": 1,
        "flow_params": dict(v3_ckpt["flow_params"]),
        "bg_logit_bias": float(best_bias),
        "stage2_state_dict": v3_ckpt["stage2_state_dict"],
        "stage3_state_dict": best_state,
        "conformal_coef": coef.tolist(),
        "conformal_intercept": intercept,
        "conformal_deadband": deadband,
        "conformal_cal_scores": cal_scores.tolist(),
        "val_stage2_loss": float(v3_ckpt.get("val_stage2_loss", 0.0)),
        "val_stage3_score": float(best_score),
    }
    torch.save(canon_ckpt, DEFAULT_PAT_CANONICAL_WEIGHTS)
    print(f"[Canonical Stage 3] Saved -> {DEFAULT_PAT_CANONICAL_WEIGHTS} in {time.perf_counter()-t0:.1f}s (bg_bias={best_bias:+.2f}, deadband={deadband:.3f})", flush=True)

    # Immediate read-only benchmark of Canonical 1-View on 192 held-out test samples
    vault = load_vault_readonly()
    pred_can = SafetyNetPredictor(pat_weights_path=DEFAULT_PAT_CANONICAL_WEIGHTS)
    count_apes, naive_apes, viab_aes, lats = [], [], [], []
    obj_gt, obj_pr = [], []
    tp_c = fp_c = fn_c = 0
    for s in vault:
        ts = time.perf_counter()
        out = pred_can.analyze_pat([s["img"]], magnification="auto", alpha=0.05)
        lats.append((time.perf_counter() - ts) * 1000.0)
        pt = int(out["cell_count_total"])
        nt = int(out["naive_unfiltered_count"])
        if s["has_count_gt"] and s["gt_total"] >= 5:
            count_apes.append(abs(pt - s["gt_total"]) / float(s["gt_total"]))
            if s["cohort"] == "deconfound_pat_stress":
                naive_apes.append(abs(nt - s["gt_total"]) / float(s["gt_total"]))
        if s["has_viab_gt"] and s["gt_total"] >= 5:
            viab_aes.append(abs(float(out["viability"]) - s["gt_viability"]))
        if s["cohort"] in ("debris_vs_dead_real", "suspension_count_viability", "deconfound_pat_stress"):
            obj_gt.append(s["gt_objs"])
            obj_pr.append(_extract_pred_objects(out, s["img"].shape[:2]))
        pc = 1 if bool(out["is_contaminated"]) else 0
        if s["gt_contam"] == 1 and pc == 1:
            tp_c += 1
        elif s["gt_contam"] == 0 and pc == 1:
            fp_c += 1
        elif s["gt_contam"] == 1 and pc == 0:
            fn_c += 1

    f1s = _match_f1_123(obj_gt, obj_pr)
    summary = {
        "model_version": canon_ckpt["version"],
        "weights_path": "src/weights/safety_net_pat_canonical.pt",
        "sha256": _sha256(DEFAULT_PAT_CANONICAL_WEIGHTS),
        "total_parameters": pred_can.total_parameters(),
        "tta_views": pred_can.tta_views,
        "in_dim": pred_can.pat_in_dim,
        "stage3_arch": pred_can.pat_stage3_arch,
        "cell_count_mape": round(float(np.mean(count_apes)), 4),
        "unfiltered_stress_mape": round(float(np.mean(naive_apes)), 4),
        "viability_mae": round(float(np.mean(viab_aes)), 4),
        "live_cell_f1": round(f1s[1], 4),
        "dead_cell_f1": round(f1s[2], 4),
        "non_cellular_debris_f1": round(f1s[3], 4),
        "conformal_contam_fn_rate": round(fn_c / max(1, tp_c + fn_c), 4),
        "contam_precision": round(tp_c / max(1, tp_c + fp_c), 4),
        "xpu_mean_latency_ms": round(float(np.mean(lats)), 2),
        "xpu_p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
        "xpu_p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
    }
    out_j = Path("experiments/journal_v4/CANONICAL_MODEL_SUMMARY.json")
    out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Canonical 1-View Benchmark]", json.dumps(summary, indent=2), flush=True)
    return DEFAULT_PAT_CANONICAL_WEIGHTS


if __name__ == "__main__":
    train_and_save_canonical()
