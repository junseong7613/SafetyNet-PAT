"""
SafetyNet-PAT v3.0 Unified Predictor Interface (src/predictor.py).

Backward-Compatible Contracts (Lv.1 evaluate.py + Lv.2 evaluate_universal.py):
  - predictor = SafetyNetPredictor()
  - predictor.predict_clip(frames, magnification="auto")
  - predictor.predict_image(image, magnification="auto")

New PAT v3.0 Contract (evaluate_pat_v3.py):
  - predictor.analyze_pat(frames, magnification="auto", alpha=0.05)
    3-Stage Halo-Preserving Deconfounded Neuro-Morphometric Micro-Cascade (<= 4.5M params total):
      * Stage 0: Local Transmittance Normalization + Edge-Preserving Restoration + Auto-Cell-Ruler
      * Stage 1: SafetyNetUniversal v2.0 + Split Conformal Prediction (non-aborting!)
      * Stage 2: PATInstanceUNet (Center-Distance Watershed) + Tri-Zone Halo/Core/Edge Biophysics
      * Stage 3: CrossObjectPATTransformer -> Deconfounded Live/Dead/Debris/Microbe Quantification
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

from src.features_universal import (
    MAG_NAMES,
    MAG_TO_IDX,
    WORK_SIZE,
    extract_universal_single_patch,
    extract_universal_tiled_maps,
)
from src.model_universal import SafetyNetUniversal, UNIVERSAL_CLASSES
from src.pat_v3_biophysics import (
    PAT_WORK_SIZE,
    compute_microbe_evidence_features,
    extract_pat_stage2_input,
    extract_trizone_biophysics,
    run_stage2_tta2,
    run_stage2_tta4,
    separate_instances_flow,
    separate_instances_watershed,
)
from src.pat_v3_model import CrossObjectPATTransformer, PATInstanceUNet, SingleObjectPATMLP


WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_UNIVERSAL_WEIGHTS = WEIGHTS_DIR / "safety_net_universal.pt"
DEFAULT_PAT_V3_WEIGHTS = WEIGHTS_DIR / "safety_net_pat_v3.pt"
DEFAULT_PAT_CANONICAL_WEIGHTS = WEIGHTS_DIR / "safety_net_pat_canonical.pt"
CLASS_NAMES = UNIVERSAL_CLASSES


def _normalize_mag_arg(magnification: str | None) -> int:
    if magnification is None:
        return -1
    m = str(magnification).strip().lower()
    if m == "auto" or m == "":
        return -1
    return MAG_TO_IDX.get(m, -1)


def _make_tile_blend_window(tile_size: int, overlap: int = 32) -> np.ndarray:
    w1d = np.ones(tile_size, dtype=np.float32)
    ramp_len = max(4, min(overlap, tile_size // 4))
    ramp = 0.15 + 0.85 * 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp_len, dtype=np.float32)))
    w1d[:ramp_len] = ramp
    w1d[-ramp_len:] = ramp[::-1]
    return np.outer(w1d, w1d).astype(np.float32)


def _format_contaminant_probs(p_cls: np.ndarray) -> Dict[str, float]:
    p_adh = float(p_cls[0])
    p_susp = float(p_cls[1])
    p_deb = float(p_cls[2])
    p_bact = float(p_cls[3])
    p_yeast = float(p_cls[4])
    p_fungi = float(p_cls[5])
    return {
        "clean": float(p_adh + p_susp + p_deb),
        "adherent_clean": p_adh,
        "suspension_clean": p_susp,
        "debris": p_deb,
        "bacteria": p_bact,
        "yeast": p_yeast,
        "fungi": p_fungi,
    }


def _stage2_microbe_score(sem_probs: np.ndarray) -> float:
    p4 = sem_probs[4]
    flat = p4.ravel()
    k = max(16, len(flat) // 400)
    topk = float(np.partition(flat, -k)[-k:].mean())
    frac_hi = float(np.mean(p4 > 0.40))
    return float(np.clip(0.75 * topk + 0.25 * np.tanh(frac_hi * 40.0), 0.0, 1.0))


class SafetyNetPredictor:
    """
    Unified SafetyNet-PAT v3.0 Predictor (~3.79M total parameters across Stage 1 + 2 + 3).
    Fully backward-compatible with evaluate.py (Lv.1) & evaluate_universal.py (Lv.2).
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        pat_weights_path: str | Path | None = None,
        tile_chunk_size: int = 8,
        tile_stride: int = 240,
        single_patch_max_dim: int = 512,
    ) -> None:
        self.device = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
        self.work_size = WORK_SIZE
        self.pat_work_size = PAT_WORK_SIZE
        self.threshold = 0.50
        self.tile_chunk_size = int(min(max(1, tile_chunk_size), 8))
        self.tile_stride = int(tile_stride)
        self.single_patch_max_dim = int(single_patch_max_dim)

        # Stage 1: SafetyNetUniversal v2.0 (2.13M params)
        self.model = SafetyNetUniversal(num_classes=6, num_mags=4).to(self.device)
        w_path = Path(weights_path) if weights_path is not None else DEFAULT_UNIVERSAL_WEIGHTS
        if w_path.exists():
            ckpt = torch.load(w_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                self.model.load_state_dict(ckpt["state_dict"], strict=False)
                self.work_size = int(ckpt.get("work_size", WORK_SIZE))
                self.threshold = float(ckpt.get("threshold", 0.50))
            else:
                self.model.load_state_dict(ckpt, strict=False)
        self.model.eval()

        # Stage 2 & Stage 3: PATInstanceUNet (~1.88M) + 5-Class CrossObjectPATTransformer (~0.17M)
        self.pat_stage2 = PATInstanceUNet(in_ch=6, num_mags=4).to(self.device)
        self.pat_in_dim = 60
        self.pat_num_classes = 5
        self.instance_mode = "flow"
        self.tta_views = 2
        self.flow_params: Dict[str, Any] = {
            "fg_thr": 0.52,
            "sink_thr": 3,
            "n_steps": 30,
            "min_area": 18,
        }
        self.ws_params: Dict[str, Any] = {
            "fg_thr": 0.44,
            "peak_thr": 0.30,
            "min_peak_dist": 4,
            "min_area": 14,
        }
        self.bg_logit_bias = 0.0
        self.conformal_coef = np.array([0.3, 3.0, 2.0, 1.5, 2.5, 2.0], dtype=np.float32)
        self.conformal_intercept = -2.0
        self.conformal_deadband = 0.0
        self.conformal_cal_scores = np.linspace(0.02, 0.35, 64, dtype=np.float32)
        self.pat_loaded = False
        self.pat_stage3_arch = "transformer"
        self.pat_keep_dims: List[int] | None = None

        pw_path = Path(pat_weights_path) if pat_weights_path is not None else DEFAULT_PAT_V3_WEIGHTS
        pckpt = None
        if pw_path.exists():
            pckpt = torch.load(pw_path, map_location="cpu", weights_only=False)
            if isinstance(pckpt, dict):
                self.pat_in_dim = int(pckpt.get("in_dim", 60))
                self.pat_num_classes = int(pckpt.get("num_classes", 5))
                self.pat_stage3_arch = str(pckpt.get("stage3_arch", "transformer"))
                if "stage3_keep_dims" in pckpt and pckpt["stage3_keep_dims"] is not None:
                    self.pat_keep_dims = [int(i) for i in pckpt["stage3_keep_dims"]]
                self.instance_mode = str(pckpt.get("instance_mode", "flow"))
                if "tta_views" in pckpt:
                    self.tta_views = int(pckpt["tta_views"])
                else:
                    self.tta_views = 2 if bool(pckpt.get("use_tta2", False)) else 1
                if "flow_params" in pckpt:
                    self.flow_params = dict(pckpt["flow_params"])
                if "ws_params" in pckpt:
                    self.ws_params = dict(pckpt["ws_params"])
                if "bg_logit_bias" in pckpt:
                    self.bg_logit_bias = float(pckpt["bg_logit_bias"])
                if "conformal_coef" in pckpt:
                    self.conformal_coef = np.asarray(pckpt["conformal_coef"], dtype=np.float32)
                if "conformal_intercept" in pckpt:
                    self.conformal_intercept = float(pckpt["conformal_intercept"])
                if "conformal_deadband" in pckpt:
                    self.conformal_deadband = float(pckpt["conformal_deadband"])
                if "conformal_cal_scores" in pckpt and len(pckpt["conformal_cal_scores"]) > 0:
                    self.conformal_cal_scores = np.sort(
                        np.asarray(pckpt["conformal_cal_scores"], dtype=np.float32)
                    )
                self.pat_work_size = int(pckpt.get("work_size", PAT_WORK_SIZE))

        if self.pat_stage3_arch == "mlp":
            self.pat_stage3: torch.nn.Module = SingleObjectPATMLP(
                in_dim=self.pat_in_dim,
                hidden=int(pckpt.get("stage3_hidden", 232)) if isinstance(pckpt, dict) else 232,
                num_classes=self.pat_num_classes,
            ).to(self.device)
        else:
            self.pat_stage3 = CrossObjectPATTransformer(
                in_dim=self.pat_in_dim,
                d_model=96,
                nhead=4,
                num_layers=2,
                num_classes=self.pat_num_classes,
            ).to(self.device)
        if isinstance(pckpt, dict):
            if "stage2_state_dict" in pckpt:
                self.pat_stage2.load_state_dict(pckpt["stage2_state_dict"], strict=False)
            if "stage3_state_dict" in pckpt:
                self.pat_stage3.load_state_dict(pckpt["stage3_state_dict"], strict=False)
            self.pat_loaded = True
        self.pat_stage2.eval()
        self.pat_stage3.eval()

        self._blend_win = _make_tile_blend_window(
            self.work_size, overlap=max(8, self.work_size - self.tile_stride)
        )
        self._warmup()

    def total_parameters(self) -> int:
        return int(
            sum(p.numel() for p in self.model.parameters())
            + sum(p.numel() for p in self.pat_stage2.parameters())
            + sum(p.numel() for p in self.pat_stage3.parameters())
        )

    @torch.no_grad()
    def _warmup(self) -> None:
        s = self.work_size
        ra = torch.zeros((1, 4, s, s), dtype=torch.float32, device=self.device)
        rb = torch.zeros((1, 8, s, s), dtype=torch.float32, device=self.device)
        rc = torch.zeros((1, 4, s, s), dtype=torch.float32, device=self.device)
        rv = torch.zeros((1, 8), dtype=torch.float32, device=self.device)
        hm = torch.ones((1,), dtype=torch.float32, device=self.device)
        mi = torch.full((1,), -1, dtype=torch.long, device=self.device)

        sp = self.pat_work_size
        x2 = torch.zeros((1, 6, sp, sp), dtype=torch.float32, device=self.device)
        mi2 = torch.zeros((1,), dtype=torch.long, device=self.device)
        tok = torch.zeros((1, 4, self.pat_in_dim), dtype=torch.float32, device=self.device)

        if self.device == "xpu":
            with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                _ = self.model(ra, rb, rc, rv, hm, mi)
                _ = self.pat_stage2(x2, mi2)
            _ = self.pat_stage3(tok)
            torch.xpu.synchronize()
        else:
            _ = self.model(ra, rb, rc, rv, hm, mi)
            _ = self.pat_stage2(x2, mi2)
            _ = self.pat_stage3(tok)

    # =========================================================================
    # Lv.1 & Lv.2 Methods (Intact)
    # =========================================================================
    @torch.no_grad()
    def _predict_single_patch(self, frames: List[np.ndarray], mag_idx_int: int) -> Dict[str, Any]:
        orig_h, orig_w = frames[0].shape[:2]
        ra_np, rb_np, rc_np, ruler_np, has_motion = extract_universal_single_patch(
            frames, work_size=self.work_size
        )

        ra = torch.from_numpy(ra_np).unsqueeze(0).to(self.device)
        rb = torch.from_numpy(rb_np).unsqueeze(0).to(self.device)
        rc = torch.from_numpy(rc_np).unsqueeze(0).to(self.device)
        rv = torch.from_numpy(ruler_np).unsqueeze(0).to(self.device)
        hm_flag = torch.tensor([has_motion], dtype=torch.float32, device=self.device)
        mi = torch.tensor([mag_idx_int], dtype=torch.long, device=self.device)

        if self.device == "xpu":
            with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                out = self.model(ra, rb, rc, rv, hm_flag, mi)
            torch.xpu.synchronize()
        else:
            out = self.model(ra, rb, rc, rv, hm_flag, mi)

        p_bin = float(torch.sigmoid(out["binary_logit"].float()).item())
        p_cls_np = torch.softmax(out["class_logits"].float(), dim=-1)[0].cpu().numpy()
        p_contam_cls = float(p_cls_np[3:].sum())

        risk_score = float(np.clip(0.65 * p_bin + 0.35 * p_contam_cls, 0.0, 1.0))
        is_contaminated = bool(risk_score >= self.threshold)

        est_mag_idx = (
            mag_idx_int
            if 0 <= mag_idx_int < len(MAG_NAMES)
            else int(out["mag_logits"].float().argmax(dim=-1).item())
        )
        est_mag = MAG_NAMES[est_mag_idx]

        hm_small = torch.sigmoid(out["heatmap_logits"].float())[0, 0].cpu().numpy()
        heatmap = cv2.resize(hm_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)

        cprobs = _format_contaminant_probs(p_cls_np)
        return {
            "risk_score": risk_score,
            "is_contaminated": is_contaminated,
            "heatmap": heatmap,
            "estimated_magnification": est_mag,
            "contaminant_probs": cprobs,
            "class_probs": cprobs,
            "device": self.device,
            "mode": "single_patch",
            "num_tiles": 1,
        }

    @torch.no_grad()
    def _predict_tiled_highres(self, frames: List[np.ndarray], mag_idx_int: int) -> Dict[str, Any]:
        orig_h, orig_w = frames[0].shape[:2]
        ts = self.work_size

        pad_h = max(0, ts - orig_h)
        pad_w = max(0, ts - orig_w)
        proc_frames = frames
        if pad_h > 0 or pad_w > 0:
            proc_frames = [
                cv2.copyMakeBorder(f, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101) for f in frames
            ]

        ra_full, rb_full, rc_full, coords, ruler_np, has_motion = extract_universal_tiled_maps(
            proc_frames, tile_size=ts, stride=self.tile_stride
        )
        ph, pw = ra_full.shape[1], ra_full.shape[2]
        n_tiles = len(coords)

        hm_accum = np.zeros((ph, pw), dtype=np.float32)
        w_accum = np.zeros((ph, pw), dtype=np.float32)
        tile_scores = np.zeros(n_tiles, dtype=np.float32)
        tile_cls_probs = np.zeros((n_tiles, 6), dtype=np.float32)
        tile_mag_probs = np.zeros((n_tiles, 4), dtype=np.float32)

        chunk = self.tile_chunk_size
        for start in range(0, n_tiles, chunk):
            end = min(n_tiles, start + chunk)
            batch_coords = coords[start:end]
            bsz = len(batch_coords)

            ra_b = np.empty((bsz, 4, ts, ts), dtype=np.float32)
            rb_b = np.empty((bsz, 8, ts, ts), dtype=np.float32)
            rc_b = np.empty((bsz, 4, ts, ts), dtype=np.float32)

            for bi, (y0, x0) in enumerate(batch_coords):
                ra_b[bi] = ra_full[:, y0 : y0 + ts, x0 : x0 + ts]
                rb_b[bi] = rb_full[:, y0 : y0 + ts, x0 : x0 + ts]
                rc_b[bi] = rc_full[:, y0 : y0 + ts, x0 : x0 + ts]

            ra_t = torch.from_numpy(ra_b).to(self.device)
            rb_t = torch.from_numpy(rb_b).to(self.device)
            rc_t = torch.from_numpy(rc_b).to(self.device)
            rv_t = torch.from_numpy(np.broadcast_to(ruler_np, (bsz, 8)).copy()).to(self.device)
            hm_t = torch.full((bsz,), has_motion, dtype=torch.float32, device=self.device)
            mi_t = torch.full((bsz,), mag_idx_int, dtype=torch.long, device=self.device)

            if self.device == "xpu":
                with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                    out = self.model(ra_t, rb_t, rc_t, rv_t, hm_t, mi_t)
                torch.xpu.synchronize()
            else:
                out = self.model(ra_t, rb_t, rc_t, rv_t, hm_t, mi_t)

            p_bin = torch.sigmoid(out["binary_logit"].float()).cpu().numpy()
            p_cls = torch.softmax(out["class_logits"].float(), dim=-1).cpu().numpy()
            p_mag = torch.softmax(out["mag_logits"].float(), dim=-1).cpu().numpy()
            hms = torch.sigmoid(out["heatmap_logits"].float())[:, 0].cpu().numpy()

            p_contam_cls = p_cls[:, 3:].sum(axis=-1)
            scores_b = np.clip(0.65 * p_bin + 0.35 * p_contam_cls, 0.0, 1.0)

            for bi, (y0, x0) in enumerate(batch_coords):
                idx = start + bi
                tile_scores[idx] = float(scores_b[bi])
                tile_cls_probs[idx] = p_cls[bi]
                tile_mag_probs[idx] = p_mag[bi]
                tile_hm = cv2.resize(hms[bi], (ts, ts), interpolation=cv2.INTER_LINEAR)
                hm_accum[y0 : y0 + ts, x0 : x0 + ts] += tile_hm * self._blend_win
                w_accum[y0 : y0 + ts, x0 : x0 + ts] += self._blend_win

            del ra_t, rb_t, rc_t, rv_t, hm_t, mi_t, out

        heatmap = np.divide(hm_accum, np.maximum(w_accum, 1e-6))[:orig_h, :orig_w]
        heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)

        sorted_idx = np.argsort(tile_scores)[::-1]
        top_k = min(3, n_tiles)
        top_scores = tile_scores[sorted_idx[:top_k]]
        risk_score = float(np.clip(0.65 * top_scores[0] + 0.35 * float(np.mean(top_scores)), 0.0, 1.0))
        is_contaminated = bool(risk_score >= self.threshold)

        top_cls = tile_cls_probs[sorted_idx[:top_k]]
        w_cls = np.exp((top_scores - top_scores[0]) * 6.0)
        w_cls /= np.sum(w_cls) + 1e-8
        agg_cls = (w_cls[:, None] * top_cls).sum(axis=0)
        agg_cls /= np.sum(agg_cls) + 1e-8

        if 0 <= mag_idx_int < len(MAG_NAMES):
            est_mag = MAG_NAMES[mag_idx_int]
        else:
            est_mag = MAG_NAMES[int(np.argmax(tile_mag_probs.mean(axis=0)))]

        cprobs = _format_contaminant_probs(agg_cls)
        return {
            "risk_score": risk_score,
            "is_contaminated": is_contaminated,
            "heatmap": heatmap,
            "estimated_magnification": est_mag,
            "contaminant_probs": cprobs,
            "class_probs": cprobs,
            "device": self.device,
            "mode": "tiled",
            "num_tiles": int(n_tiles),
        }

    @torch.no_grad()
    def predict_clip(
        self,
        frames: List[np.ndarray],
        magnification: str = "auto",
    ) -> Dict[str, Any]:
        if not frames or len(frames) == 0:
            raise ValueError("frames must be a non-empty list of images")
        mag_idx_int = _normalize_mag_arg(magnification)
        orig_h, orig_w = frames[0].shape[:2]
        if max(orig_h, orig_w) <= self.single_patch_max_dim:
            return self._predict_single_patch(frames, mag_idx_int)
        return self._predict_tiled_highres(frames, mag_idx_int)

    @torch.no_grad()
    def predict_image(
        self,
        image: np.ndarray,
        magnification: str = "auto",
    ) -> Dict[str, Any]:
        return self.predict_clip([image], magnification=magnification)

    # =========================================================================
    # New PAT v3.0 Micro-Cascade Method: analyze_pat()
    # =========================================================================
    def _compute_conformal_pvalue(self, nonconformity_score: float) -> float:
        """Finite-sample Split Conformal p-value: (1 + #{cal >= s}) / (n_cal + 1)."""
        cal = self.conformal_cal_scores
        n = len(cal)
        if n == 0:
            return float(np.clip(1.0 - nonconformity_score, 0.0, 1.0))
        # Number of clean calibration scores >= test score
        idx = int(np.searchsorted(cal, nonconformity_score, side="left"))
        n_ge = n - idx
        return float(np.clip((1.0 + n_ge) / (n + 1.0), 0.0, 1.0))

    @torch.no_grad()
    def analyze_pat(
        self,
        frames: List[np.ndarray],
        magnification: str = "auto",
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """
        SafetyNet-PAT v3.0: Non-aborting Conformal Contamination + Halo-Preserving
        Deconfounded Single-Cell Counting, Viability, Confluency, and Debris Quantification.
        """
        if not frames or len(frames) == 0:
            raise ValueError("frames must be a non-empty list of BGR uint8 images")

        ref_frame = frames[len(frames) // 2]
        if ref_frame.ndim == 2:
            ref_frame = cv2.cvtColor(ref_frame, cv2.COLOR_GRAY2BGR)
        orig_h, orig_w = ref_frame.shape[:2]

        # ---------------------------------------------------------------------
        # Stage 1: Non-Aborting Contamination Safety Net + Auto-Cell-Ruler
        # ---------------------------------------------------------------------
        s1_res = self.predict_clip(frames, magnification=magnification)
        s1_risk = float(s1_res["risk_score"])
        s1_heatmap = s1_res["heatmap"]  # (orig_h, orig_w) float32
        est_mag = str(s1_res["estimated_magnification"])
        mag_idx = MAG_TO_IDX.get(est_mag, 1)

        # ---------------------------------------------------------------------
        # Stage 2: Optical Restoration + Geodesic Flow Instance U-Net (TTA-2)
        # ---------------------------------------------------------------------
        x_6ch, aux_maps = extract_pat_stage2_input(
            ref_frame, s1_heatmap, work_size=self.pat_work_size
        )
        if self.tta_views == 4:
            fg_prob, flow_pred, boundary_prob, sem_probs, dec_feat = run_stage2_tta4(
                self.pat_stage2, x_6ch, self.device
            )
        elif self.tta_views == 2:
            fg_prob, flow_pred, boundary_prob, sem_probs, dec_feat = run_stage2_tta2(
                self.pat_stage2, x_6ch, self.device
            )
        else:
            x_t = torch.from_numpy(x_6ch).unsqueeze(0).to(self.device)
            mi_t = torch.tensor([mag_idx], dtype=torch.long, device=self.device)

            if self.device == "xpu":
                with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                    s2_out = self.pat_stage2(x_t, mi_t)
                torch.xpu.synchronize()
            else:
                s2_out = self.pat_stage2(x_t, mi_t)

            fg_prob = torch.sigmoid(s2_out["fg_logits"].float())[0, 0].cpu().numpy()
            flow_pred = s2_out["flow_pred"].float()[0].cpu().numpy() if "flow_pred" in s2_out else None
            boundary_prob = (
                torch.sigmoid(s2_out["boundary_logits"].float())[0, 0].cpu().numpy()
                if "boundary_logits" in s2_out
                else None
            )
            sem_probs = torch.softmax(s2_out["sem_logits"].float(), dim=1)[0].cpu().numpy()  # (5, S, S)
            dec_feat = s2_out["dec_feat"].float()[0].cpu().numpy()  # (32, S/2, S/2)
            del x_t, mi_t, s2_out

        # Cellpose-style geodesic unit-step flow tracking (~14ms in pure vectorized NumPy/OpenCV)
        if flow_pred is not None:
            inst_map_w = separate_instances_flow(
                fg_prob, flow_pred, boundary_prob=boundary_prob, sem_probs=sem_probs, **self.flow_params
            )
            obj_recs, token_feats = extract_trizone_biophysics(
                inst_map_w,
                aux_maps,
                sem_probs,
                dec_feat,
                mag_str=est_mag,
                fg_prob=fg_prob,
                boundary_prob=boundary_prob,
                flow_pred=flow_pred,
            )
        else:
            inst_map_w = np.zeros_like(fg_prob, dtype=np.int32)
            obj_recs, token_feats = [], np.zeros((0, self.pat_in_dim), dtype=np.float32)

        # ---------------------------------------------------------------------
        # Stage 3: Cross-Object Self-Attention Deconfounding & Noise Rejection
        # ---------------------------------------------------------------------
        scale_y = orig_h / float(self.pat_work_size)
        scale_x = orig_w / float(self.pat_work_size)
        area_scale = scale_y * scale_x

        class_map_w = np.zeros((self.pat_work_size, self.pat_work_size), dtype=np.uint8)
        objects_out: List[Dict[str, Any]] = []
        probs_3: np.ndarray | None = None

        live_halos: List[float] = []
        dead_halos: List[float] = []
        debris_sols: List[float] = []

        if len(obj_recs) > 0:
            tok_in = token_feats[:, self.pat_keep_dims] if self.pat_keep_dims is not None else token_feats
            tok_t = torch.from_numpy(tok_in).unsqueeze(0).to(self.device)
            logits_3 = self.pat_stage3(tok_t)[0].float()  # (M, 5) or (M, 4)
            if self.pat_num_classes == 5 and self.bg_logit_bias != 0.0:
                logits_3 = logits_3.clone()
                logits_3[:, 0] = logits_3[:, 0] + self.bg_logit_bias
            if self.device == "xpu":
                torch.xpu.synchronize()
            probs_3 = torch.softmax(logits_3, dim=-1).cpu().numpy()
            del tok_t, logits_3

            max_uid = int(inst_map_w.max())
            cls_lut = np.zeros(max_uid + 1, dtype=np.uint8)
            for rec, pr_row in zip(obj_recs, probs_3):
                raw_cls = int(np.argmax(pr_row))
                if self.pat_num_classes == 5:
                    # Class 0 = background speckle / bubble / over-split duplicate -> REJECT!
                    if raw_cls == 0:
                        continue
                    pred_cls = raw_cls  # 1:Live, 2:Dead, 3:Debris, 4:Microbe
                    conf = float(pr_row[raw_cls])
                else:
                    pred_cls = raw_cls + 1
                    conf = float(pr_row[raw_cls])

                uid = int(rec["inst_id"])
                if 0 < uid <= max_uid:
                    cls_lut[uid] = pred_cls

                cy_w, cx_w = rec["centroid_work"]
                x1_w, y1_w, x2_w, y2_w = rec["bbox_work"]
                objects_out.append(
                    {
                        "centroid": [float(cy_w * scale_y), float(cx_w * scale_x)],
                        "bbox": [
                            int(round(x1_w * scale_x)),
                            int(round(y1_w * scale_y)),
                            int(round(x2_w * scale_x)),
                            int(round(y2_w * scale_y)),
                        ],
                        "pred_class": pred_cls,
                        "confidence": conf,
                        "halo_to_core_ratio": float(rec["halo_to_core_ratio"]),
                        "area_px": float(rec["area_work"] * area_scale),
                    }
                )
                if pred_cls == 1:
                    live_halos.append(float(rec["halo_to_core_ratio"]))
                elif pred_cls == 2:
                    dead_halos.append(float(rec["halo_to_core_ratio"]))
                elif pred_cls == 3:
                    debris_sols.append(float(rec["solidity"]))
            class_map_w = cls_lut[inst_map_w]

        # Include unsegmented strong Stage-2 pixel microbe regions into class_map_w
        unseg_mic = (class_map_w == 0) & (sem_probs[4] >= 0.55)
        class_map_w[unseg_mic] = 4

        # Split Conformal Prediction for calibrated contamination risk & p-value
        ev_feat = compute_microbe_evidence_features(s1_risk, sem_probs, probs_3, obj_recs)
        conf_logit = float(np.dot(ev_feat, self.conformal_coef) + self.conformal_intercept)
        conf_risk = float(1.0 / (1.0 + np.exp(-np.clip(conf_logit, -20.0, 20.0))))
        nonconf_score = max(0.0, conf_risk - self.conformal_deadband)
        conformal_p = self._compute_conformal_pvalue(nonconf_score)
        is_contaminated = bool(conformal_p <= float(alpha))

        # Crisp contamination heatmap led by Stage-2 class-4 microbe probability (robust against dead cells!)
        mic_map_orig = cv2.resize(sem_probs[4], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        combined_hm = np.clip(0.20 * s1_heatmap + 0.80 * mic_map_orig, 0.0, 1.0).astype(np.float32)

        # Resize class_map cleanly to exact input (H, W)
        if (self.pat_work_size, self.pat_work_size) != (orig_h, orig_w):
            class_map = cv2.resize(class_map_w, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        else:
            class_map = class_map_w

        # Deconfounded PAT Quantitative Metrics (strictly excluding class 3 debris & class 4 microbes!)
        cell_count_live = int(sum(1 for o in objects_out if o["pred_class"] == 1))
        cell_count_dead = int(sum(1 for o in objects_out if o["pred_class"] == 2))
        debris_count = int(sum(1 for o in objects_out if o["pred_class"] == 3))
        microbe_count = int(sum(1 for o in objects_out if o["pred_class"] == 4))

        cell_count_total = cell_count_live + cell_count_dead
        naive_unfiltered_count = cell_count_total + debris_count + microbe_count
        viability = float(cell_count_live / cell_count_total) if cell_count_total > 0 else 0.0
        cell_px = int(np.sum((class_map == 1) | (class_map == 2)))
        confluency_pct = float(np.clip(100.0 * cell_px / max(1, orig_h * orig_w), 0.0, 100.0))
        debris_index = float(
            np.clip(debris_count / max(1, cell_count_total + debris_count), 0.0, 1.0)
        )

        # Transparent biophysical rationale string
        live_h_str = f"{np.mean(live_halos):.2f}" if live_halos else "n/a"
        dead_h_str = f"{np.mean(dead_halos):.2f}" if dead_halos else "n/a"
        deb_s_str = f"{np.mean(debris_sols):.2f}" if debris_sols else "n/a"
        removed_n = debris_count + microbe_count
        physical_rationale = (
            f"[PAT-v3 | Mag={est_mag} | Conformal p={conformal_p:.3f} (alpha={alpha:.2f}, "
            f"{'CONTAMINATED' if is_contaminated else 'CLEAN'})] "
            f"Deconfounded cells={cell_count_total} (Live={cell_count_live}, Dead={cell_count_dead}, "
            f"Viability={viability * 100:.1f}%, Confluency={confluency_pct:.1f}%) "
            f"vs Naive unfiltered={naive_unfiltered_count} (removed {removed_n}: "
            f"{debris_count} debris [mean solidity={deb_s_str}] + {microbe_count} microbes). "
            f"Tri-Zone Halo/Core ratio: Live={live_h_str} vs Dead={dead_h_str}."
        )

        return {
            "cell_count_total": cell_count_total,
            "cell_count_live": cell_count_live,
            "cell_count_dead": cell_count_dead,
            "naive_unfiltered_count": naive_unfiltered_count,
            "viability": viability,
            "confluency_pct": confluency_pct,
            "debris_count": debris_count,
            "debris_index": debris_index,
            "class_map": class_map,
            "objects": objects_out,
            "is_contaminated": is_contaminated,
            "risk_score": conf_risk,
            "conformal_p_value": conformal_p,
            "heatmap": combined_hm,
            "physical_rationale": physical_rationale,
            "estimated_magnification": est_mag,
            "device": self.device,
        }
