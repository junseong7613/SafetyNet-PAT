"""
SafetyNet-PAT Wet-Lab Workbench Core Engine & Validation Ledger (src/workbench_core.py).

Strictly uses frozen on-device weights (default: 1-View Canonical safety_net_pat_canonical.pt)
and zero external heavy packages. Handles:
  1. 8-bit/16-bit TIF/PNG/JPG decoding, vignette auto-crop, scalebar/HUD masking, QC gates
  2. Single-frame / 6-frame burst clip / high-res (>=1600px) 2x2 overlapping tiled inference
  3. Optical Ruler Calibration profiles (data/wetlab_validation/microscope_profiles.json)
  4. Multi-FOV well aggregation, vessel/hemocytometer unit conversion & SHA-256 ledger CRUD
     (data/wetlab_validation/wetlab_master_ledger.csv)
  5. 1,000x Bootstrap Wet-Lab Statistics, Publication Markdown Table & 300 DPI Figure 5
     (data/wetlab_validation/figures/fig5_wetlab_validation.png)
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.stats import wilcoxon
import tifffile
import torch

from src.features_universal import MAG_NAMES, MAG_TO_IDX
from src.journal_plots import Axes, Canvas300, PALETTE
from src.lab_verify import (
    assess_focus_quality,
    assess_magnification_gate,
    crop_eyepiece_vignette,
    mask_scalebar_and_hud,
)
from src.pat_v3_biophysics import (
    compute_microbe_evidence_features,
    extract_pat_stage2_input,
    extract_trizone_biophysics,
    run_stage2_tta2,
    run_stage2_tta4,
    separate_instances_flow,
)
from src.pat_v4_adapter import reset_lab_adapter as _reset_lab_adapter_disk
from src.pat_v4_adapter import train_continual_lab_adapter
from src.pat_v4_model import (
    DEFAULT_PAT_V4_ADAPTER_WEIGHTS,
    DEFAULT_PAT_V4_WEIGHTS,
    PATv4Predictor,
)
from src.pat_v5_adapter import reset_v5_lab_adapter as _reset_v5_lab_adapter_disk
from src.pat_v5_adapter import train_continual_v5_lab_adapter
from src.pat_v5_model import (
    DEFAULT_PAT_V5_ADAPTER_WEIGHTS,
    DEFAULT_PAT_V5_WEIGHTS,
    PATv5Predictor,
)
from src.pat_v6_adapter import reset_v6_lab_adapter as _reset_v6_lab_adapter_disk
from src.pat_v6_adapter import train_continual_v6_lab_adapter
from src.pat_v6_model import (
    DEFAULT_PAT_V6_ADAPTER_WEIGHTS,
    DEFAULT_PAT_V6_WEIGHTS,
    PATv6Predictor,
)
from src.predictor import (
    DEFAULT_PAT_CANONICAL_WEIGHTS,
    DEFAULT_PAT_V3_WEIGHTS,
    SafetyNetPredictor,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
WETLAB_DIR = ROOT_DIR / "data" / "wetlab_validation"
PROFILES_PATH = WETLAB_DIR / "microscope_profiles.json"
LEDGER_PATH = WETLAB_DIR / "wetlab_master_ledger.csv"
RAW_BACKUP_DIR = WETLAB_DIR / "raw_backups"
FIGURES_DIR = WETLAB_DIR / "figures"

VESSEL_AREAS_CM2: Dict[str, float] = {
    "96-well": 0.32,
    "24-well": 1.90,
    "12-well": 3.80,
    "6-well": 9.60,
    "T-25": 25.00,
    "T-75": 75.00,
}

LEDGER_COLUMNS: List[str] = [
    "record_id",
    "timestamp",
    "record_type",           # "multi_fov_well" | "paired_before_after" | "manual_click_fov"
    "well_id",
    "cell_line",
    "optical_mode",
    "vessel_type",
    "vessel_area_cm2",
    "profile_name",
    "magnification",
    "um_per_px",
    "fov_area_mm2",
    "n_fovs",
    "pat_cells_per_fov_mean",
    "pat_cells_per_fov_sd",
    "naive_cells_per_fov_mean",
    "pat_density_cells_cm2",
    "naive_density_cells_cm2",
    "pat_total_cells_well",
    "pat_viability_pct",
    "cw_viability_pct",
    "debris_count_mean",
    "debris_index_mean",
    "d_count_bias_pct",
    "d_viab_bias_pp",
    "is_contaminated",
    "min_conformal_p",
    "gt_source",             # "hemocytometer" | "manual_click" | "before_after" | "none"
    "hemo_live",
    "hemo_dead",
    "hemo_squares",
    "hemo_dilution",
    "hemo_volume_ml",
    "hemo_conc_cells_ml",
    "hemo_total_cells_well",
    "gt_density_cells_cm2",
    "gt_cells_per_fov",
    "gt_viability_pct",
    "before_pat_count",
    "after_pat_count",
    "before_naive_count",
    "after_naive_count",
    "before_pat_viab_pct",
    "after_pat_viab_pct",
    "time_hours",
    "spread_live_mean",
    "rounded_live_mean",
    "rounding_stress_index_pct",
    "true_confluency_pct",
    "fine_debris_count_mean",
    "media_cleanliness_status",
    "debris_clearance_pct",
    "raw_image_files",
    "raw_image_sha256s",
    "notes",
]


def ensure_wetlab_dirs() -> None:
    WETLAB_DIR.mkdir(parents=True, exist_ok=True)
    RAW_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Robust 8-bit & 16-bit Microscopy Decoding + Base64 Helpers
# =============================================================================
def decode_microscopy_bytes(raw_bytes: bytes, filename: str = "image.png") -> np.ndarray:
    """
    Decode JPG/PNG/BMP/TIF (including 12-bit / 16-bit scientific camera TIFFs) into uint8 BGR.
    """
    ext = Path(filename).suffix.lower()
    arr: Optional[np.ndarray] = None
    if ext in (".tif", ".tiff"):
        try:
            arr = tifffile.imread(io.BytesIO(raw_bytes))
            # Handle multi-page/channel-first stacks gracefully
            if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
                arr = np.transpose(arr, (1, 2, 0))
            elif arr.ndim == 3 and arr.shape[2] not in (3, 4):
                arr = arr[0]
            elif arr.ndim > 3:
                while arr.ndim > 2:
                    arr = arr[0]
        except Exception:
            arr = None

    if arr is None:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)

    if arr is None:
        raise ValueError(f"Unsupported or corrupted image file: {filename}")

    if arr.dtype != np.uint8:
        af = arr.astype(np.float32)
        lo, hi = np.percentile(af, [0.2, 99.8])
        if hi <= lo + 1e-6:
            lo, hi = float(af.min()), float(af.max())
        arr = np.clip((af - lo) / max(1e-5, hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if ext in (".tif", ".tiff") and arr.ndim == 3 and arr.shape[2] == 3:
        # tifffile reads RGB; convert to OpenCV BGR
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr


def encode_bgr_to_data_url(img_bgr: np.ndarray, max_dim: int = 1280, fmt: str = ".jpg", quality: int = 90) -> Tuple[str, float]:
    h, w = img_bgr.shape[:2]
    scale = 1.0
    vis = img_bgr
    if max(h, w) > max_dim:
        scale = float(max_dim) / float(max(h, w))
        vis = cv2.resize(img_bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if fmt == ".jpg" else []
    ok, enc = cv2.imencode(fmt, vis, params)
    if not ok:
        raise RuntimeError("Failed to encode image")
    mime = "image/jpeg" if fmt == ".jpg" else "image/png"
    b64 = base64.b64encode(enc.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}", scale


def encode_heatmap_rgba_data_url(heatmap: np.ndarray, max_dim: int = 768) -> str:
    h, w = heatmap.shape[:2]
    hm = np.clip(heatmap.astype(np.float32), 0.0, 1.0)
    if max(h, w) > max_dim:
        sc = float(max_dim) / float(max(h, w))
        hm = cv2.resize(hm, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_LINEAR)
    u8 = (hm * 255.0).astype(np.uint8)
    cm_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    # Alpha scales smoothly so clean low-risk background stays transparent
    alpha = np.clip((hm - 0.08) / 0.65 * 220.0, 0.0, 220.0).astype(np.uint8)
    bgra = cv2.cvtColor(cm_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha
    ok, enc = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("Failed to encode heatmap")
    return "data:image/png;base64," + base64.b64encode(enc.tobytes()).decode("ascii")


def save_raw_backup(raw_bytes: bytes, orig_filename: str, tag: str = "fov") -> Tuple[str, str]:
    ensure_wetlab_dirs()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    ext = Path(orig_filename).suffix.lower() or ".png"
    safe_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in tag)[:28]
    fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_tag}_{sha[:10]}{ext}"
    dst = RAW_BACKUP_DIR / fname
    if not dst.exists():
        dst.write_bytes(raw_bytes)
    return fname, sha


# =============================================================================
# 2. Thread-Safe Frozen Inference Engine (Canonical 1-View + Optional 2x2 Tiling)
# =============================================================================
class WorkbenchEngine:
    """
    Thread-safe wrapper defaulting to SafetyNet-PAT v6.0 (Unified Planar+Phase & Strict In-Focus
    Abstention 6-State, safety_net_pat_v6.pt + optional Continual Lab Adapter), with backward-compatible
    PAT v5.0, PAT v4.2, v3 Canonical, and v3.11 TTA-4 selectable.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._predictors: Dict[str, SafetyNetPredictor] = {}
        self._v4_predictor: Optional[PATv4Predictor] = None
        self._v5_predictor: Optional[PATv5Predictor] = None
        self._v6_predictor: Optional[PATv6Predictor] = None
        self._last_v4_tokens: Optional[np.ndarray] = None
        self._last_v4_objects: List[Dict[str, Any]] = []
        self._last_engine_family: str = "v6"
        if DEFAULT_PAT_V6_WEIGHTS.exists():
            self.default_mode = "v6"
        elif DEFAULT_PAT_V5_WEIGHTS.exists():
            self.default_mode = "v5"
        elif DEFAULT_PAT_V4_WEIGHTS.exists():
            self.default_mode = "v4"
        elif DEFAULT_PAT_CANONICAL_WEIGHTS.exists():
            self.default_mode = "canonical"
        else:
            self.default_mode = "v3_11"

    def resolve_mode(self, mode: str = "auto") -> str:
        m = str(mode or "auto").lower().strip()
        if m in ("", "auto", "default"):
            if DEFAULT_PAT_V6_WEIGHTS.exists():
                return "v6"
            if DEFAULT_PAT_V5_WEIGHTS.exists():
                return "v5"
            if DEFAULT_PAT_V4_WEIGHTS.exists():
                return "v4"
            return "canonical" if DEFAULT_PAT_CANONICAL_WEIGHTS.exists() else "v3_11"
        if m == "v6":
            return "v6" if DEFAULT_PAT_V6_WEIGHTS.exists() else ("v5" if DEFAULT_PAT_V5_WEIGHTS.exists() else "v4")
        if m == "v5":
            return "v5" if DEFAULT_PAT_V5_WEIGHTS.exists() else ("v4" if DEFAULT_PAT_V4_WEIGHTS.exists() else "canonical")
        if m == "v4":
            return "v4" if DEFAULT_PAT_V4_WEIGHTS.exists() else ("canonical" if DEFAULT_PAT_CANONICAL_WEIGHTS.exists() else "v3_11")
        if m == "v3_11":
            return "v3_11"
        return "canonical" if DEFAULT_PAT_CANONICAL_WEIGHTS.exists() else "v3_11"

    def get_v6_predictor(self) -> PATv6Predictor:
        if self._v6_predictor is None:
            shared_s1 = next(iter(self._predictors.values()), None)
            if shared_s1 is None and self._v5_predictor is not None:
                shared_s1 = self._v5_predictor.s1
            if shared_s1 is None and self._v4_predictor is not None:
                shared_s1 = self._v4_predictor.s1
            self._v6_predictor = PATv6Predictor(
                v6_weights_path=DEFAULT_PAT_V6_WEIGHTS,
                adapter_weights_path=DEFAULT_PAT_V6_ADAPTER_WEIGHTS,
                stage1_predictor=shared_s1,
            )
        return self._v6_predictor

    def get_v5_predictor(self) -> PATv5Predictor:
        if self._v5_predictor is None:
            shared_s1 = next(iter(self._predictors.values()), None)
            if shared_s1 is None and self._v6_predictor is not None:
                shared_s1 = self._v6_predictor.s1
            if shared_s1 is None and self._v4_predictor is not None:
                shared_s1 = self._v4_predictor.s1
            self._v5_predictor = PATv5Predictor(
                v5_weights_path=DEFAULT_PAT_V5_WEIGHTS,
                adapter_weights_path=DEFAULT_PAT_V5_ADAPTER_WEIGHTS,
                stage1_predictor=shared_s1,
            )
        return self._v5_predictor

    def get_v4_predictor(self) -> PATv4Predictor:
        if self._v4_predictor is None:
            shared_s1 = next(iter(self._predictors.values()), None)
            if shared_s1 is None and self._v6_predictor is not None:
                shared_s1 = self._v6_predictor.s1
            if shared_s1 is None and self._v5_predictor is not None:
                shared_s1 = self._v5_predictor.s1
            self._v4_predictor = PATv4Predictor(
                v4_weights_path=DEFAULT_PAT_V4_WEIGHTS,
                adapter_path=DEFAULT_PAT_V4_ADAPTER_WEIGHTS,
                stage1_predictor=shared_s1,
            )
        return self._v4_predictor

    def get_predictor(self, mode: str = "canonical") -> SafetyNetPredictor:
        key = "v3_11" if mode == "v3_11" else ("canonical" if DEFAULT_PAT_CANONICAL_WEIGHTS.exists() else "v3_11")
        if key not in self._predictors:
            w_path = DEFAULT_PAT_CANONICAL_WEIGHTS if key == "canonical" else DEFAULT_PAT_V3_WEIGHTS
            self._predictors[key] = SafetyNetPredictor(pat_weights_path=w_path)
        return self._predictors[key]

    def get_status_info(self) -> Dict[str, Any]:
        with self._lock:
            rmode = self.resolve_mode("auto")
            if rmode == "v6":
                p6 = self.get_v6_predictor()
                return {
                    "status": "ok",
                    "default_mode": "v6",
                    "default_model": "SafetyNet-PAT-v6.0-PlanarPrecision-InFocusAbstention",
                    "v6_available": True,
                    "v5_available": DEFAULT_PAT_V5_WEIGHTS.exists(),
                    "v4_available": DEFAULT_PAT_V4_WEIGHTS.exists(),
                    "adapter_active": bool(p6.adapter is not None),
                    "device": p6.device,
                    "total_parameters": p6.total_parameters(),
                    "vessels": VESSEL_AREAS_CM2,
                }
            if rmode == "v5":
                p5 = self.get_v5_predictor()
                return {
                    "status": "ok",
                    "default_mode": "v5",
                    "default_model": "SafetyNet-PAT-v5.0-HH1Nematic-CrossLineage-6State",
                    "v6_available": DEFAULT_PAT_V6_WEIGHTS.exists(),
                    "v5_available": True,
                    "v4_available": DEFAULT_PAT_V4_WEIGHTS.exists(),
                    "adapter_active": bool(p5.adapter is not None),
                    "device": p5.device,
                    "total_parameters": p5.total_parameters(),
                    "vessels": VESSEL_AREAS_CM2,
                }
            if rmode == "v4":
                p4 = self.get_v4_predictor()
                return {
                    "status": "ok",
                    "default_mode": "v4",
                    "default_model": p4.version,
                    "v6_available": DEFAULT_PAT_V6_WEIGHTS.exists(),
                    "v5_available": DEFAULT_PAT_V5_WEIGHTS.exists(),
                    "v4_available": True,
                    "adapter_active": bool(p4.adapter is not None),
                    "device": p4.device,
                    "total_parameters": p4.total_parameters(),
                    "vessels": VESSEL_AREAS_CM2,
                }
            p3 = self.get_predictor(rmode)
            return {
                "status": "ok",
                "default_mode": rmode,
                "default_model": f"{p3.pat_stage3_arch.upper()}-{p3.pat_in_dim}D-{p3.tta_views}View",
                "v6_available": DEFAULT_PAT_V6_WEIGHTS.exists(),
                "v5_available": DEFAULT_PAT_V5_WEIGHTS.exists(),
                "v4_available": DEFAULT_PAT_V4_WEIGHTS.exists(),
                "adapter_active": False,
                "device": p3.device,
                "total_parameters": p3.total_parameters(),
                "vessels": VESSEL_AREAS_CM2,
            }

    def calibrate_lab_adapter(self, corrections: List[Dict[str, Any]], steps: int = 120) -> Dict[str, Any]:
        """Train Continual Lab Adapter from clicked object corrections on the last analyzed v6/v5/v4 FOV."""
        with self._lock:
            if self._last_v4_tokens is None or len(self._last_v4_tokens) == 0:
                raise ValueError("먼저 Tab 1에서 PAT v6.0/v5.0/v4.2 판독을 실행한 뒤 교정할 객체를 클릭하세요.")
            if not corrections:
                raise ValueError("교정할 객체를 1개 이상 선택하세요.")

            toks_sel = []
            lbls_sel = []
            n_tok = len(self._last_v4_tokens)
            for c in corrections:
                oi = int(c["obj_idx"])
                tc = int(c["target_cls"])
                if 0 <= oi < n_tok and 0 <= tc <= 5:
                    toks_sel.append(self._last_v4_tokens[oi])
                    lbls_sel.append(tc)
            if not toks_sel:
                raise ValueError("유효한 객체 인덱스/클래스 교정이 없습니다.")

            if self._last_engine_family == "v6" and DEFAULT_PAT_V6_WEIGHTS.exists():
                p6 = self.get_v6_predictor()
                stats = train_continual_v6_lab_adapter(
                    new_tokens=np.asarray(toks_sel, dtype=np.float32),
                    new_labels=np.asarray(lbls_sel, dtype=np.int64),
                    base_stage3=p6.stage3,
                    device=p6.device,
                    steps=int(steps),
                )
                p6.reload_adapter(DEFAULT_PAT_V6_ADAPTER_WEIGHTS)
                stats["adapter_active"] = bool(p6.adapter is not None)
                return stats

            if self._last_engine_family == "v5" and DEFAULT_PAT_V5_WEIGHTS.exists():
                p5 = self.get_v5_predictor()
                stats = train_continual_v5_lab_adapter(
                    new_tokens=np.asarray(toks_sel, dtype=np.float32),
                    new_labels=np.asarray(lbls_sel, dtype=np.int64),
                    base_stage3=p5.stage3,
                    device=p5.device,
                    steps=int(steps),
                )
                p5.reload_adapter(DEFAULT_PAT_V5_ADAPTER_WEIGHTS)
                stats["adapter_active"] = bool(p5.adapter is not None)
                return stats

            p4 = self.get_v4_predictor()
            stats = train_continual_lab_adapter(
                new_tokens=np.asarray(toks_sel, dtype=np.float32),
                new_labels=np.asarray(lbls_sel, dtype=np.int64),
                base_stage3=p4.stage3,
                device=p4.device,
                steps=int(steps),
            )
            p4.reload_adapter(DEFAULT_PAT_V4_ADAPTER_WEIGHTS)
            stats["adapter_active"] = bool(p4.adapter is not None)
            return stats

    def reset_lab_adapter(self) -> Dict[str, Any]:
        with self._lock:
            r4 = _reset_lab_adapter_disk()
            r5 = _reset_v5_lab_adapter_disk()
            r6 = _reset_v6_lab_adapter_disk()
            if self._v4_predictor is not None:
                self._v4_predictor.adapter = None
            if self._v5_predictor is not None:
                self._v5_predictor.adapter = None
            if self._v6_predictor is not None:
                self._v6_predictor.adapter = None
            return {"reset": bool(r4 or r5 or r6), "adapter_active": False}

    def _run_single_view_or_tta(
        self,
        pred: SafetyNetPredictor,
        frames: List[np.ndarray],
        magnification: str,
        alpha: float,
    ) -> Dict[str, Any]:
        ref = frames[len(frames) // 2]
        orig_h, orig_w = ref.shape[:2]

        s1_res = pred.predict_clip(frames, magnification=magnification)
        s1_risk = float(s1_res["risk_score"])
        s1_hm = s1_res["heatmap"]
        est_mag = str(s1_res["estimated_magnification"])
        mag_idx = MAG_TO_IDX.get(est_mag, 1)

        x_6ch, aux_maps = extract_pat_stage2_input(ref, s1_hm, work_size=pred.pat_work_size)
        with torch.no_grad():
            if pred.tta_views == 4:
                fg_p, fl_p, bp_p, sem_p, dec_f = run_stage2_tta4(pred.pat_stage2, x_6ch, pred.device)
            elif pred.tta_views == 2:
                fg_p, fl_p, bp_p, sem_p, dec_f = run_stage2_tta2(pred.pat_stage2, x_6ch, pred.device)
            else:
                x_t = torch.from_numpy(x_6ch).unsqueeze(0).to(pred.device)
                mi_t = torch.tensor([mag_idx], dtype=torch.long, device=pred.device)
                if pred.device == "xpu":
                    with torch.amp.autocast(device_type="xpu", dtype=torch.float16):
                        s2_out = pred.pat_stage2(x_t, mi_t)
                    torch.xpu.synchronize()
                else:
                    s2_out = pred.pat_stage2(x_t, mi_t)
                fg_p = torch.sigmoid(s2_out["fg_logits"].float())[0, 0].cpu().numpy()
                fl_p = s2_out["flow_pred"].float()[0].cpu().numpy()
                bp_p = torch.sigmoid(s2_out["boundary_logits"].float())[0, 0].cpu().numpy()
                sem_p = torch.softmax(s2_out["sem_logits"].float(), dim=1)[0].cpu().numpy()
                dec_f = s2_out["dec_feat"].float()[0].cpu().numpy()
                del x_t, mi_t, s2_out

        inst_w = separate_instances_flow(fg_p, fl_p, boundary_prob=bp_p, sem_probs=sem_p, **pred.flow_params)
        obj_recs, toks = extract_trizone_biophysics(
            inst_w, aux_maps, sem_p, dec_f, mag_str=est_mag,
            fg_prob=fg_p, boundary_prob=bp_p, flow_pred=fl_p,
        )

        sx = orig_w / float(pred.pat_work_size)
        sy = orig_h / float(pred.pat_work_size)
        probs_3: Optional[np.ndarray] = None
        objects_draw: List[Dict[str, Any]] = []
        cw_live = 0
        cw_tot = 0
        cell_px_w = 0

        if len(obj_recs) > 0:
            tok_in = toks[:, pred.pat_keep_dims] if pred.pat_keep_dims is not None else toks
            with torch.no_grad():
                lg = pred.pat_stage3(torch.from_numpy(tok_in).unsqueeze(0).to(pred.device))[0].float()
                if pred.bg_logit_bias != 0.0:
                    lg = lg.clone()
                    lg[:, 0] += pred.bg_logit_bias
                if pred.device == "xpu":
                    torch.xpu.synchronize()
                lg_np = lg.cpu().numpy()
                probs_3 = torch.softmax(lg, dim=-1).cpu().numpy()

            for rec_o, pr_row, lg_row in zip(obj_recs, probs_3, lg_np):
                raw_cls = int(np.argmax(pr_row))
                if raw_cls == 0:
                    continue
                uid = int(rec_o["inst_id"])
                cy_w, cx_w = rec_o["centroid_work"]
                cw_tot += 1
                if lg_row[1] >= lg_row[2]:
                    cw_live += 1
                if raw_cls in (1, 2):
                    cell_px_w += int(rec_o["area_work"])

                # Extract compact vector contour in original (orig_w, orig_h) coordinates!
                x1, y1, x2, y2 = rec_o["bbox_work"]
                sub_m = (inst_w[y1 : y2 + 1, x1 : x2 + 1] == uid).astype(np.uint8)
                cnts, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                poly: List[List[float]] = []
                if cnts:
                    big = max(cnts, key=cv2.contourArea)
                    approx = cv2.approxPolyDP(big, epsilon=0.85, closed=True)
                    pts = approx.reshape(-1, 2)
                    poly = [[round((float(px) + x1) * sx, 1), round((float(py) + y1) * sy, 1)] for px, py in pts]

                rad_orig = float(math.sqrt(max(1.0, float(rec_o["area_work"]) * sx * sy) / math.pi))
                objects_draw.append(
                    {
                        "cls": raw_cls,
                        "cx": round(float(cx_w * sx), 1),
                        "cy": round(float(cy_w * sy), 1),
                        "r": round(rad_orig, 1),
                        "conf": round(float(pr_row[raw_cls]), 3),
                        "halo_ratio": round(float(rec_o["halo_to_core_ratio"]), 3),
                        "contour": poly,
                    }
                )

        ev_feat = compute_microbe_evidence_features(s1_risk, sem_p, probs_3, obj_recs)
        conf_logit = float(np.dot(ev_feat, pred.conformal_coef) + pred.conformal_intercept)
        conf_risk = float(1.0 / (1.0 + np.exp(-np.clip(conf_logit, -20.0, 20.0))))
        nonconf_score = max(0.0, conf_risk - pred.conformal_deadband)
        conformal_p = pred._compute_conformal_pvalue(nonconf_score)
        is_contaminated = bool(conformal_p <= float(alpha))

        mic_orig = cv2.resize(sem_p[4], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        heatmap = np.clip(0.20 * s1_hm + 0.80 * mic_orig, 0.0, 1.0).astype(np.float32)
        confluency_pct = float(np.clip(100.0 * cell_px_w / float(pred.pat_work_size * pred.pat_work_size), 0.0, 100.0))

        return {
            "objects": objects_draw,
            "heatmap": heatmap,
            "cw_live": cw_live,
            "cw_tot": cw_tot,
            "confluency_pct": confluency_pct,
            "is_contaminated": is_contaminated,
            "risk_score": conf_risk,
            "conformal_p": conformal_p,
            "est_mag": est_mag,
        }

    def _run_2x2_tiled(
        self,
        pred: SafetyNetPredictor,
        frames: List[np.ndarray],
        magnification: str,
        alpha: float,
    ) -> Dict[str, Any]:
        """
        2x2 overlapping tiled inference (~12% overlap) for ultra-high-resolution microscopy (>=1600px)
        with quadrant ownership + seam NMS deduplication so cells on borders are never double-counted.
        """
        ref = frames[len(frames) // 2]
        h, w = ref.shape[:2]
        hm_mid, wm_mid = h // 2, w // 2
        ov_h, ov_w = max(48, int(round(h * 0.12))), max(48, int(round(w * 0.12)))

        # (tile_y1, tile_y2, tile_x1, tile_x2, own_y1, own_y2, own_x1, own_x2)
        tile_specs = [
            (0, min(h, hm_mid + ov_h), 0, min(w, wm_mid + ov_w), 0, hm_mid, 0, wm_mid),
            (0, min(h, hm_mid + ov_h), max(0, wm_mid - ov_w), w, 0, hm_mid, wm_mid, w),
            (max(0, hm_mid - ov_h), h, 0, min(w, wm_mid + ov_w), hm_mid, h, 0, wm_mid),
            (max(0, hm_mid - ov_h), h, max(0, wm_mid - ov_w), w, hm_mid, h, wm_mid, w),
        ]

        hm_acc = np.zeros((h, w), dtype=np.float32)
        w_acc = np.zeros((h, w), dtype=np.float32)
        kept_objects: List[Dict[str, Any]] = []
        cw_live_sum = 0
        cw_tot_sum = 0
        confl_vals = []
        max_risk = 0.0
        min_p = 1.0
        any_contam = False
        mags = []

        for ty1, ty2, tx1, tx2, oy1, oy2, ox1, ox2 in tile_specs:
            sub_frames = [f[ty1:ty2, tx1:tx2] for f in frames]
            res = self._run_single_view_or_tta(pred, sub_frames, magnification, alpha)
            th, tw = ty2 - ty1, tx2 - tx1

            # Smooth cosine blend window for seamless heatmap stitching
            wy = np.ones(th, dtype=np.float32)
            wx = np.ones(tw, dtype=np.float32)
            ry, rx = max(8, ov_h // 2), max(8, ov_w // 2)
            if ty1 > 0:
                wy[:ry] = np.linspace(0.15, 1.0, ry)
            if ty2 < h:
                wy[-ry:] = np.linspace(1.0, 0.15, ry)
            if tx1 > 0:
                wx[:rx] = np.linspace(0.15, 1.0, rx)
            if tx2 < w:
                wx[-rx:] = np.linspace(1.0, 0.15, rx)
            win = np.outer(wy, wx)
            hm_acc[ty1:ty2, tx1:tx2] += res["heatmap"] * win
            w_acc[ty1:ty2, tx1:tx2] += win

            confl_vals.append(res["confluency_pct"])
            max_risk = max(max_risk, res["risk_score"])
            min_p = min(min_p, res["conformal_p"])
            any_contam = any_contam or res["is_contaminated"]
            mags.append(res["est_mag"])

            # Map objects to global coordinates, keep objects owned by this quadrant + seam dedup
            tile_kept_n = 0
            for obj in res["objects"]:
                gx = obj["cx"] + tx1
                gy = obj["cy"] + ty1
                if not (ox1 <= gx < ox2 and oy1 <= gy < oy2):
                    continue
                # Seam proximity dedup against already kept objects
                dup = False
                for ex in kept_objects:
                    if abs(ex["cx"] - gx) < 28.0 and abs(ex["cy"] - gy) < 28.0:
                        tol = max(10.0, 0.75 * min(ex["r"], obj["r"]))
                        if math.hypot(ex["cx"] - gx, ex["cy"] - gy) <= tol:
                            dup = True
                            break
                if dup:
                    continue
                g_poly = [[round(pt[0] + tx1, 1), round(pt[1] + ty1, 1)] for pt in obj["contour"]]
                kept_objects.append({**obj, "cx": round(gx, 1), "cy": round(gy, 1), "contour": g_poly})
                tile_kept_n += 1

            # Scale closed-world live/tot proportionally to kept quadrant fraction
            frac = tile_kept_n / float(max(1, len(res["objects"])))
            cw_live_sum += int(round(res["cw_live"] * frac))
            cw_tot_sum += int(round(res["cw_tot"] * frac))

        heatmap = np.clip(hm_acc / np.maximum(w_acc, 1e-6), 0.0, 1.0).astype(np.float32)
        est_mag = max(set(mags), key=mags.count) if mags else "10x"
        return {
            "objects": kept_objects,
            "heatmap": heatmap,
            "cw_live": cw_live_sum,
            "cw_tot": cw_tot_sum,
            "confluency_pct": float(np.mean(confl_vals)) if confl_vals else 0.0,
            "is_contaminated": any_contam,
            "risk_score": max_risk,
            "conformal_p": min_p,
            "est_mag": est_mag,
        }

    def analyze_frames(
        self,
        frames: List[np.ndarray],
        magnification: str = "auto",
        optical_mode: str = "auto",
        alpha: float = 0.05,
        enable_vignette_crop: bool = True,
        enable_hud_mask: bool = False,
        tiling_mode: str = "auto",   # v4: "auto"|"force_2x2" -> Seamless Full-FOV ON, "off" -> 384px; v3: >=1600px 2x2
        model_mode: str = "auto",    # "auto" (v4 default) | "v4" | "canonical" | "v3_11"
        include_visuals: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not frames:
            raise ValueError("Empty frames list")

        resolved_mode = self.resolve_mode(model_mode)

        # ---- PAT v6.0 / v5.0 / v4.2 Seamless Full-FOV 6-State Engine ----
        if resolved_mode in ("v6", "v5", "v4"):
            seamless_on = (str(tiling_mode).lower() != "off")
            is_v6 = (resolved_mode == "v6")
            is_v5 = (resolved_mode == "v5")
            with self._lock:
                if is_v6:
                    p_eng = self.get_v6_predictor()
                    v4_res = p_eng.analyze_v6(
                        frames=frames,
                        magnification=magnification,
                        alpha=alpha,
                        auto_crop_vignette=enable_vignette_crop,
                        auto_mask_hud=enable_hud_mask,
                        seamless_stitch=seamless_on,
                        return_tokens=True,
                    )
                elif is_v5:
                    p_eng = self.get_v5_predictor()
                    v4_res = p_eng.analyze_v5(
                        frames=frames,
                        magnification=magnification,
                        alpha=alpha,
                        auto_crop_vignette=enable_vignette_crop,
                        auto_mask_hud=enable_hud_mask,
                        seamless_stitch=seamless_on,
                        return_tokens=True,
                    )
                else:
                    p_eng = self.get_v4_predictor()
                    v4_res = p_eng.analyze_v4(
                        frames=frames,
                        magnification=magnification,
                        alpha=alpha,
                        enable_vignette_crop=enable_vignette_crop,
                        enable_hud_mask=enable_hud_mask,
                        seamless_stitch=seamless_on,
                        return_tokens=True,
                    )
                ref = v4_res["preprocessed_bgr"]
                orig_h, orig_w = ref.shape[:2]
                focus_info = assess_focus_quality(ref)
                mag_info = assess_magnification_gate(p_eng.s1, [ref], requested_mag=magnification)
                gray_std = float(np.std(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)))

                is_blank = bool(v4_res.get("is_blank_frame", False))
                is_fov_abst = bool(v4_res.get("fov_abstained", False))
                if is_blank or is_fov_abst or (not is_v6 and not focus_info["focus_passed"]):
                    self._last_v4_tokens = None
                    self._last_v4_objects = []
                    qc_abst = (
                        "FOV_ABSTAIN_REFOCUS_REQUIRED"
                        if (is_v6 and not is_blank)
                        else "REJECT_OUT_OF_FOCUS"
                    )
                    res_out: Dict[str, Any] = {
                        "engine_version": "v6.0" if is_v6 else ("v5.0" if is_v5 else "v4.2"),
                        "imaging_mode": str(v4_res.get("imaging_mode", "BLANK_FRAME" if is_blank else "PHASE_CONTRAST")),
                        "optical_modality": str(v4_res.get("optical_modality", "BLANK_FRAME" if is_blank else "PHASE_CONTRAST")),
                        "count_grade": str(v4_res.get("count_grade", "ABSTAINED_REFOCUS_REQUIRED")),
                        "mag_regime": str(v4_res.get("mag_regime", "ABSTAINED")),
                        "sub_nyquist_abstained": False,
                        "fov_abstained": True,
                        "fov_focus_status": str(v4_res.get("fov_focus_status", qc_abst)),
                        "abstain_reason": str(v4_res.get("abstain_reason", "")),
                        "abstained_out_of_focus_count": 0,
                        "abstained_objects": [],
                        "qc_status": qc_abst,
                        "is_blank_frame": is_blank,
                        "mag_gate": mag_info["mag_gate_warning"],
                        "model_mode": p_eng.version,
                        "adapter_active": bool(p_eng.adapter is not None),
                        "seamless_stitched": seamless_on,
                        "device": p_eng.device,
                        "tiling_used": False,
                        "n_frames": len(frames),
                        "optical_mode": optical_mode,
                        "orig_width": orig_w,
                        "orig_height": orig_h,
                        "gray_contrast_std": round(gray_std, 2),
                        "letterbox_cropped": bool(v4_res.get("letterbox_cropped", False)),
                        "vignette_cropped": bool(v4_res.get("vignette_cropped", False)),
                        "overlay_masked": bool(v4_res.get("overlay_masked", False)),
                        "overlay_masked_pct": float(v4_res.get("overlay_masked_pct", 0.0)),
                        **focus_info,
                        **mag_info,
                        "median_aspect_ratio": 1.0,
                        "spindle_elongation_pct": 0.0,
                        "sigma_sensor": float(v4_res.get("sigma_sensor", 0.0)),
                        "global_nematic_coherency": 0.0,
                        "cell_count_total": 0,
                        "cell_count_live": 0,
                        "spread_live_count": 0,
                        "rounded_live_count": 0,
                        "cell_count_dead": 0,
                        "debris_count": 0,
                        "coarse_debris_count": 0,
                        "fine_debris_count": 0,
                        "fine_debris_density_per_mpix": 0.0,
                        "media_cleanliness_status": "CLEAN",
                        "microbe_count": 0,
                        "naive_unfiltered_count": 0,
                        "viability_pct": 0.0,
                        "closed_world_viability_pct": 0.0,
                        "rounding_stress_index_pct": 0.0,
                        "true_confluency_pct": 0.0,
                        "confluency_pct": 0.0,
                        "debris_index": 0.0,
                        "delta_count_bias_pct": 0.0,
                        "delta_viability_bias_pp": 0.0,
                        "is_contaminated": False,
                        "risk_score": 0.0,
                        "conformal_p_value": 1.0,
                        "objects": [],
                        "fine_debris_points": [],
                        "confluency_polygons": [],
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                    if include_visuals:
                        b64_img, disp_sc = encode_bgr_to_data_url(ref, max_dim=1280)
                        res_out["base_image_url"] = b64_img
                        res_out["display_scale"] = disp_sc
                        res_out["heatmap_url"] = ""
                    return res_out

                # Cache object tokens for interactive Continual Lab Adapter calibration
                self._last_v4_tokens = v4_res.get("_tokens")
                self._last_v4_objects = v4_res["objects"]
                self._last_engine_family = "v6" if is_v6 else ("v5" if is_v5 else "v4")

            objs_clean = []
            for o in v4_res["objects"]:
                objs_clean.append(
                    {
                        "obj_idx": int(o["obj_idx"]),
                        "cls": int(o["cls_v4"]),
                        "cls_v4": int(o["cls_v4"]),
                        "cls_name": str(o["cls_name"]),
                        "pred_class": int(o["pred_class"]),
                        "focus_status": str(o.get("focus_status", "IN_FOCUS")),
                        "boundary_acuity_snr": float(o.get("boundary_acuity_snr", 0.0)),
                        "mtf_sharpness_ratio": float(o.get("mtf_sharpness_ratio", 0.0)),
                        "cx": float(o["cx"]),
                        "cy": float(o["cy"]),
                        "r": float(o["r"]),
                        "conf": float(o["conf"]),
                        "halo_ratio": float(o["halo_to_core_ratio"]),
                        "circularity": float(o["circularity"]),
                        "aspect_ratio": float(o.get("aspect_ratio", 1.0)),
                        "vacuole_index": float(o["vacuole_index"]),
                        "blebbing_index": float(o["blebbing_index"]),
                        "contour": o["contour"],
                    }
                )

            res_out = {
                "engine_version": "v6.0" if is_v6 else ("v5.0" if is_v5 else "v4.2"),
                "imaging_mode": str(v4_res.get("imaging_mode", "CULTURE_PLATE")),
                "optical_modality": str(v4_res.get("optical_modality", v4_res.get("imaging_mode", "CULTURE_PLATE"))),
                "count_grade": str(v4_res.get("count_grade", "PHASE_ESTIMATE")),
                "mag_regime": str(v4_res.get("mag_regime", "10x_STANDARD")),
                "mag_regime_reason": str(v4_res.get("mag_regime_reason", "")),
                "rescale_factor": float(v4_res.get("rescale_factor", 1.0)),
                "sub_nyquist_abstained": bool(v4_res.get("sub_nyquist_abstained", False)),
                "fov_abstained": False,
                "fov_focus_status": str(v4_res.get("fov_focus_status", "IN_FOCUS_PASS")),
                "abstained_out_of_focus_count": int(v4_res.get("abstained_out_of_focus_count", 0)),
                "abstained_objects": v4_res.get("abstained_objects", []),
                "grid_info": v4_res.get("grid_info", {"is_hemocytometer_grid": False}),
                "hemocytometer_concentration": v4_res.get("hemocytometer_concentration"),
                "qc_status": "PASS_WITH_MAG_WARN" if mag_info["mag_gate_warning"] == "WARN_MANUAL_MAG" else "PASS",
                "is_blank_frame": False,
                "mag_gate": mag_info["mag_gate_warning"],
                "model_mode": v4_res["version"],
                "adapter_active": bool(v4_res["adapter_active"]),
                "seamless_stitched": bool(v4_res["seamless_stitched"]),
                "device": v4_res["device"],
                "tiling_used": bool(v4_res["seamless_stitched"]),
                "n_frames": len(frames),
                "optical_mode": optical_mode,
                "orig_width": orig_w,
                "orig_height": orig_h,
                "gray_contrast_std": round(gray_std, 2),
                "sigma_sensor": float(v4_res.get("sigma_sensor", 0.0)),
                "global_nematic_coherency": float(v4_res.get("global_nematic_coherency", 0.0)),
                "nematic_monolayer_rescued": bool(v4_res.get("nematic_monolayer_rescued", False)),
                "median_aspect_ratio": float(v4_res.get("median_aspect_ratio", 1.0)),
                "spindle_elongation_pct": float(v4_res.get("spindle_elongation_pct", 0.0)),
                "letterbox_cropped": bool(v4_res.get("letterbox_cropped", False)),
                "vignette_cropped": bool(v4_res.get("vignette_cropped", False)),
                "overlay_masked": bool(v4_res.get("overlay_masked", False)),
                "overlay_masked_pct": float(v4_res.get("overlay_masked_pct", 0.0)),
                **focus_info,
                **mag_info,
                "estimated_magnification": v4_res["estimated_magnification"],
                "cell_count_total": int(v4_res["cell_count_total"]),
                "cell_count_live": int(v4_res["cell_count_live"]),
                "spread_live_count": int(v4_res["spread_live_count"]),
                "rounded_live_count": int(v4_res["rounded_live_count"]),
                "cell_count_dead": int(v4_res["cell_count_dead"]),
                "debris_count": int(v4_res["debris_count"]),
                "coarse_debris_count": int(v4_res["coarse_debris_count"]),
                "fine_debris_count": int(v4_res["fine_debris_count"]),
                "fine_debris_density_per_mpix": float(v4_res["fine_debris_density_per_mpix"]),
                "media_cleanliness_status": str(v4_res["media_cleanliness_status"]),
                "microbe_count": int(v4_res["microbe_count"]),
                "naive_unfiltered_count": int(v4_res["naive_unfiltered_count"]),
                "viability_pct": float(v4_res["viability_pct"]),
                "closed_world_viability_pct": float(v4_res["closed_world_viability_pct"]),
                "rounding_stress_index_pct": float(v4_res["rounding_stress_index_pct"]),
                "true_confluency_pct": float(v4_res["true_confluency_pct"]),
                "confluency_pct": float(v4_res["true_confluency_pct"]),
                "debris_index": float(v4_res["debris_index"]),
                "delta_count_bias_pct": float(v4_res["delta_count_bias_pct"]),
                "delta_viability_bias_pp": float(v4_res["delta_viability_bias_pp"]),
                "is_contaminated": bool(v4_res["is_contaminated"]),
                "risk_score": float(v4_res["risk_score"]),
                "conformal_p_value": float(v4_res["conformal_p_value"]),
                "objects": objs_clean,
                "fine_debris_points": v4_res["fine_debris_points"],
                "confluency_polygons": v4_res["confluency_polygons"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            if include_visuals:
                b64_img, disp_sc = encode_bgr_to_data_url(ref, max_dim=1280)
                res_out["base_image_url"] = b64_img
                res_out["display_scale"] = disp_sc
                res_out["heatmap_url"] = encode_heatmap_rgba_data_url(v4_res["heatmap"], max_dim=768)
            return res_out

        # ---- Legacy v3 Canonical / v3.11 TTA-4 Engine ----
        proc_frames = []
        vig_meta: Dict[str, Any] = {"vignette_cropped": False}
        hud_meta: Dict[str, Any] = {"overlay_masked": False, "overlay_masked_pct": 0.0}
        mid_i = len(frames) // 2
        for fi, fr in enumerate(frames):
            cur = fr
            if enable_vignette_crop:
                cur, vm = crop_eyepiece_vignette(cur)
                if fi == mid_i:
                    vig_meta = vm
            if enable_hud_mask:
                cur, _, hm = mask_scalebar_and_hud(cur, enabled=True)
                if fi == mid_i:
                    hud_meta = hm
            proc_frames.append(cur)

        ref = proc_frames[mid_i]
        orig_h, orig_w = ref.shape[:2]

        with self._lock:
            pred = self.get_predictor(resolved_mode)
            focus_info = assess_focus_quality(ref)
            mag_info = assess_magnification_gate(pred, proc_frames, requested_mag=magnification)

            use_tiling = (tiling_mode == "force_2x2") or (tiling_mode == "auto" and max(orig_h, orig_w) >= 1600)
            if use_tiling and min(orig_h, orig_w) < 320:
                use_tiling = False

            if not focus_info["focus_passed"]:
                res_out = {
                    "engine_version": "v3",
                    "qc_status": "REJECT_OUT_OF_FOCUS",
                    "mag_gate": mag_info["mag_gate_warning"],
                    "model_mode": f"{pred.pat_stage3_arch.upper()}-{pred.pat_in_dim}D-{pred.tta_views}View",
                    "adapter_active": False,
                    "seamless_stitched": False,
                    "device": pred.device,
                    "tiling_used": False,
                    "n_frames": len(proc_frames),
                    "optical_mode": optical_mode,
                    "orig_width": orig_w,
                    "orig_height": orig_h,
                    **vig_meta,
                    **hud_meta,
                    **focus_info,
                    **mag_info,
                    "cell_count_total": 0,
                    "cell_count_live": 0,
                    "spread_live_count": 0,
                    "rounded_live_count": 0,
                    "cell_count_dead": 0,
                    "debris_count": 0,
                    "coarse_debris_count": 0,
                    "fine_debris_count": 0,
                    "media_cleanliness_status": "CLEAN",
                    "microbe_count": 0,
                    "naive_unfiltered_count": 0,
                    "viability_pct": 0.0,
                    "closed_world_viability_pct": 0.0,
                    "rounding_stress_index_pct": 0.0,
                    "true_confluency_pct": 0.0,
                    "confluency_pct": 0.0,
                    "debris_index": 0.0,
                    "delta_count_bias_pct": 0.0,
                    "delta_viability_bias_pp": 0.0,
                    "is_contaminated": False,
                    "risk_score": 0.0,
                    "conformal_p_value": 1.0,
                    "objects": [],
                    "fine_debris_points": [],
                    "confluency_polygons": [],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                if include_visuals:
                    b64_img, disp_sc = encode_bgr_to_data_url(ref, max_dim=1280)
                    res_out["base_image_url"] = b64_img
                    res_out["display_scale"] = disp_sc
                    res_out["heatmap_url"] = ""
                return res_out

            core = (
                self._run_2x2_tiled(pred, proc_frames, magnification, alpha)
                if use_tiling
                else self._run_single_view_or_tta(pred, proc_frames, magnification, alpha)
            )

        objs = core["objects"]
        n_live = sum(1 for o in objs if o["cls"] == 1)
        n_dead = sum(1 for o in objs if o["cls"] == 2)
        n_deb = sum(1 for o in objs if o["cls"] == 3)
        n_mic = sum(1 for o in objs if o["cls"] == 4)
        n_tot = n_live + n_dead
        n_naive = n_tot + n_deb + n_mic

        pat_viab = float(n_live / n_tot) if n_tot > 0 else 0.0
        cw_viab = float(core["cw_live"] / core["cw_tot"]) if core["cw_tot"] > 0 else pat_viab
        debris_idx = float(np.clip(n_deb / float(max(1, n_tot + n_deb)), 0.0, 1.0))
        d_cnt_bias = (n_naive - n_tot) / float(max(1, n_tot)) * 100.0
        d_viab_bias = (pat_viab - cw_viab) * 100.0

        res_out = {
            "engine_version": "v3",
            "qc_status": "PASS_WITH_MAG_WARN" if mag_info["mag_gate_warning"] == "WARN_MANUAL_MAG" else "PASS",
            "mag_gate": mag_info["mag_gate_warning"],
            "model_mode": f"{pred.pat_stage3_arch.upper()}-{pred.pat_in_dim}D-{pred.tta_views}View",
            "adapter_active": False,
            "seamless_stitched": False,
            "device": pred.device,
            "tiling_used": use_tiling,
            "n_frames": len(proc_frames),
            "optical_mode": optical_mode,
            "orig_width": orig_w,
            "orig_height": orig_h,
            **vig_meta,
            **hud_meta,
            **focus_info,
            **mag_info,
            "estimated_magnification": core["est_mag"] if magnification == "auto" else magnification,
            "cell_count_total": n_tot,
            "cell_count_live": n_live,
            "spread_live_count": n_live,
            "rounded_live_count": 0,
            "cell_count_dead": n_dead,
            "debris_count": n_deb,
            "coarse_debris_count": n_deb,
            "fine_debris_count": 0,
            "media_cleanliness_status": "CLEAN",
            "microbe_count": n_mic,
            "naive_unfiltered_count": n_naive,
            "viability_pct": round(pat_viab * 100.0, 2),
            "closed_world_viability_pct": round(cw_viab * 100.0, 2),
            "rounding_stress_index_pct": 0.0,
            "true_confluency_pct": round(float(core["confluency_pct"]), 2),
            "confluency_pct": round(float(core["confluency_pct"]), 2),
            "debris_index": round(debris_idx, 4),
            "delta_count_bias_pct": round(d_cnt_bias, 2),
            "delta_viability_bias_pp": round(d_viab_bias, 2),
            "is_contaminated": bool(core["is_contaminated"]),
            "risk_score": round(float(core["risk_score"]), 4),
            "conformal_p_value": round(float(core["conformal_p"]), 4),
            "objects": objs,
            "fine_debris_points": [],
            "confluency_polygons": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if include_visuals:
            b64_img, disp_sc = encode_bgr_to_data_url(ref, max_dim=1280)
            res_out["base_image_url"] = b64_img
            res_out["display_scale"] = disp_sc
            res_out["heatmap_url"] = encode_heatmap_rgba_data_url(core["heatmap"], max_dim=768)
        return res_out


# =============================================================================
# 3. Optical Ruler Calibration Profiles (microscope_profiles.json)
# =============================================================================
def load_profiles() -> List[Dict[str, Any]]:
    ensure_wetlab_dirs()
    if not PROFILES_PATH.exists():
        return []
    try:
        data = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data.get("profiles", [])
    except Exception:
        return []


def save_profile(
    profile_name: str,
    magnification: str,
    optical_mode: str,
    point1: Tuple[float, float],
    point2: Tuple[float, float],
    known_length_um: float,
    image_width_px: int,
    image_height_px: int,
    notes: str = "",
) -> Dict[str, Any]:
    ensure_wetlab_dirs()
    px_dist = float(math.hypot(float(point2[0]) - float(point1[0]), float(point2[1]) - float(point1[1])))
    if px_dist < 2.0:
        raise ValueError("Selected calibration points are too close (<2 px).")
    if known_length_um <= 0.0:
        raise ValueError("Known physical length (um) must be positive.")

    um_per_px = float(known_length_um) / px_dist
    fov_w_um = um_per_px * float(image_width_px)
    fov_h_um = um_per_px * float(image_height_px)
    fov_area_mm2 = (fov_w_um * fov_h_um) / 1.0e6
    fov_area_cm2 = fov_area_mm2 / 100.0

    rec = {
        "profile_name": profile_name.strip() or f"Microscope_{magnification}_{datetime.now().strftime('%m%d_%H%M')}",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "magnification": magnification,
        "optical_mode": optical_mode,
        "point1_px": [round(float(point1[0]), 2), round(float(point1[1]), 2)],
        "point2_px": [round(float(point2[0]), 2), round(float(point2[1]), 2)],
        "pixel_distance": round(px_dist, 3),
        "known_length_um": round(float(known_length_um), 3),
        "image_width_px": int(image_width_px),
        "image_height_px": int(image_height_px),
        "um_per_px": round(um_per_px, 6),
        "fov_width_um": round(fov_w_um, 2),
        "fov_height_um": round(fov_h_um, 2),
        "fov_area_mm2": round(fov_area_mm2, 6),
        "fov_area_cm2": round(fov_area_cm2, 8),
        "notes": notes,
    }

    profiles = [p for p in load_profiles() if p.get("profile_name") != rec["profile_name"]]
    profiles.append(rec)
    PROFILES_PATH.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def delete_profile(profile_name: str) -> bool:
    profiles = load_profiles()
    kept = [p for p in profiles if p.get("profile_name") != profile_name]
    if len(kept) == len(profiles):
        return False
    PROFILES_PATH.write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


# =============================================================================
# 4. Hemocytometer Conversion, Multi-FOV Aggregation & Master CSV Ledger CRUD
# =============================================================================
def compute_hemocytometer_metrics(
    live_count: float,
    dead_count: float,
    n_squares: float,
    dilution_factor: float,
    total_volume_ml: float,
    vessel_area_cm2: float,
) -> Dict[str, float]:
    """
    Standard Neubauer hemocytometer equations:
      Each large 1mm x 1mm x 0.1mm square = 10^-4 mL.
      Conc (cells/mL) = ((live + dead) / n_squares) * dilution_factor * 10^4
      Total cells/well = Conc * total_volume_ml
      Surface density (cells/cm^2) = Total cells/well / vessel_area_cm2
      Trypan Blue Viability (%) = 100 * live / (live + dead)
    """
    sq = max(1e-6, float(n_squares))
    dil = max(1e-6, float(dilution_factor))
    vol = max(0.0, float(total_volume_ml))
    v_area = max(1e-6, float(vessel_area_cm2))
    tot = max(0.0, float(live_count) + float(dead_count))
    conc_ml = (tot / sq) * dil * 1.0e4
    tot_well = conc_ml * vol
    dens_cm2 = tot_well / v_area
    viab_pct = (100.0 * float(live_count) / tot) if tot > 0.0 else 0.0
    return {
        "hemo_conc_cells_ml": round(conc_ml, 2),
        "hemo_total_cells_well": round(tot_well, 2),
        "gt_density_cells_cm2": round(dens_cm2, 2),
        "gt_viability_pct": round(viab_pct, 2),
    }


def aggregate_multi_fov_well(
    fov_results: List[Dict[str, Any]],
    fov_area_mm2: float,
    vessel_area_cm2: float,
) -> Dict[str, Any]:
    """Aggregate 1..5 FOV readings from a single well into Mean ± SD & physical surface/well densities."""
    valid = [r for r in fov_results if r.get("qc_status") != "REJECT_OUT_OF_FOCUS"]
    if not valid:
        raise ValueError("All FOVs in this well were rejected (REJECT_OUT_OF_FOCUS).")

    pat_counts = np.array([float(r["cell_count_total"]) for r in valid], dtype=np.float64)
    naive_counts = np.array([float(r["naive_unfiltered_count"]) for r in valid], dtype=np.float64)
    pat_viabs = np.array([float(r["viability_pct"]) for r in valid], dtype=np.float64)
    cw_viabs = np.array([float(r["closed_world_viability_pct"]) for r in valid], dtype=np.float64)
    deb_cnts = np.array([float(r["debris_count"]) for r in valid], dtype=np.float64)
    deb_idxs = np.array([float(r["debris_index"]) for r in valid], dtype=np.float64)
    d_cnts = np.array([float(r["delta_count_bias_pct"]) for r in valid], dtype=np.float64)
    d_viabs = np.array([float(r["delta_viability_bias_pp"]) for r in valid], dtype=np.float64)

    mean_pat = float(np.mean(pat_counts))
    sd_pat = float(np.std(pat_counts, ddof=1)) if len(pat_counts) > 1 else 0.0
    mean_naive = float(np.mean(naive_counts))

    fov_cm2 = max(1e-9, float(fov_area_mm2) / 100.0) if fov_area_mm2 > 0 else 0.0
    pat_dens = (mean_pat / fov_cm2) if fov_cm2 > 0 else 0.0
    naive_dens = (mean_naive / fov_cm2) if fov_cm2 > 0 else 0.0
    pat_well = pat_dens * float(vessel_area_cm2) if (fov_cm2 > 0 and vessel_area_cm2 > 0) else 0.0

    any_contam = any(bool(r.get("is_contaminated", False)) for r in valid)
    min_p = float(min(float(r.get("conformal_p_value", 1.0)) for r in valid))

    spread_cnts = np.array([float(r.get("spread_live_count", r.get("cell_count_live", 0))) for r in valid], dtype=np.float64)
    rounded_cnts = np.array([float(r.get("rounded_live_count", 0)) for r in valid], dtype=np.float64)
    rsi_vals = np.array([float(r.get("rounding_stress_index_pct", 0.0)) for r in valid], dtype=np.float64)
    confl_vals = np.array([float(r.get("true_confluency_pct", r.get("confluency_pct", 0.0))) for r in valid], dtype=np.float64)
    fine_debs = np.array([float(r.get("fine_debris_count", 0.0)) for r in valid], dtype=np.float64)

    clean_rank = {"CLEAN": 0, "MODERATE_DEBRIS": 1, "MEDIA_CHANGE_RECOMMENDED": 2}
    worst_status = max(
        (str(r.get("media_cleanliness_status", "CLEAN")) for r in valid),
        key=lambda s: clean_rank.get(s, 0),
    )

    return {
        "n_fovs": len(valid),
        "pat_cells_per_fov_mean": round(mean_pat, 3),
        "pat_cells_per_fov_sd": round(sd_pat, 3),
        "naive_cells_per_fov_mean": round(mean_naive, 3),
        "pat_density_cells_cm2": round(pat_dens, 2),
        "naive_density_cells_cm2": round(naive_dens, 2),
        "pat_total_cells_well": round(pat_well, 2),
        "pat_viability_pct": round(float(np.mean(pat_viabs)), 2),
        "cw_viability_pct": round(float(np.mean(cw_viabs)), 2),
        "spread_live_mean": round(float(np.mean(spread_cnts)), 2),
        "rounded_live_mean": round(float(np.mean(rounded_cnts)), 2),
        "rounding_stress_index_pct": round(float(np.mean(rsi_vals)), 2),
        "true_confluency_pct": round(float(np.mean(confl_vals)), 2),
        "debris_count_mean": round(float(np.mean(deb_cnts)), 2),
        "fine_debris_count_mean": round(float(np.mean(fine_debs)), 2),
        "debris_index_mean": round(float(np.mean(deb_idxs)), 4),
        "media_cleanliness_status": worst_status,
        "d_count_bias_pct": round(float(np.mean(d_cnts)), 2),
        "d_viab_bias_pp": round(float(np.mean(d_viabs)), 2),
        "is_contaminated": any_contam,
        "min_conformal_p": round(min_p, 4),
    }


def compute_doubling_time_from_ledger(cell_line: str = "", well_id: str = "") -> Dict[str, Any]:
    """
    Compute exponential growth rate (mu, h^-1) and Doubling Time (Td = ln(2)/mu, hours)
    from time-stamped rows in wetlab_master_ledger.csv.
    """
    rows = read_ledger()
    cl_f = cell_line.strip().lower()
    wl_f = well_id.strip().lower()

    pts = []
    for r in rows:
        th = _fval(r, "time_hours")
        if th is None:
            continue
        if cl_f and str(r.get("cell_line", "")).strip().lower() != cl_f:
            continue
        if wl_f and str(r.get("well_id", "")).strip().lower() != wl_f:
            continue
        dens = _fval(r, "pat_density_cells_cm2")
        fov_c = _fval(r, "pat_cells_per_fov_mean")
        val = dens if (dens is not None and dens > 0) else (fov_c if (fov_c is not None and fov_c > 0) else None)
        unit = "cells/cm^2" if (dens is not None and dens > 0) else "cells/FOV"
        if val is None:
            continue
        pts.append(
            {
                "record_id": r.get("record_id", ""),
                "well_id": r.get("well_id", ""),
                "cell_line": r.get("cell_line", ""),
                "time_hours": float(th),
                "value": float(val),
                "unit": unit,
                "viability_pct": _fval(r, "pat_viability_pct"),
                "true_confluency_pct": _fval(r, "true_confluency_pct"),
                "media_cleanliness_status": r.get("media_cleanliness_status", ""),
            }
        )

    pts.sort(key=lambda x: x["time_hours"])
    if len(pts) < 2:
        raise ValueError("배가 시간(Td) 계산에는 '배양 경과 시간(time_hours)'이 기록된 샘플이 최소 2건 이상 필요합니다.")

    t_arr = np.array([p["time_hours"] for p in pts], dtype=np.float64)
    y_arr = np.array([p["value"] for p in pts], dtype=np.float64)
    if float(np.ptp(t_arr)) < 1e-6:
        raise ValueError("서로 다른 경과 시간(hours) 포인트가 최소 2개 이상 필요합니다.")

    ln_y = np.log(np.maximum(1e-6, y_arr))
    slope, intercept = np.polyfit(t_arr, ln_y, 1)
    y_hat = slope * t_arr + intercept
    ss_res = float(np.sum((ln_y - y_hat) ** 2))
    ss_tot = float(np.sum((ln_y - np.mean(ln_y)) ** 2))
    r2_exp = float(1.0 - ss_res / max(1e-12, ss_tot)) if ss_tot > 1e-12 else 1.0

    td_h = float(math.log(2.0) / slope) if slope > 1e-6 else None
    fold_exp = float(y_arr[-1] / max(1e-6, y_arr[0]))
    delta_t = float(t_arr[-1] - t_arr[0])

    return {
        "n_points": len(pts),
        "unit": pts[0]["unit"],
        "cell_line_filter": cell_line.strip() or "ALL",
        "well_id_filter": well_id.strip() or "ALL",
        "delta_t_hours": round(delta_t, 2),
        "growth_rate_per_h": round(float(slope), 5),
        "doubling_time_hours": round(td_h, 2) if td_h is not None else None,
        "fold_expansion": round(fold_exp, 3),
        "r2_exponential": round(float(np.clip(r2_exp, 0.0, 1.0)), 4),
        "points": pts,
    }


def read_ledger() -> List[Dict[str, Any]]:
    ensure_wetlab_dirs()
    if not LEDGER_PATH.exists():
        return []
    with open(LEDGER_PATH, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_ledger(rows: List[Dict[str, Any]]) -> None:
    ensure_wetlab_dirs()
    tmp = LEDGER_PATH.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            clean_r = {k: ("" if r.get(k) is None else r.get(k)) for k in LEDGER_COLUMNS}
            w.writerow(clean_r)
    tmp.replace(LEDGER_PATH)


def append_ledger_record(record: Dict[str, Any]) -> Dict[str, Any]:
    rows = read_ledger()
    rec = dict(record)
    if not rec.get("record_id"):
        rec["record_id"] = f"WL-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
    if not rec.get("timestamp"):
        rec["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows.append(rec)
    _write_ledger(rows)
    return rec


def update_ledger_record(record_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rows = read_ledger()
    updated = None
    for r in rows:
        if r.get("record_id") == record_id:
            for k, v in updates.items():
                if k in LEDGER_COLUMNS and k != "record_id":
                    r[k] = "" if v is None else v
            # Recompute hemocytometer derived fields automatically if edited
            if r.get("gt_source") == "hemocytometer" and str(r.get("hemo_live", "")).strip() != "":
                try:
                    hm = compute_hemocytometer_metrics(
                        float(r["hemo_live"]),
                        float(r.get("hemo_dead") or 0),
                        float(r.get("hemo_squares") or 4),
                        float(r.get("hemo_dilution") or 2),
                        float(r.get("hemo_volume_ml") or 1),
                        float(r.get("vessel_area_cm2") or 1.9),
                    )
                    r.update(hm)
                except Exception:
                    pass
            updated = r
            break
    if updated is not None:
        _write_ledger(rows)
    return updated


def delete_ledger_record(record_id: str) -> bool:
    rows = read_ledger()
    kept = [r for r in rows if r.get("record_id") != record_id]
    if len(kept) == len(rows):
        return False
    _write_ledger(kept)
    return True


# =============================================================================
# 5. Wet-Lab Publication Statistics (1,000x Bootstrap 95% CI) & 300 DPI Figure 5
# =============================================================================
def _fval(row: Dict[str, Any], key: str) -> Optional[float]:
    v = row.get(key, "")
    if v is None or str(v).strip() == "":
        return None
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except Exception:
        return None


def _bootstrap_metric(fn, arrays: Tuple[np.ndarray, ...], n_boot: int = 1000, seed: int = 2026) -> Tuple[float, float, float]:
    n = len(arrays[0])
    pt = float(fn(*arrays))
    if n < 2:
        return pt, pt, pt
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            v = float(fn(*(a[idx] for a in arrays)))
            if not math.isnan(v) and not math.isinf(v):
                vals.append(v)
        except Exception:
            pass
    if not vals:
        return pt, pt, pt
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)


def _ccc_fn(x: np.ndarray, y: np.ndarray) -> float:
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    cov = float(np.cov(x, y, ddof=1)[0, 1])
    return float(2.0 * cov / max(1e-12, vx + vy + (mx - my) ** 2))


def _r2_lin_fn(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    return r * r


def _mape_fn(gt: np.ndarray, pr: np.ndarray) -> float:
    return float(np.mean(np.abs(pr - gt) / np.maximum(1e-6, np.abs(gt))) * 100.0)


def _mae_fn(gt: np.ndarray, pr: np.ndarray) -> float:
    return float(np.mean(np.abs(pr - gt)))


def generate_wetlab_fig5_and_stats(unit_mode: str = "auto") -> Dict[str, Any]:
    """
    Compute 1,000x bootstrap 95% CI Wet-Lab validation statistics from wetlab_master_ledger.csv,
    render 300 DPI Figure 5 (data/wetlab_validation/figures/fig5_wetlab_validation.png),
    and export publication Markdown summary table.
    """
    ensure_wetlab_dirs()
    rows = read_ledger()
    if not rows:
        raise ValueError("wetlab_master_ledger.csv에 기록된 샘플이 없습니다. Tab 3에서 먼저 샘플을 저장해 주세요.")

    # Decide unit: cells/cm^2 (when hemocytometer density pairs exist) vs cells/FOV (manual click pairs)
    dens_pairs = []
    fov_pairs = []
    viab_pairs = []
    ba_pairs = []

    for r in rows:
        gt_d = _fval(r, "gt_density_cells_cm2")
        pat_d = _fval(r, "pat_density_cells_cm2")
        naive_d = _fval(r, "naive_density_cells_cm2")
        if gt_d is not None and gt_d > 0 and pat_d is not None and pat_d > 0:
            dens_pairs.append((gt_d, pat_d, naive_d if naive_d is not None else pat_d, r.get("well_id", "")))

        gt_f = _fval(r, "gt_cells_per_fov")
        pat_f = _fval(r, "pat_cells_per_fov_mean")
        naive_f = _fval(r, "naive_cells_per_fov_mean")
        if gt_f is not None and gt_f > 0 and pat_f is not None:
            fov_pairs.append((gt_f, pat_f, naive_f if naive_f is not None else pat_f, r.get("well_id", "")))

        gt_v = _fval(r, "gt_viability_pct")
        pat_v = _fval(r, "pat_viability_pct")
        cw_v = _fval(r, "cw_viability_pct")
        if gt_v is not None and pat_v is not None:
            viab_pairs.append((gt_v, pat_v, cw_v if cw_v is not None else pat_v, r.get("well_id", "")))

        b_pat = _fval(r, "before_pat_count")
        a_pat = _fval(r, "after_pat_count")
        b_cw = _fval(r, "before_naive_count")
        a_cw = _fval(r, "after_naive_count")
        if b_pat is not None and a_pat is not None and b_pat > 0:
            ba_pairs.append((b_pat, a_pat, b_cw if b_cw is not None else b_pat, a_cw if a_cw is not None else a_pat))

    if unit_mode == "cells_cm2" or (unit_mode == "auto" and len(dens_pairs) >= 2):
        active_unit = "cells/cm^2"
        cnt_pairs = dens_pairs
    elif len(fov_pairs) >= 2:
        active_unit = "cells/FOV"
        cnt_pairs = fov_pairs
    elif len(dens_pairs) >= 1:
        active_unit = "cells/cm^2"
        cnt_pairs = dens_pairs
    else:
        active_unit = "cells/FOV"
        cnt_pairs = fov_pairs

    if len(cnt_pairs) < 2:
        raise ValueError(
            f"통계 분석 및 Figure 5 생성에는 실측 매칭 샘플이 최소 2건 이상 필요합니다 "
            f"(현재 density 매칭 {len(dens_pairs)}건, FOV 매칭 {len(fov_pairs)}건)."
        )

    gt_c = np.array([p[0] for p in cnt_pairs], dtype=np.float64)
    pat_c = np.array([p[1] for p in cnt_pairs], dtype=np.float64)
    cw_c = np.array([p[2] for p in cnt_pairs], dtype=np.float64)

    r2_pt, r2_lo, r2_hi = _bootstrap_metric(_r2_lin_fn, (gt_c, pat_c))
    ccc_pt, ccc_lo, ccc_hi = _bootstrap_metric(_ccc_fn, (gt_c, pat_c))
    mape_pt, mape_lo, mape_hi = _bootstrap_metric(_mape_fn, (gt_c, pat_c))
    cw_mape_pt, cw_mape_lo, cw_mape_hi = _bootstrap_metric(_mape_fn, (gt_c, cw_c))
    r_val = float(np.corrcoef(gt_c, pat_c)[0, 1]) if (np.std(gt_c) > 1e-9 and np.std(pat_c) > 1e-9) else 0.0

    # Bland-Altman 95% LoA (PAT - GT)
    diff_c = pat_c - gt_c
    ba_bias = float(np.mean(diff_c))
    ba_sd = float(np.std(diff_c, ddof=1)) if len(diff_c) > 1 else 0.0
    ba_loa_lo = ba_bias - 1.96 * ba_sd
    ba_loa_hi = ba_bias + 1.96 * ba_sd

    # Paired Wilcoxon p-value for Closed-World vs PAT APE rescue
    ape_pat_vec = np.abs(pat_c - gt_c) / np.maximum(1e-6, gt_c) * 100.0
    ape_cw_vec = np.abs(cw_c - gt_c) / np.maximum(1e-6, gt_c) * 100.0
    diff_ape = ape_cw_vec - ape_pat_vec
    if len(diff_ape[np.abs(diff_ape) > 1e-9]) >= 3:
        try:
            _, p_rescue_cnt = wilcoxon(diff_ape, alternative="two-sided")
            p_rescue_cnt = float(p_rescue_cnt)
        except Exception:
            p_rescue_cnt = 1.0
    else:
        p_rescue_cnt = 1.0

    # Viability metrics
    viab_stats: Dict[str, Any] = {"n": len(viab_pairs)}
    gt_v = np.array([p[0] for p in viab_pairs], dtype=np.float64) if viab_pairs else np.zeros(0)
    pat_v = np.array([p[1] for p in viab_pairs], dtype=np.float64) if viab_pairs else np.zeros(0)
    cw_v = np.array([p[2] for p in viab_pairs], dtype=np.float64) if viab_pairs else np.zeros(0)
    if len(viab_pairs) >= 2:
        vmae_pt, vmae_lo, vmae_hi = _bootstrap_metric(_mae_fn, (gt_v, pat_v))
        cw_vmae_pt, cw_vmae_lo, cw_vmae_hi = _bootstrap_metric(_mae_fn, (gt_v, cw_v))
        vccc_pt, vccc_lo, vccc_hi = _bootstrap_metric(_ccc_fn, (gt_v, pat_v))
        vr2_pt, vr2_lo, vr2_hi = _bootstrap_metric(_r2_lin_fn, (gt_v, pat_v))
        viab_stats.update(
            {
                "viability_mae_pp": round(vmae_pt, 3),
                "viability_mae_ci95": [round(vmae_lo, 3), round(vmae_hi, 3)],
                "cw_viability_mae_pp": round(cw_vmae_pt, 3),
                "cw_viability_mae_ci95": [round(cw_vmae_lo, 3), round(cw_vmae_hi, 3)],
                "viability_ccc": round(vccc_pt, 4),
                "viability_ccc_ci95": [round(vccc_lo, 4), round(vccc_hi, 4)],
                "viability_r2": round(vr2_pt, 4),
                "viability_r2_ci95": [round(vr2_lo, 4), round(vr2_hi, 4)],
                "viability_rescue_pp": round(cw_vmae_pt - vmae_pt, 3),
            }
        )

    # Before-After invariance stats
    ba_stats: Dict[str, Any] = {"n": len(ba_pairs)}
    if ba_pairs:
        pat_drift = [abs(a - b) / max(1.0, b) * 100.0 for b, a, _, _ in ba_pairs]
        cw_drift = [abs(ac - bc) / max(1.0, bc) * 100.0 for _, _, bc, ac in ba_pairs]
        ba_stats["pat_before_after_drift_pct"] = round(float(np.mean(pat_drift)), 2)
        ba_stats["cw_before_after_drift_pct"] = round(float(np.mean(cw_drift)), 2)

    stats = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "unit": active_unit,
        "n_count_pairs": len(cnt_pairs),
        "pearson_r": round(r_val, 4),
        "r2": round(r2_pt, 4),
        "r2_ci95": [round(r2_lo, 4), round(r2_hi, 4)],
        "lins_ccc": round(ccc_pt, 4),
        "lins_ccc_ci95": [round(ccc_lo, 4), round(ccc_hi, 4)],
        "pat_mape_pct": round(mape_pt, 2),
        "pat_mape_ci95": [round(mape_lo, 2), round(mape_hi, 2)],
        "cw_mape_pct": round(cw_mape_pt, 2),
        "cw_mape_ci95": [round(cw_mape_lo, 2), round(cw_mape_hi, 2)],
        "count_rescue_pp": round(cw_mape_pt - mape_pt, 2),
        "count_rescue_wilcoxon_p": round(p_rescue_cnt, 6),
        "bland_altman_bias": round(ba_bias, 2),
        "bland_altman_sd": round(ba_sd, 2),
        "bland_altman_loa_lo": round(ba_loa_lo, 2),
        "bland_altman_loa_hi": round(ba_loa_hi, 2),
        "viability": viab_stats,
        "before_after": ba_stats,
    }

    fig_path = FIGURES_DIR / "fig5_wetlab_validation.png"
    _render_fig5_wetlab(gt_c, pat_c, cw_c, gt_v, pat_v, cw_v, stats, fig_path)

    md_lines = [
        f"# Figure 5. Wet-Lab Prospective Validation Summary ({stats['generated_at']})",
        f"- **비교 단위:** `{active_unit}` | **유효 실측 매칭 수:** `n = {stats['n_count_pairs']}` | **부트스트랩:** `1,000회 95% CI`",
        "",
        "| 정량 지표 | SafetyNet-PAT (1-View Canonical) | Closed-World (간섭 미제거) | 95% Bootstrap CI / 비고 |",
        "| :--- | :---: | :---: | :---: |",
        f"| **계수 결정계수 ($R^2$)** | **`{stats['r2']:.4f}`** | — | [`{stats['r2_ci95'][0]:.4f}`, `{stats['r2_ci95'][1]:.4f}`] ($r={stats['pearson_r']:.4f}$) |",
        f"| **Lin's CCC (일치상관계수)** | **`{stats['lins_ccc']:.4f}`** | — | [`{stats['lins_ccc_ci95'][0]:.4f}`, `{stats['lins_ccc_ci95'][1]:.4f}`] |",
        f"| **계수 오차 (Count MAPE)** | **`{stats['pat_mape_pct']:.2f}%`** | `{stats['cw_mape_pct']:.2f}%` | PAT [`{stats['pat_mape_ci95'][0]:.2f}%`, `{stats['pat_mape_ci95'][1]:.2f}%`] / 구제 **`{stats['count_rescue_pp']:+.2f}%p`** ($p={stats['count_rescue_wilcoxon_p']:.4g}$) |",
        f"| **Bland-Altman 95% LoA ({active_unit})** | Bias **`{stats['bland_altman_bias']:+.2f}`** | — | 95% LoA: [`{stats['bland_altman_loa_lo']:+.2f}`, `{stats['bland_altman_loa_hi']:+.2f}`] |",
    ]
    if viab_stats.get("n", 0) >= 2:
        md_lines.append(
            f"| **생존율 오차 (Viability MAE, n={viab_stats['n']})** | **`{viab_stats['viability_mae_pp']:.2f}%p`** | `{viab_stats['cw_viability_mae_pp']:.2f}%p` | PAT [`{viab_stats['viability_mae_ci95'][0]:.2f}`, `{viab_stats['viability_mae_ci95'][1]:.2f}`] / CCC `{viab_stats['viability_ccc']:.4f}` / 구제 **`{viab_stats['viability_rescue_pp']:+.2f}%p`** |"
        )
    if ba_stats.get("n", 0) >= 1:
        md_lines.append(
            f"| **동일 시야 전·후 불변성 (n={ba_stats['n']})** | **`{ba_stats['pat_before_after_drift_pct']:.2f}%`** | `{ba_stats['cw_before_after_drift_pct']:.2f}%` | 파편 투입 전·후 계수 변동폭 |"
        )

    md_text = "\n".join(md_lines) + "\n"
    md_path = FIGURES_DIR / "fig5_wetlab_summary.md"
    md_path.write_text(md_text, encoding="utf-8")
    (FIGURES_DIR / "fig5_wetlab_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    b64_fig = "data:image/png;base64," + base64.b64encode(fig_path.read_bytes()).decode("ascii")
    return {
        "stats": stats,
        "markdown_table": md_text,
        "figure_path": str(fig_path),
        "markdown_path": str(md_path),
        "figure_data_url": b64_fig,
    }


def _render_fig5_wetlab(
    gt_c: np.ndarray,
    pat_c: np.ndarray,
    cw_c: np.ndarray,
    gt_v: np.ndarray,
    pat_v: np.ndarray,
    cw_v: np.ndarray,
    stats: Dict[str, Any],
    out_path: Path,
) -> None:
    c = Canvas300(2400, 1650)
    unit = stats["unit"]
    c.text(
        (1200, 38),
        f"Figure 5. Prospective Wet-Lab Validation of SafetyNet-PAT (1-View Canonical, n = {stats['n_count_pairs']})",
        size=34, bold=True, color=PALETTE["navy"], anchor="mt",
    )
    c.text(
        (1200, 84),
        f"R^2 = {stats['r2']:.3f} | Lin's CCC = {stats['lins_ccc']:.3f} (95% CI [{stats['lins_ccc_ci95'][0]:.3f}, {stats['lins_ccc_ci95'][1]:.3f}]) | "
        f"PAT MAPE = {stats['pat_mape_pct']:.2f}% vs Closed-World = {stats['cw_mape_pct']:.2f}%",
        size=22, color=PALETTE["slate"], anchor="mt",
    )

    # Panel A: Identity Regression (PAT & Closed-World vs Ground Truth)
    lim_hi = max(float(np.max(gt_c)), float(np.max(pat_c)), float(np.max(cw_c))) * 1.12
    axA = Axes(
        c, (185, 195, 1130, 750), xlim=(0, lim_hi), ylim=(0, lim_hi),
        title=f"Quantitative Concordance ({unit})",
        xlabel=f"Wet-Lab Reference ({unit})",
        ylabel=f"Predicted ({unit})",
        panel_tag="A",
    )
    c.line([(axA.px(0), axA.py(0)), (axA.px(lim_hi), axA.py(lim_hi))], PALETTE["slate"], width=2.2, dashed=True)
    for x, y_cw, y_pat in zip(gt_c, cw_c, pat_c):
        c.marker((axA.px(float(x)), axA.py(float(y_cw))), color=PALETTE["vermilion"], radius=6.5, shape="s")
        c.marker((axA.px(float(x)), axA.py(float(y_pat))), color=PALETTE["blue"], radius=8.0, shape="o")
    axA.draw_legend(
        [
            (f"SafetyNet-PAT (CCC={stats['lins_ccc']:.3f})", PALETTE["blue"], "o", False),
            (f"Closed-World (MAPE={stats['cw_mape_pct']:.1f}%)", PALETTE["vermilion"], "s", False),
            ("Identity (y = x)", PALETTE["slate"], "D", True),
        ],
        loc="upper left", font_size=19,
    )

    # Panel B: Bland-Altman 95% LoA
    means = 0.5 * (gt_c + pat_c)
    diffs = pat_c - gt_c
    y_abs = max(abs(stats["bland_altman_loa_lo"]), abs(stats["bland_altman_loa_hi"]), float(np.max(np.abs(diffs)))) * 1.25 + 1.0
    axB = Axes(
        c, (1375, 195, 2320, 750), xlim=(0, lim_hi), ylim=(-y_abs, y_abs),
        title=f"Bland-Altman 95% Agreement ({unit})",
        xlabel=f"Mean of PAT & Reference ({unit})",
        ylabel=f"Difference: PAT - Ref ({unit})",
        panel_tag="B",
    )
    axB.hline(0.0, PALETTE["slate"], width=1.6, dashed=True)
    axB.hline(stats["bland_altman_bias"], PALETTE["blue"], width=2.8, dashed=False, label=f"Bias: {stats['bland_altman_bias']:+.1f}")
    axB.hline(stats["bland_altman_loa_hi"], PALETTE["vermilion"], width=2.2, dashed=True, label=f"+1.96 SD: {stats['bland_altman_loa_hi']:+.1f}")
    axB.hline(stats["bland_altman_loa_lo"], PALETTE["vermilion"], width=2.2, dashed=True, label=f"-1.96 SD: {stats['bland_altman_loa_lo']:+.1f}")
    for xm, yd in zip(means, diffs):
        c.marker((axB.px(float(xm)), axB.py(float(yd))), color=PALETTE["teal"], radius=8.0, shape="D")

    # Panel C: Viability Concordance (Trypan Blue / Manual vs PAT & Closed-World)
    axC = Axes(
        c, (185, 965, 1130, 1520), xlim=(0, 105), ylim=(0, 105),
        title="Label-Free Viability Concordance (%)",
        xlabel="Reference Viability (Trypan Blue / Manual, %)",
        ylabel="Predicted Viability (%)",
        xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100], panel_tag="C",
    )
    c.line([(axC.px(0), axC.py(0)), (axC.px(100), axC.py(100))], PALETTE["slate"], width=2.2, dashed=True)
    if len(gt_v) >= 1:
        for x, y_cw, y_pat in zip(gt_v, cw_v, pat_v):
            c.marker((axC.px(float(x)), axC.py(float(y_cw))), color=PALETTE["vermilion"], radius=6.5, shape="s")
            c.marker((axC.px(float(x)), axC.py(float(y_pat))), color=PALETTE["blue"], radius=8.0, shape="o")
        v_s = stats["viability"]
        lbl_pat = f"SafetyNet-PAT (MAE={v_s.get('viability_mae_pp', 0):.2f}pp)" if v_s.get("n", 0) >= 2 else "SafetyNet-PAT"
        lbl_cw = f"Closed-World (MAE={v_s.get('cw_viability_mae_pp', 0):.2f}pp)" if v_s.get("n", 0) >= 2 else "Closed-World"
        axC.draw_legend([(lbl_pat, PALETTE["blue"], "o", False), (lbl_cw, PALETTE["vermilion"], "s", False)], loc="upper left", font_size=19)
    else:
        c.text(((185 + 1130) / 2, (965 + 1520) / 2), "No paired viability records yet", size=22, color=PALETTE["slate"], anchor="mm")

    # Panel D: Closed-World vs SafetyNet-PAT Error Rescue Comparison (with 95% Bootstrap CI whiskers)
    v_s = stats["viability"]
    has_v = v_s.get("n", 0) >= 2
    bars_x = [0, 1] if has_v else [0]
    x_lbls = ["Count MAPE (%)", "Viability MAE (%p)"] if has_v else ["Count MAPE (%)"]
    cw_vals = [stats["cw_mape_pct"], v_s["cw_viability_mae_pp"]] if has_v else [stats["cw_mape_pct"]]
    cw_cis = [stats["cw_mape_ci95"], v_s["cw_viability_mae_ci95"]] if has_v else [stats["cw_mape_ci95"]]
    pat_vals = [stats["pat_mape_pct"], v_s["viability_mae_pp"]] if has_v else [stats["pat_mape_pct"]]
    pat_cis = [stats["pat_mape_ci95"], v_s["viability_mae_ci95"]] if has_v else [stats["pat_mape_ci95"]]

    ymax_d = max(20.0, max(ci[1] for ci in cw_cis + pat_cis) * 1.22)
    axD = Axes(
        c, (1375, 965, 2320, 1520), xlim=(-0.6, len(bars_x) - 0.4), ylim=(0, ymax_d),
        title="Interference Deconfounding Rescue (95% Bootstrap CI)",
        xlabel="Validation Error Metric (Lower is Better)",
        ylabel="Error Magnitude (% or %p)",
        xticks=bars_x, xticklabels=x_lbls, panel_tag="D",
    )
    bw = 0.28
    for xi in bars_x:
        for off, val, ci, col in [
            (-bw * 0.56, cw_vals[xi], cw_cis[xi], PALETTE["vermilion"]),
            (bw * 0.56, pat_vals[xi], pat_cis[xi], PALETTE["blue"]),
        ]:
            cx = axD.px(xi + off)
            x0, x1 = axD.px(xi + off - bw * 0.46), axD.px(xi + off + bw * 0.46)
            y0, y1 = axD.py(val), axD.py(0.0)
            c.rect((x0, y0, x1, y1), fill=col, outline=PALETTE["dark"], width=1.4)
            py_lo, py_hi = axD.py(min(ymax_d, ci[0])), axD.py(min(ymax_d, ci[1]))
            c.line([(cx, py_lo), (cx, py_hi)], PALETTE["dark"], width=2.4)
            c.line([(cx - 7, py_lo), (cx + 7, py_lo)], PALETTE["dark"], width=2.2)
            c.line([(cx - 7, py_hi), (cx + 7, py_hi)], PALETTE["dark"], width=2.2)
            c.text((cx, py_hi - 10), f"{val:.2f}", size=20, bold=True, color=PALETTE["dark"], anchor="mb")
    axD.draw_legend(
        [
            ("Closed-World (Unfiltered)", PALETTE["vermilion"], "s", False),
            ("SafetyNet-PAT (Deconfounded)", PALETTE["blue"], "s", False),
        ],
        loc="upper right", font_size=19,
    )

    c.save(out_path, dpi=300)
