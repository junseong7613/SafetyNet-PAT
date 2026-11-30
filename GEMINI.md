# Project Constitution v3.0: SafetyNet-PAT (Halo-Preserving Deconfounded Neuro-Morphometric Micro-Cascade)

## 1. Hardware & Memory Guardrails (Windows 11 + Intel Arc 130V 8GB Shared GPU)
- Reuse existing `.venv` (`torch.xpu.is_available() == True`).
- Enforce `torch.amp.autocast("xpu", dtype=torch.float16)`, `AdamW(foreach=False)`, `clip_grad_norm_(..., foreach=False)`, `torch.xpu.synchronize()`, `batch_size <= 8`, `num_workers=0`.
- Total parameter budget: `<= 4.5M` parameters (strictly lightweight on-device micro-cascade, NO heavy ViT-H SAM or external paid API calls).

## 2. Backward Compatibility + New PAT v3.0 Contract (`src/predictor.py`)
- **KEEP EXISTING METHODS INTACT:** `predict_clip(frames, magnification="auto")` and `predict_image(image, magnification="auto")` MUST continue passing both `evaluate.py` (Lv.1) and `evaluate_universal.py` (Lv.2).
- **ADD NEW METHOD:** `predictor.analyze_pat(frames, magnification="auto", alpha=0.05)` accepting `list[np.ndarray]` (`len == 1` or `>= 2`, BGR `uint8` `(H, W, 3)`) and returning dict:
  - `"cell_count_total"`: `int` (deconfounded `live + dead` target cells, strictly excluding class 3 debris & class 4 microbes)
  - `"cell_count_live"`: `int`
  - `"cell_count_dead"`: `int`
  - `"naive_unfiltered_count"`: `int` (all detected foreground objects `1+2+3+4` prior to deconfounding)
  - `"viability"`: `float` in `[0.0, 1.0]`
  - `"confluency_pct"`: `float` in `[0.0, 100.0]`
  - `"debris_count"`: `int`
  - `"debris_index"`: `float` in `[0.0, 1.0]`
  - `"class_map"`: `np.ndarray` shape `(H, W)`, `uint8` in `{0: bg, 1: live_cell, 2: dead_cell, 3: non_cellular_debris, 4: microbe}`
  - `"objects"`: `list[dict]`, each `{"centroid": [float_y, float_x], "bbox": [x1, y1, x2, y2], "pred_class": int (1..4), "confidence": float, "halo_to_core_ratio": float, "area_px": float}`
  - `"is_contaminated"`: `bool` (calibrated via Split Conformal Prediction at significance level `alpha`)
  - `"risk_score"`: `float` in `[0.0, 1.0]`
  - `"conformal_p_value"`: `float` in `[0.0, 1.0]`
  - `"heatmap"`: `np.ndarray` shape `(H, W)`, `float32` in `[0.0, 1.0]`
  - `"physical_rationale"`: `str`
  - `"estimated_magnification"`: `str`
  - `"device"`: `str`

## 3. Open Real-World Ground-Truth Data Mandate & Zero Leakage
- NEVER modify `evaluate.py`, `evaluate_universal.py`, or `evaluate_pat_v3.py`.
- Populate `data/public_train_v3/` and `data/test_vault_pat_v3/samples/` ONCE before v3.0 training from strictly disjoint official splits (SHA-256 zero overlap enforced against both `public_train` and `public_train_v3`), updating `data/LICENSE_MANIFEST.json`:
  1. **Adherent Single-Cell Instance GT:** Official `LIVECell` COCO JSON annotations (`livecell_coco_train.json` vs held-out `livecell_coco_test.json` on S3) paired with existing LIVECell images + `EVICAN` (Edmond Max Planck Dataverse `doi:10.17617/3.AJBV1S` multi-microscope BF/PhC cells & background artifacts).
  2. **Suspension & Label-Free Live/Dead Viability GT:** Held-out vs train splits from `Zenodo 10572200` (Human Monocytes StarDist instance masks), `Zenodo 14191724` (`scCamAge` `Live_vs_Dead` phase-contrast real live/dead cells), and `ViabiLens` (arXiv:2610.10473 / project repo open brightfield live/dead dataset or open Zenodo brightfield live/dead cell sets).
  3. **Real Non-Cellular Debris & Deconfounding Stress GT:** Real lab debris/cellular detritus from `EVICAN` difficult/artifact splits, non-cell fragments, and Beer-Lambert optical overlays combining held-out mammalian instance fields with held-out real debris and `DeepBacs/YeaZ/DeFungi` test microbes so exact pixel/instance ground truth (`1: live, 2: dead, 3: debris, 4: microbe`) is preserved without cartoon drawing.
- Once `data/test_vault_pat_v3/samples/` is built (minimum 160 samples across 4 cohorts), treat it as strictly READ-ONLY.
