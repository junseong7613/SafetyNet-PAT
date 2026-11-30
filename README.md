# SafetyNet-PAT: Trust-Aware Microscopy Cell Segmentation & Optical Audit Pipeline

> **Human-in-the-Loop AI Safety Net for Microscopy Workflows**
> Addressing real-world laboratory counting failures — optical defocus collapse, cellular debris, high-density clustering, scale shifts (5x/10x/40x), and hemocytometer grid false positives — through focus-aware abstention and transparent visual verification.

## 1. Motivation & Problem Statement
Standard cell segmentation models often produce overconfident false positives under routine wet-lab perturbations such as out-of-focus capture, culture debris, or counting-chamber grid lines. **SafetyNet-PAT (v4.2 - v7.0)** reframes automated cell counting around **operator trust and risk control**:
- **Optical Focus Abstention & Risk-Coverage Alignment:** Quantifies defocus degradation via **AURC** (Area Under the Risk-Coverage Curve) and flags unreliable focal planes instead of silently outputting corrupted counts.
- **Scale & Perturbation Robustness:** Audits failure boundaries across magnification tiers and common imaging artifacts against established baselines.
- **Interactive Visual Verification:** Provides an offline browser-based **Workbench (v5.0)** for tiled inference, physical scale calibration, and multi-version side-by-side inspection.

## 2. Key Technical Highlights (v7.0)
- **Compact & Fast Architecture:** `4,236,801` parameters optimized for hardware-accelerated inference (`~173.0 ms` latency on Intel Arc XPU) while preserving strict read-only backward compatibility across prior versions.
- **Zero-Leakage Academic Validation:**
  - **LIVECell Official Test Split:** Achieved **F1@0.50 = 0.7459** under zero-leakage evaluation protocols.
  - **NeurIPS 2022 CellSeg & Perturbation Ablations:** Cross-domain generalization and defocus AURC benchmarking against **Cellpose-cyto3**, **Cellpose-livecell**, and **Classical-Watershed**.
- **Workbench v5.0:** Offline web UI supporting tiled high-resolution segmentation, physical unit calibration, and before/after comparative auditing (9/9 integration tests passed).

## Visual Overview & Quantitative Benchmarks

### Benchmark & Optical Audit Results
| Qualitative Comparison (GT vs. Baselines vs. v7.0) | Defocus Risk-Coverage (AURC) |
| :---: | :---: |
| ![Qualitative Comparison](docs/fig4_qualitative_gt_vs_sota_vs_v7.png) | ![Risk-Coverage AURC](docs/fig3_track3_risk_coverage_aurc_v7.png) |

| LIVECell Official Split (AP / F1) | Fair Perturbation Ablation |
| :---: | :---: |
| ![LIVECell Benchmark](docs/fig1_track1_ap_f1_v7.png) | ![Ablation Analysis](docs/fig2_track2_fair_ablation_mpq_v7.png) |

## 3. Repository Structure
```text
.
├── src/                  # Core SafetyNet-PAT models, focus/audit metrics, and Workbench v5.0 modules
├── experiments/pat_v7/   # Benchmark scripts, ablation configs, and quantitative evaluation summaries
└── docs/                 # Architecture diagrams and Workbench comparison screenshots
```

## 4. Reproducibility & Data Policy
- **Original Data & Weights Isolation:** To comply with benchmark dataset licenses (LIVECell, NeurIPS 2022 CellSeg) and repository size limits, raw microscopy datasets and frozen model weights (`src/weights/*.pt`, `*.pth`) are excluded from this public repository.
- Evaluation scripts, audit logic, and Workbench source modules are provided in full for architectural and methodological review.

## 5. Author
- **Junseong Choi** — Department of Bioengineering, Seoul National University of Science and Technology (SeoulTech)
- Contact: `cjs63976397@gmail.com`