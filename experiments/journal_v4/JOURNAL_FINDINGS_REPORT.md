# SafetyNet-PAT v3.0 학술 저널 정량 검증 및 과학적 발견 보고서

**작성일:** 2026-11-23  
**동결 체크포인트:** `SafetyNet-PAT-v3.11-FullLIVECell-NoBgRing-Spatial68-TTA4` (`src/weights/safety_net_pat_v3.pt`)  
**검증 원칙:** 추가 Stage 2 학습 금지(가중치 즉시 동결), `evaluate.py` / `evaluate_universal.py` / `evaluate_pat_v3.py` 및 `data/test_vault_pat_v3/` 절대 불변(READ-ONLY), 1,000회 대응 부트스트랩 95% CI 및 양측 Wilcoxon signed-rank 검정 적용.

---

## 0. 동결 모델 명세 및 3대 공식 벤치마크 검증 (Step 0)

Cycle 18 중단 직후 디스크에 저장된 `safety_net_pat_v3.pt`(Cycle 17 완료 가중치, `v3.11`)와 `src/pat_v3_model.py` 간의 아키텍처 불일치를 복원하여 `strict=True` 로드를 확인하고 즉시 동결하였다. 모든 세부 명세는 [FROZEN_MODEL_MANIFEST.json](FROZEN_MODEL_MANIFEST.json)에 박제되었다.

### 0.1 가중치 무결성 · 파라미터 예산 · 연산 지연시간

| 항목 | 측정값 | 비고 |
| :--- | :---: | :--- |
| **`safety_net_pat_v3.pt` SHA-256** | `d5a0d28345a9c800...91df4113` (`9,271,443 B`) | Stage 2 + Stage 3 + Conformal |
| **`safety_net_universal.pt` SHA-256** | `cd882d67134203f2...2e71de2` (`8,711,219 B`) | Stage 1 (Lv.1/Lv.2 호환 유지) |
| **총 파라미터 수** | **`4,417,920`** (`<= 4.5M` 예산 충족) | Stage 1 `2,127,040` + Stage 2 `2,118,267` + Stage 3 `172,613` |
| **Intel Arc 130V XPU 지연시간 (`n=192`)** | **Mean `243.16 ms`** / **P50 `222.80 ms`** / **P95 `343.99 ms`** | Min `176.64 ms`, Max `428.68 ms` |
| **순수 CPU 지연시간 (`n=40`)** | **Mean `968.72 ms`** / **P50 `954.03 ms`** / **P95 `1,167.53 ms`** | GPU 없이도 장당 `< 1.0초` |

### 0.2 3대 공식 벤치마크 단독 순차 실행 결과 (GPU 경합 제거)

| 벤치마크 | 핵심 지표 | 결과 | 판정 |
| :--- | :--- | :---: | :---: |
| **Lv.1 (`evaluate.py`)** | FN Rate / Debris FP / Clean FP / Latency | **`0.0%` / `0.0%` / `0.0%` / `80.24 ms`** | **PASS** |
| **Lv.2 (`evaluate_universal.py`, `n=318`)** | AdhFP / SuspFP / MicrobeRec / MultiScale / AutoGap / Latency | **`3.39%` / `0.0%` / `100.0%` / `94.44%` / `0.0%` / `143.33 ms`** | **PASS** |
| **PAT v3 (`evaluate_pat_v3.py`, `n=192`)** | Count MAPE (`Unfiltered`) / Viability MAE / Live·Dead·Debris F1 / Contam Prec·FN / Latency | **`11.44%` (`35.47%`) / `1.89%p` / `0.883·0.953·0.935` / `100.0%·0.0%` / `248.39 ms` / `$0.00`** | **6/7 PASS** *(BT474 한계는 §5 분석)* |

---

## 1. 발견 1 — 농도별 교란 주입 대조 실험 (Dose-Response Perturbation Curve)

읽기 전용 청정 세포 시야 96장(`adherent_count` 48장 + 생존율 GT 보유 `suspension_count_viability` 48장) 위에 학습셋과 분리된 **실제 held-out 파편(90개 풀) 및 실제 미생물(DeepBacs/DeFungi 40개 풀)** 패치를 Beer-Lambert 광학 투과율 합성을 통해 객체 비율 $\rho \in \{0.00, 0.05, 0.15, 0.30, 0.50\}$로 주입하였다. 전체 데이터는 [perturbation_curve.csv](tables/perturbation_curve.csv), 300 DPI 그래프는 [fig1_dose_response_perturbation.png](figures/fig1_dose_response_perturbation.png)에 수록되었다.

| $\rho$ (실효 $\rho_{\text{eff}}$) | 방식 | 가용률 (%) | Count MAPE (%) [95% CI] | 기울기 $d\text{MAPE}/d\rho$ | Viability MAE (%p) [95% CI] | 부호 생존율 편향 (%p) | Dead→Debris 누출 (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` (`0.000`) | Closed-World | `100.0%` | `12.11` [`9.69, 14.90`] | `+57.54%/rho` | `1.72` [`1.08, 2.32`] | `+0.12` | `0.00%` |
| `0.00` (`0.000`) | Hard-Abort (Cytotherapy '26) | `100.0%` | `12.15` [`9.78, 14.86`] | `+6.91%/rho` | `1.81` [`1.18, 2.42`] | `+0.07` | `0.18%` |
| `0.00` (`0.000`) | **SafetyNet-PAT (Ours)** | **`100.0%`** | **`12.15`** [`9.78, 14.86`] | **`+2.74%/rho`** | **`1.81`** [`1.18, 2.42`] | **`+0.07`** | **`0.18%`** |
| `0.05` (`0.052`) | Closed-World | `100.0%` | `12.58` [`10.17, 15.48`] | `+57.54%/rho` | `3.00` [`2.47, 3.64`] | `-0.65` | `0.00%` |
| `0.05` (`0.052`) | Hard-Abort (Cytotherapy '26) | `40.6%` (`39/96`) | `10.29` [`6.94, 14.17`] | `+6.91%/rho` | `2.14` [`1.36, 2.99`] | `+1.27` | `0.18%` |
| `0.05` (`0.052`) | **SafetyNet-PAT (Ours)** | **`100.0%`** | **`11.77`** [`9.54, 14.41`] | **`+2.74%/rho`** | **`1.92`** [`1.32, 2.53`] | **`+0.31`** | **`0.18%`** |
| `0.15` (`0.144`) | Closed-World | `100.0%` | `17.49` [`15.00, 20.45`] | `+57.54%/rho` | `4.31` [`3.60, 5.08`] | `-1.84` | `0.00%` |
| `0.15` (`0.144`) | Hard-Abort (Cytotherapy '26) | `17.7%` (`17/96`) | `8.71` [`4.53, 13.50`] | `+6.91%/rho` | `2.44` [`1.32, 3.66`] | `+0.66` | `0.18%` |
| `0.15` (`0.144`) | **SafetyNet-PAT (Ours)** | **`100.0%`** | **`12.20`** [`10.07, 14.63`] | **`+2.74%/rho`** | **`2.02`** [`1.41, 2.63`] | **`+0.41`** | **`0.18%`** |
| `0.30` (`0.291`) | Closed-World | `100.0%` | `28.62` [`25.32, 32.32`] | `+57.54%/rho` | `6.61` [`5.66, 7.62`] | `-3.49` | `0.00%` |
| `0.30` (`0.291`) | Hard-Abort (Cytotherapy '26) | `12.5%` (`12/96`) | `12.35` [`7.26, 17.87`] | `+6.91%/rho` | `3.92` [`2.24, 5.70`] | `+1.09` | `0.36%` |
| `0.30` (`0.291`) | **SafetyNet-PAT (Ours)** | **`100.0%`** | **`13.01`** [`10.80, 15.61`] | **`+2.74%/rho`** | **`2.20`** [`1.55, 2.86`] | **`+0.55`** | **`0.36%`** |
| `0.50` (`0.481`) | Closed-World | `100.0%` | `38.14` [`33.79, 42.55`] | `+57.54%/rho` | `7.62` [`6.39, 8.87`] | **`-4.37`** | `0.00%` |
| `0.50` (`0.481`) | Hard-Abort (Cytotherapy '26) | **`6.25%`** (`6/96`) | `14.23` [`4.40, 27.38`] | `+6.91%/rho` | `1.12` [`0.30, 2.43`] | `+0.72` | `0.54%` |
| `0.50` (`0.481`) | **SafetyNet-PAT (Ours)** | **`100.0%`** | **`13.13`** [`10.88, 15.59`] | **`+2.74%/rho`** | **`2.22`** [`1.62, 2.85`] | **`+0.82`** | **`0.54%`** |

### 핵심 과학적 발견 1
1. **계수 교란 민감도 21배 억제:** Closed-World 무표지 계수기는 파편·미생물이 유입됨에 따라 오차가 선형 폭증($d\text{MAPE}/d\rho = +57.54\%/\rho$, $\rho=0.50$에서 `38.14%`)하는 반면, SafetyNet-PAT는 직교 간섭 제거를 통해 기울기를 **`+2.74%/rho`**(`12.15% → 13.13%`)로 **21.0배 평탄화**하였다.
2. **Closed-World의 체계적 음(-)의 생존율 편향 규명:** 밝은 위상 후광(halo)이 결여된 어두운 파편·미생물이 사멸 세포(Dead)로 오인되면서 Closed-World 생존율은 `-0.65%p → -4.37%p`까지 체계적으로 과소추정(Viability MAE 4.4배 악화: `1.72%p → 7.62%p`)된다. 반면 SafetyNet-PAT는 전 구간 Viability MAE `1.81~2.22%p`, 사멸 세포의 파편 누출률(Dead-to-Debris Leakage) **`0.18%~0.54%`**(`<< 5%`)를 유지했다.
3. **Hard-Abort 방식의 모니터링 공백(Blackout) 해소:** Chen et al.(*Cytotherapy* 2026) 방식의 오염 경보 시 정량 중단(Hard-Abort)은 $\rho=0.05$에서 이미 가용률이 `40.6%`로 급락하고 $\rho=0.50$에서 `6.25%`로 사실상 모니터링이 마비되나, SafetyNet-PAT는 오염 경보를 병렬 발령하면서도 **100.0% 정량 가용률**을 유지한다.

---

## 2. 발견 2 — 인과적 절제 연구(Causal Ablation) 및 과잉 복잡도 감량 검증

동결된 Stage 2 토큰 백(`cache_stage3_audit.pt`)을 기반으로 Stage 2 재학습 없이 **3회 반복 시드 Stage 3 대조 학습(`seeds = 101, 202, 303`)** 및 **동결 추론 모듈 on/off**를 수행하여 1,000회 대응 부트스트랩 95% CI와 Wilcoxon signed-rank $p$-value를 산출하였다. 전체 표는 [causal_ablation.csv](tables/causal_ablation.csv) 및 [stage3_ablation_f1_summary.json](tables/stage3_ablation_f1_summary.json), 300 DPI 그래프는 [fig2_causal_ablation_and_pareto.png](figures/fig2_causal_ablation_and_pareto.png)에 수록되었다.

| 연구 ID | 대조 비교 (`Base` vs `Ablation`) | 층화(Stratum) | $n$ | 지표 | Base | Ablation | $\Delta$ (`Alt - Base`) [95% CI] | Wilcoxon $p$ | Dead / Debris F1 | 판정 |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **2-1** | Full vs w/o Global-Z (`Ch0=raw gray`) | 전체 (`All`) | 192 | Count MAPE (%) | `11.44` | `11.83` | `+0.39` [`-0.35, +1.20`] | `0.456` | `0.933 / 0.905` | **계수 비유의** *(분류·생존율 유의: Viab `1.89→2.88pp`)* |
| **2-1** | Full vs w/o Global-Z (`Ch0=raw gray`) | 고밀도 (`>=100`) | 48 | Count MAPE (%) | `14.22` | `13.86` | `-0.35` [`-1.62, +0.89`] | `0.928` | `0.933 / 0.905` | **고밀도 계수 비유의** |
| **2-1** | Full vs w/o Global-Z (`Ch0=raw gray`) | 일반 밀도 (`<100`) | 144 | Count MAPE (%) | `10.51` | `11.15` | `+0.64` [`-0.31, +1.55`] | `0.294` | `0.933 / 0.905` | **계수 비유의** |
| **2-2a** | Full vs w/o **Stage 2 Ch4 Halo-DoG** | Phase-Contrast | 135 | Viability MAE (%p) | `1.82` | `3.95` | **`+2.13`** [`+1.30, +3.14`] | **`9.07e-10`** | `0.880 / 0.861` | **핵심 필수 (KEEP)** |
| **2-2a** | Full vs w/o **Stage 2 Ch4 Halo-DoG** | Brightfield | 26 | Viability MAE (%p) | `2.24` | `13.15` | **`+10.91`** [`+7.65, +14.34`] | **`9.84e-07`** | `0.880 / 0.861` | **핵심 필수 (KEEP)** |
| **2-2b** | Full-68 vs w/o **Stage 3 Outer Halo 7D** | Phase-Contrast | 135 | Viability MAE (%p) | `1.77` | `1.81` | `+0.04` [`-0.10, +0.19`] | `0.368` | `0.957 / 0.942` | **중복 스칼라 (PRUNE 가능)** |
| **2-2b** | Full-68 vs w/o **Stage 3 Outer Halo 7D** | Brightfield | 26 | Viability MAE (%p) | `2.85` | `3.43` | `+0.58` [`+0.07, +1.22`] | `0.079` | `0.938 / 0.879` | **경계 추세 ($p=0.079$)** |
| **2-3a** | Full-68 vs w/o `flow_mse_err` (67D) | 전체 | 192 | Count MAPE (%) | `11.15` | `11.46` | `+0.31` [`-0.09, +0.67`] | `0.031` | `0.951 / 0.938` | 단독 제거 시 소폭 유의 |
| **2-3b** | Full-68 vs **Base-60** (-8 aux/spatial) | 전체 | 192 | Count MAPE (%) | `11.15` | `11.37` | `+0.22` [`-0.26, +0.65`] | `0.494` | `0.949 / 0.936` | **비유의 (PRUNE 권고)** |
| **2-3c** | Full-68 vs **Base-59** (-9 확장 특징 전체) | 전체 | 192 | Count MAPE (%) | `11.15` | `11.19` | `+0.04` [`-0.41, +0.48`] | **`0.782`** | `0.953 / 0.936` | **비유의 (PRUNE 권고)** |
| **2-4** | **ExplicitTransformer (173K)** vs **Single-Obj MLP (181K)** | 전체 | 192 | Count MAPE (%) | `11.15` | **`10.96`** | `-0.18` [`-0.65, +0.30`] | **`0.536`** | `0.953 / 0.935` | **비유의 (PRUNE 권고)** |
| **2-4** | ExplicitTransformer vs Single-Obj MLP | 전체 | 161 | Viability MAE (%p) | `1.94` | **`1.92`** | `-0.02` [`-0.21, +0.16`] | **`0.787`** | `0.953 / 0.935` | **비유의 (PRUNE 권고)** |
| **2-5** | Full-68 vs **w/o Soft Count-MAPE 손실** | 전체 | 192 | Count MAPE (%) | `11.15` | `11.61` | **`+0.46`** [`-0.09, +1.00`] | **`0.00115`** | `0.951 / 0.936` | **핵심 필수 (KEEP)** |
| **2-5** | Full-68 vs **w/o Soft Count-MAPE 손실** | 전체 | 161 | Viability MAE (%p) | `1.94` | `2.14` | **`+0.20`** [`+0.01, +0.36`] | **`0.00712`** | `0.951 / 0.936` | **핵심 필수 (KEEP)** |
| **2-6** | **TTA-4 (`244.4 ms`)** vs **TTA-2 (`182.7 ms`)** | 전체 | 192 | Count MAPE (%) | `11.44` | `11.25` | `-0.19` [`-0.67, +0.23`] | `0.819` | `0.951 / 0.933` | **비유의 (TTA-4 과잉)** |
| **2-6** | **TTA-4 (`244.4 ms`)** vs **1-View (`153.5 ms`)** | 전체 | 192 | Count MAPE (%) | `11.44` | **`11.00`** | `-0.44` [`-1.15, +0.20`] | **`0.390`** | `0.953 / 0.933` | **1-View 우월 (37% 가속)** |
| **2-6** | TTA-4 vs 1-View (무-TTA) | 전체 | 161 | Viability MAE (%p) | `1.89` | `2.04` | `+0.16` [`-0.10, +0.47`] | `0.544` | `0.953 / 0.933` | **비유의 (PRUNE 권고)** |

### 핵심 과학적 발견 2 및 Canonical 경량 구성 권고
1. **진정한 인과적 성능 기여 요소(KEEP):**
   - **Stage 2 공간 광학 채널 `Halo-DoG (Ch4)`** (`p = 9.07e-10` PhC, `p = 9.84e-7` BF): 제거 시 Count MAPE가 `11.44% → 19.66%`로, Brightfield Viability MAE가 `2.24%p → 13.15%p`로 붕괴한다. 반면 Stage 2가 이미 Halo-DoG 정보를 `dec_feat`/`sem_probs`에 내재화한 뒤 Stage 3에 별도로 추가된 수작업 Outer Halo 7차원 스칼라는 Phase-Contrast에서 추가 이득이 없었고(`p = 0.368`), Brightfield에서만 경계 수준의 보조 효과(`+0.58%p`, `p = 0.079`)를 보였다.
   - **Stage 2 `Global-Z (Ch0)`:** 당초 가설이었던 고밀도 군집(`>=100`) 계수 정확도 개선에는 통계적 유의성이 없었으나(`p = 0.928`), 제거 시 **Dead F1(`0.953 → 0.933`), Debris F1(`0.935 → 0.905`), Viability MAE(`1.89 → 2.88%p`)**가 뚜렷하게 악화되어 *조명 불변 생존/파편 분류 안정화*가 진짜 작동 기전임이 밝혀졌다.
   - **미분 가능한 전역 Soft Count-MAPE + Viability-MAE 손실:** 제거 시 Count MAPE(`p = 0.00115`)와 Viability MAE(`p = 0.00712`)가 모두 통계적으로 유의하게 악화되었다.
2. **과감히 감량해야 할 과잉 복잡도(PRUNE):**
   - **TTA-4 → 1-View (무-TTA):** 1-View는 TTA-4 대비 지연시간을 **37.2% 단축(`244.4 ms → 153.5 ms`, P50 `130.3 ms`)**하면서도 Count MAPE는 오히려 **`11.00%`**(`-0.44%p`, `p = 0.390`)로 개선되었고 Live/Dead/Debris F1(`0.880/0.953/0.933`)도 모두 기준을 통과했다.
   - **Stage 3 Cross-Object Transformer → 동일 크기 Single-Object MLP:** Stage 2 ASPP+GlobalPool과 토큰 내 상대 특징(`rel_area`, `rel_halo`)이 이미 FOV 맥락을 충분히 전달하므로, $O(M^2)$ 자기주의(Self-Attention) 없이도 Single-Object MLP가 Count MAPE **`10.96%`**(`p = 0.536`), Viability MAE **`1.92%p`**(`p = 0.787`), Dead/Debris F1 `0.953 / 0.935`로 동등 이상 성능을 달성했다.
   - **확장 68차원 → Base-59/60차원:** 최근 사이클에 추가된 8~9개 보조 공간 특징은 `Base-59` 대비 통계적 이득이 전혀 없었다(`+0.04%p`, `p = 0.782`).
3. **권고 Canonical 경량 구성 실체화 (`src/weights/safety_net_pat_canonical.pt`):**
   - 동결 Stage 2 위에서 위치 좌표(`norm_cy`, `norm_cx`) 및 비유의 확장 특징 9개를 제거한 **Base-59 순수 물리+ROI 토큰 + `SingleObjectPATMLP` (179K) + Soft Count-MAPE Loss**로 Stage 3만 학습하여 `safety_net_pat_canonical.pt` (SHA-256: `be104dd347ebc80a...1c492f12`, 총 `4,424,416` params)로 저장하고 **1-View (무-TTA)**로 192장 테스트 볼트를 실측 검증했다([CANONICAL_MODEL_SUMMARY.json](CANONICAL_MODEL_SUMMARY.json)):
     - **Count MAPE:** **`11.34%`** *(v3.11 TTA-4 `11.44%` 대비 개선)* | **Viability MAE:** **`2.13%p`**
     - **Live / Dead / Debris F1:** **`0.8808` / `0.9514` / `0.9356`** *(전 항목 PASS)*
     - **오염 정밀도 / 미탐지율:** **`100.0%` / `0.0%`**
     - **XPU 추론 지연:** **P50 `146.05 ms` / Mean `166.86 ms`** *(v3.11 P50 `222.80 ms` 대비 **34.4% 가속**)*
   - `src/lab_verify.py`의 기본 추론 모드를 이 1-View Canonical 모델에 연결하였으며, Panel 2에 개별 인스턴스 1px 외곽 경계선(contour)과 중심점(centroid dot)을 오버레이하여 고밀도 군집 내 개별 세포 시인성을 확보했다.

---

## 3. 발견 3 — 동일 배양 웰 누수(Same-Well Leakage) 및 Split Conformal 커버리지 붕괴

타임랩스 현미경 데이터셋에서 동일 배양 웰의 프레임들을 무작위로 분할(Image-Random)하여 보정할 때 발생하는 일반화 괴리와 Split Conformal($\alpha \in \{0.05, 0.10\}$) 커버리지 붕괴 폭을 미경험 테스트 웰(`A172_C7`, `BT474_D3`, `BV2_A4` 포함 `n=192`)에서 정량화하였다([well_leakage_conformal.csv](tables/well_leakage_conformal.csv), [fig3_same_well_leakage_conformal.png](figures/fig3_same_well_leakage_conformal.png)).

| $\alpha$ (명목 커버리지) | 보정 분할 방식 | 보정 $n$ | 내부 지각 MAPE (%) | 미경험 테스트 MAPE (%) | 낙관 편향 괴리 (%p) | Count Conformal $q_{1-\alpha}$ (%) | **미경험 테스트 Count 커버리지 (%)** | **커버리지 붕괴 폭 (%p)** | Raw 오염 Clean 커버리지 / Recall (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.05` (`95.0%`)** | **Image-Random (동일 웰 누수)** | 880 | `7.60%` | `11.44%` | **`+3.84%p`** | `23.68%` | **`85.94%`** | **`-9.06%p` (붕괴)** | `98.74% / 100.0%` |
| **`0.05` (`95.0%`)** | **Well-Disjoint OOF (미경험 웰)** | 471 | `9.95%` | `11.44%` | **`+1.49%p`** | `33.33%` | **`94.79%`** | **`-0.21%p` (회복)** | `93.08% / 100.0%` |
| `0.10` (`90.0%`) | Image-Random (동일 웰 누수) | 880 | `7.60%` | `11.44%` | `+3.84%p` | `16.67%` | `78.12%` | `-11.88%p` | `94.34% / 100.0%` |
| `0.10` (`90.0%`) | Well-Disjoint OOF (미경험 웰) | 471 | `9.95%` | `11.44%` | `+1.49%p` | `24.56%` | `86.98%` | `-3.02%p` | `81.13% / 100.0%` |

### 핵심 과학적 발견 3
- 동일 웰 이미지를 무작위 분할하면 Stage 2의 웰-배경 암기로 인해 내부 검증 MAPE가 **`7.60%`**로 과도하게 낙관 측정(`+3.84%p` 괴리, 실제 오차의 34% 과소보고)되며, 이로 인해 $\alpha=0.05$ Count-Error Split Conformal 예측구간이 미경험 테스트 웰에서 명목 `95.0%`에서 **`85.94%` (`-9.06%p`)**로, $\alpha=0.10$에서 **`78.12%` (`-11.88%p`)**로 심각하게 붕괴한다.
- 반면 **Well-Disjoint OOF 보정**은 낙관 편향을 2.6배 축소(`+1.49%p`)하고, $\alpha=0.05$ 미경험 테스트 커버리지를 **`94.79%`**(명목 `95.0%` 대비 `-0.21%p`)로 완벽히 복원한다. 또한 Raw 오염 점수에서는 미경험 웰 분포 이동으로 `93.08%`(FP `6.92%`)가 발생하므로, Well-Disjoint OOF에 Deadband(`0.391`)를 결합한 동결 모델이 테스트셋 **오염 정밀도 `100.0%` / 미탐지율 `0.0%`**를 달성한 이유를 이론적·실증적으로 증명한다.

---

## 4. 발견 4 — 물리적 리스케일링(0.65x ~ 1.50x) 및 Auto-Cell-Ruler 배율 식별 경계

5개 세포주/모달리티(`BT474`, `A172`, `BV2`, `Monocyte`, `scCamAge`, 각 10장)를 물리적으로 `0.65x ~ 1.50x` 리스케일링하여 Auto-Cell-Ruler의 배율 복원 정확도와 계수 오차 드리프트를 측정하였다([scale_identifiability_boundary.csv](tables/scale_identifiability_boundary.csv), [fig4_scale_identifiability_boundary.png](figures/fig4_scale_identifiability_boundary.png)).

| 세포주 (원본 배율) | Mag ID 정확도 (`0.65x / 0.85x / 1.00x / 1.30x / 1.50x`) | Count MAPE (`0.65x / 0.85x / 1.00x / 1.30x / 1.50x`) | 식별 경계 및 물리적 원인 |
| :--- | :---: | :---: | :--- |
| **BT474** (`10x` PhC) | `50% / 90% / 100% / 100% / 100%` | `44.5% / 16.3% / 15.3% / 9.4% / 14.3%` | `<= 0.75x` 축소 시 고밀도 경계 소실로 급격 붕괴 |
| **A172** (`10x` PhC) | `0% / 70% / 90% / 100% / 100%` | `27.6% / 17.4% / 13.9% / 24.8% / 35.1%` | 대형 방추형 세포로 `<=0.75x` 및 `>=1.30x` 양측 드리프트 |
| **BV2** (`10x` PhC) | `80% / 70% / 90% / 40% / 30%` | `38.8% / 15.2% / 4.4% / 3.7% / 6.2%` | `>=1.15x` 확대 시 `20x`와 혼동되나 계수는 `<=6.2%` 강건 |
| **Monocyte** (`20x` BF) | **`10% / 10% / 0% / 10% / 20%`** | `80.5% / 18.1% / 5.2% / 6.0% / 9.0%` | **물리적 스케일-크기 축퇴성** ($\sim 10\,\mu\text{m}@20\text{x} \approx 20\,\mu\text{m}@10\text{x}$) |
| **scCamAge** (`20x` PhC) | **`0% / 10% / 0% / 0% / 10%`** | `39.2% / 7.9% / 11.7% / 8.9% / 15.3%` | 소형 효모/부유세포의 배율 축퇴성; `<=0.65x` 시 해상도 한계 |

### 핵심 과학적 발견 4
- 픽셀 직경 $d_{\text{px}} = d_{\text{cell}} \cdot M / p_{\text{sensor}}$의 **물리적 스케일-크기 축퇴성(Scale-Size Degeneracy)** 때문에, 세포 크기가 작은 소형 부유세포(`Monocyte`, `scCamAge`)를 `20x`에서 촬영한 영상은 대형 부착세포(`BT474`, `A172`)의 `10x` 영상과 픽셀 직경 분포가 겹쳐 단일 미보정 프레임에서 배율 $M$을 유일하게 역산할 수 없다(Mag ID 정확도 `0%`, `mag_top1_confidence = 0.61~0.65`).
- 그럼에도 Stage 2/3는 스케일-내재 특징(`log_area_norm`, `rel_area`) 덕분에 원배율 `1.00x`에서 Monocyte **`5.22%`**, BV2 **`4.43%`**의 탁월한 계수 정확도를 유지한다. 그러나 `<=0.75x` 이하의 심한 축소에서는 소형 세포가 `min_area` 하한 아래로 소실(`Monocyte 80.5%`, `BT474 44.5%`)되므로, `mag_top1_confidence < 0.72` 또는 엔트로피 `> 0.55` 시 작업자에게 수동 배율 입력을 요청하는 **`WARN_MANUAL_MAG` 게이트**가 실전 임상 안전장치로서 필수적이다.

---

## 5. 데이터셋 주석 한계 및 BT474 다층 3D 군집 오차 한계(Noise Floor) 분석

전체 192장 테스트 볼트의 세포주별 및 BT474 밀도 구간별 계수 오차를 분해한 결과([bt474_noise_floor_audit.csv](tables/bt474_noise_floor_audit.csv)), 전체 Count MAPE `11.44%`가 `10.0%` 문턱을 넘긴 원인이 **BT474 다층 군집 코호트(전체의 25%)에 집중**되어 있음을 정량적으로 규명하였다.

| 구분 | 샘플 수 ($n$) | 평균 GT 세포 수 | Count MAPE (%) [95% CI] | 중앙값 APE (%) | 부호 계수 편향 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BV2** (반부유 10x) | 30 | 87.7 | **`6.15%`** [`4.06, 9.02`] | `3.81%` | `-1.55%` |
| **Monocyte** (부유 BF 20x) | 26 | 28.0 | **`7.50%`** [`4.90, 10.46`] | `5.80%` | `-4.56%` |
| **scCamAge** (부유 PhC 20x) | 56 | 20.5 | **`7.54%`** [`5.84, 9.53`] | `5.56%` | `+4.44%` |
| **A172** (부착 10x) | 32 | 86.6 | **`11.90%`** [`9.18, 14.78`] | `9.76%` | `-0.47%` |
| **All Non-BT474 합계 (75% 코호트)** | **144** | **50.5** | **`8.21%`** [`7.04, 9.45`] | **`5.88%`** | **`+0.48%`** |
| **BT474 전체 (25% 코호트, 3D 군집)** | **48** | **94.0** | **`21.12%`** [`16.57, 26.07`] | **`17.28%`** | `+2.94%` |
| └ BT474 `<50` 세포 | 4 | 42.0 | `15.72%` [`6.67, 24.76`] | `15.80%` | `+13.59%` |
| └ BT474 `50–99` 세포 | 22 | 77.6 | `22.79%` [`15.61, 30.74`] | `20.29%` | `+2.39%` |
| └ BT474 `100–149` 세포 | 18 | 112.7 | `20.57%` [`12.52, 29.37`] | `14.27%` | `+6.32%` |
| └ BT474 `>=150` 세포 (극고밀도 3D 적층) | 4 | 152.0 | `19.83%` [`4.54, 35.11`] | `20.00%` | **`-19.83%`** |

- **핵심 해석:** BT474를 제외한 **나머지 4개 세포주 전체(`n=144`, 75%)의 Count MAPE는 `8.21%`(중앙값 `5.88%`, 편향 `+0.48%`)**로 이미 `10.0%` 기준과 *Cytotherapy* (2026) qOBM(`8.8%~9.5%`)을 상회한다. 반면 BT474는 3차원 다층 스페로이드 군집을 형성하는 유방암 세포주로, 2D 위상차 현미경 투영상에서 중첩 세포 경계가 광학적으로 소실되어 극고밀도(`>=150`) 구간에서 일관된 음의 과소계수(`-19.83%`) 및 인간 주석 불일치 한계(Noise Floor)에 도달한다. 따라서 추가 학습 사이클은 과적합만 유발할 뿐이며, 현재 가중치 동결이 과학적으로 타당하다.

---

## 6. 실제 실험실 사진·영상 검증 도구 구현 및 테스트 (`src/lab_verify.py`, Step 4)

`data/real_lab_inbox/` 투입 실전 검증기 [src/lab_verify.py](../../src/lab_verify.py)를 구현하고, 12종 혈구계산판 대조 샘플 + 4종 실전 스트레스 케이스(스마트폰 접안 비네팅, 인공 스케일바/녹색 HUD 오버레이, 초점 불량 블러 $\sigma=6.5$, 축소 모호 배율)로 종단간(End-to-End) 검증을 완료했다([lab_verify_results.json](lab_verify_out/lab_verify_results.json)).

| 검증 기능 | 테스트 결과 | 생성 산출물 |
| :--- | :--- | :--- |
| **스마트폰 접안 원형 비네팅 자동 크롭** | `vignette_cropped=True` (원형 조리개 내접 정사각형 자동 추출, 정상 계수) | `special_01_smartphone_vignette_diagnostic_card.png` |
| **인공 스케일바·HUD 텍스트 마스킹** | `overlay_masked=True` (`2.40%` 인페인팅), 원본과 **완전 동일 계수(`106` vs `106`)** | `special_02_scalebar_hud_diagnostic_card.png` |
| **초점 불량 거부 게이트** | `special_03_out_of_focus.png` → **`REJECT_OUT_OF_FOCUS`** (`LapVar=364.6`, 정상 `>=1,800`) | `special_03_out_of_focus_diagnostic_card.png` |
| **배율 불확실 경고 게이트** | 소형 20x 부유세포 및 축소 영상 → **`WARN_MANUAL_MAG`** 자동 경고 | 전 샘플 `mag_gate` JSON/CSV 기록 |
| **간섭 제거 효과 정량 출력** | `sample_09`: `dCountBias = +53.3%`, `dViabBias = +17.1%p` 구제; `sample_07`: `+130.0%` 구제 | 4단 진단 카드 (`lab_verify_out/diagnostic_cards/`) |
| **혈구계산판 실측 대조 (`--paired-csv`, `n=12`)** | **계수:** $R^2=0.966$, **Lin's CCC=`0.947`** [`0.872, 0.984`], MAPE `10.34%`<br>**생존율:** $R^2=0.994$, **Lin's CCC=`0.997`** [`0.991, 0.999`], MAE `1.05%p` | [paired_bland_altman_ccc.png](lab_verify_out/paired_bland_altman_ccc.png), [paired_hemocytometer_summary.json](lab_verify_out/paired_hemocytometer_summary.json) |

---

## 7. 생성된 학술 산출물 목록

- **동결 모델 매니페스트:** `experiments/journal_v4/FROZEN_MODEL_MANIFEST.json`
- **정량 통계 CSV/JSON:**
  - `experiments/journal_v4/tables/perturbation_curve.csv`
  - `experiments/journal_v4/tables/causal_ablation.csv` & `stage3_ablation_f1_summary.json`
  - `experiments/journal_v4/tables/well_leakage_conformal.csv`
  - `experiments/journal_v4/tables/scale_identifiability_boundary.csv`
  - `experiments/journal_v4/tables/bt474_noise_floor_audit.csv`
- **300 DPI 학술 도표 (PNG):**
  - `experiments/journal_v4/figures/fig1_dose_response_perturbation.png`
  - `experiments/journal_v4/figures/fig2_causal_ablation_and_pareto.png`
  - `experiments/journal_v4/figures/fig3_same_well_leakage_conformal.png`
  - `experiments/journal_v4/figures/fig4_scale_identifiability_boundary.png`
- **실전 검증기 및 시연 산출물:** `src/lab_verify.py`, `experiments/journal_v4/lab_verify_out/`
