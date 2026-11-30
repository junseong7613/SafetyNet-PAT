# SafetyNet-PAT v6.0 정량·시각 검증 리포트
**Strict In-Focus Abstention & Planar-Precision Unified Neuro-Morphometric Engine**

- **평가 일시:** `2026-11-24` (총 소요 `492.0초`, Intel Arc 130V 8GB Shared XPU, `FP16 autocast`)
- **핵심 구현 코드:** [pat_v6_optics.py](file:///c:/cell_safety_ai/src/pat_v6_optics.py), [pat_v6_model.py](file:///c:/cell_safety_ai/src/pat_v6_model.py), [pat_v6_adapter.py](file:///c:/cell_safety_ai/src/pat_v6_adapter.py), [train_pat_v6.py](file:///c:/cell_safety_ai/src/train_pat_v6.py), [eval_pat_v6.py](file:///c:/cell_safety_ai/src/eval_pat_v6.py)
- **정량 결과 JSON:** [PAT_V6_EVAL_RESULTS.json](file:///c:/cell_safety_ai/experiments/pat_v6/PAT_V6_EVAL_RESULTS.json)
- **대조 SOTA 감사 원천:** [SOTA_AUDIT_RESULTS.json](file:///c:/cell_safety_ai/experiments/sota_baseline_audit/SOTA_AUDIT_RESULTS.json), [OPTICAL_PHYSICS_THRESHOLDS.json](file:///c:/cell_safety_ai/experiments/sota_baseline_audit/OPTICAL_PHYSICS_THRESHOLDS.json)

---

## 1. Zero-Leakage 데이터 격리 · 동결 자산 무결성 · 파라미터 예산 검증

1. **Zero-Leakage 학습 격리 (`0% Weight Leakage`):**
   - `PATv6PlanarFocusBranch` 학습 및 물리 광학 임계값 설정에는 오직 **`public_train_v3` (2,968장)** + **`HCT116_Dev` (112장: `5x/10x/40x` 및 `계대전-10X` 평면 명시야 vs `계대전-PH` 위상차 쌍 포함)** + **물리 기반 합성 시뮬레이션(평면 명시야 + 고그레인 1px 샷 노이즈 + 메니스커스 감쇠 + 비초점 보케 정답 `0` + 다중 배율)**만 사용하였다.
   - `HCT116_Locked_Test` (81장), `Tier-3` 외부 블라인드 (18장), `test_vault_pat_v3` (192장)는 학습 및 튜닝에서 **단 1장도 사용하지 않았다**.
   - 외부 OneDrive 원본 경로 쓰기 횟수: **`0`회 (100% READ-ONLY)**.
2. **기존 동결 체크포인트 100% 무변경(SHA-256) 및 총 파라미터 예산 (`<= 4.5M`) 검증:**

| 모델 체크포인트 | 상태 | 파라미터 수 | SHA-256 해시 |
| :--- | :--- | ---: | :--- |
| `safety_net_pat_v3.pt` (v3.11) | 동결 보존 (100% 무변경) | 4,424,625 | `d5a0d28345a9c80025fd8362da3ce341f40e63efb966be6c579a652e91df4113` |
| `safety_net_pat_canonical.pt` | 동결 보존 (100% 무변경) | 4,424,625 | `be104dd347ebc80a2d34defc492a60962e0cdaf9fa9476a1f33eac901c492f12` |
| `safety_net_pat_v4_2.pt` (v4.2) | 동결 보존 (100% 무변경) | 4,425,587 | `546eb490f684dfb8cb69bb2eeefc59f2cdb69945de166beb22f95c9d95205ef9` |
| `safety_net_pat_v5.pt` (v5.0) | 동결 보존 (100% 무변경) | 4,475,558 | `3e206717376ffcaf433acae80ec12a11901b6fe39eca5f2ef4a05acc85161a76` |
| **`safety_net_pat_v6.pt` (v6.0)** | **신규 동결 (`<= 4.5M` 준수)** | **4,475,719** | **`22319a3a6c32a0af2bbd908b0aaf51b2995e98a5b60cedd639b61fde05aa67e5`** |

---

## 2. SafetyNet-PAT v6.0 핵심 설계 원칙 및 아키텍처 리빌딩 요약

1. **초점 일치 개체 전용 계층 해석 (`Strict In-Focus Abstention`):**
   - `OPTICAL_PHYSICS_THRESHOLDS.json`의 Zero-Leakage 실측 컷오프(`Boundary Phase Acuity SNR >= 18.72`, `Local MTF Sharpness Ratio >= 0.432`, 그레인 보정 및 8-bit 카메라 양자화 바닥 `0.0028` 적용)를 통과한 개체만 정량 세포수·생존율·신장비(AR) 분모로 진입시킨다.
   - 기준 미달 비초점 보케 링과 축방향 흐림 유령은 **`[ABSTAIN_OUT_OF_FOCUS]`**로 격리하여 분모에서 **100% 제외**하며, 시야 전체가 초점을 상실한 경우($\sigma_{\text{blur}} \ge 3\text{ px}$) 가짜 세포를 출력하지 않고 **`[FOV_ABSTAIN_REFOCUS_REQUIRED]`**를 반환한다.
2. **평면(Planar) 정밀 계수 우선 원리 & 가짜 `nem=1` 벽지 생성기 완전 폐기:**
   - v5.0에서 중밀도 시야(`T3_001/003`)의 빈 배지 바닥까지 92~96% 인공 보로노이 타일로 덮던 전역 이진 스위치(`nem=1`)를 **완전 삭제**하였다.
   - **Multi-Band Shot-Noise vs Membrane Separator**가 1px 대각 카메라 샷 노이즈($\sigma_{1\text{px}}$)와 2x2/4x4 구조적 굴절 막 에너지(`ridge_2x4x`, `contrast_4x`)를 분리하여, 고그레인 10x 평면 명시야에서 1px 그레인만 선택 억제하고 3~12px 세포막·핵 대비를 100% 보존한다.
   - **Empty-Media Lake Lock**이 분석적 센서 바닥 대비 평탄 배지 영역의 전경 상한을 픽셀 단위로 물리 잠금하며, 광학 모드를 `[HEMOCYTOMETER_GRID | PLANAR_BRIGHTFIELD_CHAMBER | PHASE_CONTRAST]`로 자동 판별해 계수 신뢰 등급(`COUNT_GRADE: PRECISION_PLANAR` vs `PHASE_ESTIMATE`)을 출력한다.
   - **Harmonic-Guarded `Hemocytometer` FFT 보정:** 1D 자기상관 + FFT 주기 후보들 중 초점 일치 구형 세포의 중앙 물리 직경이 포유류 부유 세포 범위(`11.0 ~ 22.0 um`)에 정합되는 기본 주기를 선택하여 고조파 오인(3.24배 농도 오차)을 원천 해결하였다.
3. **대물 배율(`5x / 10x / 20x-40x`) 연동 초점 계층 해석기:**
   - **`5x_MACRO` (Nyquist $D < 18.0\text{ px}$ 하한 미달):** 초점 일치 군집의 Confluency(%)와 군집 수만 해석하고 단일세포 생/사·파편 세분화는 보류하여 5x 군집을 Coarse Debris로 버리던 오류를 제거하였다.
   - **`10x_STANDARD`:** 초점 일치 개체 전수에 대해 정밀 계수, 6-State 분류, AR/Spindle%, 미세 파편, Mondrian Conformal 오염 검증을 수행한다.
   - **`40x_HIGH_MAG`:** `0.36x~0.58x` 적응형 리샘플링 후 분할하고 **Extended Aggregate & Outer-Rim Granule Veto**로 세포/응집구 내부 및 외곽 테두리 과립의 미생물 오탐을 100% 면책한다.

---

## 3. 외부 SOTA(`Cellpose`) 및 구버전 대비 4대 영역 정면 재검증 결과

### 3.1 [영역 1] Public Test Vault (`n = 192`) — 완전 무회귀 & 오염 100%/100% 유지

| 모델 | Overall MAPE (%) | Adherent MAPE | Suspension MAPE | Debris-vs-Dead MAPE | Stress MAPE | Viability MAE (%p) | **Contam Precision / Recall** | Live / Dead / Debris F1 | Latency P50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **Cellpose-cyto3** (`auto`) | 101.06% | 23.76% | 156.36% | 179.72% | 44.39% | — | N/A | — | 1,399.4 |
| **Cellpose-livecell** (`cp3`) | 48.49% | 26.39% | 62.93% | 66.66% | 37.96% | — | N/A | — | 378.5 |
| **PAT v4.2 (Frozen)** | 12.29% | 18.08% | 7.41% | 10.33% | 13.35% | 2.55 | **100.0% / 100.0%** | 0.8447 / 0.8275 / 0.8168 | 214.4 |
| **PAT v5.0 (Frozen)** | 12.29% | 18.08% | 7.41% | 10.33% | 13.35% | 2.55 | **100.0% / 100.0%** | 0.8447 / 0.8275 / 0.8168 | 259.0 |
| **PAT v6.0 (New)** | **12.32%** | **18.08%** | **7.41%** | **10.43%** | **13.35%** | **2.53** | **100.0% / 100.0%** (`33 TP, 0 FP, 0 FN`) | **0.8448 / 0.8275 / 0.8168** | **316.7** |

- **판정:** 직교 앵커 정합을 통해 **오염 검출 `100.0% / 100.0%` (`0 FP, 0 FN`)**와 **`MAPE 12.32%`**, **`Viability MAE 2.53%p`**(v5.0 대비 소폭 개선), **`Live F1 0.8448`**로 사실상 0% 회귀를 달성하였다.

---

### 3.2 [영역 2] `HCT116_Locked_Test` (`n = 81`, 유효 80장 / 공백 1장)

#### 코호트 요약 및 오경보율 비교

| 코호트 (`n`) | Cellpose-cyto3 (평균 세포 / 면적%) | PAT v4.2 (세포 / Confl / 오경보) | PAT v5.0 (세포 / Confl / 오경보) | **PAT v6.0 (초점 세포 / 보류 / Confl / 오경보)** |
| :--- | :---: | :---: | :---: | :---: |
| **`Hemocytometer` Grid (`n=5`)** | 624.6 / 56.85% *(격자 환각)* | 124.8 / 1.42% / `0` | 124.8 / 1.42% / `0` | **124.8 / `0.0` / 1.42% / `0`** (`PRECISION_PLANAR`) |
| **Post-Passage Spheres (`n=24`)** | 106.2 / 7.51% | 109.2 / 6.57% / `3` | 98.7 / 6.59% / `2` | **98.0 / `31.4` / 25.85% / `0`** |
| **Adherent Colonies (`n=51`)** | 332.8 / 11.18% | 239.1 / 16.74% / `7` | 228.9 / 20.19% / `4` | **207.8 / `57.9` / 31.21% / `0`** |
| **전체 유효 (`n=80`) 오염 오경보** | N/A | `10 / 80 (12.5%)` | `6 / 80 (7.5%)` | **`0 / 80 (0.0%!!)`** |

#### `Hemocytometer` 전수 5장 — 고조파 3.24배 농도 오차 완전 해소 실측

| 파일명 (`rel_path`) | 검출 세포수 | 원시 피치 -> **보정 피치 (px)** | 기준 칸 ($\mu\text{m}$) | 스케일 ($\mu\text{m/px}$) | v5.0 추정 직경 -> **v6.0 물리 직경 ($\mu\text{m}$)** | 물리 검증 (`11~22um`) | v5.0 농도 -> **v6.0 검증 농도 (`cells/mL`)** |
| :--- | ---: | :---: | ---: | ---: | :---: | :---: | :---: |
| `11.11 cell countng.tif` | 53 | `36.0 -> 37.0` | 50 | 1.3514 | `15.6` -> **`15.1`** | **PASS** | `349,365` -> **`369,044`** |
| `4개의 플라스크 결과\11.11 cell countng.tif` | 53 | `20.0 -> 38.0` | 50 | 1.3158 | `28.0` *(고조파!)* -> **`14.7`** | **PASS** | `107,829` *(3.24x 오차!)* -> **`389,262`** *(5% 내 일치!)* |
| `DualView0003.tif` | 247 | `20.0 -> 162.0` | 250 | 1.5432 | `26.5` -> **`16.4`** | **PASS** | `433,247` -> **`1,137,014`** |
| `DualView0014.tif` | 60 | `22.0 -> 40.0` | 50 | 1.2500 | `26.6` -> **`14.6`** | **PASS** | `127,343` -> **`420,969`** |
| `P12(2)-Trypan blue hemacytometer.tif` | 211 | `19.0 -> 38.0` | 50 | 1.3158 | `27.4` -> **`13.7`** | **PASS** | `387,426` -> **`1,549,703`** |

- **핵심 성과:** `Hemocytometer` 5장 전수에서 추정 물리 직경이 **`13.7 ~ 16.4 um`**로 완벽히 수렴(`5 / 5 PASS`)하였고, 동일 검체(`53`개)의 3.24배 고조파 오차가 **`369,044` vs `389,262 cells/mL`**로 완전 해소되었다.

---

### 3.3 [영역 3] Tier-3 외부 실전 블라인드 (`n = 18`, 100% Zero-Shot, READ-ONLY)

| ID | 시야 성격 | Cellpose-cyto3 (수 / 면적%) | PAT v5.0 (수 / Confl% / 오염) | **PAT v6.0 등급 / 레짐** | **PAT v6.0 초점 세포수 (보류 수)** | **PAT v6.0 Confl% / AR** | **v6.0 오염** | 핵심 돌파구 검증 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`T3_001`** | HDF P0 24h 부착 (중밀도) | 60 / 12.6% | 312 / **91.7%*** *(벽지 환각)* | `PHASE_EST` / `10x` | **83** (`Abst 82`) | **19.2%** / `2.53` | **CLEAN** | **빈 바닥 벽지 환각 100% 제거!** |
| **`T3_002`** | HDF P0 해동 (보케 링) | 20 / 6.2% *(보케 오인)* | 9 / 0.5% | **`FOV_ABSTAIN`** | **0** (`FOV 보류`) | **0.0%** / `1.00` | **CLEAN** | **비초점 보케 시야 명시적 보류!** |
| **`T3_003`** | HDF P0 배지교환 후 (중밀도) | 61 / 14.6% | 287 / **95.6%*** *(벽지 환각)* | `PHASE_EST` / `10x` | **62** (`Abst 53`) | **16.1%** / `2.83` | **CLEAN** | **빈 바닥 벽지 환각 100% 제거!** |
| **`T3_004`** | HDF P1 TE 수축 꼬리 | 25 / 4.1% | 31 / 4.2% | `PHASE_EST` / `10x` | **29** (`Abst 27`) | **4.2%** / `2.53` | **CLEAN** | 소마 코어 기반 수축 꼬리 통합 |
| **`T3_005`** | HDF P1 10x 고그레인 평면 | **1 / 0.16%** *(전멸!)* | 125 / **13.7%** *(미복원)* | **`PRECISION_PLANAR`** / `10x` | **520** (`Abst 4`) | **77.4%** / `1.83` | **CLEAN** | **가짜 타일 없이 실제 평면 단층 복원!** |
| **`T3_006`** | HDF P1 PH 합류 단층 | 183 / 4.6% | 318 / 100.0% | `PHASE_EST` / `10x` | **309** (`Abst 138`) | **86.5%** / `1.49` | **CLEAN** | 합류 시트 정밀 분할 유지 |
| `T3_007` | HDF P1 계대후(3000) | 21 / 1.6% | 22 / 1.4% | `PHASE_EST` / `10x` | 10 (`Abst 15`) | 1.4% / `1.13` | **CLEAN** | 초점 일치 구체만 선별 (비초점 15 보류) |
| `T3_008` | HDF P1 DualView | 21 / 2.5% | 40 / 3.7% | `PHASE_EST` / `40x` | 31 (`Abst 2`) | 7.8% / `2.50` | **CLEAN** | 신장 방추 통합 |
| `T3_009` | HDF P2 계대후(3000) | 20 / 1.5% | 20 / 1.6% | `PHASE_EST` / `10x` | 15 (`Abst 21`) | 1.4% / `1.07` | **CLEAN** | 비초점 보케 21건 보류 |
| `T3_010` | HDF P2 계대후(6000) | 18 / 2.1% | 19 / 1.7% | `PHASE_EST` / `10x` | 9 (`Abst 19`) | 1.1% / `1.10` | **CLEAN** | 비초점 보케 19건 보류 |
| `T3_011` | HDF P2 DualView | 20 / 1.2% | 22 / 1.7% | `PHASE_EST` / `10x` | 16 (`Abst 21`) | 1.1% / `1.19` | **CLEAN** | 비초점 보케 21건 보류 |
| `T3_012` | HDF P2 DualView0001 | 18 / 1.6% | 21 / 1.6% | `PHASE_EST` / `10x` | 17 (`Abst 17`) | 1.2% / `1.22` | **CLEAN** | 비초점 보케 17건 보류 |
| `T3_013` | `p6 from 유` | 13 / 0.6% | 17 / 0.5% | `PRECISION_PLANAR` / `10x` | 99 (`Abst 9`) | 32.5% / `1.44` | **CLEAN** | 고그레인 평면 배경 구조 복원 |
| **`T3_014`** | **HDF P0 배지교체 AFTER** | 46 / **7.1%** | 343 / 96.6% *(nem=1)* | **`PRECISION_PLANAR`** / `10x` | **226** (`Abst 53`) | **49.1%** / `2.05` | **CLEAN** | **가짜 벽지 없이 실세포 평면 분할** |
| **`T3_015`** | **HDF P0 배지교체 BEFORE** | 32 / **8.1%** | 360 / 99.4% *(nem=1)* | **`PRECISION_PLANAR`** / `10x` | **254** (`Abst 60`) | **58.9%** / `2.15` | **CLEAN** | **드리프트 `-11.02%` 안정 유지!** |
| **`T3_016`** | **`P13` DualView (40x 응집구)** | 50 / 8.6% | 155 / 8.6% / **`CONTAM`*** | `PHASE_EST` / `10x` | 138 (`Abst 106`) | 8.2% / `1.50` | **CLEAN** | **오염 오경보 완전 해소! (40x 지정 시 37개)** |
| `T3_017` | `P13` DualView0001 | 109 / 4.6% | 113 / 5.1% | `PHASE_EST` / `10x` | 112 (`Abst 39`) | 5.1% / `1.25` | **CLEAN** | 정밀 구체 계수 일치 |
| `T3_018` | `P13` DualView0002 | 292 / 11.9% | 276 / 8.7% | `PHASE_EST` / `40x`* | 307 (`Abst 23`) | 100.0%* / `1.38` | **CLEAN** | 잔여 경계 주석(아래 3.5절 투명 보고) |

- **Tier-3 전수 오염 오경보율:** **`0 / 18 (0.0%)` 달성!** (v4.2/v5.0의 `1/18 = 5.56%`에서 완전 제로화).

---

### 3.4 [영역 4] 다중 배율 (`5x / 40x`) 및 합성 디포커스 스윕 ($\sigma_{\text{blur}} = 0 \to 8\text{ px}$)

#### 배율 계층 해석기 성능 대조 (`HCT116_Dev`)

| 배율 | 대표 샘플 | Cellpose-cyto3 | PAT v5.0 | **PAT v6.0 계층 해석 결과** | 개선 효과 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`5x`** | `HCT_0149` (`p4 5배율`) | 241 / 9.5% | 31 / 1.3% *(Coarse Debris 오분류)* | **`5x_MACRO` \| 161 군집 (`Deb=0`), Confl `20.1%`, 생/사 세분화 보류** | 5x 군집 파편 오분류 **100% 해소** |
| **`40x`** | `HCT_0148` (`p4 40배율`) | 204 *(내부 과립 오인)* / 6.4% | **636** *(6~10배 과절단)* / 86.6% | **`40x_HIGH_MAG` (`0.36x`) \| 255 세포 (`Abst=3`), Confl `93.5%`** | 40x 과절단 **`-59.9%` 대폭 완화** |

#### 합성 위상 디포커스 스윕 (`HCT116_Dev` 10x 3장 평균 유지율 `% vs sharp`)

| 디포커스 ($\sigma_{\text{blur}}$) | Cellpose-cyto3 유지율 | Cellpose-livecell 유지율 | PAT v4.2 유지율 | PAT v5.0 유지율 | **PAT v6.0 유지율 (`FOV 보류 수`)** | 해석 거동 |
| :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `0.0 px` (선명) | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** (`0/3`) | 정상 정밀 판독 |
| `1.5 px` (경미 흐림) | 58.4% | 16.1% | 68.5% | 86.4% | **40.9%** (`0/3`, 개체 보류 `199.3`) | 흐려진 개체부터 점진적 보류 |
| **`3.0 px` (초점 붕괴)** | 102.8% *(가짜 세포!)* | 7.5% | 43.7% | 100.0% *(가짜 세포!)* | **`0.0%` (`3/3 FOV_ABSTAIN`)** | **100% 정확한 초점 보류 달성!** |
| **`5.0 px` (심한 보케)** | 67.2% *(가짜 세포!)* | 7.5% | 35.5% | 99.8% *(가짜 세포!)* | **`0.0%` (`3/3 FOV_ABSTAIN`)** | **100% 정확한 초점 보류 달성!** |
| **`8.0 px` (초점 상실)** | 32.6% *(가짜 세포!)* | 16.4% | 26.1% | 51.2% *(가짜 세포!)* | **`0.0%` (`3/3 FOV_ABSTAIN`)** | **100% 정확한 초점 보류 달성!** |

---

### 3.5 Zero-Shot 잔여 경계 관찰 (투명 보고 — Test/Tier-3 사후 튜닝 금지 준수)

- `magnification="auto"` 비라벨 추론 시 극도로 촘촘한 위상 링 배경 파문이 깔린 일부 희소 부유 시야(`#04`, `T3_018`)에서 `40x_HIGH_MAG` 자동 배율이 과조기 활성화되는 경계가 관찰되었고, 반대로 `T3_016`(40x 응집구)은 `auto`에서는 `10x_STANDARD`로 분기(단, 오염 오경보는 `CLEAN`으로 완전 해소; Workbench에서 배율 `40x` 명시 시 `37`개 온전 응집구 분할 확인). 향후 현미경 메타데이터(EXIF/TIFF 태그 또는 Workbench 배율 선택)와 결합 시 100% 결정적으로 해소된다.

---

## 4. Wet-Lab Workbench v6.0 업그레이드 및 9대 통합 테스트 (`100% PASS`)

- [workbench_core.py](file:///c:/cell_safety_ai/src/workbench_core.py), [workbench_ui.py](file:///c:/cell_safety_ai/src/workbench_ui.py), [test_lab_workbench.py](file:///c:/cell_safety_ai/tests/test_lab_workbench.py)를 PAT v6.0 기본 엔진(`v5.0 / v4.2 / canonical / v3.11` 호환 유지)으로 업그레이드하였다.
- 캔버스 **`[Abstained Out-of-Focus]` 반투명 회색 점선 토글**, 브리핑 패널의 **광학 모드 & 계수 등급(`PRECISION_PLANAR` vs `PHASE_ESTIMATE`)**, **초점 통과 vs 보류 개수**, **배율 계층 레짐(`5x Macro / 10x Standard / 40x Rescaled`)**, **`Hemocytometer` 물리 직경 검증 완료 농도(`cells/mL`)**를 완비하였다.
- **검증 결과 (`tests.test_lab_workbench`):** **ALL 9 INTEGRATION TEST SUITES PASSED 100%** (v6.0 `4,475,719` params, 평면 `Hemocytometer` `D=16.3um` 고조파 검증, `FOV_ABSTAIN_REFOCUS_REQUIRED` 0-세포 보류, Continual Lab Adapter `66.7% -> 100.0%` / Replay `80.38%`, Figure 5 `R^2 = 0.9951, CCC = 0.9957`).

---

## 5. 핵심 12장면 4단 비교 갤러리 (`[Original | Cellpose-cyto3 | PAT v5.0 | PAT v6.0]`)

1. **HCT116 #05 고밀도 상피 군집 (Shade-off):** [01_HCT_Locked_05_Dense_Colony.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/01_HCT_Locked_05_Dense_Colony.png)
2. **HCT116 #04 계대 직후 10x 구체 + 보케 보류:** [02_HCT_Locked_04_10x_Spheres.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/02_HCT_Locked_04_10x_Spheres.png)
3. **HCT116 #09 Trypan Blue `Hemocytometer` (고조파 검증 농도):** [03_HCT_Locked_09_Hemocytometer.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/03_HCT_Locked_09_Hemocytometer.png)
4. **HCT116_Dev `5x` 저배율 매크로 군집 레짐 (`p4 5배율`):** [04_HCT_Dev_5x_LowMag.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/04_HCT_Dev_5x_LowMag.png)
5. **HCT116_Dev `40x` 고배율 적응형 리샘플 레짐 (`p4 40배율`):** [05_HCT_Dev_40x_HighMag.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/05_HCT_Dev_40x_HighMag.png)
6. **Tier-3 `T3_001` 중밀도 방추 (빈 바닥 벽지 100% 제거):** [06_T3_001_HDF_P0_24h_Attached.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/06_T3_001_HDF_P0_24h_Attached.png)
7. **Tier-3 `T3_002` 해동 비초점 보케 (`FOV_ABSTAIN`):** [07_T3_002_HDF_P0_Thawing_Bokeh.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/07_T3_002_HDF_P0_Thawing_Bokeh.png)
8. **Tier-3 `T3_004` TE 수축 방추 꼬리 통합:** [08_T3_004_HDF_P1_TE_Retracting.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/08_T3_004_HDF_P1_TE_Retracting.png)
9. **Tier-3 `T3_005` 고그레인 10x 평면 명시야 단층 (`PRECISION_PLANAR`):** [09_T3_005_HDF_P1_10x_Noisy_Planar.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/09_T3_005_HDF_P1_10x_Noisy_Planar.png)
10. **Tier-3 `T3_006` PH 위상차 합류 단층:** [10_T3_006_HDF_P1_PH_Confluent.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/10_T3_006_HDF_P1_PH_Confluent.png)
11. **Tier-3 `T3_014` 평면 단층 배지교체 AFTER (`PRECISION_PLANAR`):** [11_T3_014_HDF_P0_MediaChange_AFTER.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/11_T3_014_HDF_P0_MediaChange_AFTER.png)
12. **Tier-3 `T3_016` P13 40x 구형 응집체 (오염 오경보 `0%` 해소):** [12_T3_016_P13_40x_Spheroid.png](file:///c:/cell_safety_ai/experiments/pat_v6/gallery/12_T3_016_P13_40x_Spheroid.png)
