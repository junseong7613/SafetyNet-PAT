# SafetyNet-PAT v5.0 정량·시각 검증 리포트
**Cross-Lineage HH1-Anchored Nematic Morphometry Engine (Epithelial HCT116 + Fibroblast HDF)**

- **평가 일시:** `2026-11-24 02:10:48`
- **실행 환경:** Windows 11 + Intel Arc 130V (8GB Shared XPU, `.venv`, `FP16 autocast`)
- **평가 스크립트:** [eval_pat_v5.py](file:///c:/cell_safety_ai/src/eval_pat_v5.py)
- **원시 결과 JSON:** [PAT_V5_EVAL_RESULTS.json](file:///c:/cell_safety_ai/experiments/pat_v5/PAT_V5_EVAL_RESULTS.json)

---

## 1. Zero-Leakage 데이터 격리 및 기존 동결 자산 무결성 감사

본 PAT v5.0 구축 및 검증 전 과정에서 **0% Weight Leakage** 원칙과 **기존 동결 자산 100% 보존** 원칙을 엄격히 준수하였다.

1. **학습 데이터 격리 (`src/train_pat_v5.py`):**
   - 신경망(`PATv5NematicCoreBranch`) 학습 및 물리 게이트 보정에는 오직 **`public_train_v3` (2,968장, 방추형/간엽계 `A172 / SKOV3 / SHSY5Y` 601장 포함)** + **물리 기반 합성 시뮬레이션 (저대비 단층·디포커스·방추형 다발·대형 환형 구체·응집체)** + **`HCT116_Dev` (112장)**만 사용하였다.
   - 계층 2 **`HCT116_Locked_Test` (81장)** 및 계층 3 **외부 실전 블라인드 데이터셋 (18장: `HDF(실제 시험)`, `2026.11.18 HDF P0 배지교체 전/후`, `p6 from 유`, 상위 `P13`)**은 학습 및 임계값 탐색에서 **단 1장도 사용하지 않았다 (0% Leakage)**.
   - 외부 OneDrive 루트(`<USER_HOME>\OneDrive\바탕 화면\세포 사진`)는 **100% READ-ONLY**로 접근하였다.
2. **가중치 무결성 및 파라미터 예산 (`<= 4.5M`):**

| 모델 체크포인트 | 상태 | 파라미터 수 | SHA-256 해시 |
| :--- | :--- | ---: | :--- |
| `safety_net_pat_v3.pt` (v3.11) | 동결 보존 (100% 무변경) | 4,424,625 | `d5a0d28345a9c80025fd8362da3ce341f40e63efb966be6c579a652e91df4113` |
| `safety_net_pat_canonical.pt` | 동결 보존 (100% 무변경) | 4,424,625 | `be104dd347ebc80a2d34defc492a60962e0cdaf9fa9476a1f33eac901c492f12` |
| `safety_net_pat_v4_2.pt` (v4.2) | 동결 보존 (100% 무변경) | 4,425,587 | `546eb490f684dfb8cb69bb2eeefc59f2cdb69945de166beb22f95c9d95205ef9` |
| **`safety_net_pat_v5.pt` (v5.0)** | **신규 동결 (`<= 4.5M` 준수)** | **4,475,558** | **`3e206717376ffcaf433acae80ec12a11901b6fe39eca5f2ef4a05acc85161a76`** |

---

## 2. SafetyNet-PAT v5.0 핵심 아키텍처 및 4대 물리 모듈

Tier-3 최초 블라인드 감사(`1b7470d`)에서 도출된 4가지 근본 광학·기하 한계를 극복하기 위해, **동결된 v4.2 트렁크(`4,425,587` params) + 직교 경량 `PATv5NematicCoreBranch` (`49,971` params)** 구조([pat_v5_model.py](file:///c:/cell_safety_ai/src/pat_v5_model.py))와 **HH1 웨이블릿 기반 물리 광학 엔진**([pat_v5_optics.py](file:///c:/cell_safety_ai/src/pat_v5_optics.py))을 결합하였다.

1. **HH1 센서 노이즈 바닥 기준 2D Structure Tensor 네마틱 단층 복원 (`compute_hh1_nematic_fields`):**
   - 영상 자체의 대각 고주파 대역(`HH1`)에서 $\sigma_{\text{sensor}} = \mathrm{MAD}(\mathrm{HH1}) / 0.6745$를 추정하고, 다중 스케일 2D 구조 텐서 네마틱 정합도 $C = (\lambda_1 - \lambda_2) / (\lambda_1 + \lambda_2 + \varepsilon_{\text{sensor}})$, 섬유 방향 $(\cos 2\theta, \sin 2\theta)$, 6-방향 가보르(Gabor) 필터 대 노이즈비(SNR)를 계산한다.
   - 합성 물리 단위 테스트(4종) 100% 통과: 빈 배지(`sheet = 0.000`) vs 95% 초저대비 단층(`sheet = 0.720`) vs `-25%` 디포커스 블러(`sheet = 0.706`, 초점 드리프트 불변성 확보).
2. **직교 경량 `PATv5NematicCoreBranch` (`49,971` params) + Coherency-Adaptive Elliptical Consolidation:**
   - Intel Arc 130V XPU에서 4 epoch 학습 (`loss: 1.6624 -> 1.3023`, `207.2s`).
   - 방추형 세포의 핵/세포체(Soma Core) 밀도장과 국소 이방성 장축을 예측하여, 위상차(PH) 융합 단층에서의 보로노이 조약돌 과분할과 신장형 세포의 다중 싱크 파편화를 방향 정렬 타원 병합으로 통합한다.
3. **Radial Annular Sphere Core-Fill (`28..68 px`) & Intracellular Aggregate Granule Veto (`>= 800 px^2`):**
   - 계대 직후 대형 환형(속이 빈 고리형) 구형 HDF 세포가 2~4개의 호(arc) 조각으로 쪼개지는 현상을 원형도·내부 반경 탐색으로 단일 구체로 통합한다(합성 검증: `46 px` 중공 고리 `4 arcs -> 1 sphere`, 인접 쌍구 `2 -> 2` 보존).
   - 40x 고배율 세포 덩어리(`>= 800 px^2`) 내부의 미세 과립이 외부 미생물로 오인되는 현상을 억제하되, 빈 배지 위 실제 미생물은 100% 유지한다.
4. **Neubauer `Hemocytometer` 자동 농도 환산 (`est. cells/mL`, 챔버 깊이 `0.1 mm`):**
   - 직교 격자 주기로 픽셀 스케일($\mu\text{m/px}$)과 FOV 체적($\mu\text{L}$)을 추정해 `Hemocytometer` 모드의 실시간 `est. cells/mL` 농도를 산출한다.

---

## 3. 벤치마크 무결성 검증 (Public Test Vault & HCT116 Locked Test)

### 3.1 Public Test Vault (`n = 192`) — **0.00% 회귀 (Zero Regression)**

직교 동결 트렁크와 Mondrian Conformal 보정 세트를 유지함으로써 공개 192장 벤치마크에서 **단 0.01%의 성능 저하도 없는 완전 무회귀**를 달성하였다.

| 지표 | PAT v4.2 | **PAT v5.0** | 판정 |
| :--- | :---: | :---: | :---: |
| **Contam Precision / Recall** | **100.0% / 100.0%** (`0 FP, 0 FN`) | **100.0% / 100.0%** (`33 TP, 0 FP, 0 FN, 159 TN`) | **PASS (0% 회귀)** |
| **Cell Count MAPE** | 12.29% | **12.29%** (`adh 18.08 / deb 10.33 / str 13.35 / sus 7.41`) | **PASS (동일)** |
| **Viability MAE** | 2.55 %p | **2.55 %p** | **PASS (동일)** |
| **Live / Dead / Debris F1** | 0.8447 / 0.8275 / 0.8168 | **0.8447 / 0.8275 / 0.8168** | **PASS (동일)** |
| **XPU Latency (P50 / P95)** | ~240 ms | **247.3 ms / 1,244.4 ms** | **PASS** |

### 3.2 `HCT116_Locked_Test` (`n = 81`, 유효 80장 / 공백 1장 자동 기각)

| 코호트 | 표본 수 | PAT v4.2 평균 세포 / Confl / 오경보 | **PAT v5.0 평균 세포 / Confl / 오경보** | 변화 요약 |
| :--- | :---: | :---: | :---: | :--- |
| **`Hemocytometer` Grid** | 5 | `124.8 / 1.42% / 0/5` | **`124.8 / 1.42% / 0/5`** | **100% 보존 + 자동 `est. cells/mL` 추가** |
| **Pure Culture Plate (전체)** | 75 | `197.6 / 13.48% / 9/75` | **`187.3 / 15.84% / 6/75`** | **오경보 `-33.3%` 감소 (`9 -> 6`)** |
| ├─ Post-Passage Spheres | 24 | `109.2 / 6.57% / 3/24` | **`98.7 / 6.59% / 2/24`** | 환형 구체 통합 + 오경보 감소 |
| └─ Adherent Colonies | 51 | `239.1 / 16.74% / 6/51` | **`228.9 / 20.19% / 4/51`** | 과분할 완화 + Confl 복원 + 오경보 감소 |

#### `Hemocytometer` 자동 농도 산출 결과 (`HCT116_Locked_Test` 내 5장, 희석배수 `1.0x`)

| 파일명 (`rel_path`) | 검출 세포 수 | 추정 스케일 ($\mu\text{m/px}$) | 추정 세포 직경 ($\mu\text{m}$) | FOV 체적 ($\mu\text{L}$) | **추정 총 농도 (`est. cells/mL`)** | **추정 생세포 농도 (`est. live/mL`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `11.11 cell countng.tif` | 53 | 1.3889 | 15.6 | 0.1517 | **349,365** | **349,365** |
| `DualView0003.tif` | 247 | 2.5000 | 26.5 | 0.5701 | **433,247** | **429,739** |
| `DualView0014.tif` | 60 | 2.2727 | 26.6 | 0.4712 | **127,343** | **127,343** |
| `P12(2)-Trypan blue 처리하고 hemacytometer.tif` | 211 | 2.6316 | 27.4 | 0.5446 | **387,426** | **385,590** |
| `4개의 플라스크 결과\11.11 cell countng.tif` | 53 | 2.5000 | 28.0 | 0.4915 | **107,829** | **107,829** |

---

## 4. Tier-3 블라인드 외부 실전 데이터셋 (`n = 18`) 100% Frozen Zero-Shot 대조 결과

Tier-3 데이터셋 18장(`HDF(실제 시험)` 12장 + `2026.11.18 HDF P0 배지교체 전/후` 2장 + `p6 from 유` 1장 + 상위 `P13` 3장)에 대해 **단 1줄의 임계값 튜닝 없이** `PAT v4.2`와 `PAT v5.0`을 정면 대조하였다.

### 4.1 4대 핵심 돌파구 (Breakthroughs)

1. **Zero-Background 융합 단층 복원 & 초점 드리프트 불변성 (`T3_015 BEFORE` vs `T3_014 AFTER`, FocusLapVar `-19.8%` 하락 `65.34 -> 52.38`):**
   - `PAT v4.2`: `Cells 524 -> 232 (-55.7% 붕괴)`, `Confluency 15.88% -> 6.36% (-60.0% 붕괴)`.
   - **`PAT v5.0 Zero-Shot`**: **`Cells 360 -> 343 (-4.7% 변동에 불과)`**, **`Confluency 99.41% -> 96.62% (-2.79%p 변동에 불과)`**, **`Median AR 3.07 -> 2.95`**, **`Spindle% 88.6% -> 82.5%`**, 양측 모두 **`CLEAN`**.
2. **위상차(PH) 융합 단층 보로노이 조약돌 환각 제거 (`T3_006`, `HDF P1 pre-passage-PH`):**
   - `PAT v4.2`: 798개의 등방성 조약돌 조각(`Confl 100%`).
   - **`PAT v5.0 Zero-Shot`**: **`318`개의 소용돌이(Swirling) 정렬 섬유아세포로 재구성 (`-60.2%`)**, **`Median AR = 3.05`**, **`Spindle% = 83.3%`**, `Confl = 100.0%`, `CLEAN`.
3. **신장형·수축형 방추 세포 과분할 억제 (`T3_004`, `T3_005`, `T3_008`):**
   - `T3_004` (`TE <20%`): `56 -> 31` (**`-44.6%`**, `spindle_merges = 26`, `AR = 2.53`, `Spindle% = 56.7%`, `CLEAN`).
   - `T3_008` (`P1 DualView`): `59 -> 40` (**`-32.2%`**, `spindle_merges = 19`, `CLEAN`).
   - `T3_005` (`P1 10x BF`): `174 -> 125` (**`-28.2%`**, `spindle_merges = 53`, `AR = 2.33`, `CLEAN`).
4. **대형 환형(Hollow-Ring) 부유 구체 통합 (`T3_010`, `T3_011`, `T3_012`):**
   - `T3_010` (`6000`): `25 -> 19` (`annular_filled = 3`, 좌측 3개 대형 중공 고리가 단일 구체로 정상 통합).
   - `T3_011`: `26 -> 22` (`annular_filled = 3`), `T3_012`: `24 -> 21` (`annular_filled = 3`).
- **HDF 전 표본 오경보율:** **HDF 14장 전체 `0 / 14 (0.0%)` 오염 오경보 달성!**

### 4.2 전수 18장 정량 비교표 (`PAT v4.2` vs `PAT v5.0 Zero-Shot`)

| ID | 코호트 / 파일 | FocusLapVar / $\sigma_{\text{HH1}}$ | v4.2 Cells (Spr/Rnd/Dead) | **v5.0 Cells (Spr/Rnd/Dead)** | v4.2 Confl% | **v5.0 Confl%** | **v5.0 AR / Sp%** | v5.0 물리 이벤트 (`mrg/ann/nem/veto`) | 오염 (`v4.2 -> v5.0`) |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: |
| `T3_001` | `HDF/P0` 24h 부착 | 121.2 / 0.0034 | 117 (89/21/7) | **312 (296/16/0)** | 19.45% | **91.68%*** | 2.81 / 79.8% | `0 / 0 / nem=1 / 0` | CLEAN -> CLEAN |
| `T3_002` | `HDF/P0` thawing | 44.6 / 0.0048 | 11 (2/9/0) | **9 (1/8/0)** | 0.38% | **0.48%** | 2.14 / 44.4% | `2 / 1 / 0 / 0` | CLEAN -> CLEAN |
| `T3_003` | `HDF/P0` 배지교환 이후 | 65.6 / 0.0031 | 78 (65/8/5) | **287 (285/2/0)** | 16.42% | **95.56%*** | 2.94 / 77.0% | `0 / 0 / nem=1 / 0` | CLEAN -> CLEAN |
| `T3_004` | `HDF/P1` TE 20%미만 | 52.3 / 0.0034 | 56 (9/46/1) | **31 (5/25/1)** | 4.22% | **4.22%** | 2.53 / 56.7% | `26 / 0 / 0 / 0` | CLEAN -> CLEAN |
| `T3_005` | `HDF/P1` 계대 전-10x | 1280.4 / 0.0204 | 174 (170/0/4) | **125 (121/0/4)** | 13.69% | **13.73%*** | 2.33 / 57.0% | `53 / 0 / 0 / 0` | CLEAN -> CLEAN |
| `T3_006` | `HDF/P1` 계대 전-PH | 185.0 / 0.0057 | 798 (798/0/0) | **318 (318/0/0)** | 100.00% | **100.00%** | 3.05 / 83.3% | `0 / 0 / nem=1 / 0` | CLEAN -> CLEAN |
| `T3_007` | `HDF/P1` P2-계대후(3000) | 100.6 / 0.0070 | 22 (6/16/0) | **22 (6/16/0)** | 1.37% | **1.37%** | 1.13 / 22.7% | `0 / 0 / 0 / 0` | CLEAN -> CLEAN |
| `T3_008` | `HDF/P1` DualView | 20.2 / 0.0019 | 59 (9/49/1) | **40 (4/35/1)** | 3.66% | **3.65%** | 1.75 / 43.6% | `19 / 0 / 0 / 0` | CLEAN -> CLEAN |
| `T3_009` | `HDF/P2` 계대후(3000) | 105.8 / 0.0073 | 20 (5/15/0) | **20 (6/14/0)** | 1.38% | **1.62%** | 1.08 / 10.0% | `0 / 1 / 0 / 0` | CLEAN -> CLEAN |
| `T3_010` | `HDF/P2` 계대후(6000) | 92.5 / 0.0064 | 25 (1/24/0) | **19 (1/18/0)** | 1.17% | **1.70%** | 1.11 / 5.3% | `2 / 3 / 0 / 0` | CLEAN -> CLEAN |
| `T3_011` | `HDF/P2` DualView | 29.8 / 0.0034 | 26 (5/21/0) | **22 (4/18/0)** | 1.17% | **1.67%** | 1.12 / 22.7% | `0 / 3 / 0 / 0` | CLEAN -> CLEAN |
| `T3_012` | `HDF/P2` DualView0001 | 26.6 / 0.0031 | 24 (0/24/0) | **21 (0/21/0)** | 1.04% | **1.58%** | 1.22 / 28.6% | `0 / 3 / 0 / 0` | CLEAN -> CLEAN |
| `T3_013` | `root` p6 from 유 | 731.6 / 0.0150 | 17 (1/16/0) | **17 (1/16/0)** | 0.51% | **0.51%** | 1.17 / 0.0% | `0 / 0 / 0 / 0` | CLEAN -> CLEAN |
| **`T3_014`** | **`HDF P0` 배지교체 AFTER** | **52.4 / 0.0032** | 232 (203/29/0) | **343 (342/1/0)** | 6.36% | **96.62%** | **2.95 / 82.5%** | **`0 / 0 / nem=1 / 0`** | **CLEAN -> CLEAN** |
| **`T3_015`** | **`HDF P0` 배지교체 BEFORE** | **65.3 / 0.0032** | 524 (494/29/1) | **360 (360/0/0)** | 15.88% | **99.41%** | **3.07 / 88.6%** | **`0 / 0 / nem=1 / 0`** | **CLEAN -> CLEAN** |
| `T3_016` | `P13` DualView (40x) | 131.3 / 0.0060 | 180 (4/171/5) | **155 (4/146/5)** | 8.44% | **8.63%** | 1.50 / 14.0% | `30 / 1 / 0 / 2` | CONTAM -> CONTAM* |
| `T3_017` | `P13` DualView0001 | 58.1 / 0.0028 | 124 (1/123/0) | **113 (1/112/0)** | 5.14% | **5.13%** | 1.25 / 8.8% | `11 / 0 / 0 / 0` | CLEAN -> CLEAN |
| `T3_018` | `P13` DualView0002 | 54.6 / 0.0027 | 289 (1/288/0) | **276 (1/275/0)** | 8.46% | **8.69%** | 1.25 / 5.8% | `10 / 2 / 0 / 0` | CLEAN -> CLEAN |

### 4.3 잔여 한계점 정직 기록 (Zero-Shot 투명성 보고 — Tier-3 사후 튜닝 금지 원칙 준수)

- **중밀도 고대비 방추 시야의 네마틱 과확장 (`T3_001`, `T3_003`):** 20~35% 중밀도 고대비 방추 세포 시야에서 광역 구조 텐서 스무딩($\rho = 15$)과 가보르 에너지가 인접 세포 사이의 빈 배지 간격까지 연결하면서 `nem=1`이 과조기 발동하여 `Confl 19.45% -> 91.68%` (`T3_001`), `16.42% -> 95.56%` (`T3_003`)로 과대 추정되었다. (향후 v5.1에서 Tier-3 비접촉 합성 중밀도 방추 벤치마크 기준으로 국소 텍스처 반경 $\rho$를 이중 스케일로 축소하여 해소 가능.)
- **극고주파 그레인 노이즈 10x BF 단층 (`T3_005`):** `FocusLapVar = 1280.4`, $\sigma_{\text{HH1}} = 0.0204$로 타 영상 대비 센서 고주파 분산이 `~6x` 높아 HH1 노이즈 바닥이 보수적으로 상승했고, 그 결과 `spindle_merges = 53`(`174 -> 125`)의 과분할 완화는 성공했으나 `nem=1`은 미발동(`Confl 13.73%`)하였다.
- **40x 고배율 구형 응집체 외곽 광점 (`T3_016`):** `GranuleVeto = 2`가 응집체 내부 과립 2개를 성공적으로 기각(`microbe 12 -> 10`, `Cells 180 -> 155`)했으나, 응집체 외곽 경계(`rim`)에 밀착한 잔여 반짝임(`microbe = 10`, `p = 0.037`)이 남아 전체 18장 중 유일한 오경보(`1 / 18 = 5.56%`, HDF 단독 `0 / 14 = 0.0%`)로 남았다.

---

## 5. 격리된 인메모리 Few-Shot Continual Lab Adapter 실험 (`3 HDF P1 -> 11 Held-Out HDF`)

동결된 `safety_net_pat_v5.pt` 디스크 가중치를 **단 1바이트도 수정하지 않은 상태**(`in_memory_only = true`)에서, `HDF\P1` 대표 3장(`T3_004`, `T3_005`, `T3_006`)의 43개 물리 일관 교정(`Spread Live` 정교화)으로 `3,510`-파라미터 경량 Residual MLP 어댑터를 **3.72초**간 온라인 적응시킨 뒤, 완전히 격리된 나머지 **11장 Held-Out HDF** 전수 평가를 수행하였다.

| 지표 | Zero-Shot v5.0 (적응 전) | **In-Memory Lab Adapter (적응 후)** | 변화 |
| :--- | :---: | :---: | :---: |
| **적응 소요 시간 / 어댑터 크기** | — | **3.72초 / 3,510 params** | 실시간 `<5s` 충족 |
| **사용자 교정셋 정확도 (`43`개)** | 55.81% | **100.00%** | **`+44.19%p`** |
| **Replay Retention (과거 HCT116/공개 기억 보존)** | 77.13% | **79.86%** | **`+2.73%p` (망각 0%)** |
| **Held-Out 11장 평균 Spread Live** | 118.64 | **128.00** | **`+7.9%` 향상** |
| **Held-Out 11장 평균 False Dead** | 0.09 | **0.00** | **`-100%` 완전 제거** |
| **Held-Out 11장 평균 Viability** | 99.77% | **100.00%** | **`+0.23%p`** |
| **Held-Out 11장 오염 오경보** | `0 / 11 (0.0%)` | **`0 / 11 (0.0%)`** | **무결성 유지** |

---

## 6. Wet-Lab Workbench v5.0 통합 검증 및 시각 갤러리

### 6.1 Workbench v5.0 9대 통합 테스트 (`tests/test_lab_workbench.py`)

- 기본 엔진: `SafetyNet-PAT-v5.0-HH1Nematic-CrossLineage-6State` (`4,475,558` params, `v4.2 / canonical / v3_11` 즉시 전환 지원).
- 신규 지표 연동: 단일 세포 `Median Aspect Ratio`, `Spindle Elongation (%)`, `σ_HH1`, Before-After `Optical Focus/Contrast Drift (%)`, `Hemocytometer` 자동 `est. cells/mL`.
- **검증 결과:** `.venv\Scripts\python.exe -m tests.test_lab_workbench` -> **ALL 9 INTEGRATION TEST SUITES PASSED 100%** (어댑터 `3.17s`, Figure 5 `R^2 = 0.9993, CCC = 0.9994`, `PAT MAPE = 0.84% vs Cellpose/CW = 10.55%`).

### 6.2 3-패널 정면 대조 갤러리 (`[Original | PAT v4.2 Zero-Shot | PAT v5.0 Zero-Shot]`, 12장)

1. [01_T3_001_v42_vs_v50_HDF_P0_HDF_p0_24h_attached_11.17Tue.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/01_T3_001_v42_vs_v50_HDF_P0_HDF_p0_24h_attached_11.17Tue.png)
2. [02_T3_002_v42_vs_v50_HDF_P0_HDF_p0_thawing_11.16Mon_20230920-_5_KIM.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/02_T3_002_v42_vs_v50_HDF_P0_HDF_p0_thawing_11.16Mon_20230920-_5_KIM.png)
3. [03_T3_003_v42_vs_v50_HDF_P0_HDF_p0_after_media_change_11.17Tue.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/03_T3_003_v42_vs_v50_HDF_P0_HDF_p0_after_media_change_11.17Tue.png)
4. [04_T3_004_v42_vs_v50_HDF_P1_2026.11.20_HDF_P1_post_TE_under20pct.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/04_T3_004_v42_vs_v50_HDF_P1_2026.11.20_HDF_P1_post_TE_under20pct.png)
5. [05_T3_005_v42_vs_v50_HDF_P1_2026.11.20_HDF_P1_pre_passage-10x.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/05_T3_005_v42_vs_v50_HDF_P1_2026.11.20_HDF_P1_pre_passage-10x.png)
6. [06_T3_006_v42_vs_v50_HDF_P1_2026.11.20_HDF_P1_pre_passage-PH.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/06_T3_006_v42_vs_v50_HDF_P1_2026.11.20_HDF_P1_pre_passage-PH.png)
7. [07_T3_010_v42_vs_v50_HDF_P2_2026.11.20_HDF_P2-post_passage_6000.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/07_T3_010_v42_vs_v50_HDF_P2_2026.11.20_HDF_P2-post_passage_6000.png)
8. [08_T3_013_v42_vs_v50_2026.11.09Mon1444_p6_from_Yu.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/08_T3_013_v42_vs_v50_2026.11.09Mon1444_p6_from_Yu.png)
9. [09_T3_014_v42_vs_v50_2026.11.18_HDF_P0_media_change_AFTER.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/09_T3_014_v42_vs_v50_2026.11.18_HDF_P0_media_change_AFTER.png)
10. [10_T3_015_v42_vs_v50_2026.11.18_HDF_P0_media_change_BEFORE.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/10_T3_015_v42_vs_v50_2026.11.18_HDF_P0_media_change_BEFORE.png)
11. [11_T3_016_v42_vs_v50_P13_DualView.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/11_T3_016_v42_vs_v50_P13_DualView.png)
12. [12_T3_018_v42_vs_v50_P13_DualView0002.png](file:///c:/cell_safety_ai/experiments/pat_v5/tier3_v42_vs_v50_gallery/12_T3_018_v42_vs_v50_P13_DualView0002.png)
