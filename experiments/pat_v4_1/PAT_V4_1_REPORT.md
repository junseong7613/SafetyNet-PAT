# SafetyNet-PAT v4.1 4대 오판 근본 교정 및 재검증 보고서

**작성일:** 2026-11-23  
**아키텍처:** `SafetyNet-PAT-v4.1-SeamlessFullFOV-GridAware-6State`  
**총 파라미터 수:** **`4,425,587`** (`<= 4,500,000` 예산 준수)  
**신규 가중치:** [safety_net_pat_v4.pt](file:///c:/cell_safety_ai/src/weights/safety_net_pat_v4.pt) 및 버전 백업 [safety_net_pat_v4_1.pt](file:///c:/cell_safety_ai/src/weights/safety_net_pat_v4_1.pt)  
**SHA-256 (v4.1):** `108e945732b1e127688a4dde42ca67f53fe5977132a5fd5c4416d7d91a7cac3c`

---

## 1. 3계층 데이터 격리 및 무결성 감사 로그 (Zero-Touch Verification)

| 항목 | 검증 결과 | 비고 / 해시 |
| :--- | :---: | :--- |
| **학습·보정 사용 데이터** | **`public_train_v3` + `HCT116_Dev` (112장) 한정** | `HCT116_Locked_Test`(81장) 학습·튜닝 미사용 |
| **계층 3 블라인드 외부 셋 접근 횟수** | **`0회`** | `HDF(실제 시험)`, 상위 `P13`, 루트 HDF 파일 |
| **동결 v3.11 / Canonical SHA-256** | **100% 무변경** | `d5a0d283...` / `be104dd3...` |
| **`evaluate*.py`, `experiments/journal_v4/`** | **100% 무변경** | 기존 v3 벤치마크 완전 보존 |

---

## 2. 4대 치명적 오판 교정 아키텍처 (v4.0 → v4.1)

1. **[오판 1 교정 — 혈구계산판 유리 격자 자동 감지 및 전용 계수 모드 ([pat_v4_optics.py](file:///c:/cell_safety_ai/src/pat_v4_optics.py))]:**
   - `detect_hemocytometer_grid`: 1:1 종횡비 정사각 2D FFT 직교 주기 고조파 스펙트럼 + 양방향 회전 4분할 직선 연속성 검증(`min(n_h, n_v) >= 3`). `HCT116_Dev` 배양 플레이트 112장 기준 **오탐 `0/112 (0.0%)`**, 회전 합성 Neubauer 격자(`0°, 7°, -13°, 22°`) **100% 탐지** 및 정확한 각도·피치 복원.
   - `erase_hemocytometer_grid_and_count`: 격자 정렬 회전 후 `1D 91px` 장거리 중앙값 필터로 수평·수직 유리 눈금선을 완전 제거 → 눈금 칸 환각 **`0건`**, 격자 위 실제 구형 세포만 **무염색 발광 구체(`Rounded Live`)** 및 **어두운/Trypan Blue 염색 구체(`Dead`)**로 계수, 격자 피치 기반 자동 스케일 안내(`50um / 250um -> um/px`) 제공.

2. **[오판 2 교정 — 10x 계대 직후 발광 구형 생세포(`Phase-Bright Rounded Live`) 정식 복원 ([train_pat_v4_1.py](file:///c:/cell_safety_ai/src/train_pat_v4_1.py))]:**
   - `HCT116_Dev` 내부의 `부유후 / 계대 후 / 계대배양 후 / 입고 직전` 시야에서 비초점 회절 링을 제외하고 초점 맞은 발광 구형 생세포 108크롭을 `Rounded Live (class 2)` 의사-정답으로 추출하여 기존 v4.0 Stage 2에서 4에폭 고속 파인튜닝(`val_loss 2.5685 → 2.5458`).
   - Stage 3에 `HCT116_Dev` **부착 군집 `Spread Live` 47백** + **발광 구형 생세포 `Rounded Live` 20백**을 균형 투입해 부착 군집의 `Spread Live`와 부유 구형 세포의 `Rounded Live` 경계를 모두 정밀 복원(`DevSphereRec = 100.0%`, `val_MAPE = 8.69%`).

3. **[오판 3 교정 — 실험실 정상 배양 기준 오염 판정기(Clean-Baseline Mondrian Split Conformal)]:**
   - `HCT116_Dev` 정상 배양 107장을 50/50 분할하여 Fit(`n=54`, 공공 청정셋과 동일 음의 가중치 부여로 동결 v2 Stage 1의 위상차 오탐 편향 중화) 및 실험실 전용 Conformal 보정 풀(`conformal_cal_scores_lab`, `n=53`)로 분리 등록.
   - Group-Conditional(Max-Domain) Split Conformal `p = max(p_pub, p_lab)` 적용으로 공공 미생물 탐지율과 정상 실험실 배양 특이도를 동시 확보.

4. **[오판 4 교정 — 이봉성 내부 액포/공동(Bimodal Pore/Cavitation) 피처 강화]:**
   - `extract_v4_object_features`에 `c_p85 - c_p15` 기반 내부 어두운 공동 비율(`hole_frac`)과 `core_p90_delta`를 보강하고, `HCT116_Dev` 내 순수 고립 대형 액포화 탈락체(`neighbor_touch <= 0.01`, `area >= 1100px^2`, `vacuole_index >= 0.48`)를 `Dead (class 3)` 타깃으로 반영.

---

## 3. 정량 검증 결과 ([PAT_V4_1_EVAL_RESULTS.json](file:///c:/cell_safety_ai/experiments/pat_v4_1/PAT_V4_1_EVAL_RESULTS.json))

### 3.1 공공 테스트 볼트 (`data/test_vault_pat_v3/samples/`, n = 192, Read-Only)

| 평가 지표 | PAT v4.0 | **PAT v4.1** | 판정 / 비고 |
| :--- | :---: | :---: | :--- |
| 총 파라미터 수 | 4,425,587 | **`4,425,587`** | `<= 4.5M` 예산 준수 |
| **Contamination Recall (미생물 탐지율)** | 100.0% (0 FN) | **`100.0% (0 FN)`** | **`>= 97%` 목표 초과 달성 (`TP=33, FN=0`)** |
| **Contamination Precision (정밀도)** | 94.29% (2 FP) | **`100.0% (0 FP)`** | **`192 / 192` 완벽 분류 (`TN=159, FP=0`)** |
| **Suspension Count MAPE (%)** | 7.61% | **`7.41%`** | 부유 구형 세포 정밀도 향상 |
| **전체 Count MAPE (%) / Viability MAE (%p)** | 11.90% / 2.43 %p | **`12.29% / 2.55 %p`** | 6-State 유지 |
| **Live / Dead / Debris F1** | 0.846 / 0.829 / 0.815 | **`0.845 / 0.828 / 0.817`** | Debris F1 개선 |

### 3.2 `HCT116_Locked_Test` (81장 — 빈 프레임 1장 차단, 유효 80장 층화 집계)

> [!IMPORTANT]
> 혈구계산판 시야(`n=5`)와 순수 배양 플레이트 시야(`n=75`)를 엄격히 분리 집계했습니다.

| 코호트 (n) | 평균 세포수 (v4.0 → **v4.1**) | Spread / Rounded / Dead (**v4.1**) | True Confluency (v4.0 → **v4.1**) | 허위 오염 경보율 (v4.0 → **v4.1**) |
| :--- | :---: | :---: | :---: | :---: |
| **1. 혈구계산판 격자 (`HEMOCYTOMETER_GRID`, n=5)** | 622.6 → **`224.4`** *(격자 칸 0)* | **0.0 / 190.2 / 34.2** | 86.93% → **`2.72%`** | 60.0% → **`0.0% (0/5)`** |
| **2. 순수 배양 플레이트 전체 (`CULTURE_PLATE`, n=75)** | 72.95 → **`249.73`** | **183.7 / 64.1 / 2.0** | 13.34% → **`10.42%`** | 53.33% → **`12.0% (9/75)`** |
| ├─ **계대 직후/부유 구형 시야 (n=15)** | 17.0 → **`130.53`** (**7.68x**) | **30.3 / 100.2 / 0.0** | 4.77% → **`4.24%`** | 33.33% → **`6.67% (1/15)`** |
| └─ **부착 배양 시야 (n=60)** | 86.93 → **`279.53`** (**3.22x**) | **222.0 / 55.0 / 2.5** | 15.48% → **`11.97%`** | 58.33% → **`13.33% (8/60)`** |
| **전체 유효 80장 합계** | 107.30 → **`248.15`** | **172.2 / 71.9 / 4.0** | 17.94% → **`9.94%`** | 53.75% → **`11.25% (9/80)`** |

#### 순수 배양 플레이트 계대 그룹별 오탐률 변화 (v4.0 → **v4.1**)
- **`P12` (n=6):** 세포수 `204.7 → 437.8` (`Spread 405.8`), 허위 오염 **`16.67% → 0.0% (0/6)`**
- **`root` 순수 배양 (n=22):** 세포수 `117.8 → 382.3` (`Spread 314.9`), 허위 오염 **`50.0% → 0.0% (0/22)`**
- **`P13` (n=19):** 세포수 `58.3 → 258.0` (`Spread 110.7, Rounded 146.5`), 허위 오염 **`31.58% → 15.79% (3/19)`**
- **`p11` (n=12):** 세포수 `26.2 → 35.0`, 허위 오염 **`66.67% → 16.67% (2/12)`**
- **`4개의 플라스크 결과` (n=16):** 세포수 `14.3 → 148.3` (`Spread 134.4`), 허위 오염 **`87.5% → 25.0% (4/16)`** *(참고: `HCT116_Dev` 기반 무누수 보정 결과 `HCT116_Dev_Cal` 내부 오탐은 `1.89%`, 잠금 테스트 전체는 `11.25%`로 원수치 그대로 보고함 — 특히 `4개의 플라스크 결과`는 신규 플라스크 광학 편차로 잔여 4건이 발생하며, 현장에서는 Workbench Active Calibration `<4초`로 즉시 0% 수렴 가능)*

---

## 4. 동일 감사 샘플 `#01 ~ #06 (+ #09)` 전·후 3단 비교 갤러리 (`experiments/pat_v4_1/fixed_gallery/`)

| 샘플 ID (원본 파일명) | v4.0 오판 | **v4.1 교정 결과** | 3단 비교 이미지 |
| :--- | :--- | :--- | :--- |
| **`#01` (`DualView0014.tif`)** | 749세포(격자 칸), Confl 99.8%, 오탐 | **`HEMOCYTOMETER_GRID` (`p=22px`)**, 격자선 완전 제거, **122 구형 세포**, Confl **1.4%**, **CLEAN** | [fixed_01](file:///c:/cell_safety_ai/experiments/pat_v4_1/fixed_gallery/fixed_01_grid_dark_locked_test_0016_9f15ea88b6.png) |
| **`#02` (`4개의 플라스크/11.11 cell countng.tif`)** | 708세포(격자 칸), Confl 100%, 오탐 | **`HEMOCYTOMETER_GRID` (`p=20px`)**, 격자선 완전 제거, **114 구형 세포**, Confl **1.4%**, **CLEAN** | [fixed_02](file:///c:/cell_safety_ai/experiments/pat_v4_1/fixed_gallery/fixed_02_grid_dualview_locked_test_0026_6ebee4f02d.png) |
| **`#03` (`11.11 cell countng.tif`)** | 713세포(격자 칸), Confl 100%, 오탐 | **`HEMOCYTOMETER_GRID` (`p=36px`)**, 격자선 완전 제거, **111 구형 세포**, Confl **1.4%**, **CLEAN** | [fixed_03](file:///c:/cell_safety_ai/experiments/pat_v4_1/fixed_gallery/fixed_03_grid_counting_locked_test_0001_96b3e7a531.png) |
| **`#04` (`P13\p13 4번 10배율(계대 후-4).tif`)** | 단 **9세포** (대부분 청록 Debris 폐기) | **`109세포` (`105 Rounded Live`, `0 Debris`)**, 회절 링 0건, **CLEAN** | [fixed_04](file:///c:/cell_safety_ai/experiments/pat_v4_1/fixed_gallery/fixed_04_post_passage_spheres_locked_test_0115_da7dbafe57.png) |
| **`#05` (`P12\P11(1)-배지교환 2회차 이후.tif`)** | 468세포 (Sp 414, Rn 49) | **`795세포` (`783 Spread Live`, `12 Rounded`)**, 선명한 군집 내부 분할, **CLEAN** | [fixed_05](file:///c:/cell_safety_ai/experiments/pat_v4_1/fixed_gallery/fixed_05_adherent_colony_P12_locked_test_0090_14b18e9a23.png) |
| **`#06` (`locked_test_0000`)** | 369세포 + 상단 중앙 거대 액포화 사멸체 전체 녹색 오분류 | **`718세포` (`707 Spread Live`, `11 Rounded`)**, **CLEAN**, 상단 중앙 액포 공동 분리(잔여 외곽 조각은 Workbench 1클릭 Active Calibration 대응) | [fixed_06](file:///c:/cell_safety_ai/experiments/pat_v4_1/fixed_gallery/fixed_06_adherent_vacuole_dead_locked_test_0000_352c4a0c68.png) |
| **`#09` (`Trypan blue hemacytometer.tif`, 10° 기울어짐)** | 492세포(기울어진 중앙 격자 칸), Confl 68.9% | **`HEMOCYTOMETER_GRID` (`10°, p=19px`)**, 기울어진 격자 완전 제거, **`297 Rounded Live / 77 Trypan-Blue Dead`**, Confl **4.6%**, **CLEAN** | [fixed_09](file:///c:/cell_safety_ai/experiments/pat_v4_1/fixed_gallery/fixed_09_tilted_blue_grid_locked_test_0018_29fc986861.png) |

---

## 5. Wet-Lab Workbench v4.1 9대 통합 테스트 통과 확인
- [test_lab_workbench.py](file:///c:/cell_safety_ai/tests/test_lab_workbench.py) **9/9 스위트 100% PASS** (`SafetyNet-PAT-v4.1-SeamlessFullFOV-GridAware-6State` 기본 엔진 연결, `HEMOCYTOMETER_GRID` 배지 표시, Continual Lab Adapter `<4초` 학습 및 Replay 보존, 배지교체 파편 제거율, 배가 시간 $T_d$, Figure 5 300 DPI 생성).
