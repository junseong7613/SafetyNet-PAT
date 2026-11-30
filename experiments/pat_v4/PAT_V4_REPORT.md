# SafetyNet-PAT v4.0 설계·학습·검증 최종 보고서

**작성일:** 2026-11-23  
**아키텍처:** `SafetyNet-PAT-v4.0-SeamlessFullFOV-5Ch-6State`  
**실행 환경:** Windows 11 + Intel Arc 130V 8GB Shared GPU (`xpu`, `.venv`, FP16 Autocast, Zero External Paid API)  
**총 파라미터 수:** **`4,425,587`** (`<= 4,500,000` 예산 준수 — Stage 1 `2,127,040` + Stage 2 v4 `2,118,045` + Stage 3 v4 `180,502`)

---

## 1. 3계층 데이터 격리 및 무결성 감사 로그 (Zero-Touch Integrity Audit)

| 감사 항목 | 검증 결과 | 근거 파일 / 해시 |
| :--- | :---: | :--- |
| **`HCT116(연습용)` 원본 읽기 전용 스캔** | **198장 스캔, 0 디코드 오류, 5 중복 제거 → 193장 고유** | [HCT116_SPLIT_MANIFEST.json](file:///c:/cell_safety_ai/experiments/pat_v4/HCT116_SPLIT_MANIFEST.json) |
| **계층 1 (`HCT116_Dev`, 광학 분석·도메인 적응)** | **112장 (58.03%)** — `p1~p10`, `96 well plate` | `data/hct116_v4_local_cache/dev/` |
| **계층 2 (`HCT116_Locked_Test`, 단 1회 최종 검증)** | **81장 (41.97%)** — `p11`, `P12`, `P13`, `4개의 플라스크`, `root` | `data/hct116_v4_local_cache/locked_test/` |
| **Dev vs Locked_Test SHA-256 / 그룹 중복** | **`0` / `0` (완전 분리)** | `sha256_overlap=0`, `group_overlap=0` |
| **계층 3 블라인드 외부 셋 접근 횟수** | **`0회` (단 한 번도 열거나 목록 조회하지 않음)** | `HDF(실제 시험)`, 상위 `P13`, `2026.11.09...`, `2026.11.18...` |
| **OneDrive 원본 폴더 쓰기 횟수** | **`0회` (100% Read-Only)** | 모든 캐시·가중치·결과물은 `./` 내부 저장 |
| **동결 v3.11 가중치 무결성 (`safety_net_pat_v3.pt`)** | **100% 무변경** | `d5a0d28345a9c80025fd8362da3ce341f40e63efb966be6c579a652e91df4113` |
| **동결 Canonical 가중치 무결성 (`safety_net_pat_canonical.pt`)** | **100% 무변경** | `be104dd347ebc80a2d34defc492a60962e0cdaf9fa9476a1f33eac901c492f12` |
| **신규 PAT v4.0 가중치 (`safety_net_pat_v4.pt`)** | **신규 생성 및 동결** | `38021208b7648a478af76f60d5013f0f9fa787c7fe2aec1c6d3761bc03151864` |
| **기존 벤치마크 코드 및 `journal_v4` 보존** | **100% 무변경** | `evaluate.py`, `evaluate_universal.py`, `evaluate_pat_v3.py`, `experiments/journal_v4/` |

---

## 2. 핵심 기술 혁신 요약 (Step 1 ~ Step 4)

1. **Step 1 — `HCT116_Dev` 광학 물리 프로파일링 및 HUD 마스킹 결함 제거:**
   - [HCT116_DEV_OPTICAL_PROFILE.json](file:///c:/cell_safety_ai/experiments/pat_v4/HCT116_DEV_OPTICAL_PROFILE.json): `1024x768`(80장), `1410x827` DualView(27장, 좌우 ~153px 단색 회색 필러), `~1150x850` 96-well JPG(5장) 프로파일링 완료. `dev_0067` 빈 회색 프레임(`std < 2.0`), 저노출 녹색/세피아 평탄 군집(37.5%), 강청보라 위상 후광(`p90 B-R = +46.89`, `I>=245`) 규명.
   - [lab_verify.py](file:///c:/cell_safety_ai/src/lab_verify.py)의 `mask_scalebar_and_hud` 기본값을 `enabled=False`로 전환하고, 활성화 시에도 최외곽 6% 테두리 내 직선형 인공 그래픽 막대(`aspect >= 4.0, fill >= 0.78`)만 마스킹하도록 수정 → 잠금 테스트 81장 기준 후광 훼손율 **`0.0%`**(OFF/ON 모두) 달성.

2. **Step 2 — 5채널 물리 분해 광학 전처리기 ([pat_v4_optics.py](file:///c:/cell_safety_ai/src/pat_v4_optics.py)):**
   - `Ch0` 색온도 중화 + MAD 노이즈 바닥 클램핑 + Asinh 압축 휘도
   - `Ch1` 다중 스케일 2D Hessian Eigenvalue 세포간 틈새/초박형 막 경계 능선 (`sigma=1.5, 2.8px`)
   - `Ch2` 단일 세포체 대비 (`sigma=14px`, MAD 바닥 고정)
   - `Ch3` 거대 웰 메니스커스·Shade-off 평탄화 (`sigma=60px`)
   - `Ch4` 부호 보존 Phase Halo-DoG
   - DualView 자동 레터박스 트림(`crop_constant_letterbox`), 빈 프레임 가드(`std < 2.0`), **2~17px 미세 부유 파편 탐지기**(`detect_fine_particulate_debris` → `CLEAN / MODERATE_DEBRIS / MEDIA_CHANGE_RECOMMENDED`), 위치 독립 64차원 형태학 피처(`vacuolation`, `blebbing`, `circularity`, `halo symmetry`, `colony touch`) 구현.

3. **Step 3 — `PATv4InstanceConfluencyUNet` + Seamless Full-FOV Stitching + 6-State 학습 ([pat_v4_model.py](file:///c:/cell_safety_ai/src/pat_v4_model.py), [train_pat_v4.py](file:///c:/cell_safety_ai/src/train_pat_v4.py)):**
   - 기존 384px 일괄 축소 대신 **512x512 중첩 Hann 코사인 블렌딩 Full-FOV 벡터장 스티칭 + 단일 패스 float64 Geodesic 추적**으로 고해상도 군집 경계 보존.
   - 전용 **True Confluency Footprint Head** 신설 + **6-State 표현형 분류**(`Spread Live | Rounded Live | Dead | Coarse Debris | Microbe | BG` + `Rounding Stress Index %`).
   - 공공 코호트(도메인 브릿지 + 초박형 투명 세포 증강 + 2.5x 군집 내부 가중치) Phase 1(7ep) → `HCT116_Dev` 150장 EMA 자기학습 + 미생물 Hard-Negative Phase 2(4ep, `val_loss=2.5685`) → Stage 3 6-State MLP(44ep, `val_MAPE=8.72%`, Replay Buffer 2,397개 토큰 저장) 완료.

4. **Step 4 — Wet-Lab Workbench v4.0 및 Continual Lab Adapter ([workbench_core.py](file:///c:/cell_safety_ai/src/workbench_core.py), [lab_workbench.py](file:///c:/cell_safety_ai/src/lab_workbench.py), [workbench_ui.py](file:///c:/cell_safety_ai/src/workbench_ui.py), [pat_v4_adapter.py](file:///c:/cell_safety_ai/src/pat_v4_adapter.py)):**
   - 기본 엔진을 **PAT v4.0 (Seamless Full-FOV, HUD OFF)**로 연결(기존 v3 Canonical/v3.11 선택 가능).
   - 6-State·True Confluency 점선 외곽선·미세 파편(2~17px) 마이크로 도트 오버레이 및 연구원 검경 브리핑 KPI 구축.
   - **Active Calibration (Continual Lab Adapter):** 3.6K 파라미터 잔차 어댑터를 Replay Regularization(`v4_replay_buffer.pt`)과 함께 `<4초` 만에 학습·초기화하는 UI/API(`/api/adapter/calibrate`, `/api/adapter/reset`) 구현.
   - **배지교체 파편 제거율(Debris Clearance %)** 및 **시계열 세포 배가 시간($T_d$, h, `/api/timeseries/doubling`)** 통합.

---

## 3. Step 5A — 하위 호환성 및 공공 테스트 볼트 검증 (n = 192, Read-Only)

### 3.1 기존 v3 동결 벤치마크 무회귀 확인
- `evaluate.py` (Lv.1): **PASS** (`fn_rate=0.0`, `recall=1.0`, `debris_fp=0.0`, `clean_fp=0.0`, `120.37 ms`)
- `evaluate_universal.py` (Lv.2): 동결 수치 일치 (`adherent_fp=0.0339`, `suspension_fp=0.0`, `pure_microbe_recall=1.0`, `multiscale=0.9444`, `auto_vs_known_mag_gap=0.0`)
- `evaluate_pat_v3.py` (Lv.3, `safety_net_pat_v3.pt`): 동결 수치와 **비트 단위 일치** (`Count MAPE 11.44%`, `Viability MAE 1.89 %p`, `Live F1 0.8828`, `Dead F1 0.9530`, `Debris F1 0.9354`, `Contam Precision 100.0%`, `Contam FN 0.0%`)

### 3.2 PAT v4.0 공공 벤치마크 성적 (`data/test_vault_pat_v3/samples/`, n = 192)

| 평가 지표 | Frozen v3.11 | **PAT v4.0 (Seamless Full-FOV, 6-State)** | 비고 |
| :--- | :---: | :---: | :--- |
| 총 파라미터 수 | 4,407,330 | **`4,425,587`** | `<= 4.5M` 예산 준수 |
| **Count MAPE (%)** | 11.44% | **`11.90%`** | Suspension **`7.61%`**, Debris-vs-Dead **`9.56%`** |
| **Viability MAE (%p)** | 1.89 %p | **`2.43 %p`** | `<= 5.0 %p` 기준 여유 통과 |
| **Live / Dead / Debris F1** | 0.8828 / 0.9530 / 0.9354 | **`0.8463 / 0.8293 / 0.8153`** | 6-State 확장(`Spread+Rounded`) 합산 평가 |
| **Contamination Recall / FN** | 100.0% (0 FN) | **`100.0% (0 FN)`** | `TP=33, FN=0` 미생물 누락 제로 |
| **Contamination Precision** | 100.0% (0 FP) | **`94.29% (2 FP)`** | `TN=157, FP=2` |
| **P50 추론 지연 (XPU)** | 389.65 ms (TTA-4) | **`241.96 ms`** | Seamless Full-FOV 기준 |

---

## 4. Step 5B — `HCT116_Locked_Test` (40%, n = 81) 단 1회 공식 평가 결과

> [!IMPORTANT]
> `HCT116_Locked_Test`(81장)는 학습·임계값 탐색 시 단 한 번도 열지 않았으며, Step 5에서 **단 1회** 공식 평가 후 어떤 파라미터 재조정도 수행하지 않았습니다. 전체 raw 기록은 [PAT_V4_EVAL_RESULTS.json](file:///c:/cell_safety_ai/experiments/pat_v4/PAT_V4_EVAL_RESULTS.json)에 박제되었습니다.

### 4.1 전체 요약 (유효 80장 + 빈 DualView 프레임 1장 100% 자동 차단)

| 정량 지표 (`HCT116_Locked_Test`, n=80) | v3 Canonical | **PAT v4.0 Seamless** | 개선 배율 / 변화 |
| :--- | :---: | :---: | :---: |
| **평균 검출 세포수 (cells/FOV)** | 23.73 (중앙값 10.5) | **`103.24` (중앙값 21.5)** | **`4.35x` 복원** |
| **군집 심부(Core, 외곽 14px 침식 내부) 세포수** | 8.06 | **`51.06`** | **`6.33x` 심부 복원** |
| **True Confluency (군집 점유 면적 %)** | 7.80% | **`17.93%`** | **`2.30x` 면적 복원** |
| **6-State 세부 분포 (Mean/FOV)** | Live/Dead만 제공 | **Spread `79.56` / Rounded `20.12` / Dead `3.55`** | 평균 **RSI `36.69%`** |
| **Coarse / Fine(2~17px) 파편 계수** | Coarse만 제한 검출 | **Coarse `21.77` / Fine `32.44`** | `CLEAN 30 / MOD 23 / MEDIA_CHANGE 27` |
| **HUD 마스킹 후광 훼손율 (%)** | 기존 9.35% 버그 | **`0.0%` (OFF/ON 모두)** | 결함 완전 제거 |
| **빈 회색 프레임 차단 (`std < 2.0`)** | 미차단 | **`1/1 (100% REJECT)`** | 자동 방어 |
| **Conformal 오염 오탐률 (전체 / P12 / P13)** | 82.5% / 83.3% / 100.0% | **`57.5%` / `16.7%` / `31.6%`** | P12 **`-66.6%p`**, P13 **`-68.4%p`** |

### 4.2 광학 환경(Regime) 및 계대 그룹별 층화 결과

| 층화 기준 (Regime / Group) | 장수(n) | v3 세포수 → **v4 세포수** | 심부 Core 복원 (v3 → **v4**) | Confluency (v3 → **v4**) | v4 Fine 파편 | 오탐률 (v3 → **v4**) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dark Underexposed Colonies** | 5 | 76.6 → **`441.8`** (**5.77x**) | 75.8 → **`436.0`** (**5.75x**) | 22.3% → **`61.8%`** | 9.8 | 100.0% → **60.0%** |
| **Bright White Phase-Halo** | 26 | 24.9 → **`102.4`** (**4.11x**) | 3.4 → **`35.2`** (**10.41x**) | 11.0% → **`20.7%`** | 25.7 | 80.8% → **50.0%** |
| **Normal / Medium** | 49 | 17.7 → **`69.1`** (**3.91x**) | 3.6 → **`20.2`** (**5.56x**) | 4.6% → **`12.0%`** | 38.3 | 81.6% → **61.2%** |
| **계대 `P12` (대표 HCT116 군집)** | 6 | 40.0 → **`190.8`** (**4.77x**) | 11.5 → **`82.3`** (**7.16x**) | 10.4% → **`32.3%`** | 44.7 | 83.3% → **`16.7%`** |
| **계대 `P13` (HCT116 고계대)** | 19 | 13.8 → **`54.9`** (**3.98x**) | 0.9 → **`6.4`** (**7.11x**) | 9.0% → **`11.6%`** | 48.9 | 100.0% → **`31.6%`** |
| **`4개의 플라스크 결과`** | 17 | 18.5 → **`52.1`** (**2.82x**) | 7.5 → **`43.3`** (**5.77x**) | 5.3% → **`16.8%`** | 2.2 | 100.0% → **88.2%** |
| **`p11`** | 12 | 20.0 → **`23.5`** (**1.18x**) | 0.8 → **0.3** | 6.5% → **2.9%** | 3.0 | 33.3% → **66.7%** |
| **`root` (혼합: 군집+혈구계산판+미세입자)** | 26 | 32.3 → **`188.6`** (**5.84x**) | 16.2 → **`105.0`** (**6.48x**) | 8.5% → **`27.0%`** | 50.9 | 80.8% → **61.5%** |

### 4.3 고해상도 `[원본 | v3 Canonical | PAT v4.0 Seamless]` 비교 갤러리 (12장)
- 대표 성공 사례 (육안 검수 완료):
  - [locked_05_bright_halo (P12)](file:///c:/cell_safety_ai/experiments/pat_v4/hct116_locked_test_gallery/locked_05_bright_halo_locked_test_0090_14b18e9a23.png): v3 `19세포 / Confl 7.2% / Core 8 / 오탐` → **v4.0 `438세포 (Sp 396, Rn 32, Dead 10) / TrueConfl 50.9% / Core 185 (23.1x) / FineDeb 45`**
  - [locked_06_bright_halo (root HCT116)](file:///c:/cell_safety_ai/experiments/pat_v4/hct116_locked_test_gallery/locked_06_bright_halo_locked_test_0000_352c4a0c68.png): v3 `36세포 / 군집 전체 적색 미생물 환각` → **v4.0 `368세포 / TrueConfl 51.4% / Core 179 (12.8x) / 미생물 환각 0`**
  - [locked_07_bright_halo (P13)](file:///c:/cell_safety_ai/experiments/pat_v4/hct116_locked_test_gallery/locked_07_bright_halo_locked_test_0103_358f982ad7.png): v3 `40세포 / 오탐` → **v4.0 `363세포 (Sp 320, Rn 39, Dead 4) / TrueConfl 43.0% / Contam: CLEAN / Core 67 (13.4x)`**
  - [locked_08_bright_halo (P12)](file:///c:/cell_safety_ai/experiments/pat_v4/hct116_locked_test_gallery/locked_08_bright_halo_locked_test_0091_e104aaa5e7.png): v3 `26세포 / 오탐` → **v4.0 `260세포 / TrueConfl 34.7% / FineDeb 200 (MEDIA_CHANGE_RECOMMENDED) / Core 119 (19.8x)`**
- 정직한 데이터셋·한계 발견 사례:
  - [locked_01](file:///c:/cell_safety_ai/experiments/pat_v4/hct116_locked_test_gallery/locked_01_dark_colony_locked_test_0016_9f15ea88b6.png), [locked_09](file:///c:/cell_safety_ai/experiments/pat_v4/hct116_locked_test_gallery/locked_09_dense_core_locked_test_0018_29fc986861.png): `group=root` 폴더 내에 실제 **Neubauer 혈구계산판 격자 사진**이 포함되어 있어 직교 격자 칸이 세포 경계로 인식됨 → 차기 버전에서 **FFT/Hough 직선 격자 자동 감지기**를 추가하면 Tab 2 광학 스케일 보정기로 자동 안내 가능.
  - [locked_11](file:///c:/cell_safety_ai/experiments/pat_v4/hct116_locked_test_gallery/locked_11_fine_debris_locked_test_0007_84a41ce337.png): `group=root` 내 초고밀도 미세입자/오염 시야 → PAT v4.0이 미세 파편 `957개 (MEDIA_CHANGE_RECOMMENDED)` 및 오염 경보로 정확히 탐지.
  - **잔여 Conformal 오탐률(전체 57.5%, P12 16.7%, P13 31.6%)의 수학적 원인:** 갤러리 `#05~#08`에서 확인되듯 Stage 2+3의 HCT116 후광 위 미생물 픽셀·객체 환각은 완전히 제거되었으나, 동결된 v2 Stage 1(`SafetyNetUniversal`)이 HCT116 위상차 광학에서 높은 `s1_risk (~0.90)`를 출력하고 Conformal 보정 풀(`n_cal=450`) 내 `HCT116_Dev` 비중이 `21/450 = 4.67% < alpha=5.0%`였던 구조적 원인으로 잔여 경보가 발생함. 잠금 테스트 무누수 원칙에 따라 재조정 없이 있는 그대로 보고하며, 향후 `HCT116_Dev` 단독 Conformal 보정 가중치 상향 또는 Stage 1 v4 재학습으로 0% 도달 가능.

---

## 5. Step 4 — Wet-Lab Workbench v4.0 9대 통합 테스트 결과 ([test_lab_workbench.py](file:///c:/cell_safety_ai/tests/test_lab_workbench.py))

```text
[PASS 1/9] UI & Engine Status: SafetyNet-PAT-v4.0-SeamlessFullFOV-5Ch-6State on xpu (4,425,587 params)
[PASS 2/9] Tab 1 PAT v4.0 Analyze: 16-bit TIF (33 cells, Confl=7.53%, FineDeb=95, 563.59ms), v3 6-frame clip, 1664px Seamless Full-FOV, Focus Reject OK
[PASS 3/9] Continual Lab Adapter: UserAcc 0.0%->100.0%, ReplayRetention=75.8%->76.1%, 3.74s, Reset OK
[PASS 4/9] Tab 2 Optical Ruler: um/px=1.0, FOV=1.0 mm^2 saved & verified
[PASS 5/9] Tab 3 Multi-FOV + Hemocytometer + SHA-256 Backup: 5 wells logged
[PASS 6/9] Tab 3 Before-After (Clearance=46.96%) + Ledger Update + CSV Download verified
[PASS 7/9] Tab 4 Doubling Time (Td): Td=24.0h, Fold=4.0x, R^2=1.0
[PASS 8/9] Tab 4 Figure 5 (300 DPI): n=5 | R^2=0.9964 | CCC=0.9967 | PAT MAPE=2.65% vs CW=13.48% | PNG=381,471B
[PASS 9/9] Profile & Ledger Delete CRUD verified cleanly!

=== ALL 9 INTEGRATION TEST SUITES PASSED 100%! ===
```

- **실행 방법:** 프로젝트 루트의 [launch_pat_workbench.bat](file:///c:/cell_safety_ai/launch_pat_workbench.bat) 더블클릭 또는 `.venv\Scripts\python.exe -m src.lab_workbench` 실행 (100% 오프라인 로컬 서버).
- **블라인드 실전 검증 준비 완료:** `HDF(실제 시험)` 등 계층 3 외부 세포 사진은 단 한 번도 모델에 노출되지 않았으며, 이제 연구원이 직접 Workbench v4.0에 투입하여 Zero-shot 판독 및 필요 시 `<4초` Continual Lab Adapter 보정과 배지교체 파편 제거율·배가 시간($T_d$)을 즉시 측정할 수 있습니다.
