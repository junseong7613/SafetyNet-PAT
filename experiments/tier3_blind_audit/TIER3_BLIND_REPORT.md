# 계층 3 블라인드 외부 실전 데이터셋 최초 Zero-Shot 실증 감사 보고서 (SafetyNet-PAT v4.2)

- **감사 일시:** 2026-11-24
- **평가 엔진 (100% 동결):** `SafetyNet-PAT-v4.2-SeamlessFullFOV-AdaptiveGrid-6State` (`xpu`, Intel Arc 130V)
- **활성 가중치:** [`src/weights/safety_net_pat_v4.pt`](file:///c:/cell_safety_ai/src/weights/safety_net_pat_v4.pt) (`4,425,587` params ≤ 4.5M, `SHA-256: 546eb490f684dfb8cb69bb2eeefc59f2cdb69945de166beb22f95c9d95205ef9`)
- **평가 프로토콜:** **100% Frozen Zero-Shot Evaluation** — 기존 가중치, 임계값, 전처리, 후처리 코드 단 1줄도 수정·튜닝하지 않고 원본 그대로 투입
- **원본 데이터 경로 (100% READ-ONLY):** `<USER_HOME>\OneDrive\바탕 화면\세포 사진` (OneDrive 쓰기 횟수 `0회`, `HCT116(연습용)` 완전 제외)
- **산출물 매니페스트 및 원시 결과:**
  - SHA-256 매니페스트: [`TIER3_MANIFEST.json`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/TIER3_MANIFEST.json)
  - 전 샘플 정량 결과 JSON: [`TIER3_RESULTS.json`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/TIER3_RESULTS.json)
  - 감사 실행 스크립트: [`audit_tier3_blind.py`](file:///c:/cell_safety_ai/src/audit_tier3_blind.py)

---

## 1. 데이터 자산 인벤토리 및 SHA-256 무결성 교차 검증

총 **18개 파일(전원 고유 SHA-256, 다중 페이지 TIF 0건, 해상도 `1024×768` 12장 + DualView 레터박스 `1410×827` 6장)**을 한글 경로 안전 바이너리 로더(READ-ONLY)로 적재했습니다.

| 코호트 | 하위 경로 | 파일 수 | `HCT116_Dev`(학습셋) SHA-256 겹침 | `HCT116_Locked_Test` SHA-256 겹침 | 비고 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`HDF_REAL_TRIAL`** | `HDF(실제 시험)\P0, P1, P2` | 12 | **0** | **0** | 100% 최초 미관측 이종 세포주(인간 진피 섬유아세포, HDF) |
| **`HDF_MEDIA_CHANGE_BEFORE`** | 루트 `2026.11.18 HDF P0 배지교체 전.tif` | 1 | **0** | **0** | 100% 최초 미관측 HDF P0 고밀도 단층(배지교체 전) |
| **`HDF_MEDIA_CHANGE_AFTER`** | 루트 `2026.11.18 HDF P0 배지교체 .tif` | 1 | **0** | **0** | 100% 최초 미관측 HDF P0 고밀도 단층(배지교체 후) |
| **`ROOT_P6_FROM_YU`** | 루트 `2026.11.09(월14시 44분) p6 from 유.tif` | 1 | **0** | **0** | 100% 최초 미관측 저밀도 고노이즈 부유 시야 |
| **`SIBLING_P13`** | 상위 `P13\DualView*.tif` | 3 | **0** | **3** | 포렌식 확인: `HCT116(연습용)\P13\DualView*.tif`(`locked_test` 소속)과 동일 파일(학습셋 노출 0건) |
| **합계** | **계층 3 블라인드 전체** | **18** | **0 / 18 (0.0%)** | **3 / 18** | **학습 데이터 누수 0건(100% 엄격 Zero-Shot 검증 완료)** |

> **포렌식 중복 발견 기록:** 상위 `P13\DualView.tif`, `DualView0001.tif`, `DualView0002.tif`(`T3_016`~`T3_018`)는 `HCT116(연습용)\P13`의 `locked_test` 파일들과 SHA-256이 일치했으나, `HCT116_Dev` 학습셋과의 겹침은 **0건**이므로 모델 학습에 전혀 사용되지 않은 엄격한 미학습 검증 표본입니다. 또한 `HDF(실제 시험)\P1\DualView.tif`(`T3_008`)는 `T3_004`(TE 처리 후)의 DualView 레터박스 캡처본, `P2\DualView.tif`/`DualView0001.tif`(`T3_011`/`T3_012`)는 `T3_009`/`T3_010`의 DualView 캡처본임이 시각 검수에서 확인되었습니다.

---

## 2. 전 샘플 정량 판독 결과표 (100% Frozen PAT v4.2 Zero-Shot)

| ID | 코호트 | 파일명(상대 경로) | 라우팅 모드 (FFT) | 해상도(크롭 후) | FocusVar | 총 세포수 (Sp / Rn / D) | Viab % | Confl % | Coarse / Fine Deb (배지 상태) | Conformal (p) | Spread 중위 종횡비 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T3_001` | HDF | `HDF\P0\HDF, p0(24h 이후 부착), 11.17(화).tif` | `CULTURE_PLATE` (1.22) | 1024×768 | 121.2 | **117** (89 / 21 / 7) | 94.0 | 19.45 | 5 / 18 (`MODERATE_DEBRIS`) | CLEAN (1.000) | 2.43 |
| `T3_002` | HDF | `HDF\P0\HDF, p0(thawing), 11.16(월), [20230920-#5, KIM].tif` | `CULTURE_PLATE` (1.13) | 1024×768 | 44.6 | **11** (2 / 9 / 0) | 100.0 | 0.38 | 0 / 1 (`CLEAN`) | CLEAN (1.000) | 25.50 |
| `T3_003` | HDF | `HDF\P0\HDF, p0(배지교환 이후), 11.17(화).tif` | `CULTURE_PLATE` (1.12) | 1024×768 | 65.6 | **78** (65 / 8 / 5) | 93.6 | 16.42 | 0 / 0 (`CLEAN`) | CLEAN (1.000) | 2.68 |
| `T3_004` | HDF | `HDF\P1\2026.11.20 HDF P1 TE넣고 20%미만 남.tif` | `CULTURE_PLATE` (1.09) | 1024×768 | 52.2 | **56** (9 / 46 / 1) | 98.2 | 4.22 | 0 / 1 (`CLEAN`) | CLEAN (1.000) | 3.88 |
| `T3_005` | HDF | `HDF\P1\2026.11.20 HDF P1 계대배양 전-10x.tif` | `CULTURE_PLATE` (1.08) | 1024×768 | 1280.4 | **174** (170 / 0 / 4) | 97.7 | 13.69 | 14 / 5 (`CLEAN`) | CLEAN (1.000) | 2.18 |
| `T3_006` | HDF | `HDF\P1\2026.11.20 HDF P1 계대배양 전-PH .tif` | `CULTURE_PLATE` (1.17) | 1024×768 | 185.0 | **798** (798 / 0 / 0) | 100.0 | 100.00 | 0 / 0 (`CLEAN`) | CLEAN (1.000) | 1.47 |
| `T3_007` | HDF | `HDF\P1\2026.11.20 HDF P2-계대배양후(3000).tif` | `CULTURE_PLATE` (1.12) | 1024×768 | 100.6 | **22** (6 / 16 / 0) | 100.0 | 1.37 | 0 / 0 (`CLEAN`) | CLEAN (1.000) | 1.09 |
| `T3_008` | HDF | `HDF\P1\DualView.tif` | `CULTURE_PLATE` (1.09) | 1103×827 | 20.2 | **59** (9 / 49 / 1) | 98.3 | 3.66 | 0 / 1 (`CLEAN`) | CLEAN (1.000) | 2.49 |
| `T3_009` | HDF | `HDF\P2\2026.11.20 HDF P2-계대배양후(3000).tif` | `CULTURE_PLATE` (1.17) | 1024×768 | 105.8 | **20** (5 / 15 / 0) | 100.0 | 1.38 | 0 / 0 (`CLEAN`) | CLEAN (1.000) | 1.04 |
| `T3_010` | HDF | `HDF\P2\2026.11.20 HDF P2-계대배양후(6000).tif` | `CULTURE_PLATE` (1.12) | 1024×768 | 92.5 | **25** (1 / 24 / 0) | 100.0 | 1.17 | 0 / 3 (`CLEAN`) | CLEAN (1.000) | 1.90 |
| `T3_011` | HDF | `HDF\P2\DualView.tif` | `CULTURE_PLATE` (1.17) | 1103×827 | 29.8 | **26** (5 / 21 / 0) | 100.0 | 1.17 | 0 / 0 (`CLEAN`) | CLEAN (1.000) | 1.82 |
| `T3_012` | HDF | `HDF\P2\DualView0001.tif` | `CULTURE_PLATE` (1.12) | 1103×827 | 26.6 | **24** (0 / 24 / 0) | 100.0 | 1.04 | 0 / 3 (`CLEAN`) | CLEAN (1.000) | 0.00 |
| `T3_013` | p6_Yu | `2026.11.09(월14시 44분) p6 from 유.tif` | `CULTURE_PLATE` (1.17) | 1024×768 | 731.6 | **17** (1 / 16 / 0) | 100.0 | 0.51 | 2 / 17 (`CLEAN`) | CLEAN (1.000) | 1.12 |
| `T3_014` | HDF_MC_후 | `2026.11.18 HDF P0 배지교체 .tif` | `CULTURE_PLATE` (1.17) | 1024×768 | 52.4 | **232** (203 / 29 / 0) | 100.0 | 6.36 | 11 / 7 (`CLEAN`) | CLEAN (1.000) | 2.08 |
| `T3_015` | HDF_MC_전 | `2026.11.18 HDF P0 배지교체 전.tif` | `CULTURE_PLATE` (1.23) | 1024×768 | 65.3 | **524** (494 / 29 / 1) | 99.8 | 15.88 | 8 / 1 (`CLEAN`) | CLEAN (1.000) | 2.39 |
| `T3_016` | P13 | `P13\DualView.tif` | `CULTURE_PLATE` (1.17) | 1103×827 | 131.3 | **180** (4 / 171 / 5) | 97.2 | 8.44 | 2 / 7 (`CLEAN`) | **CONTAM** (0.037) | 1.70 |
| `T3_017` | P13 | `P13\DualView0001.tif` | `CULTURE_PLATE` (1.31) | 1103×827 | 58.1 | **124** (1 / 123 / 0) | 100.0 | 5.14 | 0 / 21 (`MODERATE_DEBRIS`) | CLEAN (1.000) | 4.75 |
| `T3_018` | P13 | `P13\DualView0002.tif` | `CULTURE_PLATE` (1.12) | 1103×827 | 54.6 | **289** (1 / 288 / 0) | 100.0 | 8.46 | 0 / 21 (`MODERATE_DEBRIS`) | CLEAN (1.000) | 1.96 |

- **오염 경보 안정성 (Zero-Shot):** 전체 14장 HDF 시야에서 **허위 오염 경보 `0 / 14 (0.0%)`**, 전체 18장 중 단 `1 / 18 (5.56%)` (`T3_016`, 고배율 3D 응집구 내부 과립 텍스처).
- **추론 속도 (XPU P50):** `1335.2 ms` (전 샘플 Seamless Full-FOV 기준).

---

## 3. 3대 핵심 질문에 대한 냉정하고 정직한 실증 분석

### [질문 A] 초박형 투명 섬유아세포(HDF) Zero-Shot 지각력: 강점과 명확한 구조적 한계

#### 1) 입증된 Zero-Shot 강점
- **저밀도 부유·해동·초기 파종 시야에서 탁월한 초점 선별력 (`T3_002`, `T3_007`, `T3_009`, `T3_010`):**
  - 해동 직후(`T3_002`) 및 계대 직후 파종(`T3_007`, `T3_010`) 시야에는 초점면 위에 떠 있는 거대한 **비초점 회절 링(Out-of-Focus Bokeh Rings)**이 10~25개씩 겹쳐 있으나, PAT v4.2는 비초점 링에 대한 **환각 오탐 0건**을 달성하며 초점이 맞은 실제 구형 HDF 세포만 정확히 포착했습니다(`T3_002`: 11개, `T3_007`: 22개, `T3_009`: 20개).
- **중·저밀도 위상차 부착 HDF의 세포체 윤곽 추적 및 오염 무오탐 (`T3_001`, `T3_003`):**
  - 상피세포(HCT116)와 완전히 다른 방추형(spindle, 종횡비 2.4~3.9) HDF를 한 번도 학습하지 않았음에도 `T3_001`(Confl `19.45%`)과 `T3_003`(Confl `16.42%`)에서 주된 방추형 세포체 골격을 일관되게 분리했으며, **14장 HDF 전량에서 Conformal 오염 오경보 0.0%**를 기록했습니다.

#### 2) 냉정하게 적발된 4가지 Zero-Shot 구조적 한계 (필수 개선 대상)
1. **장축 방추형 과분할 (Spindle-Axis Sausage-Link Over-Splitting, 2.0~4.0× 과대 계수):**
   - Stage 2 지오데식 플로우 `(dy, dx)`가 직경 `25~50 px` 상피세포 스케일로 학습되었기 때문에, 길이 `180~350 px`에 달하는 단일 방추형 HDF 세포의 양 끝이 하나의 중심점으로 수렴하지 못하고 **세포 축을 따라 2~5개의 소시지 마디로 절단**됩니다.
   - 실제 육안 확인 결과 `T3_001`(실제 ~35~45개 → 예측 `117`개), `T3_003`(실제 ~28~35개 → 예측 `78`개), 특히 트립신(TE) 처리로 밝게 수축 중인 **`T3_004`**(실제 ~12~15개 → 예측 `56`개, 밝은 수축 축이 구슬처럼 4~8개 `Rounded Live`로 쪼개짐)에서 뚜렷한 과분할이 확인되었습니다.
2. **초박형 저대비 고밀도 HDF 단층의 심각한 전경 탈락 (`T3_005`, `T3_014`, `T3_015`):**
   - `T3_005`(10x 명시야, 실제 Confl ~95%)는 세포막 위상 후광이 거의 없는 초박형 투명 시트여서 Stage 2가 두꺼운 능선 일부만 검출해 **`Confl = 13.69%`**로 **~80%p 과소추정**했습니다.
   - `T3_015`/`T3_014`(2026.11.18 HDF P0, 실제 Confl ~85~95%) 역시 각각 **`15.88%` / `6.36%`**로 반투명 세포질의 대부분을 누락했습니다.
3. **고밀도 위상차(PH) HDF 단층의 보로노이 조약돌 환각 (`T3_006`):**
   - 반대로 고밀도 위상차 HDF 단층(`T3_006`, 실제 Confl ~85~95%)에서는 빈 배지가 사라지자 Stage 2가 프레임 전체(`100.00%`)를 전경으로 잡고, 상피세포 조약돌 귀납 편향(inductive bias) 때문에 긴 섬유아세포 시트를 **`798`개의 다각형 보로노이 셀(`AR_med = 1.47`)로 격자 분할**했습니다(실제 세포 ~120~180개 대비 ~4~6배 과대 계수).
4. **고배율 대형 부유 구체(직경 35~55 px)의 링 분할 및 극세 위족 말단 누락 (`T3_010`, `T3_001`):**
   - `T3_010`(6000 파종)에서는 직경이 큰 환형(halo-ring) 부유 HDF 구체 4개가 테두리를 따라 2~4개로 쪼개져 실제 ~16개가 `25`개로 계수되었고, `T3_001`/`T3_003`에서는 극도로 얇아지는 위족(lamellipodia) 끝자락 15~30 px 구간이 일부 절단되었습니다.

---

### [질문 B] 배지 교체 전·후(Before vs After Media Change) 공정 변화 감지

본 데이터셋에는 **두 쌍의 배지교체 전·후 시야**가 존재하며, 두 쌍이 **극명하게 대비되는 중요한 공학적 교훈**을 보여줍니다.

| 비교 쌍 | 구분 | FocusLapVar | 총 세포수 (Sp / Rn / D) | Confluency % | Coarse Debris | Fine Debris (밀도/MPix) | 배지 청정도 상태 | 육안 진실 대비 해석 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **쌍 1: 루트 `2026.11.18 HDF P0`** | **교체 전 (`T3_015`)** | **65.3** | 524 (494 / 29 / 1) | 15.88% | 8 | 1 (2.6) | `CLEAN` | 실제 ~90% 합류 초박형 단층 (미세 파편 극소) |
| (`00_BEFORE_VS_AFTER...png`) | **교체 후 (`T3_014`)** | **52.4 (-19.8%)** | 232 (203 / 29 / 0) | 6.36% (-9.52%p) | 11 (+3) | 7 (+6, 12.0) | `CLEAN` | **실제 ~85~90% 합류 단층이나 초점·대비 약화로 전경 60% 탈락 (공정 변화가 아닌 광학 도메인 드리프트!)** |
| **쌍 2: `HDF\P0\` `11.17(화)`** | **24h 부착 (`T3_001`)** | 121.2 | 117 (89 / 21 / 7) | 19.45% | **5** | **18** | **`MODERATE_DEBRIS`** | 부유 파편·미부착 구형 세포 혼재 |
| (`01_T3_001` vs `03_T3_003`) | **배지교환 후 (`T3_003`)** | 65.6 | 78 (65 / 8 / 5) | 16.42% | **0 (-100%)** | **0 (-100%)** | **`CLEAN`** | **실제 부유 파편 및 미부착 구형 세포(-61.9%) 세척 효과를 생물학적 의도대로 정확히 포착!** |

- **핵심 결론 (질문 B):**
  - **쌍 1 (`2026.11.18 HDF P0 배지교체 전 vs 후`):** 육안 원본 검수 결과 **두 시야 모두 실제 ~85~95% 합류된 초박형 HDF 단층**이며, 교체 전에도 부유 파편이 거의 없는 청정 상태였습니다. 수치상 세포 수 급감(`524 → 232`)과 Confluency 하락(`15.88% → 6.36%`), Debris 소폭 증가(`CDeb 8→11, FDeb 1→7`)는 생물학적 변화가 아니라 **교체 후 촬영 시 노출·초점이 부드러워지면서(`FocusLapVar 65.3 → 52.4`, `-19.8%`) 저대비 HDF 단층의 전경 재현율이 무너진 광학 민감도 한계**입니다.
  - **쌍 2 (`HDF\P0\11.17 24h 부착 vs 배지교환 이후`):** 반대로 세포 경계가 선명하고 실제 미부착 구형 세포 및 부유 파편이 존재하던 저~중밀도 시야에서는 배지교환 직후 **`Coarse Debris 5 → 0 (-100%)`, `Fine Debris 18 → 0 (-100%)`, `MODERATE_DEBRIS → CLEAN`, `Rounded Live 21 → 8 (-61.9%)`**로 공정 세척 효과를 정확하게 정량화했습니다.

---

### [질문 C] Hemocytometer 자동 라우팅 및 상위 `P13` / `p6 from 유` 판독 결과

1. **Hemocytometer 자동 라우팅 정확도: `18 / 18 (100.0%)` 정상 분류 (오트리거 0건)**
   - 계층 3 전체 18장 중 실제 Hemocytometer 유리 격자 이미지는 **0장**이었습니다(`DualView.tif` 6장 모두 레터박스가 포함된 일반 배양 플레이트 시야).
   - PAT v4.2의 2D FFT 직교 격자 검출기는 전 샘플에서 `ortho_fft_score ∈ [1.08, 1.31]` (임계값 `2.50` 대비 큰 여유)을 기록하며 **18/18 전량을 `CULTURE_PLATE`로 정확히 라우팅**했고, DualView 레터박스 회색 기둥 6장(`1410×827 → 1103×827`)을 100% 자동 제거했습니다.
2. **루트 `2026.11.09 p6 from 유.tif` (`T3_013`):**
   - 고노이즈 배경(`FocusLapVar = 731.6`)의 극저밀도 부유 시야에서 배경 노이즈를 전혀 오탐하지 않고 실제 밝은 구형 세포 **17개(`Sp:1, Rn:16, D:0`)**와 파편 2개를 깔끔하게 분리했습니다(`CLEAN`, `p=1.000`).
3. **상위 `P13\DualView*.tif` (`T3_016`, `T3_017`, `T3_018`):**
   - `T3_017`(124개, `Rn:123`, `CLEAN`) 및 `T3_018`(289개, `Rn:288`, `CLEAN`)에서는 계대 직후 부유·응집 세포를 정밀하게 검출했습니다.
   - **유일한 오염 경보 사례 (`T3_016`, `P13\DualView.tif`):** `risk = 0.826, p = 0.037, Microbe = 12`로 계층 3 중 유일하게 `CONTAM ALERT`가 발생했습니다. 육안 확인 결과 실제 미생물 증식보다는 **40x 고배율에서 3D 세포 응집구(spheroid) 내부의 미세 과립(`FocusLapVar = 131.3`)**을 Stage 3가 소형 미생물 점으로 오인한 **고배율 3D 응집구 위양성(1/18 = 5.56%)**으로 판명되었습니다.

---

## 4. 고해상도 진단 갤러리 (`[Original | PAT v4.2 Overlay & Telemetry]`)

총 19장(배지교체 전·후 2×2 전용 비교 시트 1장 + 전 고유 샘플 18장)을 [`experiments/tier3_blind_audit/gallery/`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery)에 생성했으며, 핵심 10대 대표/한계 시트는 다음과 같습니다:

| 구분 | 감사 포인트 | 진단 시트 링크 |
| :--- | :--- | :--- |
| **배지교체 2×2 비교** | `2026.11.18 HDF P0` 교체 전 vs 후 (고밀도 저대비 단층 초점·노출 드리프트 한계 실증) | [`00_BEFORE_VS_AFTER_MEDIA_CHANGE_HDF_P0.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/00_BEFORE_VS_AFTER_MEDIA_CHANGE_HDF_P0.png) |
| **HDF 중밀도 부착** | `HDF P0 24h 부착` (방추형 추적 성공 + 장축 2~3마디 과분할, `CDeb:5 FDeb:18`) | [`01_T3_001_HDF_P0_HDF_p0_24h_attached_11.17Tue.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/01_T3_001_HDF_P0_HDF_p0_24h_attached_11.17Tue.png) |
| **HDF 해동 직후** | `HDF P0 thawing` (비초점 보케 링 ~25개 100% 무시, 초점 구체만 선별) | [`02_T3_002_HDF_P0_HDF_p0_thawing_11.16Mon_20230920-_5_KIM.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/02_T3_002_HDF_P0_HDF_p0_thawing_11.16Mon_20230920-_5_KIM.png) |
| **HDF 배지교환 후** | `HDF P0 배지교환 이후` (`CDeb 5→0, FDeb 18→0, CLEAN` 세척 효과 정확 감지) | [`03_T3_003_HDF_P0_HDF_p0_after_media_change_11.17Tue.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/03_T3_003_HDF_P0_HDF_p0_after_media_change_11.17Tue.png) |
| **HDF TE 수축 (한계)** | `HDF P1 TE넣고 20%미만 남` (밝은 수축 방추축이 `Rn:46` 구슬로 과분할) | [`04_T3_004_HDF_P1_2026.11.20_HDF_P1_post_TE_under20pct.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/04_T3_004_HDF_P1_2026.11.20_HDF_P1_post_TE_under20pct.png) |
| **HDF 10x 단층 (한계)** | `HDF P1 계대배양 전-10x` (실제 ~95% 단층을 `Confl 13.69%`로 대폭 과소추정) | [`05_T3_005_HDF_P1_2026.11.20_HDF_P1_pre_passage-10x.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/05_T3_005_HDF_P1_2026.11.20_HDF_P1_pre_passage-10x.png) |
| **HDF PH 단층 (한계)** | `HDF P1 계대배양 전-PH` (`Confl 100%` 포착, 그러나 `798`개 보로노이 조약돌 과분할) | [`06_T3_006_HDF_P1_2026.11.20_HDF_P1_pre_passage-PH.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/06_T3_006_HDF_P1_2026.11.20_HDF_P1_pre_passage-PH.png) |
| **HDF 파종 저밀도** | `HDF P2 계대배양후(6000)` (저밀도 부유 구체 포착 + 대형 링 구체 4개 분할 관찰) | [`10_T3_010_HDF_P2_2026.11.20_HDF_P2-post_passage_6000.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/10_T3_010_HDF_P2_2026.11.20_HDF_P2-post_passage_6000.png) |
| **고노이즈 저밀도** | `2026.11.09 p6 from 유` (거친 배경 노이즈 무오탐, 17개 부유 세포 정밀 검출) | [`13_T3_013_2026.11.09Mon1444_p6_from_Yu.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/13_T3_013_2026.11.09Mon1444_p6_from_Yu.png) |
| **P13 위양성 (한계)** | `P13\DualView.tif` (40x 3D 응집구 과립으로 인한 유일한 `CONTAM` 위양성 `p=0.037`) | [`16_T3_016_P13_DualView.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/16_T3_016_P13_DualView.png) |
| **P13 정상 부유** | `P13\DualView0002.tif` (DualView 자동 크롭 + 289개 부유 세포 정밀 분리, `CLEAN`) | [`18_T3_018_P13_DualView0002.png`](file:///c:/cell_safety_ai/experiments/tier3_blind_audit/gallery/18_T3_018_P13_DualView0002.png) |

---

## 5. 차세대 엔진(v4.3+ / v5.0)을 위한 공학적 제언 (금번 감사 기반)
1. **장축 섬유아세포(Spindle) 대응 다중 스케일/비등방성 플로우 학습:** 상피세포(`LIVECell`/`HCT116`) 중심의 25~50 px 플로우 반경을 넘어, 공개 섬유아세포/간엽계(mesenchymal) 데이터셋(예: `Cellpose` cyto/fibroblast, `EVICAN` spindle split)과 장축 비등방성 지오데식 플로우를 결합해야 `2~4×` 방추 마디 과분할과 `T3_006` 보로노이 격자 분할을 근본 해결할 수 있습니다.
2. **저대비 초박형 단층 Confluency 전용 텍스처 헤드:** 고밀도 HDF 단층(`T3_005`, `T3_014`, `T3_015`)은 개별 세포 경계보다 **방향성 섬유 텍스처(Structure Tensor Coherency / Orientation Anisotropy)**가 빈 배지와 가장 강하게 구분되므로, Confluency 헤드에 국소 방향성 결맞음(coherency) 채널을 추가하면 초점·노출 변화에도 강건한 단층 점유율 추정이 가능합니다.
3. **고배율 3D 응집구(Spheroid) 내부 과립의 Conformal 미생물 오탐 가드:** `T3_016`처럼 밝은 3D 세포 덩어리 내부에 매립된 과립은 독립 부유 미생물과 공간 분포가 다르므로, Stage 3 미생물 판정 시 "주 세포체 외부 자유 배지(free media) 존재 여부" 특징을 강화하면 위양성을 0%로 낮출 수 있습니다.
