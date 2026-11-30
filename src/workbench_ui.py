"""
Offline HTML5/CSS/JS Frontend for SafetyNet-PAT Wet-Lab Workbench (src/workbench_ui.py).
100% self-contained: zero external CDN links, zero external fonts, pure HTML5 Canvas + Vanilla JS.
"""

from __future__ import annotations

WORKBENCH_HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SafetyNet-PAT v6.0 Wet-Lab Workbench (Planar Precision &amp; In-Focus Abstention)</title>
<style>
  :root {
    --bg: #0f141c;
    --panel: #161d28;
    --panel2: #1d2635;
    --border: #2a364a;
    --text: #e6edf7;
    --muted: #93a4bc;
    --accent: #38bdf8;
    --green: #4be155;
    --lime: #eab308;
    --orange: #ff911e;
    --cyan: #2dcdeb;
    --sky: #67e8f9;
    --red: #f54242;
    --amber: #f5b727;
    --magenta: #f472b6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Segoe UI", "Malgun Gothic", system-ui, sans-serif;
    background: var(--bg); color: var(--text); font-size: 13px; line-height: 1.45;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 20px; background: #0b1017; border-bottom: 1px solid var(--border);
    position: sticky; top: 0; z-index: 50;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { margin: 0; font-size: 16px; color: var(--accent); letter-spacing: 0.3px; }
  .pill {
    display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px;
    border-radius: 999px; font-size: 11px; font-weight: 600; background: var(--panel2); border: 1px solid var(--border);
  }
  .pill.ok { color: var(--green); border-color: rgba(75,225,85,0.45); background: rgba(75,225,85,0.12); }
  .pill.warn { color: var(--amber); border-color: rgba(245,183,39,0.5); background: rgba(245,183,39,0.14); }
  .pill.err { color: var(--red); border-color: rgba(245,66,66,0.5); background: rgba(245,66,66,0.16); }
  .pill.info { color: var(--accent); border-color: rgba(56,189,248,0.45); background: rgba(56,189,248,0.12); }

  nav.tabs {
    display: flex; gap: 6px; padding: 10px 20px 0; background: #0d131b; border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }
  nav.tabs button {
    padding: 9px 16px; border: 1px solid transparent; border-bottom: none; border-radius: 8px 8px 0 0;
    background: transparent; color: var(--muted); font-weight: 600; cursor: pointer; font-size: 13px;
  }
  nav.tabs button:hover { color: var(--text); background: rgba(255,255,255,0.04); }
  nav.tabs button.active {
    background: var(--bg); color: var(--accent); border-color: var(--border);
    margin-bottom: -1px; padding-bottom: 10px;
  }

  main { padding: 16px 20px 40px; max-width: 1680px; margin: 0 auto; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }

  .grid-2 { display: grid; grid-template-columns: 370px 1fr; gap: 16px; align-items: start; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
  @media (max-width: 1080px) { .grid-2 { grid-template-columns: 1fr; } .grid-4 { grid-template-columns: repeat(2, 1fr); } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
    margin-bottom: 14px;
  }
  .card h2 { margin: 0 0 10px; font-size: 14px; color: var(--accent); display: flex; align-items: center; justify-content: space-between; }
  .card h3 { margin: 10px 0 6px; font-size: 13px; color: #c7d6ea; }

  .dropzone {
    border: 2px dashed #384963; border-radius: 9px; padding: 18px 12px; text-align: center;
    background: rgba(56,189,248,0.04); cursor: pointer; transition: all 0.15s;
  }
  .dropzone:hover, .dropzone.drag { border-color: var(--accent); background: rgba(56,189,248,0.11); }
  .dropzone input { display: none; }

  label.field { display: block; margin: 8px 0 4px; color: var(--muted); font-size: 12px; font-weight: 600; }
  input[type="text"], input[type="number"], select, textarea {
    width: 100%; padding: 7px 9px; border-radius: 6px; border: 1px solid var(--border);
    background: #0d121a; color: var(--text); font-size: 13px;
  }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .row > * { flex: 1; min-width: 80px; }
  .chk { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; font-size: 12px; color: var(--text); margin-right: 10px; }

  button.btn {
    padding: 8px 14px; border-radius: 7px; border: 1px solid var(--border); cursor: pointer;
    font-weight: 600; font-size: 13px; background: var(--panel2); color: var(--text);
  }
  button.btn:hover { filter: brightness(1.15); }
  button.btn.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.btn.success { background: #15803d; border-color: #4be155; color: #fff; }
  button.btn.danger { background: #991b1b; border-color: #f54242; color: #fff; }
  button.btn.sm { padding: 4px 9px; font-size: 11px; }
  button.btn:disabled { opacity: 0.45; cursor: not-allowed; }

  .canvas-wrap {
    position: relative; background: #070a0f; border: 1px solid var(--border); border-radius: 8px;
    overflow: hidden; width: 100%; height: 590px; user-select: none;
  }
  .canvas-wrap canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  .canvas-wrap canvas:active { cursor: grabbing; }
  .canvas-toolbar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    padding: 8px 10px; background: var(--panel2); border-radius: 7px; margin-bottom: 8px; border: 1px solid var(--border);
  }

  .kpi {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
  }
  .kpi .lbl { font-size: 11px; color: var(--muted); }
  .kpi .val { font-size: 20px; font-weight: 700; margin-top: 2px; }
  .kpi .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }

  table.tbl { width: 100%; border-collapse: collapse; font-size: 12px; }
  table.tbl th, table.tbl td { padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: left; }
  table.tbl th { background: var(--panel2); color: #b9cae0; position: sticky; top: 0; }
  table.tbl tr:hover td { background: rgba(56,189,248,0.06); }
  .table-scroll { max-height: 360px; overflow: auto; border: 1px solid var(--border); border-radius: 7px; }

  .subtabs { display: flex; gap: 6px; margin-bottom: 10px; }
  .subtabs button { padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel2); color: var(--muted); cursor: pointer; font-weight: 600; font-size: 12px; }
  .subtabs button.active { background: #0284c7; color: #fff; border-color: #38bdf8; }

  .toast {
    position: fixed; bottom: 18px; right: 20px; background: #0c4a6e; color: #fff; border: 1px solid var(--accent);
    padding: 10px 16px; border-radius: 8px; font-weight: 600; display: none; z-index: 200; box-shadow: 0 8px 24px rgba(0,0,0,0.5);
  }
  .modal-bg {
    position: fixed; inset: 0; background: rgba(0,0,0,0.72); display: none; align-items: center; justify-content: center; z-index: 150;
  }
  .modal-bg.open { display: flex; }
  .modal { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 18px; width: 540px; max-width: 95vw; max-height: 90vh; overflow: auto; }
  pre.md-box {
    background: #0a0f16; border: 1px solid var(--border); border-radius: 8px; padding: 12px;
    overflow-x: auto; font-family: Consolas, monospace; font-size: 12px; color: #cde6ff; white-space: pre-wrap;
  }
</style>
</head>
<body>

<header>
  <div class="brand">
    <h1>SafetyNet-PAT v6.0 Wet-Lab Workbench</h1>
    <span class="pill info" id="hdr-engine">Engine: Loading...</span>
    <span class="pill" id="hdr-adapter">Adapter: Base</span>
    <span class="pill ok" id="hdr-offline">100% Offline Local</span>
  </div>
  <div class="row" style="flex:0 0 auto; gap:8px;">
    <span class="pill" id="hdr-profiles">Profiles: 0</span>
    <span class="pill" id="hdr-ledger">Ledger: 0 rows</span>
  </div>
</header>

<nav class="tabs">
  <button class="active" onclick="switchTab('tab1', this)">1. 실시간 현미경 판독 &amp; 타일링</button>
  <button onclick="switchTab('tab2', this)">2. Hemocytometer 물리 스케일 보정기</button>
  <button onclick="switchTab('tab3', this)">3. Wet-Lab 다중 FOV 기록장 &amp; 실측 원장</button>
  <button onclick="switchTab('tab4', this)">4. 논문용 실증 통계 &amp; Figure 5 생성</button>
</nav>

<main>
<!-- ======================= TAB 1 ======================= -->
<section id="tab1" class="tab-pane active">
  <div class="grid-2">
    <div>
      <div class="card">
        <h2>입력 영상 &amp; 전처리 설정</h2>
        <div class="dropzone" id="t1-drop" onclick="document.getElementById('t1-files').click()">
          <input type="file" id="t1-files" multiple accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff" />
          <div style="font-weight:700; color:var(--accent); margin-bottom:4px;">현미경 사진 또는 6프레임 연속 클립 드래그/선택</div>
          <div style="font-size:11px; color:var(--muted);">JPG / PNG / BMP / 8·16-bit TIF 지원 (다중 선택 시 연속 프레임 모션 추론)</div>
          <div id="t1-file-list" style="margin-top:6px; font-size:11px; color:#b7e4c7;"></div>
        </div>

        <div class="row" style="margin-top:10px;">
          <div>
            <label class="field">추론 엔진</label>
            <select id="t1-model">
              <option value="auto" selected>PAT v6.0 Planar Precision &amp; In-Focus Abstention (기본)</option>
              <option value="v5">PAT v5.0 HH1 Nematic Full-FOV (호환)</option>
              <option value="v4">PAT v4.2 Seamless Full-FOV (호환)</option>
              <option value="canonical">v3 Canonical 1-View (~150ms)</option>
              <option value="v3_11">v3.11 TTA-4 (~245ms)</option>
            </select>
          </div>
          <div>
            <label class="field">대물렌즈 배율</label>
            <select id="t1-mag">
              <option value="auto" selected>Auto (자동 추정)</option>
              <option value="4x">4x</option>
              <option value="5x">5x</option>
              <option value="10x">10x</option>
              <option value="20x">20x</option>
              <option value="40x">40x</option>
            </select>
          </div>
        </div>

        <div class="row">
          <div>
            <label class="field">광학 모드</label>
            <select id="t1-opt">
              <option value="Phase-Contrast">Phase-Contrast</option>
              <option value="Brightfield">Brightfield</option>
              <option value="DIC">DIC</option>
              <option value="Auto" selected>Auto</option>
            </select>
          </div>
          <div>
            <label class="field">Full-FOV 스티칭 / 타일링</label>
            <select id="t1-tile">
              <option value="auto" selected>Seamless Full-FOV 자동 (권장)</option>
              <option value="off">384px 고속 단일 패스</option>
              <option value="force_2x2">강제 2x2 타일링 (v3용)</option>
            </select>
          </div>
        </div>

        <div style="margin-top:10px;">
          <label class="chk"><input type="checkbox" id="t1-vig" checked /> 접안 원형 비네팅 / DualView 레터박스 자동 크롭</label><br/>
          <label class="chk"><input type="checkbox" id="t1-hud" /> 인공 스케일바/HUD 마스킹 (외곽 6% 전용, 기본 OFF)</label>
        </div>

        <div class="row" style="margin-top:12px;">
          <button class="btn primary" id="t1-run-btn" onclick="runTab1Analyze()">실시간 PAT 판독 실행</button>
          <button class="btn" id="t1-send-t3" onclick="sendTab1ToTab3()" disabled>Tab 3 기록장으로 보내기</button>
        </div>
      </div>

      <div class="card">
        <h2>연구원 검경 브리핑 &amp; 간섭 구제량</h2>
        <div class="row" id="t1-badges" style="margin-bottom:10px; gap:6px;">
          <span class="pill">대기 중</span>
        </div>
        <div class="grid-2" style="grid-template-columns:1fr 1fr; gap:8px;">
          <div class="kpi"><div class="lbl">초점 통과 정량 세포수 vs 보류 (Abstained)</div><div class="val" id="k-pat-tot">-</div><div class="sub" id="k-pat-ld">In-Focus - | Abstained - | Dead -</div></div>
          <div class="kpi"><div class="lbl">광학 모드 &amp; 계수 등급 / 배율 레짐</div><div class="val" style="font-size:15px; color:var(--accent);" id="k-opt-grade">-</div><div class="sub" id="k-mag-regime">Regime: - | Hemocytometer: -</div></div>
          <div class="kpi"><div class="lbl">생존율 / 구형화 스트레스(RSI)</div><div class="val" style="color:var(--green);" id="k-viab-rsi">-</div><div class="sub" id="k-viab-cmp">PAT - vs CW -</div></div>
          <div class="kpi"><div class="lbl">True Confluency / Hemocytometer 농도</div><div class="val" style="color:var(--accent);" id="k-conf-deb">-</div><div class="sub" id="k-naive-sub">Naive - | DI -</div></div>
          <div class="kpi"><div class="lbl">단일세포 신장비 (AR) &amp; 방추형 비율</div><div class="val" style="font-size:16px; color:var(--lime);" id="k-morph-ar">-</div><div class="sub" id="k-morph-sub">Spindle (AR≥2.2): -% | σ_HH1: -</div></div>
          <div class="kpi"><div class="lbl">미세 파편(2~17px) / Conformal p / 지연</div><div class="val" style="font-size:15px;" id="k-fine-deb">-</div><div class="sub" id="k-deb-mic">Coarse - / Microbe -</div></div>
        </div>
        <div class="sub" id="k-dcb" style="margin-top:6px; font-size:11px; color:var(--accent);">dCnt -</div>
        <div class="sub" id="k-pval" style="font-size:11px; color:var(--muted);">p = - | - ms</div>
        <div class="sub" id="k-focus" style="margin-top:2px; font-size:11px; color:var(--muted);">Focus -</div>
        <div class="sub" id="k-lat" style="display:none;">-</div>
      </div>
    </div>

    <div class="card">
      <h2>대화형 현미경 캔버스 뷰어 (휠 줌 / 드래그 팬 / 6-State &amp; Active Calibration)</h2>
      <div class="canvas-toolbar">
        <div class="row" style="flex:0 0 auto; gap:4px;">
          <button class="btn sm" onclick="t1Zoom(1.25)">+ 줌인</button>
          <button class="btn sm" onclick="t1Zoom(0.8)">- 줌아웃</button>
          <button class="btn sm" onclick="t1ResetView()">화면 맞춤</button>
        </div>
        <div class="row" style="flex:0 0 auto; gap:7px;">
          <label class="chk"><input type="checkbox" id="ly-spread" checked onchange="drawTab1Canvas()" /><span style="color:var(--green);">■ Spread</span></label>
          <label class="chk"><input type="checkbox" id="ly-round" checked onchange="drawTab1Canvas()" /><span style="color:var(--lime);">■ Rounded</span></label>
          <label class="chk"><input type="checkbox" id="ly-dead" checked onchange="drawTab1Canvas()" /><span style="color:var(--orange);">■ Dead</span></label>
          <label class="chk"><input type="checkbox" id="ly-deb" checked onchange="drawTab1Canvas()" /><span style="color:var(--cyan);">■ CoarseDeb</span></label>
          <label class="chk"><input type="checkbox" id="ly-fine" checked onchange="drawTab1Canvas()" /><span style="color:var(--sky);">● FineDeb</span></label>
          <label class="chk"><input type="checkbox" id="ly-mic" checked onchange="drawTab1Canvas()" /><span style="color:var(--red);">■ Microbe</span></label>
          <label class="chk"><input type="checkbox" id="ly-abstain" checked onchange="drawTab1Canvas()" /><span style="color:#cbd5e1;">┄ Abstained Out-of-Focus</span></label>
          <label class="chk"><input type="checkbox" id="ly-confl" checked onchange="drawTab1Canvas()" /><span style="color:#5eead4;">┄ Confl</span></label>
        </div>
        <div class="row" style="flex:0 0 auto; gap:10px; font-size:11px; color:var(--muted);">
          <span>윤곽 <input type="range" id="op-ov" min="0" max="100" value="85" style="width:65px; vertical-align:middle;" oninput="drawTab1Canvas()"/></span>
          <span>히트맵 <input type="range" id="op-hm" min="0" max="100" value="25" style="width:65px; vertical-align:middle;" oninput="drawTab1Canvas()"/></span>
        </div>
      </div>

      <!-- Continual Lab Adapter (Active Calibration) Bar -->
      <div class="canvas-toolbar" style="background:#131d2d; border-color:#2b4162;">
        <label class="chk" style="color:var(--magenta); font-weight:700;">
          <input type="checkbox" id="adp-mode" onchange="onAdapterModeToggle()" /> 🎯 Active Calibration 클릭 교정 모드 (v6.0 / v5.0 / v4.2)
        </label>
        <div class="row" style="flex:0 0 auto; gap:6px; align-items:center;">
          <select id="adp-cls" style="width:165px; padding:4px 6px; font-size:12px;">
            <option value="1">1: Spread Live (건강)</option>
            <option value="2">2: Rounded Live (구형/분열)</option>
            <option value="3">3: Dead Cell (사멸)</option>
            <option value="4">4: Coarse Debris (파편)</option>
            <option value="5">5: Microbe (미생물)</option>
            <option value="0">0: Background (오검출 제거)</option>
          </select>
          <span class="pill" id="adp-cnt">교정 0건</span>
          <button class="btn sm success" id="adp-train-btn" onclick="runAdapterCalibrate()" disabled>어댑터 학습 (&lt;15초)</button>
          <button class="btn sm" onclick="clearAdapterQueue()">선택 취소</button>
          <button class="btn sm danger" onclick="runAdapterReset()">어댑터 초기화</button>
        </div>
      </div>

      <div class="canvas-wrap"><canvas id="t1-canvas"></canvas></div>
    </div>
  </div>
</section>

<!-- ======================= TAB 2 ======================= -->
<section id="tab2" class="tab-pane">
  <div class="grid-2">
    <div>
      <div class="card">
        <h2>1. Hemocytometer 격자 / 마이크로미터 업로드</h2>
        <div class="dropzone" onclick="document.getElementById('t2-file').click()">
          <input type="file" id="t2-file" accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff" />
          <div style="font-weight:700; color:var(--accent);">빈 Neubauer 격자 사진 선택 (8·16-bit TIF 포함)</div>
          <div id="t2-fname" style="font-size:11px; color:#b7e4c7; margin-top:4px;"></div>
        </div>
        <label class="field">프로필 이름</label>
        <input type="text" id="t2-name" placeholder="예: Olympus_CKX53_10x_iPhone" />
        <div class="row">
          <div>
            <label class="field">대물렌즈 배율</label>
            <select id="t2-mag"><option value="4x">4x</option><option value="10x" selected>10x</option><option value="20x">20x</option><option value="40x">40x</option></select>
          </div>
          <div>
            <label class="field">광학 모드</label>
            <select id="t2-opt"><option value="Phase-Contrast">Phase-Contrast</option><option value="Brightfield" selected>Brightfield</option><option value="DIC">DIC</option></select>
          </div>
        </div>
        <label class="field">기준선 실제 길이 (um)</label>
        <div class="row">
          <input type="number" id="t2-um" value="250" step="1" oninput="updateCalibPreview()" />
          <button class="btn sm" onclick="setCalibUm(50)">50 um</button>
          <button class="btn sm" onclick="setCalibUm(250)">250 um</button>
          <button class="btn sm" onclick="setCalibUm(1000)">1000 um</button>
        </div>
        <div class="kpi" style="margin-top:12px;">
          <div class="lbl">실시간 보정 계산 미리보기</div>
          <div class="val" style="font-size:16px; color:var(--accent);" id="t2-preview">캔버스에서 기준선 두 점을 클릭하세요</div>
          <div class="sub" id="t2-preview-sub">Pixel 거리: - px | FOV 면적: - mm²</div>
        </div>
        <div class="row" style="margin-top:10px;">
          <button class="btn primary" onclick="saveOpticalProfile()">보정 프로필 저장</button>
          <button class="btn" onclick="resetCalibPoints()">두 점 초기화</button>
        </div>
      </div>

      <div class="card">
        <h2>저장된 현미경 프로필 (microscope_profiles.json)</h2>
        <div class="table-scroll" style="max-height:240px;">
          <table class="tbl" id="t2-prof-tbl">
            <thead><tr><th>프로필명</th><th>배율</th><th>um/px</th><th>FOV (mm²)</th><th>삭제</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>2. 캔버스에서 격자 기준선 두 점(P1 → P2) 클릭</h2>
      <div class="canvas-toolbar">
        <span style="font-size:12px; color:var(--muted);">좌클릭: 기준점 지정 (P1, P2) | 휠: 줌 | 우클릭 드래그(또는 Shift+드래그): 팬</span>
        <div class="row" style="flex:0 0 auto; gap:4px;">
          <button class="btn sm" onclick="t2Zoom(1.25)">+ 줌인</button>
          <button class="btn sm" onclick="t2Zoom(0.8)">- 줌아웃</button>
          <button class="btn sm" onclick="t2ResetView()">화면 맞춤</button>
        </div>
      </div>
      <div class="canvas-wrap"><canvas id="t2-canvas"></canvas></div>
    </div>
  </div>
</section>

<!-- ======================= TAB 3 ======================= -->
<section id="tab3" class="tab-pane">
  <div class="card">
    <h2>웰 메타데이터 &amp; 물리 스케일 연동</h2>
    <div class="grid-4">
      <div><label class="field">Well / Sample ID</label><input type="text" id="t3-well" value="Well_A1" /></div>
      <div>
        <label class="field">세포주명 &amp; 배양 경과 시간 (h)</label>
        <div class="row">
          <input type="text" id="t3-line" value="HCT116" />
          <input type="number" id="t3-time-h" value="" step="1" placeholder="시간(h)" style="max-width:90px;" />
        </div>
      </div>
      <div>
        <label class="field">배양 용기 규격 (Vessel Area cm²)</label>
        <div class="row">
          <select id="t3-vessel" onchange="onVesselChange()">
            <option value="96-well">96-well (0.32 cm²)</option>
            <option value="24-well" selected>24-well (1.90 cm²)</option>
            <option value="12-well">12-well (3.80 cm²)</option>
            <option value="6-well">6-well (9.60 cm²)</option>
            <option value="T-25">T-25 (25.0 cm²)</option>
            <option value="T-75">T-75 (75.0 cm²)</option>
            <option value="custom">직접 입력</option>
          </select>
          <input type="number" id="t3-vessel-area" value="1.90" step="0.01" style="max-width:90px;" oninput="recalcTab3Live()" />
        </div>
      </div>
      <div>
        <label class="field">현미경 스케일 프로필 (Tab 2)</label>
        <div class="row">
          <select id="t3-profile" onchange="onProfileSelect()"><option value="">-- 직접 입력 --</option></select>
          <input type="number" id="t3-fov-mm2" value="0.25" step="0.001" placeholder="FOV mm²" style="max-width:95px;" oninput="recalcTab3Live()" />
        </div>
      </div>
    </div>
  </div>

  <div class="subtabs">
    <button class="active" onclick="switchT3Sub('sub-multi', this)">A. 웰 다중 FOV (1~5장) + Hemocytometer 실측</button>
    <button onclick="switchT3Sub('sub-ba', this)">B. 배지교체 전·후 파편 제거율 &amp; 광학 드리프트 감사</button>
    <button onclick="switchT3Sub('sub-click', this)">C. 캔버스 클릭 수동 계수기 (Manual GT)</button>
  </div>

  <!-- Sub A: Multi-FOV + Hemocytometer -->
  <div id="sub-multi" class="t3-sub">
    <div class="grid-2" style="grid-template-columns: 1fr 1fr;">
      <div class="card">
        <h2>1. 다중 시야(1~5 FOV) 업로드 &amp; PAT 일괄 산출</h2>
        <div class="dropzone" onclick="document.getElementById('t3-multi-files').click()">
          <input type="file" id="t3-multi-files" multiple accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff" />
          <div style="font-weight:700; color:var(--accent);">한 웰의 1~5장 FOV 사진 선택 (원본 SHA-256 자동 백업)</div>
          <div id="t3-multi-names" style="font-size:11px; color:#b7e4c7; margin-top:4px;"></div>
        </div>
        <div class="row" style="margin-top:8px;">
          <select id="t3-mag"><option value="auto">배율: Auto</option><option value="4x">4x</option><option value="10x" selected>10x</option><option value="20x">20x</option><option value="40x">40x</option></select>
          <select id="t3-opt"><option value="Phase-Contrast" selected>Phase-Contrast</option><option value="Brightfield">Brightfield</option><option value="DIC">DIC</option></select>
          <button class="btn primary" onclick="runTab3MultiFov()">다중 FOV PAT 분석</button>
        </div>
        <div class="grid-2" style="grid-template-columns:1fr 1fr; gap:8px; margin-top:10px;">
          <div class="kpi"><div class="lbl">PAT cells/FOV (Mean ± SD)</div><div class="val" style="font-size:16px;" id="t3-pat-fov">-</div></div>
          <div class="kpi"><div class="lbl">PAT 표면밀도 (cells/cm²)</div><div class="val" style="font-size:16px; color:var(--accent);" id="t3-pat-dens">-</div></div>
          <div class="kpi"><div class="lbl">PAT 총 세포수 (cells/well)</div><div class="val" style="font-size:16px;" id="t3-pat-well">-</div></div>
          <div class="kpi"><div class="lbl">PAT 생존율 / 파편지수 / 오염</div><div class="val" style="font-size:15px;" id="t3-pat-viab">-</div></div>
        </div>
      </div>

      <div class="card">
        <h2>2. Hemocytometer 실측 대조기 (Trypan Blue)</h2>
        <div class="row">
          <div><label class="field">Live 계수합</label><input type="number" id="h-live" value="" placeholder="예: 120" oninput="recalcTab3Live()" /></div>
          <div><label class="field">Dead 계수합</label><input type="number" id="h-dead" value="" placeholder="예: 10" oninput="recalcTab3Live()" /></div>
          <div><label class="field">대격자 수</label><input type="number" id="h-sq" value="4" step="1" oninput="recalcTab3Live()" /></div>
        </div>
        <div class="row">
          <div><label class="field">희석배수 (Dilution)</label><input type="number" id="h-dil" value="2" step="0.1" oninput="recalcTab3Live()" /></div>
          <div><label class="field">총 현탁액 부피 (mL)</label><input type="number" id="h-vol" value="1.0" step="0.05" oninput="recalcTab3Live()" /></div>
          <div><label class="field">비고 (Notes)</label><input type="text" id="t3-notes" placeholder="배양일수/특이사항" /></div>
        </div>
        <div class="grid-2" style="grid-template-columns:1fr 1fr; gap:8px; margin-top:10px;">
          <div class="kpi"><div class="lbl">Hemo 농도 (cells/mL)</div><div class="val" style="font-size:16px;" id="h-conc">-</div></div>
          <div class="kpi"><div class="lbl">Hemo 표면밀도 (cells/cm²)</div><div class="val" style="font-size:16px; color:var(--green);" id="h-dens">-</div></div>
          <div class="kpi"><div class="lbl">Hemo 총 세포수 (cells/well)</div><div class="val" style="font-size:16px;" id="h-tot">-</div></div>
          <div class="kpi"><div class="lbl">Trypan Blue 생존율 (%)</div><div class="val" style="font-size:16px;" id="h-viab">-</div></div>
        </div>
        <div style="margin-top:12px;">
          <button class="btn success" style="width:100%;" onclick="saveMultiFovToLedger()">원장(wetlab_master_ledger.csv)에 누적 저장</button>
        </div>
      </div>
    </div>
  </div>

  <!-- Sub B: Paired Before-After / Media Change -->
  <div id="sub-ba" class="t3-sub" style="display:none;">
    <div class="card">
      <h2>배지교체 전·후 파편 제거율(Debris Clearance %) 및 동일 시야 계수 불변성 대조</h2>
      <div class="row">
        <div><label class="field">전(Before — 배지교체 전 / Clean) 이미지</label><input type="file" id="ba-before" accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff" /></div>
        <div><label class="field">후(After — 배지교체 후 / Perturbed) 이미지</label><input type="file" id="ba-after" accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff" /></div>
        <div style="flex:0 0 180px; align-self:end;"><button class="btn primary" style="width:100%;" onclick="runBeforeAfter()">전·후 비교 실행</button></div>
      </div>
      <div class="grid-4" style="margin-top:12px;">
        <div class="kpi"><div class="lbl">Before → After (PAT 세포수)</div><div class="val" style="font-size:15px; color:var(--green);" id="ba-pat-res">-</div><div class="sub" id="ba-cw-res">Naive: -</div></div>
        <div class="kpi"><div class="lbl">배지교체 파편 제거율 (Clearance)</div><div class="val" style="font-size:16px; color:var(--cyan);" id="ba-clear-res">-</div><div class="sub" id="ba-deb-sub">Before - → After -</div></div>
        <div class="kpi"><div class="lbl">생존율 &amp; 배지 청정도 변화</div><div class="val" style="font-size:15px;" id="ba-viab-res">-</div><div class="sub" id="ba-status-sub">-</div></div>
        <div style="align-self:center;"><button class="btn success" style="width:100%;" onclick="saveBeforeAfterToLedger()">전·후 대조 원장 저장</button></div>
      </div>
    </div>
  </div>

  <!-- Sub C: Interactive Manual Click Counter -->
  <div id="sub-click" class="t3-sub" style="display:none;">
    <div class="grid-2">
      <div class="card">
        <h2>캔버스 클릭 수동 계수기 (FOV 정답 생성)</h2>
        <label class="field">계수할 FOV 이미지 선택 (또는 Tab 1 결과 불러오기)</label>
        <input type="file" id="mc-file" accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff" />
        <div class="row" style="margin-top:8px;">
          <button class="btn primary" onclick="loadManualClickFile()">이미지 분석 &amp; 계수 시작</button>
          <button class="btn" onclick="importTab1ToManualClick()">Tab 1 영상 불러오기</button>
        </div>
        <div class="row" style="margin-top:10px;">
          <button class="btn success sm" id="mc-mode-live" onclick="setMcMode('live')">● Live 클릭 모드 (좌클릭)</button>
          <button class="btn sm" id="mc-mode-dead" onclick="setMcMode('dead')" style="border-color:var(--orange); color:var(--orange);">● Dead 클릭 모드 (우클릭)</button>
        </div>
        <div class="row" style="margin-top:6px;">
          <button class="btn sm" onclick="mcUndo()">실행 취소 (Undo)</button>
          <button class="btn sm danger" onclick="mcClear()">전체 지우기</button>
        </div>
        <div class="grid-2" style="grid-template-columns:1fr 1fr; gap:8px; margin-top:10px;">
          <div class="kpi"><div class="lbl">수동 정답 (Live / Dead)</div><div class="val" id="mc-counts">0 / 0</div><div class="sub" id="mc-viab">Total: 0 | Viab: -%</div></div>
          <div class="kpi"><div class="lbl">PAT 자동 예측</div><div class="val" id="mc-pat">-</div><div class="sub" id="mc-pat-sub">Naive: -</div></div>
        </div>
        <button class="btn success" style="width:100%; margin-top:10px;" onclick="saveManualClickToLedger()">수동 정답 FOV 원장에 저장</button>
      </div>
      <div class="card">
        <h2>클릭 계수 캔버스 (좌클릭=Live, 우클릭=Dead, 휠=줌, Shift+드래그=팬)</h2>
        <div class="canvas-wrap"><canvas id="mc-canvas"></canvas></div>
      </div>
    </div>
  </div>

  <!-- Master Ledger Table -->
  <div class="card">
    <h2>
      <span>Wet-Lab 실측 매칭 원장 (data/wetlab_validation/wetlab_master_ledger.csv)</span>
      <span class="row" style="flex:0 0 auto; gap:6px;">
        <button class="btn sm" onclick="refreshLedger()">새로고침</button>
        <a class="btn sm" href="/api/ledger/download" style="text-decoration:none; display:inline-block;">CSV 다운로드</a>
      </span>
    </h2>
    <div class="table-scroll">
      <table class="tbl" id="ledger-tbl">
        <thead>
          <tr>
            <th>ID</th><th>유형</th><th>Well</th><th>세포주</th><th>용기(cm²)</th><th>FOV수</th>
            <th>PAT/FOV</th><th>PAT 밀도(/cm²)</th><th>GT 밀도(/cm²)</th><th>GT/FOV</th>
            <th>PAT Viab</th><th>GT Viab</th><th>dCntBias</th><th>오염</th><th>관리</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</section>

<!-- ======================= TAB 4 ======================= -->
<section id="tab4" class="tab-pane">
  <div class="card">
    <h2>논문용 Wet-Lab 실증 통계 (1,000회 부트스트랩 95% CI) &amp; Figure 5 원클릭 생성</h2>
    <div class="row" style="max-width:740px;">
      <div>
        <label class="field">통계 비교 단위 기준</label>
        <select id="t4-unit">
          <option value="auto" selected>자동 선택 (cells/cm² 우선, 없으면 cells/FOV)</option>
          <option value="cells_cm2">표면밀도 기준 (cells/cm² — Hemocytometer 매칭)</option>
          <option value="cells_fov">시야당 세포수 기준 (cells/FOV — 수동 클릭 매칭)</option>
        </select>
      </div>
      <div style="align-self:end;">
        <button class="btn primary" style="width:100%;" onclick="runFig5Generate()">실증 통계 산출 &amp; Figure 5 (300 DPI) 생성</button>
      </div>
    </div>
  </div>

  <div class="grid-4" id="t4-kpis" style="margin-bottom:14px;">
    <div class="kpi"><div class="lbl">결정계수 R² (95% CI)</div><div class="val" id="f5-r2">-</div><div class="sub" id="f5-r2-ci">-</div></div>
    <div class="kpi"><div class="lbl">Lin's CCC (95% CI)</div><div class="val" style="color:var(--green);" id="f5-ccc">-</div><div class="sub" id="f5-ccc-ci">-</div></div>
    <div class="kpi"><div class="lbl">PAT MAPE vs Closed-World</div><div class="val" style="color:var(--accent);" id="f5-mape">-</div><div class="sub" id="f5-rescue">-</div></div>
    <div class="kpi"><div class="lbl">Bland-Altman 95% LoA</div><div class="val" style="font-size:16px;" id="f5-ba">-</div><div class="sub" id="f5-viab">-</div></div>
  </div>

  <div class="grid-2" style="grid-template-columns: 1.35fr 1fr;">
    <div class="card">
      <h2>
        <span>Figure 5 (300 DPI 출판용 도표 미리보기)</span>
        <a id="f5-dl" class="btn sm" href="/api/fig5/download" style="text-decoration:none; display:none;">PNG 다운로드 (300 DPI)</a>
      </h2>
      <div style="background:#0a0f16; border:1px solid var(--border); border-radius:8px; padding:8px; text-align:center; min-height:360px;">
        <img id="f5-img" style="max-width:100%; border-radius:4px; display:none;" />
        <div id="f5-placeholder" style="padding:120px 20px; color:var(--muted);">상단 생성 버튼을 클릭하면 data/wetlab_validation/figures/fig5_wetlab_validation.png가 생성됩니다.</div>
      </div>
    </div>
    <div class="card">
      <h2>
        <span>논문용 요약 마크다운 표</span>
        <button class="btn sm" onclick="copyFig5Md()">마크다운 복사</button>
      </h2>
      <pre class="md-box" id="f5-md">생성된 통계 요약 표가 여기에 표시됩니다.</pre>
    </div>
  </div>
  <div class="card">
    <h2>배양 공정 시계열 증식 속도 &amp; 배가 시간 (Doubling Time, Td) 산출</h2>
    <div class="row" style="max-width:860px;">
      <div><label class="field">세포주 필터 (선택, 비우면 전체)</label><input type="text" id="td-line" placeholder="예: HCT116 또는 HDF" /></div>
      <div><label class="field">Well ID 필터 (선택)</label><input type="text" id="td-well" placeholder="예: Well_A1" /></div>
      <div style="align-self:end;"><button class="btn primary" style="width:100%;" onclick="runDoublingTime()">배가 시간(Td) 계산</button></div>
    </div>
    <div class="grid-4" style="margin-top:10px;">
      <div class="kpi"><div class="lbl">세포 배가 시간 (Doubling Time, Td)</div><div class="val" style="color:var(--green);" id="td-val">-</div><div class="sub" id="td-mu">증식률 μ: - h⁻¹</div></div>
      <div class="kpi"><div class="lbl">증폭 배수 (Fold Expansion)</div><div class="val" style="color:var(--accent);" id="td-fold">-</div><div class="sub" id="td-dt">Δt: - h</div></div>
      <div class="kpi"><div class="lbl">지수 성장 적합도 (R²)</div><div class="val" id="td-r2">-</div><div class="sub" id="td-n">시점 수: -</div></div>
      <div class="kpi"><div class="lbl">단위 / 필터</div><div class="val" style="font-size:15px;" id="td-unit">-</div><div class="sub">Tab 3에서 경과 시간(h) 입력 누적</div></div>
    </div>
  </div>
</section>
</main>

<!-- Edit Ledger Modal -->
<div class="modal-bg" id="edit-modal">
  <div class="modal">
    <h2 style="margin-top:0; color:var(--accent);">원장 레코드 수정</h2>
    <input type="hidden" id="ed-id" />
    <div class="row">
      <div><label class="field">Well ID</label><input type="text" id="ed-well" /></div>
      <div><label class="field">세포주</label><input type="text" id="ed-line" /></div>
    </div>
    <div class="row">
      <div><label class="field">Hemo Live</label><input type="number" id="ed-hl" /></div>
      <div><label class="field">Hemo Dead</label><input type="number" id="ed-hd" /></div>
      <div><label class="field">GT cells/FOV</label><input type="number" id="ed-gtf" /></div>
      <div><label class="field">GT Viability (%)</label><input type="number" id="ed-gtv" step="0.1" /></div>
    </div>
    <label class="field">비고 (Notes)</label>
    <input type="text" id="ed-notes" />
    <div class="row" style="margin-top:14px;">
      <button class="btn primary" onclick="submitEditLedger()">저장</button>
      <button class="btn" onclick="closeEditModal()">취소</button>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
const VESSEL_MAP = {"96-well":0.32, "24-well":1.90, "12-well":3.80, "6-well":9.60, "T-25":25.0, "T-75":75.0};
let PROFILES = [];
let LEDGER = [];
let T1_LAST = null;
let T1_IMG = null, T1_HM = null;
let T1_VIEW = {scale:1, ox:0, oy:0, drag:false, lx:0, ly:0};
let ADP_QUEUE = [];   // [{obj_idx, target_cls, cx, cy}]

let T2_IMG = null, T2_META = null, T2_PTS = [];
let T2_VIEW = {scale:1, ox:0, oy:0, drag:false, lx:0, ly:0};

let T3_MULTI_RES = null;
let T3_BA_RES = null;
let MC_IMG = null, MC_RES = null, MC_PTS = [], MC_MODE = 'live';
let MC_VIEW = {scale:1, ox:0, oy:0, drag:false, lx:0, ly:0};

function toast(msg, isErr=false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.background = isErr ? '#7f1d1d' : '#0c4a6e';
  el.style.borderColor = isErr ? '#f54242' : '#38bdf8';
  el.style.display = 'block';
  clearTimeout(window._tTimer);
  window._tTimer = setTimeout(() => el.style.display = 'none', 3600);
}

function switchTab(id, btn) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('nav.tabs button').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  setTimeout(() => { drawTab1Canvas(); drawTab2Canvas(); drawMcCanvas(); }, 40);
}

function switchT3Sub(id, btn) {
  document.querySelectorAll('.t3-sub').forEach(p => p.style.display = 'none');
  document.querySelectorAll('.subtabs button').forEach(b => b.classList.remove('active'));
  document.getElementById(id).style.display = 'block';
  btn.classList.add('active');
  setTimeout(() => drawMcCanvas(), 40);
}

async function fileToBase64(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res({filename: file.name, data_b64: r.result.split(',')[1]});
    r.onerror = rej;
    r.readAsDataURL(file);
  });
}

async function apiPost(url, payload) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
  const d = await r.json();
  if (!r.ok || d.error) throw new Error(d.error || ('HTTP ' + r.status));
  return d;
}

// ---------------- INIT ----------------
async function initApp() {
  try {
    const st = await (await fetch('/api/status')).json();
    document.getElementById('hdr-engine').textContent = `Engine: ${st.default_model} (${st.device.toUpperCase()})`;
    updateAdapterBadge(!!st.adapter_active);
  } catch (e) {}
  await refreshProfiles();
  await refreshLedger();
  setupTab1Interactions();
  setupTab2Interactions();
  setupMcInteractions();
}

function updateAdapterBadge(active) {
  const el = document.getElementById('hdr-adapter');
  if (!el) return;
  el.textContent = active ? 'Adapter: Active (Lab Tuned)' : 'Adapter: Base v6.0';
  el.className = 'pill ' + (active ? 'ok' : '');
}

// ---------------- TAB 1: REALTIME ANALYZE ----------------
function setupTab1Interactions() {
  const drop = document.getElementById('t1-drop');
  const inp = document.getElementById('t1-files');
  inp.onchange = () => {
    const names = Array.from(inp.files).map(f => f.name);
    document.getElementById('t1-file-list').textContent = names.length ? `${names.length}개 파일 선택됨: ${names.slice(0,3).join(', ')}${names.length>3?' ...':''}` : '';
  };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('drag'); };
  drop.ondragleave = () => drop.classList.remove('drag');
  drop.ondrop = e => {
    e.preventDefault(); drop.classList.remove('drag');
    inp.files = e.dataTransfer.files;
    inp.onchange();
  };

  const cv = document.getElementById('t1-canvas');
  cv.addEventListener('wheel', e => {
    e.preventDefault();
    const rect = cv.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const f = e.deltaY < 0 ? 1.18 : 0.85;
    T1_VIEW.ox = mx - (mx - T1_VIEW.ox) * f;
    T1_VIEW.oy = my - (my - T1_VIEW.oy) * f;
    T1_VIEW.scale = Math.max(0.2, Math.min(12, T1_VIEW.scale * f));
    drawTab1Canvas();
  }, {passive:false});
  cv.onmousedown = e => {
    const adpOn = document.getElementById('adp-mode') && document.getElementById('adp-mode').checked;
    const engVer = String((T1_LAST && T1_LAST.res && T1_LAST.res.engine_version) || '');
    if (adpOn && e.button === 0 && !e.shiftKey && T1_LAST && T1_LAST.res && (engVer.startsWith('v4') || engVer.startsWith('v5') || engVer.startsWith('v6'))) {
      const rect = cv.getBoundingClientRect();
      const ds = T1_LAST.res.display_scale || 1.0;
      const ox = ((e.clientX - rect.left - T1_VIEW.ox) / T1_VIEW.scale) / ds;
      const oy = ((e.clientY - rect.top - T1_VIEW.oy) / T1_VIEW.scale) / ds;
      let best = null, bestDist = 1e9;
      for (const o of (T1_LAST.res.objects || [])) {
        if (o.obj_idx === undefined) continue;
        const d = Math.hypot(o.cx - ox, o.cy - oy);
        if (d < bestDist && d <= Math.max(22, (o.r || 12) * 1.8)) {
          bestDist = d; best = o;
        }
      }
      if (best) {
        const tgt = parseInt(document.getElementById('adp-cls').value, 10);
        ADP_QUEUE = ADP_QUEUE.filter(q => q.obj_idx !== best.obj_idx);
        ADP_QUEUE.push({obj_idx: best.obj_idx, target_cls: tgt, cx: best.cx, cy: best.cy});
        updateAdapterQueueUI();
        drawTab1Canvas();
        toast(`객체 #${best.obj_idx} → 클래스 ${tgt} 교정 대기 (${ADP_QUEUE.length}건)`);
      } else {
        toast('근처에 검출된 객체가 없습니다. 세포/파편 중심 근처를 클릭하세요.', true);
      }
      return;
    }
    T1_VIEW.drag = true; T1_VIEW.lx = e.clientX; T1_VIEW.ly = e.clientY;
  };
  window.addEventListener('mouseup', () => { T1_VIEW.drag = false; T2_VIEW.drag = false; MC_VIEW.drag = false; });
  window.addEventListener('mousemove', e => {
    if (T1_VIEW.drag) {
      T1_VIEW.ox += e.clientX - T1_VIEW.lx; T1_VIEW.oy += e.clientY - T1_VIEW.ly;
      T1_VIEW.lx = e.clientX; T1_VIEW.ly = e.clientY; drawTab1Canvas();
    }
    if (T2_VIEW.drag) {
      T2_VIEW.ox += e.clientX - T2_VIEW.lx; T2_VIEW.oy += e.clientY - T2_VIEW.ly;
      T2_VIEW.lx = e.clientX; T2_VIEW.ly = e.clientY; drawTab2Canvas();
    }
    if (MC_VIEW.drag) {
      MC_VIEW.ox += e.clientX - MC_VIEW.lx; MC_VIEW.oy += e.clientY - MC_VIEW.ly;
      MC_VIEW.lx = e.clientX; MC_VIEW.ly = e.clientY; drawMcCanvas();
    }
  });
}

function fitView(cv, img, view) {
  cv.width = cv.clientWidth || 800; cv.height = cv.clientHeight || 580;
  if (!img) return;
  const s = Math.min((cv.width - 20) / img.width, (cv.height - 20) / img.height);
  view.scale = s;
  view.ox = (cv.width - img.width * s) / 2;
  view.oy = (cv.height - img.height * s) / 2;
}
function t1Zoom(f) { const cv = document.getElementById('t1-canvas'); T1_VIEW.ox = cv.width/2 - (cv.width/2 - T1_VIEW.ox)*f; T1_VIEW.oy = cv.height/2 - (cv.height/2 - T1_VIEW.oy)*f; T1_VIEW.scale *= f; drawTab1Canvas(); }
function t1ResetView() { fitView(document.getElementById('t1-canvas'), T1_IMG, T1_VIEW); drawTab1Canvas(); }

async function runTab1Analyze() {
  const inp = document.getElementById('t1-files');
  if (!inp.files.length) return toast('먼저 현미경 이미지를 선택하세요.', true);
  const btn = document.getElementById('t1-run-btn');
  btn.disabled = true; btn.textContent = '판독 중...';
  try {
    const filesArr = [];
    for (const f of Array.from(inp.files).slice(0, 6)) filesArr.push(await fileToBase64(f));
    const res = await apiPost('/api/analyze', {
      files: filesArr,
      model_mode: document.getElementById('t1-model').value,
      magnification: document.getElementById('t1-mag').value,
      optical_mode: document.getElementById('t1-opt').value,
      tiling_mode: document.getElementById('t1-tile').value,
      enable_vignette_crop: document.getElementById('t1-vig').checked,
      enable_hud_mask: document.getElementById('t1-hud').checked,
    });
    T1_LAST = {res, files: filesArr};
    renderTab1Results(res);
    document.getElementById('t1-send-t3').disabled = false;
    toast(`판독 완료 (${res.latency_ms} ms, ${res.model_mode})`);
  } catch (e) {
    toast('판독 오류: ' + e.message, true);
  } finally {
    btn.disabled = false; btn.textContent = '실시간 PAT 판독 실행';
  }
}

function renderTab1Results(r) {
  ADP_QUEUE = [];
  updateAdapterQueueUI();
  updateAdapterBadge(!!r.adapter_active);

  const bd = document.getElementById('t1-badges');
  const qcCls = (r.qc_status === 'REJECT_OUT_OF_FOCUS' || r.qc_status === 'FOV_ABSTAIN_REFOCUS_REQUIRED') ? 'err' : (r.qc_status === 'PASS_WITH_MAG_WARN' ? 'warn' : 'ok');
  const contCls = r.is_contaminated ? 'err' : 'ok';
  const medSt = r.media_cleanliness_status || 'CLEAN';
  const medCls = medSt === 'MEDIA_CHANGE_RECOMMENDED' ? 'err' : (medSt === 'MODERATE_DEBRIS' ? 'warn' : 'ok');
  const optMod = r.optical_modality || r.imaging_mode || 'CULTURE_PLATE';
  const cGrade = r.count_grade || (optMod === 'HEMOCYTOMETER_GRID' ? 'PRECISION_PLANAR' : 'PHASE_ESTIMATE');
  const gradeCls = cGrade === 'PRECISION_PLANAR' ? 'ok' : (cGrade === 'ABSTAINED_REFOCUS_REQUIRED' ? 'err' : 'info');
  const magReg = r.mag_regime || '10x_STANDARD';
  const magRegTxt = magReg === '5x_MACRO' ? '5x Macro (Nyquist Col)' : (magReg === '40x_HIGH_MAG' ? '40x Rescaled' : (magReg === 'ABSTAINED' ? 'Abstained' : '10x Standard'));
  const abstCnt = r.abstained_out_of_focus_count || 0;
  const isGrid = optMod === 'HEMOCYTOMETER_GRID';
  const gInfo = r.grid_info || {};
  const hConc = r.hemocytometer_concentration || gInfo || {};
  const hemoDiamOk = hConc.harmonic_guard_verified ? `D=${hConc.est_cell_diam_um}um OK` : (hConc.est_cell_diam_um ? `D=${hConc.est_cell_diam_um}um` : '');
  const concTxt = hConc.hemocytometer_calibrated && hConc.est_conc_total_cells_per_ml > 0
    ? ` | est. ${Math.round(hConc.est_conc_total_cells_per_ml).toLocaleString()} cells/mL (${hemoDiamOk})`
    : '';
  bd.innerHTML = [
    `<span class="pill ${qcCls}">QC: ${r.qc_status}</span>`,
    `<span class="pill ${gradeCls}">${cGrade} (${optMod})</span>`,
    `<span class="pill info">Regime: ${magRegTxt}</span>`,
    abstCnt > 0 ? `<span class="pill warn">Abstained Blur: ${abstCnt}</span>` : `<span class="pill ok">Abstained Blur: 0</span>`,
    isGrid ? `<span class="pill ok">Hemocytometer Verified (Pitch ${hConc.selected_pitch_px||gInfo.grid_pitch_px||'?'}px${concTxt})</span>` : '',
    `<span class="pill ${contCls}">${r.is_contaminated ? 'CONTAMINATED' : 'CLEAN'} (p=${r.conformal_p_value})</span>`,
    `<span class="pill ${medCls}">Media: ${medSt}</span>`,
    r.seamless_stitched ? `<span class="pill info">Full-FOV (${r.orig_width}x${r.orig_height})</span>` : `<span class="pill">${r.orig_width}x${r.orig_height}</span>`,
    r.letterbox_cropped ? `<span class="pill info">DualView Trimmed</span>` : '',
    r.vignette_cropped ? `<span class="pill info">Vignette Cropped</span>` : '',
    r.overlay_masked ? `<span class="pill info">HUD Masked ${r.overlay_masked_pct}%</span>` : '',
  ].join('');

  const sp = r.spread_live_count !== undefined ? r.spread_live_count : r.cell_count_live;
  const rn = r.rounded_live_count !== undefined ? r.rounded_live_count : 0;
  const rsi = r.rounding_stress_index_pct !== undefined ? r.rounding_stress_index_pct : 0;
  const tc = r.true_confluency_pct !== undefined ? r.true_confluency_pct : r.confluency_pct;
  const fd = r.fine_debris_count !== undefined ? r.fine_debris_count : 0;
  const medAr = r.median_aspect_ratio !== undefined ? Number(r.median_aspect_ratio) : 1.0;
  const spPct = r.spindle_elongation_pct !== undefined ? Number(r.spindle_elongation_pct) : 0.0;
  const sigS = r.sigma_sensor !== undefined ? Number(r.sigma_sensor) : 0.0;

  document.getElementById('k-pat-tot').textContent = `${r.cell_count_total} (보류 ${abstCnt})`;
  document.getElementById('k-pat-ld').textContent = r.sub_nyquist_abstained
    ? `5x Macro 군집 ${r.cell_count_total}개 | 생/사 세분화 보류 (D<18px)`
    : `Spread ${sp} | Round ${rn} | Dead ${r.cell_count_dead} | Abstained ${abstCnt}`;
  if (document.getElementById('k-opt-grade')) {
    document.getElementById('k-opt-grade').textContent = `${cGrade}`;
    document.getElementById('k-mag-regime').textContent = `${optMod} | ${magRegTxt}`;
  }
  document.getElementById('k-viab-rsi').textContent = r.sub_nyquist_abstained
    ? 'ABSTAIN (<18px)'
    : `${r.viability_pct.toFixed(1)}% / RSI ${rsi.toFixed(1)}%`;
  document.getElementById('k-viab-cmp').textContent = r.sub_nyquist_abstained
    ? 'Nyquist 해상 하한 미달 (군집 면적 전용)'
    : `PAT ${r.viability_pct.toFixed(1)}% vs CW ${r.closed_world_viability_pct.toFixed(1)}%`;
  document.getElementById('k-conf-deb').textContent = isGrid && hConc.est_conc_total_cells_per_ml > 0
    ? `${Math.round(hConc.est_conc_total_cells_per_ml).toLocaleString()} /mL`
    : `${tc.toFixed(1)}%`;
  document.getElementById('k-naive-sub').textContent = isGrid && hConc.est_conc_total_cells_per_ml > 0
    ? `Hemocytometer 물리 직경 ${hConc.est_cell_diam_um}um (${hConc.harmonic_guard_verified ? '검증 완료' : '추정'})`
    : `Naive ${r.naive_unfiltered_count} | DI ${r.debris_index.toFixed(3)}`;
  if (document.getElementById('k-morph-ar')) {
    document.getElementById('k-morph-ar').textContent = `AR ${medAr.toFixed(2)} | Spindle ${spPct.toFixed(1)}%`;
    document.getElementById('k-morph-sub').textContent = `StructC ${(r.global_nematic_coherency||0).toFixed(2)} | σ_1px ${sigS.toFixed(4)}`;
  }
  document.getElementById('k-fine-deb').textContent = `Fine ${fd} (${medSt})`;
  document.getElementById('k-deb-mic').textContent = `Coarse Deb ${r.debris_count} | Microbe ${r.microbe_count}`;
  document.getElementById('k-dcb').textContent = `간섭 구제: +${r.delta_count_bias_pct.toFixed(1)}% / ${r.delta_viability_bias_pp>=0?'+':''}${r.delta_viability_bias_pp.toFixed(1)}pp`;
  document.getElementById('k-pval').textContent = `Conformal p = ${r.conformal_p_value.toFixed(4)} | ${r.latency_ms} ms (${r.engine_version || 'v6.0'})`;
  document.getElementById('k-focus').textContent = `Focus LapVar: ${r.raw_laplacian_var} | Contrast SD: ${r.gray_contrast_std || '-'} | Status: ${r.fov_focus_status || r.qc_status}`;
  document.getElementById('k-lat').textContent = `${r.latency_ms} ms (${r.engine_version || 'v6.0'})`;

  T1_IMG = new Image();
  T1_IMG.onload = () => { fitView(document.getElementById('t1-canvas'), T1_IMG, T1_VIEW); drawTab1Canvas(); };
  T1_IMG.src = r.base_image_url;

  if (r.heatmap_url) {
    T1_HM = new Image();
    T1_HM.onload = () => drawTab1Canvas();
    T1_HM.src = r.heatmap_url;
  } else { T1_HM = null; }
}

function drawTab1Canvas() {
  const cv = document.getElementById('t1-canvas');
  if (!cv || !cv.clientWidth) return;
  if (cv.width !== cv.clientWidth || cv.height !== cv.clientHeight) { cv.width = cv.clientWidth; cv.height = cv.clientHeight; }
  const ctx = cv.getContext('2d');
  ctx.fillStyle = '#070a0f'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!T1_IMG || !T1_LAST) return;

  const r = T1_LAST.res;
  const ds = r.display_scale || 1.0;
  const isV4 = String(r.engine_version || '').startsWith('v4') || String(r.engine_version || '').startsWith('v5') || String(r.engine_version || '').startsWith('v6');

  ctx.save();
  ctx.translate(T1_VIEW.ox, T1_VIEW.oy);
  ctx.scale(T1_VIEW.scale, T1_VIEW.scale);
  ctx.drawImage(T1_IMG, 0, 0);

  const hmOp = parseInt(document.getElementById('op-hm').value, 10) / 100.0;
  if (T1_HM && hmOp > 0.01) {
    ctx.globalAlpha = hmOp;
    ctx.drawImage(T1_HM, 0, 0, T1_IMG.width, T1_IMG.height);
    ctx.globalAlpha = 1.0;
  }

  const ovOp = parseInt(document.getElementById('op-ov').value, 10) / 100.0;
  const showAbstain = document.getElementById('ly-abstain') && document.getElementById('ly-abstain').checked;
  if (ovOp > 0.01 && showAbstain && r.abstained_objects && r.abstained_objects.length) {
    ctx.save();
    ctx.globalAlpha = ovOp * 0.78;
    ctx.fillStyle = 'rgba(148,163,184,0.18)';
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = Math.max(0.85, 1.35 / T1_VIEW.scale);
    ctx.setLineDash([4 / T1_VIEW.scale, 3 / T1_VIEW.scale]);
    for (const ab of r.abstained_objects) {
      if (ab.contour && ab.contour.length >= 3) {
        ctx.beginPath();
        ctx.moveTo(ab.contour[0][0] * ds, ab.contour[0][1] * ds);
        for (let i = 1; i < ab.contour.length; i++) ctx.lineTo(ab.contour[i][0] * ds, ab.contour[i][1] * ds);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else if (ab.cx !== undefined && ab.cy !== undefined) {
        ctx.beginPath();
        ctx.arc(ab.cx * ds, ab.cy * ds, Math.max(4, (ab.r || 10) * ds), 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  const showConfl = document.getElementById('ly-confl') && document.getElementById('ly-confl').checked;
  if (ovOp > 0.01 && showConfl && r.confluency_polygons && r.confluency_polygons.length) {
    ctx.save();
    ctx.globalAlpha = ovOp * 0.72;
    ctx.strokeStyle = '#5eead4';
    ctx.lineWidth = Math.max(0.9, 1.4 / T1_VIEW.scale);
    ctx.setLineDash([5 / T1_VIEW.scale, 4 / T1_VIEW.scale]);
    for (const poly of r.confluency_polygons) {
      if (poly.length < 3) continue;
      ctx.beginPath();
      ctx.moveTo(poly[0][0] * ds, poly[0][1] * ds);
      for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i][0] * ds, poly[i][1] * ds);
      ctx.closePath();
      ctx.stroke();
    }
    ctx.restore();
  }

  // Unified class mapping: v4 uses {1:Spread, 2:Rounded, 3:Dead, 4:CoarseDeb, 5:Microbe}; v3 uses {1:Live, 2:Dead, 3:Deb, 4:Microbe}
  const showV4 = {
    1: document.getElementById('ly-spread').checked,
    2: document.getElementById('ly-round').checked,
    3: document.getElementById('ly-dead').checked,
    4: document.getElementById('ly-deb').checked,
    5: document.getElementById('ly-mic').checked,
  };
  const fillsV4 = {1:'rgba(75,225,85,0.24)', 2:'rgba(234,179,8,0.28)', 3:'rgba(255,145,30,0.34)', 4:'rgba(45,205,235,0.34)', 5:'rgba(245,66,66,0.38)'};
  const edgesV4 = {1:'#b8ffbe', 2:'#fde047', 3:'#ffd08a', 4:'#a8f2ff', 5:'#ff9e9e'};
  const dotsV4  = {1:'#ffffff', 2:'#facc15', 3:'#ffb703', 4:'#00f5d4', 5:'#ff4d4d'};

  if (ovOp > 0.01 && r.objects) {
    ctx.globalAlpha = ovOp;
    const lw = Math.max(0.65, 1.1 / T1_VIEW.scale);
    const dotR = Math.max(1.3, 2.0 / T1_VIEW.scale);
    for (const o of r.objects) {
      const cKey = isV4 ? o.cls : (o.cls === 1 ? 1 : (o.cls === 2 ? 3 : (o.cls === 3 ? 4 : 5)));
      if (!showV4[cKey]) continue;
      if (o.contour && o.contour.length >= 3) {
        ctx.beginPath();
        ctx.moveTo(o.contour[0][0] * ds, o.contour[0][1] * ds);
        for (let i = 1; i < o.contour.length; i++) ctx.lineTo(o.contour[i][0] * ds, o.contour[i][1] * ds);
        ctx.closePath();
        ctx.fillStyle = fillsV4[cKey]; ctx.fill();
        ctx.strokeStyle = edgesV4[cKey]; ctx.lineWidth = lw; ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(o.cx * ds, o.cy * ds, dotR * 1.4, 0, Math.PI * 2);
      ctx.fillStyle = '#0c1017'; ctx.fill();
      ctx.beginPath();
      ctx.arc(o.cx * ds, o.cy * ds, dotR, 0, Math.PI * 2);
      ctx.fillStyle = dotsV4[cKey]; ctx.fill();
    }

    // Fine Particulate Debris (2..17px) micro-dots
    if (document.getElementById('ly-fine').checked && r.fine_debris_points && r.fine_debris_points.length) {
      const fr = Math.max(1.5, 2.5 / T1_VIEW.scale);
      ctx.strokeStyle = '#67e8f9';
      ctx.lineWidth = Math.max(0.7, 1.0 / T1_VIEW.scale);
      for (const fp of r.fine_debris_points) {
        ctx.beginPath();
        ctx.arc(fp.cx * ds, fp.cy * ds, Math.max(fr, (fp.r || 2) * ds), 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // Active Calibration clicked highlights (magenta ring)
    if (ADP_QUEUE.length) {
      ctx.strokeStyle = '#f472b6';
      ctx.lineWidth = Math.max(2.0, 3.0 / T1_VIEW.scale);
      for (const q of ADP_QUEUE) {
        ctx.beginPath();
        ctx.arc(q.cx * ds, q.cy * ds, Math.max(8, 12 / T1_VIEW.scale), 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1.0;
  }
  ctx.restore();
}

function onAdapterModeToggle() {
  const on = document.getElementById('adp-mode').checked;
  const cv = document.getElementById('t1-canvas');
  cv.style.cursor = on ? 'crosshair' : 'grab';
  if (on) toast('Active Calibration 켜짐: 오분류 객체를 클릭한 뒤 [어댑터 학습]을 누르세요 (Shift+드래그 팬).');
}
function updateAdapterQueueUI() {
  const el = document.getElementById('adp-cnt');
  const btn = document.getElementById('adp-train-btn');
  if (el) el.textContent = `교정 ${ADP_QUEUE.length}건`;
  if (btn) btn.disabled = ADP_QUEUE.length === 0;
}
function clearAdapterQueue() { ADP_QUEUE = []; updateAdapterQueueUI(); drawTab1Canvas(); }

async function runAdapterCalibrate() {
  if (!ADP_QUEUE.length) return toast('먼저 교정할 객체를 클릭하세요.', true);
  const btn = document.getElementById('adp-train-btn');
  btn.disabled = true; btn.textContent = '어댑터 학습 중...';
  try {
    const res = await apiPost('/api/adapter/calibrate', {
      corrections: ADP_QUEUE.map(q => ({obj_idx: q.obj_idx, target_cls: q.target_cls})),
      steps: 120,
    });
    updateAdapterBadge(true);
    toast(`Lab Adapter 학습 완료 (${res.elapsed_sec}s): 교정 정확도 ${res.user_acc_before_pct}%→${res.user_acc_after_pct}%, 기존 지식 보존 ${res.replay_retention_after_pct}%`);
    ADP_QUEUE = []; updateAdapterQueueUI();
    await runTab1Analyze();
  } catch (e) {
    toast('어댑터 학습 오류: ' + e.message, true);
  } finally {
    btn.disabled = ADP_QUEUE.length === 0;
    btn.textContent = '어댑터 학습 (<15초)';
  }
}

async function runAdapterReset() {
  if (!confirm('저장된 실험실 전용 Continual Lab Adapter를 초기화하고 기본 PAT v4.0으로 되돌릴까요?')) return;
  try {
    await apiPost('/api/adapter/reset', {});
    updateAdapterBadge(false);
    ADP_QUEUE = []; updateAdapterQueueUI();
    toast('Lab Adapter가 기본 PAT v4.0 상태로 초기화되었습니다.');
    if (T1_LAST) await runTab1Analyze();
  } catch (e) { toast('초기화 오류: ' + e.message, true); }
}

function sendTab1ToTab3() {
  if (!T1_LAST) return;
  document.querySelectorAll('nav.tabs button')[2].click();
  importTab1ToManualClick();
  toast('Tab 1 영상을 Tab 3 수동 계수기로 전송했습니다.');
}

// ---------------- TAB 2: OPTICAL RULER CALIBRATION ----------------
function setupTab2Interactions() {
  document.getElementById('t2-file').onchange = async e => {
    const f = e.target.files[0]; if (!f) return;
    document.getElementById('t2-fname').textContent = f.name;
    try {
      const b = await fileToBase64(f);
      const d = await apiPost('/api/decode_preview', b);
      T2_META = d; T2_PTS = [];
      T2_IMG = new Image();
      T2_IMG.onload = () => { fitView(document.getElementById('t2-canvas'), T2_IMG, T2_VIEW); drawTab2Canvas(); updateCalibPreview(); };
      T2_IMG.src = d.image_url;
    } catch (err) { toast('이미지 디코딩 실패: ' + err.message, true); }
  };

  const cv = document.getElementById('t2-canvas');
  cv.addEventListener('contextmenu', e => e.preventDefault());
  cv.addEventListener('wheel', e => {
    e.preventDefault();
    const rect = cv.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const f = e.deltaY < 0 ? 1.18 : 0.85;
    T2_VIEW.ox = mx - (mx - T2_VIEW.ox) * f; T2_VIEW.oy = my - (my - T2_VIEW.oy) * f;
    T2_VIEW.scale = Math.max(0.2, Math.min(16, T2_VIEW.scale * f));
    drawTab2Canvas();
  }, {passive:false});

  cv.onmousedown = e => {
    if (e.button === 2 || e.shiftKey) {
      T2_VIEW.drag = true; T2_VIEW.lx = e.clientX; T2_VIEW.ly = e.clientY; return;
    }
    if (!T2_IMG || !T2_META) return;
    const rect = cv.getBoundingClientRect();
    const ix = (e.clientX - rect.left - T2_VIEW.ox) / T2_VIEW.scale;
    const iy = (e.clientY - rect.top - T2_VIEW.oy) / T2_VIEW.scale;
    const ox = ix / (T2_META.display_scale || 1.0);
    const oy = iy / (T2_META.display_scale || 1.0);
    if (T2_PTS.length >= 2) T2_PTS = [];
    T2_PTS.push([ox, oy]);
    drawTab2Canvas(); updateCalibPreview();
  };
}
function t2Zoom(f) { const cv = document.getElementById('t2-canvas'); T2_VIEW.ox = cv.width/2 - (cv.width/2 - T2_VIEW.ox)*f; T2_VIEW.oy = cv.height/2 - (cv.height/2 - T2_VIEW.oy)*f; T2_VIEW.scale *= f; drawTab2Canvas(); }
function t2ResetView() { fitView(document.getElementById('t2-canvas'), T2_IMG, T2_VIEW); drawTab2Canvas(); }
function setCalibUm(v) { document.getElementById('t2-um').value = v; updateCalibPreview(); }
function resetCalibPoints() { T2_PTS = []; drawTab2Canvas(); updateCalibPreview(); }

function drawTab2Canvas() {
  const cv = document.getElementById('t2-canvas');
  if (!cv || !cv.clientWidth) return;
  if (cv.width !== cv.clientWidth || cv.height !== cv.clientHeight) { cv.width = cv.clientWidth; cv.height = cv.clientHeight; }
  const ctx = cv.getContext('2d');
  ctx.fillStyle = '#070a0f'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!T2_IMG || !T2_META) return;
  const ds = T2_META.display_scale || 1.0;
  ctx.save(); ctx.translate(T2_VIEW.ox, T2_VIEW.oy); ctx.scale(T2_VIEW.scale, T2_VIEW.scale);
  ctx.drawImage(T2_IMG, 0, 0);
  if (T2_PTS.length === 2) {
    ctx.beginPath(); ctx.moveTo(T2_PTS[0][0]*ds, T2_PTS[0][1]*ds); ctx.lineTo(T2_PTS[1][0]*ds, T2_PTS[1][1]*ds);
    ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = Math.max(1.5, 2.5/T2_VIEW.scale); ctx.stroke();
  }
  const r = Math.max(3, 6/T2_VIEW.scale);
  T2_PTS.forEach((p, idx) => {
    ctx.beginPath(); ctx.arc(p[0]*ds, p[1]*ds, r, 0, Math.PI*2);
    ctx.fillStyle = idx===0 ? '#4be155' : '#ff911e'; ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5/T2_VIEW.scale; ctx.stroke();
  });
  ctx.restore();
}

function updateCalibPreview() {
  if (!T2_META || T2_PTS.length < 2) {
    document.getElementById('t2-preview').textContent = T2_PTS.length===1 ? '두 번째 기준점(P2)을 클릭하세요' : '캔버스에서 기준선 두 점을 클릭하세요';
    return;
  }
  const dx = T2_PTS[1][0] - T2_PTS[0][0], dy = T2_PTS[1][1] - T2_PTS[0][1];
  const dist = Math.hypot(dx, dy);
  const um = parseFloat(document.getElementById('t2-um').value) || 250;
  const umPerPx = um / Math.max(1e-6, dist);
  const fovW = umPerPx * T2_META.orig_width, fovH = umPerPx * T2_META.orig_height;
  const areaMm2 = (fovW * fovH) / 1e6;
  document.getElementById('t2-preview').textContent = `${umPerPx.toFixed(4)} um/px  |  FOV: ${areaMm2.toFixed(4)} mm²`;
  document.getElementById('t2-preview-sub').textContent = `Pixel 거리: ${dist.toFixed(1)} px | 실제 시야: ${fovW.toFixed(0)} x ${fovH.toFixed(0)} um (${T2_META.orig_width}x${T2_META.orig_height} px)`;
}

async function saveOpticalProfile() {
  if (!T2_META || T2_PTS.length < 2) return toast('먼저 격자 사진에서 두 점을 클릭하세요.', true);
  try {
    const rec = await apiPost('/api/profiles', {
      profile_name: document.getElementById('t2-name').value,
      magnification: document.getElementById('t2-mag').value,
      optical_mode: document.getElementById('t2-opt').value,
      point1: T2_PTS[0], point2: T2_PTS[1],
      known_length_um: parseFloat(document.getElementById('t2-um').value),
      image_width_px: T2_META.orig_width, image_height_px: T2_META.orig_height,
    });
    toast(`보정 프로필 저장 완료: ${rec.profile_name} (${rec.um_per_px} um/px)`);
    await refreshProfiles();
  } catch (e) { toast('저장 오류: ' + e.message, true); }
}

async function refreshProfiles() {
  PROFILES = await (await fetch('/api/profiles')).json();
  document.getElementById('hdr-profiles').textContent = `Profiles: ${PROFILES.length}`;
  const tb = document.querySelector('#t2-prof-tbl tbody');
  tb.innerHTML = PROFILES.map(p => `<tr><td>${p.profile_name}</td><td>${p.magnification}</td><td>${p.um_per_px}</td><td>${p.fov_area_mm2}</td><td><button class="btn sm danger" onclick="delProfile('${p.profile_name}')">삭제</button></td></tr>`).join('');
  const sel = document.getElementById('t3-profile');
  const cur = sel.value;
  sel.innerHTML = `<option value="">-- 직접 입력 --</option>` + PROFILES.map(p => `<option value="${p.profile_name}">${p.profile_name} (${p.magnification}, ${p.fov_area_mm2} mm²)</option>`).join('');
  if (cur) sel.value = cur;
}

async function delProfile(name) {
  await apiPost('/api/profiles/delete', {profile_name: name});
  toast('프로필 삭제됨'); await refreshProfiles();
}

// ---------------- TAB 3: MULTI-FOV, HEMO, BEFORE-AFTER, MANUAL CLICK, LEDGER ----------------
function onVesselChange() {
  const v = document.getElementById('t3-vessel').value;
  if (VESSEL_MAP[v]) document.getElementById('t3-vessel-area').value = VESSEL_MAP[v];
  recalcTab3Live();
}
function onProfileSelect() {
  const nm = document.getElementById('t3-profile').value;
  const p = PROFILES.find(x => x.profile_name === nm);
  if (p) {
    document.getElementById('t3-fov-mm2').value = p.fov_area_mm2;
    document.getElementById('t3-mag').value = p.magnification;
  }
  recalcTab3Live();
}

document.getElementById('t3-multi-files').onchange = e => {
  const fs = Array.from(e.target.files).slice(0, 5);
  document.getElementById('t3-multi-names').textContent = fs.length ? `${fs.length}장 선택됨: ${fs.map(x=>x.name).join(', ')}` : '';
};

async function runTab3MultiFov() {
  const inp = document.getElementById('t3-multi-files');
  if (!inp.files.length) return toast('1~5장의 FOV 사진을 선택하세요.', true);
  try {
    const filesArr = [];
    for (const f of Array.from(inp.files).slice(0, 5)) filesArr.push(await fileToBase64(f));
    const res = await apiPost('/api/well/analyze_multi_fov', {
      well_id: document.getElementById('t3-well').value,
      files: filesArr,
      magnification: document.getElementById('t3-mag').value,
      optical_mode: document.getElementById('t3-opt').value,
      fov_area_mm2: parseFloat(document.getElementById('t3-fov-mm2').value) || 0.25,
      vessel_area_cm2: parseFloat(document.getElementById('t3-vessel-area').value) || 1.9,
    });
    T3_MULTI_RES = res;
    recalcTab3Live();
    toast(`${res.agg.n_fovs}개 FOV 분석 및 SHA-256 원본 백업 완료`);
  } catch (e) { toast('다중 FOV 분석 오류: ' + e.message, true); }
}

function recalcTab3Live() {
  const fovMm2 = parseFloat(document.getElementById('t3-fov-mm2').value) || 0;
  const vArea = parseFloat(document.getElementById('t3-vessel-area').value) || 1.9;
  if (T3_MULTI_RES) {
    const a = T3_MULTI_RES.agg;
    const dens = fovMm2 > 0 ? (a.pat_cells_per_fov_mean / (fovMm2 / 100.0)) : 0;
    const wellTot = dens * vArea;
    document.getElementById('t3-pat-fov').textContent = `${a.pat_cells_per_fov_mean.toFixed(1)} ± ${a.pat_cells_per_fov_sd.toFixed(1)}`;
    document.getElementById('t3-pat-dens').textContent = dens ? Math.round(dens).toLocaleString() : '-';
    document.getElementById('t3-pat-well').textContent = wellTot ? Math.round(wellTot).toLocaleString() : '-';
    document.getElementById('t3-pat-viab').textContent = `${a.pat_viability_pct.toFixed(1)}% | Confl ${(a.true_confluency_pct||0).toFixed(1)}% | ${a.media_cleanliness_status||'CLEAN'} | ${a.is_contaminated?'오염':'청정'}`;
  }
  const hl = parseFloat(document.getElementById('h-live').value);
  const hd = parseFloat(document.getElementById('h-dead').value) || 0;
  if (!isNaN(hl)) {
    const sq = parseFloat(document.getElementById('h-sq').value) || 4;
    const dil = parseFloat(document.getElementById('h-dil').value) || 2;
    const vol = parseFloat(document.getElementById('h-vol').value) || 1;
    const tot = hl + hd;
    const conc = (tot / sq) * dil * 1e4;
    const totW = conc * vol;
    const dens = totW / Math.max(1e-6, vArea);
    const viab = tot > 0 ? (100 * hl / tot) : 0;
    document.getElementById('h-conc').textContent = Math.round(conc).toLocaleString();
    document.getElementById('h-dens').textContent = Math.round(dens).toLocaleString();
    document.getElementById('h-tot').textContent = Math.round(totW).toLocaleString();
    document.getElementById('h-viab').textContent = `${viab.toFixed(1)}%`;
  }
}

async function saveMultiFovToLedger() {
  if (!T3_MULTI_RES) return toast('먼저 다중 FOV PAT 분석을 실행하세요.', true);
  const nm = document.getElementById('t3-profile').value;
  const p = PROFILES.find(x => x.profile_name === nm);
  const hlStr = document.getElementById('h-live').value.trim();
  const payload = {
    record_type: 'multi_fov_well',
    well_id: document.getElementById('t3-well').value,
    cell_line: document.getElementById('t3-line').value,
    time_hours: document.getElementById('t3-time-h').value.trim(),
    optical_mode: document.getElementById('t3-opt').value,
    vessel_type: document.getElementById('t3-vessel').value,
    vessel_area_cm2: parseFloat(document.getElementById('t3-vessel-area').value) || 1.9,
    profile_name: nm || 'manual',
    magnification: document.getElementById('t3-mag').value,
    um_per_px: p ? p.um_per_px : '',
    fov_area_mm2: parseFloat(document.getElementById('t3-fov-mm2').value) || 0.25,
    agg: T3_MULTI_RES.agg,
    raw_image_files: T3_MULTI_RES.backup_files,
    raw_image_sha256s: T3_MULTI_RES.backup_sha256s,
    gt_source: hlStr !== '' ? 'hemocytometer' : 'none',
    hemo_live: hlStr !== '' ? parseFloat(hlStr) : null,
    hemo_dead: hlStr !== '' ? (parseFloat(document.getElementById('h-dead').value) || 0) : null,
    hemo_squares: parseFloat(document.getElementById('h-sq').value) || 4,
    hemo_dilution: parseFloat(document.getElementById('h-dil').value) || 2,
    hemo_volume_ml: parseFloat(document.getElementById('h-vol').value) || 1,
    notes: document.getElementById('t3-notes').value,
  };
  try {
    await apiPost('/api/ledger/add', payload);
    toast('원장(wetlab_master_ledger.csv)에 안전하게 저장되었습니다.');
    await refreshLedger();
  } catch (e) { toast('원장 저장 오류: ' + e.message, true); }
}

async function runBeforeAfter() {
  const fb = document.getElementById('ba-before').files[0];
  const fa = document.getElementById('ba-after').files[0];
  if (!fb || !fa) return toast('투입 전/후 두 이미지를 모두 선택하세요.', true);
  try {
    const res = await apiPost('/api/well/before_after', {
      well_id: document.getElementById('t3-well').value,
      before_file: await fileToBase64(fb),
      after_file: await fileToBase64(fa),
      magnification: document.getElementById('t3-mag').value,
      optical_mode: document.getElementById('t3-opt').value,
    });
    T3_BA_RES = res;
    document.getElementById('ba-pat-res').textContent = `${res.before.cell_count_total} → ${res.after.cell_count_total} (Δ${res.pat_drift_pct.toFixed(1)}%)`;
    document.getElementById('ba-cw-res').textContent = `Naive: ${res.before.naive_unfiltered_count} → ${res.after.naive_unfiltered_count} (Δ${res.cw_drift_pct.toFixed(1)}%)`;
    document.getElementById('ba-clear-res').textContent = `${res.debris_clearance_pct >= 0 ? '+' : ''}${res.debris_clearance_pct.toFixed(1)}%`;
    document.getElementById('ba-deb-sub').textContent = `총 파편(Coarse+Fine): ${res.before_total_debris} → ${res.after_total_debris}`;
    document.getElementById('ba-viab-res').textContent = `${res.before.viability_pct.toFixed(1)}% → ${res.after.viability_pct.toFixed(1)}% | Confl ${(res.before_true_confluency_pct||0).toFixed(1)}% → ${(res.after_true_confluency_pct||0).toFixed(1)}%`;
    const fdr = Number(res.optical_focus_drift_pct || 0);
    const cdr = Number(res.optical_contrast_drift_pct || 0);
    const drWarn = res.optical_drift_warning ? ' ⚠ Optical Drift!' : ' (Optically Stable)';
    document.getElementById('ba-status-sub').textContent = `배지: ${res.before_media_status} → ${res.after_media_status} | FocusΔ ${fdr>=0?'+':''}${fdr.toFixed(1)}% / ContrastΔ ${cdr>=0?'+':''}${cdr.toFixed(1)}%${drWarn}`;
    toast('전·후 대조 및 파편 제거율 분석 완료');
  } catch (e) { toast('전·후 대조 오류: ' + e.message, true); }
}

async function saveBeforeAfterToLedger() {
  if (!T3_BA_RES) return toast('먼저 전·후 비교를 실행하세요.', true);
  try {
    const r = T3_BA_RES;
    await apiPost('/api/ledger/add', {
      record_type: 'paired_before_after',
      well_id: document.getElementById('t3-well').value,
      cell_line: document.getElementById('t3-line').value,
      optical_mode: document.getElementById('t3-opt').value,
      vessel_type: document.getElementById('t3-vessel').value,
      vessel_area_cm2: parseFloat(document.getElementById('t3-vessel-area').value) || 1.9,
      profile_name: document.getElementById('t3-profile').value || 'manual',
      magnification: document.getElementById('t3-mag').value,
      fov_area_mm2: parseFloat(document.getElementById('t3-fov-mm2').value) || 0.25,
      gt_source: 'before_after',
      before_pat_count: r.before.cell_count_total,
      after_pat_count: r.after.cell_count_total,
      before_naive_count: r.before.naive_unfiltered_count,
      after_naive_count: r.after.naive_unfiltered_count,
      before_pat_viab_pct: r.before.viability_pct,
      after_pat_viab_pct: r.after.viability_pct,
      debris_clearance_pct: r.debris_clearance_pct,
      time_hours: document.getElementById('t3-time-h').value.trim(),
      gt_cells_per_fov: r.before.cell_count_total,
      gt_viability_pct: r.before.viability_pct,
      agg: {
        n_fovs: 2, pat_cells_per_fov_mean: r.after.cell_count_total, pat_cells_per_fov_sd: 0,
        naive_cells_per_fov_mean: r.after.naive_unfiltered_count,
        pat_viability_pct: r.after.viability_pct, cw_viability_pct: r.after.closed_world_viability_pct,
        debris_count_mean: r.after.debris_count, debris_index_mean: r.after.debris_index,
        d_count_bias_pct: r.after.delta_count_bias_pct, d_viab_bias_pp: r.after.delta_viability_bias_pp,
        is_contaminated: r.after.is_contaminated, min_conformal_p: r.after.conformal_p_value,
      },
      raw_image_files: r.backup_files,
      raw_image_sha256s: r.backup_sha256s,
      notes: document.getElementById('t3-notes').value || 'Paired Before-After',
    });
    toast('전·후 대조 레코드가 원장에 저장되었습니다.');
    await refreshLedger();
  } catch (e) { toast('저장 오류: ' + e.message, true); }
}

// Manual Click Counter
function setupMcInteractions() {
  const cv = document.getElementById('mc-canvas');
  cv.addEventListener('contextmenu', e => e.preventDefault());
  cv.addEventListener('wheel', e => {
    e.preventDefault();
    const rect = cv.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const f = e.deltaY < 0 ? 1.18 : 0.85;
    MC_VIEW.ox = mx - (mx - MC_VIEW.ox) * f; MC_VIEW.oy = my - (my - MC_VIEW.oy) * f;
    MC_VIEW.scale = Math.max(0.2, Math.min(12, MC_VIEW.scale * f));
    drawMcCanvas();
  }, {passive:false});
  cv.onmousedown = e => {
    if (e.shiftKey || e.button === 1) { MC_VIEW.drag = true; MC_VIEW.lx = e.clientX; MC_VIEW.ly = e.clientY; return; }
    if (!MC_IMG) return;
    const rect = cv.getBoundingClientRect();
    const ix = (e.clientX - rect.left - MC_VIEW.ox) / MC_VIEW.scale;
    const iy = (e.clientY - rect.top - MC_VIEW.oy) / MC_VIEW.scale;
    const cls = e.button === 2 ? 'dead' : MC_MODE;
    MC_PTS.push({x: ix, y: iy, cls});
    updateMcStats(); drawMcCanvas();
  };
}
function setMcMode(m) { MC_MODE = m; toast(`클릭 모드: ${m.toUpperCase()}`); }
function mcUndo() { MC_PTS.pop(); updateMcStats(); drawMcCanvas(); }
function mcClear() { MC_PTS = []; updateMcStats(); drawMcCanvas(); }

async function loadManualClickFile() {
  const f = document.getElementById('mc-file').files[0];
  if (!f) return toast('이미지를 선택하세요.', true);
  try {
    const b = await fileToBase64(f);
    const res = await apiPost('/api/analyze', {files: [b], model_mode: 'auto', enable_hud_mask: false, magnification: document.getElementById('t3-mag').value});
    MC_RES = {res, file: b}; MC_PTS = [];
    MC_IMG = new Image();
    MC_IMG.onload = () => { fitView(document.getElementById('mc-canvas'), MC_IMG, MC_VIEW); drawMcCanvas(); updateMcStats(); };
    MC_IMG.src = res.base_image_url;
  } catch (e) { toast('로드 실패: ' + e.message, true); }
}

function importTab1ToManualClick() {
  if (!T1_LAST) return toast('Tab 1에서 먼저 이미지를 판독하세요.', true);
  MC_RES = {res: T1_LAST.res, file: T1_LAST.files[0]}; MC_PTS = [];
  MC_IMG = new Image();
  MC_IMG.onload = () => { fitView(document.getElementById('mc-canvas'), MC_IMG, MC_VIEW); drawMcCanvas(); updateMcStats(); };
  MC_IMG.src = T1_LAST.res.base_image_url;
}

function updateMcStats() {
  const l = MC_PTS.filter(p => p.cls === 'live').length;
  const d = MC_PTS.filter(p => p.cls === 'dead').length;
  const t = l + d;
  document.getElementById('mc-counts').textContent = `${l} / ${d}`;
  document.getElementById('mc-viab').textContent = `Total: ${t} | Viab: ${t>0?(100*l/t).toFixed(1):'-'}%`;
  if (MC_RES) {
    document.getElementById('mc-pat').textContent = `${MC_RES.res.cell_count_total} (${MC_RES.res.viability_pct.toFixed(1)}%)`;
    document.getElementById('mc-pat-sub').textContent = `Naive: ${MC_RES.res.naive_unfiltered_count} | dCntBias: +${MC_RES.res.delta_count_bias_pct}%`;
  }
}

function drawMcCanvas() {
  const cv = document.getElementById('mc-canvas');
  if (!cv || !cv.clientWidth) return;
  if (cv.width !== cv.clientWidth || cv.height !== cv.clientHeight) { cv.width = cv.clientWidth; cv.height = cv.clientHeight; }
  const ctx = cv.getContext('2d');
  ctx.fillStyle = '#070a0f'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!MC_IMG) return;
  ctx.save(); ctx.translate(MC_VIEW.ox, MC_VIEW.oy); ctx.scale(MC_VIEW.scale, MC_VIEW.scale);
  ctx.drawImage(MC_IMG, 0, 0);
  const r = Math.max(3, 5/MC_VIEW.scale);
  for (const p of MC_PTS) {
    ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI*2);
    ctx.fillStyle = p.cls === 'live' ? '#4be155' : '#ff911e'; ctx.fill();
    ctx.strokeStyle = '#000'; ctx.lineWidth = 1.4/MC_VIEW.scale; ctx.stroke();
  }
  ctx.restore();
}

async function saveManualClickToLedger() {
  if (!MC_RES) return toast('먼저 계수할 FOV를 로드하세요.', true);
  const l = MC_PTS.filter(p => p.cls === 'live').length;
  const d = MC_PTS.filter(p => p.cls === 'dead').length;
  const t = l + d;
  if (t < 1) return toast('최소 1개 이상 세포를 클릭하세요.', true);
  try {
    const r = MC_RES.res;
    await apiPost('/api/ledger/add', {
      record_type: 'manual_click_fov',
      well_id: document.getElementById('t3-well').value,
      cell_line: document.getElementById('t3-line').value,
      optical_mode: document.getElementById('t3-opt').value,
      vessel_type: document.getElementById('t3-vessel').value,
      vessel_area_cm2: parseFloat(document.getElementById('t3-vessel-area').value) || 1.9,
      profile_name: document.getElementById('t3-profile').value || 'manual',
      magnification: r.estimated_magnification,
      fov_area_mm2: parseFloat(document.getElementById('t3-fov-mm2').value) || 0.25,
      gt_source: 'manual_click',
      gt_cells_per_fov: t,
      gt_viability_pct: +(100.0 * l / t).toFixed(2),
      agg: {
        n_fovs: 1, pat_cells_per_fov_mean: r.cell_count_total, pat_cells_per_fov_sd: 0,
        naive_cells_per_fov_mean: r.naive_unfiltered_count,
        pat_viability_pct: r.viability_pct, cw_viability_pct: r.closed_world_viability_pct,
        debris_count_mean: r.debris_count, debris_index_mean: r.debris_index,
        d_count_bias_pct: r.delta_count_bias_pct, d_viab_bias_pp: r.delta_viability_bias_pp,
        is_contaminated: r.is_contaminated, min_conformal_p: r.conformal_p_value,
      },
      backup_raw_file: MC_RES.file,
      notes: `Manual click GT: Live=${l}, Dead=${d}`,
    });
    toast(`수동 계수 FOV 정답(Total=${t}) 원장 저장 완료`);
    await refreshLedger();
  } catch (e) { toast('저장 오류: ' + e.message, true); }
}

// Ledger table CRUD
async function refreshLedger() {
  LEDGER = await (await fetch('/api/ledger')).json();
  document.getElementById('hdr-ledger').textContent = `Ledger: ${LEDGER.length} rows`;
  const tb = document.querySelector('#ledger-tbl tbody');
  tb.innerHTML = LEDGER.map(r => `<tr>
    <td style="font-family:monospace;font-size:11px;">${r.record_id}</td>
    <td>${r.record_type}</td><td>${r.well_id}</td><td>${r.cell_line}</td><td>${r.vessel_type} (${r.vessel_area_cm2})</td>
    <td>${r.n_fovs}</td><td>${r.pat_cells_per_fov_mean}</td><td>${r.pat_density_cells_cm2}</td>
    <td>${r.gt_density_cells_cm2 || '-'}</td><td>${r.gt_cells_per_fov || '-'}</td>
    <td>${r.pat_viability_pct}%</td><td>${r.gt_viability_pct ? r.gt_viability_pct+'%' : '-'}</td>
    <td>+${r.d_count_bias_pct}%</td><td>${String(r.is_contaminated)==='True'||r.is_contaminated===true?'⚠️':'OK'}</td>
    <td style="white-space:nowrap;">
      <button class="btn sm" onclick="openEditModal('${r.record_id}')">수정</button>
      <button class="btn sm danger" onclick="delLedger('${r.record_id}')">삭제</button>
    </td>
  </tr>`).join('');
}

function openEditModal(id) {
  const r = LEDGER.find(x => x.record_id === id); if (!r) return;
  document.getElementById('ed-id').value = id;
  document.getElementById('ed-well').value = r.well_id || '';
  document.getElementById('ed-line').value = r.cell_line || '';
  document.getElementById('ed-hl').value = r.hemo_live || '';
  document.getElementById('ed-hd').value = r.hemo_dead || '';
  document.getElementById('ed-gtf').value = r.gt_cells_per_fov || '';
  document.getElementById('ed-gtv').value = r.gt_viability_pct || '';
  document.getElementById('ed-notes').value = r.notes || '';
  document.getElementById('edit-modal').classList.add('open');
}
function closeEditModal() { document.getElementById('edit-modal').classList.remove('open'); }
async function submitEditLedger() {
  const id = document.getElementById('ed-id').value;
  await apiPost('/api/ledger/update', {
    record_id: id,
    updates: {
      well_id: document.getElementById('ed-well').value,
      cell_line: document.getElementById('ed-line').value,
      hemo_live: document.getElementById('ed-hl').value,
      hemo_dead: document.getElementById('ed-hd').value,
      gt_cells_per_fov: document.getElementById('ed-gtf').value,
      gt_viability_pct: document.getElementById('ed-gtv').value,
      notes: document.getElementById('ed-notes').value,
    }
  });
  closeEditModal(); toast('레코드가 수정되었습니다.'); await refreshLedger();
}
async function delLedger(id) {
  if (!confirm(`레코드 ${id}를 삭제하시겠습니까?`)) return;
  await apiPost('/api/ledger/delete', {record_id: id});
  toast('레코드 삭제됨'); await refreshLedger();
}

// ---------------- TAB 4: FIGURE 5 & STATS ----------------
async function runFig5Generate() {
  try {
    const res = await apiPost('/api/fig5/generate', {unit_mode: document.getElementById('t4-unit').value});
    const s = res.stats;
    document.getElementById('f5-r2').textContent = s.r2.toFixed(4);
    document.getElementById('f5-r2-ci').textContent = `95% CI [${s.r2_ci95[0]}, ${s.r2_ci95[1]}] | n=${s.n_count_pairs} (${s.unit})`;
    document.getElementById('f5-ccc').textContent = s.lins_ccc.toFixed(4);
    document.getElementById('f5-ccc-ci').textContent = `95% CI [${s.lins_ccc_ci95[0]}, ${s.lins_ccc_ci95[1]}]`;
    document.getElementById('f5-mape').textContent = `${s.pat_mape_pct}% vs ${s.cw_mape_pct}%`;
    document.getElementById('f5-rescue').textContent = `구제 ${s.count_rescue_pp>=0?'+':''}${s.count_rescue_pp}%p (p=${s.count_rescue_wilcoxon_p})`;
    document.getElementById('f5-ba').textContent = `Bias ${s.bland_altman_bias>=0?'+':''}${s.bland_altman_bias}`;
    document.getElementById('f5-viab').textContent = `LoA [${s.bland_altman_loa_lo}, ${s.bland_altman_loa_hi}]` + (s.viability && s.viability.n>=2 ? ` | Viab MAE ${s.viability.viability_mae_pp}pp` : '');

    const img = document.getElementById('f5-img');
    img.src = res.figure_data_url; img.style.display = 'block';
    document.getElementById('f5-placeholder').style.display = 'none';
    document.getElementById('f5-dl').style.display = 'inline-block';
    document.getElementById('f5-md').textContent = res.markdown_table;
    toast('Figure 5 (300 DPI) 및 논문 요약 표 생성 완료!');
  } catch (e) { toast('Figure 5 생성 불가: ' + e.message, true); }
}

function copyFig5Md() {
  const txt = document.getElementById('f5-md').textContent;
  navigator.clipboard.writeText(txt).then(() => toast('마크다운 표가 클립보드에 복사되었습니다.'));
}

async function runDoublingTime() {
  try {
    const res = await apiPost('/api/timeseries/doubling', {
      cell_line: document.getElementById('td-line').value,
      well_id: document.getElementById('td-well').value,
    });
    document.getElementById('td-val').textContent = res.doubling_time_hours !== null ? `${res.doubling_time_hours} h` : '증식 정체/감소';
    document.getElementById('td-mu').textContent = `증식률 μ: ${res.growth_rate_per_h} h⁻¹`;
    document.getElementById('td-fold').textContent = `${res.fold_expansion}x`;
    document.getElementById('td-dt').textContent = `Δt: ${res.delta_t_hours} h`;
    document.getElementById('td-r2').textContent = res.r2_exponential.toFixed(4);
    document.getElementById('td-n').textContent = `시점 수: ${res.n_points}개`;
    document.getElementById('td-unit').textContent = `${res.unit} (${res.cell_line_filter})`;
    toast(`배가 시간(Td) 계산 완료 (${res.n_points} 시점)`);
  } catch (e) { toast('배가 시간 계산 불가: ' + e.message, true); }
}

window.addEventListener('DOMContentLoaded', initApp);
</script>
</body>
</html>
"""
