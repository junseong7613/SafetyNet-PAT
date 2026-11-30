import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
EXP_DIR = PROJECT_ROOT / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)
VAULT_DIR = PROJECT_ROOT / "data" / "test_vault"


def _load_real_vault() -> List[Dict]:
    """data/test_vault 내부에 실제 현미경 클립이 5개 이상 쌓이면 자동으로 실전 채점 모드로 전환"""
    samples = []
    mapping = [
        ("clean_normal", 0),
        ("normal_debris", 0),
        ("contaminated", 1),
    ]
    for sub, label in mapping:
        folder = VAULT_DIR / sub
        if not folder.exists():
            continue
        for item in sorted(folder.iterdir()):
            if item.is_dir():
                imgs = [cv2.imread(str(p)) for p in sorted(item.glob("*.png"))[:6]]
                imgs = [im for im in imgs if im is not None]
                if len(imgs) == 6:
                    samples.append({"frames": imgs, "label": label, "subtype": sub, "name": item.name})
            elif item.suffix.lower() in (".png", ".jpg", ".jpeg"):
                im = cv2.imread(str(item))
                if im is not None:
                    samples.append({"frames": [im.copy() for _ in range(6)], "label": label, "subtype": sub, "name": item.name})
    return samples


def _build_lv1_optical_benchmark(seed: int = 20261121) -> List[Dict]:
    """Lv.1 부트스트랩용 물리 시뮬레이션 시험지 (전역 현미경 미세 흔들림 + 정지 파편 + 브라운 세균 + 정지 균사)"""
    rng = np.random.default_rng(seed)
    h, w, n_frames = 320, 320, 6
    dataset = []

    specs = (
        [("clean_normal", 0)] * 16
        + [("normal_debris", 0)] * 16
        + [("early_bacteria", 1)] * 8
        + [("fungi_yeast", 1)] * 8
    )

    for idx, (subtype, label) in enumerate(specs):
        base_color = np.array([
            int(rng.integers(162, 185)),
            int(rng.integers(145, 168)),
            int(rng.integers(205, 228)),
        ], dtype=np.uint8)

        # 기본 부착 동물세포 생성 (타원형 위상차 할로 포함)
        canvas = np.tile(base_color, (h + 16, w + 16, 1))
        gx = np.linspace(-1.0, 1.0, w + 16)[None, :]
        gy = np.linspace(-1.0, 1.0, h + 16)[:, None]
        illum = (1.0 - 0.12 * (gx ** 2 + gy ** 2))[..., None]
        canvas = np.clip(canvas.astype(np.float32) * illum, 0, 255).astype(np.uint8)

        n_cells = int(rng.integers(8, 16))
        for _ in range(n_cells):
            cx, cy = int(rng.integers(35, w - 20)), int(rng.integers(35, h - 20))
            ax1, ax2 = int(rng.integers(12, 24)), int(rng.integers(8, 15))
            ang = int(rng.integers(0, 180))
            cv2.ellipse(canvas, (cx, cy), (ax1 + 2, ax2 + 2), ang, 0, 360, (215, 205, 240), 2)
            cv2.ellipse(canvas, (cx, cy), (ax1, ax2), ang, 0, 360, (145, 130, 185), -1)

        # 정지 세포 파편 (normal_debris 및 오염 샘플 공통 포함 -> 단순 점 검출기 함정)
        if subtype in ("normal_debris", "early_bacteria"):
            n_debris = int(rng.integers(18, 32)) if subtype == "normal_debris" else int(rng.integers(6, 12))
            for _ in range(n_debris):
                dx, dy = int(rng.integers(20, w - 10)), int(rng.integers(20, h - 10))
                r = int(rng.integers(1, 3))
                cv2.circle(canvas, (dx, dy), r, (85, 75, 110), -1)

        # 무운동성 곰팡이 균사 및 출아 효모 (순수 모션 검출기 함정)
        if subtype == "fungi_yeast":
            if idx % 2 == 0:
                sx, sy = int(rng.integers(70, w - 70)), int(rng.integers(70, h - 70))
                for branch in range(3):
                    pts = [[sx, sy]]
                    ang = rng.uniform(0, 2 * np.pi)
                    for _ in range(6):
                        ang += rng.uniform(-0.45, 0.45)
                        nx = int(np.clip(pts[-1][0] + 18 * np.cos(ang), 12, w + 4))
                        ny = int(np.clip(pts[-1][1] + 18 * np.sin(ang), 12, h + 4))
                        pts.append([nx, ny])
                    cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (95, 85, 125), 2, cv2.LINE_AA)
            else:
                for _ in range(int(rng.integers(8, 14))):
                    yx, yy = int(rng.integers(40, w - 40)), int(rng.integers(40, h - 40))
                    cv2.circle(canvas, (yx, yy), 5, (105, 95, 135), -1)
                    cv2.circle(canvas, (yx + 5, yy - 3), 3, (115, 105, 145), -1)

        # 초기 세균 브라운 운동 초기 좌표
        bact_pts = None
        if subtype == "early_bacteria":
            bact_pts = rng.uniform(28, w - 28, size=(int(rng.integers(14, 24)), 2))

        # 6프레임 연속 시퀀스 생성 (현미경 스테이지 미세 전역 흔들림 0~2px 포함)
        frames = []
        drift_x, drift_y = 8, 8
        for _ in range(n_frames):
            drift_x = int(np.clip(drift_x + rng.integers(-1, 2), 4, 12))
            drift_y = int(np.clip(drift_y + rng.integers(-1, 2), 4, 12))
            frame = canvas[drift_y : drift_y + h, drift_x : drift_x + w].copy()

            if bact_pts is not None:
                bact_pts = np.clip(bact_pts + rng.normal(0.0, 2.3, size=bact_pts.shape), 16, w - 16)
                for bx, by in bact_pts:
                    px = int(bx - drift_x + 8)
                    py = int(by - drift_y + 8)
                    if 2 <= px < w - 2 and 2 <= py < h - 2:
                        cv2.circle(frame, (px, py), 1, (92, 82, 118), -1)

            noise = rng.normal(0.0, 3.2, size=frame.shape).astype(np.float32)
            frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            frames.append(frame)

        dataset.append({
            "frames": frames,
            "label": label,
            "subtype": subtype,
            "name": f"bench_{idx:02d}_{subtype}",
        })
    return dataset


def _render_error_sheet(records: List[Dict], out_path: Path) -> None:
    """오답 및 경계 샘플 상위 6건을 [원본 | 시간차분 강조 | AI 히트맵] 시트로 합성"""
    errors = [r for r in records if r["pred_bin"] != r["label"]]
    corrects = sorted(
        [r for r in records if r["pred_bin"] == r["label"]],
        key=lambda x: abs(x["score"] - 0.5),
    )
    picked = (errors + corrects)[:6]
    rows = []

    for rec in picked:
        f0 = rec["frames"][0]
        h, w = f0.shape[:2]
        g_stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in rec["frames"]], axis=0)
        t_std = np.clip(np.std(g_stack, axis=0) * 12.0, 0, 255).astype(np.uint8)
        t_vis = cv2.applyColorMap(t_std, cv2.COLORMAP_VIRIDIS)

        hmap = np.clip(rec["heatmap"], 0.0, 1.0)
        if hmap.shape[:2] != (h, w):
            hmap = cv2.resize(hmap.astype(np.float32), (w, h))
        h_vis = cv2.addWeighted(f0, 0.6, cv2.applyColorMap((hmap * 255).astype(np.uint8), cv2.COLORMAP_JET), 0.4, 0)

        strip = np.hstack([f0, t_vis, h_vis])
        status = "OK" if rec["pred_bin"] == rec["label"] else ("FN_MISS" if rec["label"] == 1 else "FP_ALARM")
        color = (80, 230, 80) if status == "OK" else (60, 70, 255)
        title = f"[{status}] {rec['name']} | True:{rec['label']} | Score:{rec['score']:.2f}"
        cv2.rectangle(strip, (0, 0), (strip.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(strip, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        rows.append(strip)

    if rows:
        cv2.imwrite(str(out_path), np.vstack(rows))


def main() -> None:
    pred_file = PROJECT_ROOT / "src" / "predictor.py"
    if not pred_file.exists():
        print("[FAIL] src/predictor.py 파일이 아직 생성되지 않았습니다.")
        sys.exit(1)

    spec = importlib.util.spec_from_file_location("src.predictor", pred_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    predictor = mod.SafetyNetPredictor()

    real_samples = _load_real_vault()
    if len(real_samples) >= 5:
        mode = "REAL_LAB_VAULT"
        dataset = real_samples
    else:
        mode = "LV1_OPTICAL_BENCHMARK"
        dataset = _build_lv1_optical_benchmark()

    records = []
    latencies = []
    reported_device = "unknown"

    for item in dataset:
        t0 = time.perf_counter()
        out = predictor.predict_clip(item["frames"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        score = float(out["risk_score"])
        pred_bin = 1 if bool(out["is_contaminated"]) else 0
        reported_device = str(out.get("device", reported_device))
        records.append({
            "name": item["name"],
            "subtype": item["subtype"],
            "label": item["label"],
            "score": score,
            "pred_bin": pred_bin,
            "heatmap": np.asarray(out["heatmap"], dtype=np.float32),
            "frames": item["frames"],
        })

    pos = [r for r in records if r["label"] == 1]
    debris = [r for r in records if r["subtype"] == "normal_debris"]
    clean = [r for r in records if r["subtype"] == "clean_normal"]

    fn_rate = sum(1 for r in pos if r["pred_bin"] == 0) / max(1, len(pos))
    debris_fp_rate = sum(1 for r in debris if r["pred_bin"] == 1) / max(1, len(debris))
    clean_fp_rate = sum(1 for r in clean if r["pred_bin"] == 1) / max(1, len(clean))
    mean_lat = float(np.mean(latencies))

    passed = (fn_rate == 0.0) and (debris_fp_rate <= 0.125) and (clean_fp_rate <= 0.0625) and (mean_lat <= 300.0)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    err_img_path = EXP_DIR / "latest_error_sheet.jpg"
    _render_error_sheet(records, err_img_path)

    summary = {
        "timestamp": ts,
        "mode": mode,
        "device": reported_device,
        "fn_rate": round(fn_rate, 4),
        "contaminant_recall": round(1.0 - fn_rate, 4),
        "debris_fp_rate": round(debris_fp_rate, 4),
        "clean_fp_rate": round(clean_fp_rate, 4),
        "mean_latency_ms": round(mean_lat, 2),
        "lv1_passed": passed,
    }
    with open(EXP_DIR / "leaderboard.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    report_md = f"""# Growth Report ({ts})

- **평가 모드:** `{mode}` (총 {len(records)} 클립)
- **활성 연산 장치:** `{reported_device}`
- **최종 통과 여부:** `{'PASS (Lv.1 달성)' if passed else 'RETRY NEEDED (추가 개선 필요)'}`

| 핵심 지표 | 현재 수치 | Lv.1 목표 기준 |
| :--- | :--- | :--- |
| **오염 미탐지율 (FN Rate)** | `{fn_rate * 100:.1f}%` (포착률 `{(1 - fn_rate) * 100:.1f}%`) | `0.0%` (오염 누락 금지) |
| **정상 세포 파편 오경보율 (Debris FP)** | `{debris_fp_rate * 100:.1f}%` | `12.5% 이하` |
| **깨끗한 정상 배양 오경보율 (Clean FP)** | `{clean_fp_rate * 100:.1f}%` | `6.2% 이하` |
| **클립당 평균 추론 시간 (6프레임)** | `{mean_lat:.1f} ms` | `300.0 ms 이하` |
"""
    (EXP_DIR / "growth_report.md").write_text(report_md, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()