import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
EXP_DIR = PROJECT_ROOT / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_DIR = PROJECT_ROOT / "data" / "public_train"
TEST_ROOT = PROJECT_ROOT / "data" / "test_vault_real"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _image_entropy(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = hist / max(1.0, float(hist.sum()))
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _collect_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])


def _verify_integrity() -> None:
    manifest = PROJECT_ROOT / "data" / "LICENSE_MANIFEST.json"
    if not manifest.exists():
        raise RuntimeError("[FAIL] data/LICENSE_MANIFEST.json 누락: 공개 데이터셋 출처 및 라이선스 기록 필수")

    train_hashes = {_sha256_file(p) for p in _collect_images(TRAIN_DIR)}
    test_files = _collect_images(TEST_ROOT)
    if len(test_files) < 240:
        raise RuntimeError(f"[FAIL] 실사 평가 샘플 부족: 현재 {len(test_files)}장 (최소 240장 이상 필요)")

    leaked = [str(p) for p in test_files if _sha256_file(p) in train_hashes]
    if leaked:
        raise RuntimeError(f"[FAIL] 데이터 누수(SHA-256 중복) 적발 ({len(leaked)}건): {leaked[:3]}")


def _render_sheet(records: List[Dict], out_path: Path) -> None:
    errors = [r for r in records if r["pred"] != r["label"]]
    hard_ok = sorted([r for r in records if r["pred"] == r["label"]], key=lambda x: abs(x["score"] - 0.5))
    picked = (errors + hard_ok)[:8]
    rows = []
    for r in picked:
        im = cv2.resize(r["img"], (256, 256))
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hp = cv2.normalize(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        hp_vis = cv2.applyColorMap(hp, cv2.COLORMAP_VIRIDIS)
        hm = cv2.resize(np.clip(r["heatmap"], 0.0, 1.0).astype(np.float32), (256, 256))
        hm_vis = cv2.addWeighted(im, 0.58, cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET), 0.42, 0)
        strip = np.hstack([im, hp_vis, hm_vis])
        tag = "OK" if r["pred"] == r["label"] else ("FN_MISS" if r["label"] == 1 else "FP_ALARM")
        col = (80, 230, 80) if tag == "OK" else (60, 70, 255)
        txt = f"[{tag}] {r['group']} | Mag:{r['mag']} | True:{r['label']} | Score:{r['score']:.2f}"
        cv2.rectangle(strip, (0, 0), (strip.shape[1], 26), (20, 20, 20), -1)
        cv2.putText(strip, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)
        rows.append(strip)
    if rows:
        cv2.imwrite(str(out_path), np.vstack(rows))


def main() -> None:
    _verify_integrity()
    pred_file = PROJECT_ROOT / "src" / "predictor.py"
    spec = importlib.util.spec_from_file_location("src.predictor", pred_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    predictor = mod.SafetyNetPredictor()

    groups = [
        ("adherent_clean", 0, 40),
        ("suspension_clean", 0, 40),
        ("real_bacteria", 1, 40),
        ("real_yeast_fungi", 1, 40),
    ]
    records, latencies, entropies = [], [], []
    device_name = "unknown"

    for gname, label, min_cnt in groups:
        files = _collect_images(TEST_ROOT / gname)
        if len(files) < min_cnt:
            raise RuntimeError(f"[FAIL] {gname} 최소 {min_cnt}장 필요 (현재 {len(files)}장)")
        for p in files[:80]:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            entropies.append(_image_entropy(img))
            t0 = time.perf_counter()
            out = predictor.predict_clip([img], magnification="auto")
            latencies.append((time.perf_counter() - t0) * 1000.0)
            device_name = str(out.get("device", device_name))
            records.append({
                "group": gname, "mag": str(out.get("estimated_magnification", "auto")),
                "label": label, "score": float(out["risk_score"]),
                "pred": 1 if bool(out["is_contaminated"]) else 0,
                "heatmap": np.asarray(out["heatmap"], dtype=np.float32), "img": img,
            })

    mc_files = _collect_images(TEST_ROOT / "multiscale_coculture")
    if len(mc_files) < 80:
        raise RuntimeError(f"[FAIL] multiscale_coculture 최소 80장 필요 (현재 {len(mc_files)}장)")

    known_correct, auto_correct, hi_mag_pos = 0, 0, []
    for p in mc_files[:120]:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        stem = p.stem.lower()
        mag = next((m for m in ("4x", "10x", "20x", "40x") if m in stem), "10x")
        label = 0 if "clean" in stem else 1

        out_known = predictor.predict_clip([img], magnification=mag)
        out_auto = predictor.predict_clip([img], magnification="auto")
        pk = 1 if bool(out_known["is_contaminated"]) else 0
        pa = 1 if bool(out_auto["is_contaminated"]) else 0
        known_correct += int(pk == label)
        auto_correct += int(pa == label)

        if label == 1 and mag in ("10x", "20x", "40x"):
            hi_mag_pos.append(pk)
        records.append({
            "group": f"coculture_{mag}", "mag": mag, "label": label,
            "score": float(out_known["risk_score"]), "pred": pk,
            "heatmap": np.asarray(out_known["heatmap"], dtype=np.float32), "img": img,
        })

    mean_entropy = float(np.mean(entropies))
    if mean_entropy < 3.2:
        raise RuntimeError(f"[FAIL] 비정상적으로 낮은 이미지 엔트로피({mean_entropy:.2f}): 합성 도형 의심")

    adh = [r for r in records if r["group"] == "adherent_clean"]
    sus = [r for r in records if r["group"] == "suspension_clean"]
    mic = [r for r in records if r["group"] in ("real_bacteria", "real_yeast_fungi")]

    adh_fp = sum(1 for r in adh if r["pred"] == 1) / len(adh)
    sus_fp = sum(1 for r in sus if r["pred"] == 1) / len(sus)
    mic_recall = sum(1 for r in mic if r["pred"] == 1) / len(mic)
    coculture_recall = sum(hi_mag_pos) / max(1, len(hi_mag_pos))
    auto_gap = abs((known_correct - auto_correct) / max(1, len(mc_files[:120])))
    mean_lat = float(np.mean(latencies))

    passed = (
        adh_fp <= 0.05
        and sus_fp <= 0.06
        and mic_recall >= 0.95
        and coculture_recall >= 0.94
        and auto_gap <= 0.05
        and mean_lat <= 180.0
    )

    _render_sheet(records, EXP_DIR / "universal_error_sheet.jpg")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary = {
        "timestamp": ts,
        "device": device_name,
        "total_real_test_images": len(records),
        "mean_image_entropy": round(mean_entropy, 2),
        "adherent_fp_rate": round(adh_fp, 4),
        "suspension_fp_rate": round(sus_fp, 4),
        "pure_microbe_recall": round(mic_recall, 4),
        "multiscale_10x_40x_recall": round(coculture_recall, 4),
        "auto_vs_known_mag_gap": round(auto_gap, 4),
        "mean_static_latency_ms": round(mean_lat, 2),
        "universal_lv2_passed": passed,
    }
    with open(EXP_DIR / "universal_leaderboard.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    report = f"""# Universal Real-Microscopy Report ({ts})
- **활성 장치:** `{device_name}` | **검증 샘플 수:** `{len(records)}장` (평균 엔트로피 `{mean_entropy:.2f}`)
- **최종 판정:** `{'PASS (Universal Lv.2 달성)' if passed else 'RETRY NEEDED'}`

| 핵심 범용성 지표 | 현재 수치 | 목표 기준 |
| :--- | :--- | :--- |
| **부착형 정상 세포 오경보율 (Adherent FP)** | `{adh_fp*100:.1f}%` | `5.0% 이하` |
| **부유형 원형 세포 오경보율 (Suspension FP)** | `{sus_fp*100:.1f}%` | `6.0% 이하` |
| **실사 세균·효모·진균 포착률 (Microbe Recall)** | `{mic_recall*100:.1f}%` | `95.0% 이상` |
| **다중 배율(10x·20x·40x) 공배양 포착률** | `{coculture_recall*100:.1f}%` | `94.0% 이상` |
| **배율 미지정(`auto`) 대비 성능 편차** | `{auto_gap*100:.1f}%` | `5.0% 이하` |
| **단일 실사 이미지 평균 추론 시간** | `{mean_lat:.1f} ms` | `180.0 ms 이하` |
"""
    (EXP_DIR / "universal_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
