import hashlib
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

TRAIN_DIRS = [
    PROJECT_ROOT / "data" / "public_train",
    PROJECT_ROOT / "data" / "public_train_v3",
]
VAULT_SAMPLES_DIR = PROJECT_ROOT / "data" / "test_vault_pat_v3" / "samples"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
REQUIRED_COHORTS = (
    "adherent_count",
    "suspension_count_viability",
    "debris_vs_dead_real",
    "deconfound_pat_stress",
)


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


def _boundary_gradient_ratio(img: np.ndarray, inst_mask: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    fg = (inst_mask > 0).astype(np.uint8)
    if int(fg.sum()) < 25:
        return 1.25
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge = cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, k) > 0
    bg = fg == 0
    if int(edge.sum()) < 10 or int(bg.sum()) < 50:
        return 1.25
    return float(np.mean(grad[edge]) / max(1e-3, float(np.mean(grad[bg]))))


def _extract_gt_objects(inst_mask: np.ndarray, cls_mask: np.ndarray) -> List[Dict]:
    objs = []
    uids = np.unique(inst_mask)
    for uid in uids:
        if uid <= 0:
            continue
        m = inst_mask == uid
        area = int(m.sum())
        if area < 6:
            continue
        vals = cls_mask[m]
        vals = vals[vals > 0]
        if len(vals) == 0:
            continue
        c = int(np.bincount(vals).argmax())
        if c not in (1, 2, 3, 4):
            continue
        ys, xs = np.nonzero(m)
        cy, cx = float(np.mean(ys)), float(np.mean(xs))
        rad = float(np.sqrt(area / np.pi))
        objs.append({"cy": cy, "cx": cx, "r": rad, "cls": c, "area": area})
    return objs


def _extract_pred_objects(out: Dict, shape_hw: Tuple[int, int]) -> List[Dict]:
    raw_objs = out.get("objects", None)
    parsed = []
    if isinstance(raw_objs, list) and len(raw_objs) > 0:
        for o in raw_objs:
            c = int(o.get("pred_class", 0))
            if c not in (1, 2, 3, 4):
                continue
            cy, cx = o["centroid"]
            parsed.append({"cy": float(cy), "cx": float(cx), "cls": c})
        return parsed

    cmap = np.asarray(out["class_map"], dtype=np.uint8)
    if cmap.shape[:2] != shape_hw:
        cmap = cv2.resize(cmap, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
    for c in (1, 2, 3, 4):
        num, _, stats, centroids = cv2.connectedComponentsWithStats((cmap == c).astype(np.uint8))
        for idx in range(1, num):
            if stats[idx, cv2.CC_STAT_AREA] >= 6:
                cx, cy = centroids[idx]
                parsed.append({"cy": float(cy), "cx": float(cx), "cls": c})
    return parsed


def _match_f1_123(all_gt: List[List[Dict]], all_pred: List[List[Dict]]) -> Dict[int, float]:
    tp = {1: 0, 2: 0, 3: 0}
    fp = {1: 0, 2: 0, 3: 0}
    fn = {1: 0, 2: 0, 3: 0}

    for g_list, p_list in zip(all_gt, all_pred):
        g123 = [g for g in g_list if g["cls"] in (1, 2, 3)]
        p123 = [p for p in p_list if p["cls"] in (1, 2, 3)]
        if not g123 and not p123:
            continue
        if not g123:
            for p in p123:
                fp[p["cls"]] += 1
            continue
        if not p123:
            for g in g123:
                fn[g["cls"]] += 1
            continue

        pairs = []
        for gi, g in enumerate(g123):
            tol = max(14.0, 1.40 * g["r"])
            for pi, p in enumerate(p123):
                dist = float(np.hypot(g["cy"] - p["cy"], g["cx"] - p["cx"]))
                if dist <= tol:
                    pairs.append((dist, gi, pi))
        pairs.sort(key=lambda x: x[0])

        matched_g, matched_p = set(), set()
        for _, gi, pi in pairs:
            if gi in matched_g or pi in matched_p:
                continue
            matched_g.add(gi)
            matched_p.add(pi)
            gc, pc = g123[gi]["cls"], p123[pi]["cls"]
            if gc == pc:
                tp[gc] += 1
            else:
                fn[gc] += 1
                fp[pc] += 1

        for gi, g in enumerate(g123):
            if gi not in matched_g:
                fn[g["cls"]] += 1
        for pi, p in enumerate(p123):
            if pi not in matched_p:
                fp[p["cls"]] += 1

    f1s = {}
    for c in (1, 2, 3):
        denom = 2 * tp[c] + fp[c] + fn[c]
        f1s[c] = (2.0 * tp[c] / denom) if denom > 0 else 0.0
    return f1s


def _verify_and_load_vault() -> List[Dict]:
    manifest_path = PROJECT_ROOT / "data" / "LICENSE_MANIFEST.json"
    if not manifest_path.exists():
        raise RuntimeError("[FAIL] data/LICENSE_MANIFEST.json 누락")

    train_hashes = set()
    for td in TRAIN_DIRS:
        if td.exists():
            for p in td.rglob("*"):
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    train_hashes.add(_sha256_file(p))

    if not VAULT_SAMPLES_DIR.exists():
        raise RuntimeError("[FAIL] data/test_vault_pat_v3/samples 폴더가 비어 있습니다.")

    sample_dirs = sorted([d for d in VAULT_SAMPLES_DIR.iterdir() if d.is_dir()])
    if len(sample_dirs) < 160:
        raise RuntimeError(f"[FAIL] PAT v3 평가 샘플 부족: 현재 {len(sample_dirs)}개 (최소 160개 이상 필요)")

    cohort_counts = {c: 0 for c in REQUIRED_COHORTS}
    samples, entropies, grad_ratios, leaked = [], [], [], []

    for sd in sample_dirs:
        img_p = sd / "image.png"
        inst_p = sd / "inst_mask.npy"
        cls_p = sd / "cls_mask.npy"
        meta_p = sd / "meta.json"
        if not (img_p.exists() and inst_p.exists() and cls_p.exists() and meta_p.exists()):
            raise RuntimeError(f"[FAIL] 필수 파일 누락 샘플: {sd.name}")

        if _sha256_file(img_p) in train_hashes:
            leaked.append(sd.name)

        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        inst = np.load(str(inst_p))
        cls_m = np.load(str(cls_p))
        meta = json.loads(meta_p.read_text(encoding="utf-8"))

        cohort = meta.get("cohort", "")
        if cohort in cohort_counts:
            cohort_counts[cohort] += 1

        entropies.append(_image_entropy(img))
        grad_ratios.append(_boundary_gradient_ratio(img, inst))
        gt_objs = _extract_gt_objects(inst, cls_m)

        gt_live = sum(1 for o in gt_objs if o["cls"] == 1)
        gt_dead = sum(1 for o in gt_objs if o["cls"] == 2)
        gt_debris = sum(1 for o in gt_objs if o["cls"] == 3)
        gt_microbe_px = int((cls_m == 4).sum())
        gt_contam = 1 if (gt_microbe_px >= 8 or any(o["cls"] == 4 for o in gt_objs) or bool(meta.get("is_contaminated", False))) else 0

        if cohort in ("adherent_count", "suspension_count_viability") and (gt_live + gt_dead) < 5:
            raise RuntimeError(f"[FAIL] 계수 코호트({sd.name}) 내 실제 세포 수가 너무 적습니다 (<5).")

        samples.append({
            "name": sd.name,
            "cohort": cohort,
            "mag": str(meta.get("magnification", "auto")),
            "has_count_gt": bool(meta.get("has_real_count_gt", True)),
            "has_viab_gt": bool(meta.get("has_real_viability_gt", False)),
            "img": img,
            "cls_mask": cls_m,
            "gt_objs": gt_objs,
            "gt_live": gt_live,
            "gt_dead": gt_dead,
            "gt_total": gt_live + gt_dead,
            "gt_debris": gt_debris,
            "gt_viability": (gt_live / max(1, gt_live + gt_dead)) if (gt_live + gt_dead) > 0 else 0.0,
            "gt_contam": gt_contam,
        })

    if leaked:
        raise RuntimeError(f"[FAIL] 학습셋-평가셋 SHA-256 중복(데이터 누수) 적발: {leaked[:5]}")

    for c, cnt in cohort_counts.items():
        if cnt < 35:
            raise RuntimeError(f"[FAIL] 코호트 '{c}' 샘플 수 부족: {cnt}개 (최소 35개 필요)")

    mean_ent = float(np.mean(entropies))
    mean_grad = float(np.mean(grad_ratios))
    if mean_ent < 3.5:
        raise RuntimeError(f"[FAIL] 낮은 평균 이미지 엔트로피({mean_ent:.2f}): 합성 도형 의심")
    if mean_grad < 1.12:
        raise RuntimeError(f"[FAIL] 마스크 경계-실사 에지 정합성 미달({mean_grad:.2f}): 부정확한 가짜 마스크 의심")

    return samples


def _colorize_class_map(cmap: np.ndarray, base_img: np.ndarray) -> np.ndarray:
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[1] = (80, 235, 90)    # Live: 초록
    lut[2] = (30, 150, 255)   # Dead: 주황
    lut[3] = (240, 210, 40)   # Debris: 하늘/청록
    lut[4] = (50, 50, 255)    # Microbe: 빨강
    col = lut[np.clip(cmap, 0, 4)]
    vis = base_img.copy()
    fg = cmap > 0
    vis[fg] = (0.45 * base_img[fg] + 0.55 * col[fg]).astype(np.uint8)
    return vis


def _render_diagnostic_sheet(records: List[Dict], out_path: Path) -> None:
    scored = sorted(records, key=lambda r: r["err_severity"], reverse=True)[:8]
    rows = []
    for r in scored:
        im = cv2.resize(r["img"], (240, 240))
        gt_cm = cv2.resize(r["gt_cls_mask"].astype(np.uint8), (240, 240), interpolation=cv2.INTER_NEAREST)
        pr_cm = cv2.resize(r["pred_cls_map"].astype(np.uint8), (240, 240), interpolation=cv2.INTER_NEAREST)
        hm = cv2.resize(np.clip(r["heatmap"], 0.0, 1.0).astype(np.float32), (240, 240))

        gt_vis = _colorize_class_map(gt_cm, im)
        pr_vis = _colorize_class_map(pr_cm, im)
        hm_vis = cv2.addWeighted(im, 0.58, cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET), 0.42, 0)

        strip = np.hstack([im, gt_vis, pr_vis, hm_vis])
        cv2.rectangle(strip, (0, 0), (strip.shape[1], 28), (18, 18, 18), -1)
        hdr = (
            f"{r['cohort']} | Cnt:{r['pred_total']}/{r['gt_total']} | "
            f"Viab:{r['pred_viab']*100:.0f}%/{r['gt_viab']*100:.0f}% | "
            f"Debris:{r['pred_debris']}/{r['gt_debris']} | Contam:{r['pred_contam']}/{r['gt_contam']} (p={r['p_val']:.3f})"
        )
        cv2.putText(strip, hdr, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 240, 250), 1, cv2.LINE_AA)
        rows.append(strip)

    if rows:
        cv2.imwrite(str(out_path), np.vstack(rows))


def main() -> None:
    samples = _verify_and_load_vault()
    pred_file = PROJECT_ROOT / "src" / "predictor.py"
    spec = importlib.util.spec_from_file_location("src.predictor", pred_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    predictor = mod.SafetyNetPredictor()

    if not hasattr(predictor, "analyze_pat"):
        raise RuntimeError("[FAIL] SafetyNetPredictor에 analyze_pat(frames, magnification, alpha) 메서드가 없습니다.")

    count_apes, naive_apes, viab_aes = [], [], []
    obj_gt_all, obj_pred_all = [], []
    contam_tp = contam_fp = contam_fn = 0
    latencies = []
    records = []
    device_name = "unknown"

    for s in samples:
        t0 = time.perf_counter()
        out = predictor.analyze_pat([s["img"]], magnification="auto", alpha=0.05)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        device_name = str(out.get("device", device_name))

        pred_total = int(out["cell_count_total"])
        naive_total = int(out.get("naive_unfiltered_count", pred_total))
        pred_viab = float(out["viability"])
        pred_debris = int(out["debris_count"])
        pred_contam = 1 if bool(out["is_contaminated"]) else 0
        p_val = float(out["conformal_p_value"])
        pred_cmap = np.asarray(out["class_map"], dtype=np.uint8)

        ape = 0.0
        if s["has_count_gt"] and s["gt_total"] >= 5:
            ape = abs(pred_total - s["gt_total"]) / float(max(5, s["gt_total"]))
            count_apes.append(ape)
            if s["cohort"] == "deconfound_pat_stress":
                naive_apes.append(abs(naive_total - s["gt_total"]) / float(max(5, s["gt_total"])))

        vae = 0.0
        if s["has_viab_gt"] and s["gt_total"] >= 5:
            vae = abs(pred_viab - s["gt_viability"])
            viab_aes.append(vae)

        if s["cohort"] in ("debris_vs_dead_real", "suspension_count_viability", "deconfound_pat_stress"):
            obj_gt_all.append(s["gt_objs"])
            obj_pred_all.append(_extract_pred_objects(out, s["img"].shape[:2]))

        if s["gt_contam"] == 1 and pred_contam == 1:
            contam_tp += 1
        elif s["gt_contam"] == 0 and pred_contam == 1:
            contam_fp += 1
        elif s["gt_contam"] == 1 and pred_contam == 0:
            contam_fn += 1

        records.append({
            "name": s["name"],
            "cohort": s["cohort"],
            "img": s["img"],
            "gt_cls_mask": s["cls_mask"],
            "pred_cls_map": pred_cmap,
            "heatmap": np.asarray(out["heatmap"], dtype=np.float32),
            "gt_total": s["gt_total"],
            "pred_total": pred_total,
            "gt_viab": s["gt_viability"],
            "pred_viab": pred_viab,
            "gt_debris": s["gt_debris"],
            "pred_debris": pred_debris,
            "gt_contam": s["gt_contam"],
            "pred_contam": pred_contam,
            "p_val": p_val,
            "err_severity": float(ape + 2.0 * vae + (1.5 if pred_contam != s["gt_contam"] else 0.0)),
        })

    f1_map = _match_f1_123(obj_gt_all, obj_pred_all)
    live_f1, dead_f1, debris_f1 = f1_map[1], f1_map[2], f1_map[3]
    count_mape = float(np.mean(count_apes)) if count_apes else 1.0
    naive_stress_mape = float(np.mean(naive_apes)) if naive_apes else count_mape
    viability_mae = float(np.mean(viab_aes)) if viab_aes else 1.0

    contam_recall = contam_tp / max(1, contam_tp + contam_fn)
    contam_fn_rate = 1.0 - contam_recall
    contam_precision = contam_tp / max(1, contam_tp + contam_fp)
    mean_lat = float(np.mean(latencies))

    passed = (
        count_mape <= 0.100
        and viability_mae <= 0.055
        and live_f1 >= 0.880
        and dead_f1 >= 0.780
        and debris_f1 >= 0.780
        and contam_fn_rate <= 0.050
        and contam_precision >= 0.880
        and mean_lat <= 260.0
    )

    _render_diagnostic_sheet(records, EXP_DIR / "pat_v3_diagnostic_sheet.jpg")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary = {
        "timestamp": ts,
        "device": device_name,
        "total_pat_samples": len(records),
        "cell_count_mape": round(count_mape, 4),
        "unfiltered_stress_mape": round(naive_stress_mape, 4),
        "viability_mae": round(viability_mae, 4),
        "live_cell_f1": round(live_f1, 4),
        "dead_cell_f1": round(dead_f1, 4),
        "non_cellular_debris_f1": round(debris_f1, 4),
        "conformal_contam_fn_rate": round(contam_fn_rate, 4),
        "contam_precision": round(contam_precision, 4),
        "mean_latency_ms": round(mean_lat, 2),
        "api_cost_usd_per_image": 0.0,
        "pat_v3_passed": passed,
    }
    with open(EXP_DIR / "pat_v3_leaderboard.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    report = f"""# SafetyNet-PAT v3.0 vs Cytotherapy (2026) Benchmark Report ({ts})
- **활성 연산 장치:** `{device_name}` | **검증 샘플:** `{len(records)}장` (SHA-256 중복 0건, 경계 정합성 통과)
- **최종 판정:** `{'PASS (SafetyNet-PAT v3.0 달성)' if passed else 'RETRY NEEDED'}`

| 핵심 지표 | Chen et al., *Cytotherapy* (2026) | **SafetyNet-PAT v3.0 (현재)** | v3.0 통과 기준 |
| :--- | :---: | :---: | :---: |
| **세포 계수 오차 (Count MAPE)** | `8.8% ~ 9.5%` (qOBM) | **`{count_mape*100:.2f}%`** *(간섭 미제거 시 `{naive_stress_mape*100:.1f}%`)* | `10.0% 이하` |
| **무표지 생존율 오차 (Viability MAE)** | 외부 `0.064 ~ 0.075` | **`{viability_mae:.4f}`** (`{viability_mae*100:.2f}%p`) | `0.055 이하` |
| **생존 세포 분류 (Live Cell F1)** | `0.90` (Slide) | **`{live_f1:.3f}`** | `0.880 이상` |
| **사멸 세포 분류 (Dead Cell F1)** | `0.75` (Slide) | **`{dead_f1:.3f}`** | `0.780 이상` |
| **비세포성 파편 분리 (Debris F1)** | `0.52` (Slide) / `0.69` (Flow) | **`{debris_f1:.3f}`** | `0.780 이상` |
| **오염 정밀도 & 미탐지율 (α=0.05)** | 정밀도 `82.0%` (미보정) | **정밀도 `{contam_precision*100:.1f}%` / 미탐 `{contam_fn_rate*100:.1f}%`** | `>=88%` / `<=5%` |
| **장당 추론 지연 및 클라우드 비용** | 수 초 / `$0.14 ~ $0.21` | **`{mean_lat:.1f} ms` / `$0.00`** | `<=260 ms` |
"""
    (EXP_DIR / "pat_v3_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
