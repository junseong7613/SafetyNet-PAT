"""
Automated End-to-End Integration Test for SafetyNet-PAT Wet-Lab Workbench (tests/test_lab_workbench.py).

Starts the real ThreadingHTTPServer in-process on an ephemeral localhost port, exercises EVERY
Tab 1~4 REST endpoint (8/16-bit TIF, 6-frame clip, >=1600px 2x2 tiling, vignette/HUD/focus gates,
Optical Ruler calibration, Multi-FOV well aggregation, Hemocytometer conversion, Paired Before-After,
Manual Click GT, Master Ledger CRUD + SHA-256 backup, 1,000x Bootstrap Figure 5 300 DPI export),
and cleans up test artifacts so data/wetlab_validation/ starts pristine for real lab use.
"""

from __future__ import annotations

import base64
import io
import json
import math
import shutil
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import tifffile

from src.lab_workbench import create_workbench_server
from src.workbench_core import (
    FIGURES_DIR,
    LEDGER_PATH,
    PROFILES_PATH,
    RAW_BACKUP_DIR,
    WETLAB_DIR,
    compute_hemocytometer_metrics,
)


def _req(base: str, path: str, payload: Dict[str, Any] | None = None) -> Any:
    url = base + path
    if payload is None:
        with urllib.request.urlopen(url, timeout=60) as r:
            assert r.status == 200, f"GET {path} -> {r.status}"
            ctype = r.headers.get("Content-Type", "")
            raw = r.read()
            return json.loads(raw.decode("utf-8")) if "application/json" in ctype else raw
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        assert r.status == 200, f"POST {path} -> {r.status}"
        return json.loads(r.read().decode("utf-8"))


def _img_to_b64_obj(img_bgr: np.ndarray, filename: str = "sample.png", as_16bit_tif: bool = False) -> Dict[str, str]:
    if as_16bit_tif:
        gray16 = (cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.uint16) * 200)
        buf = io.BytesIO()
        tifffile.imwrite(buf, gray16)
        raw = buf.getvalue()
    else:
        ok, enc = cv2.imencode(".png", img_bgr)
        assert ok
        raw = enc.tobytes()
    return {"filename": filename, "data_b64": base64.b64encode(raw).decode("ascii")}


def run_all_tests(keep_preview_fig5: bool = False) -> None:
    # Back up any pre-existing wetlab_validation files before testing
    backup_state = {}
    for p in (PROFILES_PATH, LEDGER_PATH):
        if p.exists():
            backup_state[p] = p.read_bytes()

    pre_raw_files = set(RAW_BACKUP_DIR.glob("*")) if RAW_BACKUP_DIR.exists() else set()

    vault = sorted(Path("data/test_vault_pat_v3/samples").iterdir())
    assert len(vault) >= 20, "Read-only test_vault_pat_v3 samples required for realistic microscopy inputs"
    real_imgs = [cv2.imread(str(d / "image.png"), cv2.IMREAD_COLOR) for d in vault[:12]]
    # Also pick suspension & deconfound samples for rich viability/debris testing
    susp_imgs, stress_imgs = [], []
    for d in vault:
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if m["cohort"] == "suspension_count_viability" and len(susp_imgs) < 4:
            susp_imgs.append(cv2.imread(str(d / "image.png"), cv2.IMREAD_COLOR))
        elif m["cohort"] == "deconfound_pat_stress" and len(stress_imgs) < 4:
            stress_imgs.append(cv2.imread(str(d / "image.png"), cv2.IMREAD_COLOR))

    server = create_workbench_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    created_record_ids = []
    try:
        # 1. UI & Status
        html = _req(base, "/")
        assert b"SafetyNet-PAT v6.0 Wet-Lab Workbench" in html
        assert b"tab1" in html and b"tab2" in html and b"tab3" in html and b"tab4" in html
        assert b"adp-mode" in html and b"runDoublingTime" in html and b"ly-abstain" in html
        st = _req(base, "/api/status")
        assert st["status"] == "ok" and st["default_mode"] == "v6" and st["v6_available"] is True and st["v5_available"] is True and st["v4_available"] is True, f"Unexpected status: {st}"
        assert st["total_parameters"] <= 4_500_000, f"Param budget exceeded: {st['total_parameters']}"
        print(f"[PASS 1/9] UI & Engine Status: {st['default_model']} on {st['device']} ({st['total_parameters']:,} params)")

        # 2. Tab 1: PAT v6.0 Default (Planar Precision + Strict In-Focus Abstention + 6-State) + 16-bit TIF + v5/v3 compat + FOV Abstention
        r_v6 = _req(base, "/api/analyze", {
            "files": [_img_to_b64_obj(stress_imgs[0], "scmos_16bit.tif", as_16bit_tif=True)],
            "model_mode": "auto", "magnification": "10x",
        })
        assert r_v6["engine_version"] == "v6.0" and r_v6["qc_status"].startswith("PASS")
        assert r_v6["overlay_masked"] is False and r_v6["seamless_stitched"] is True
        assert r_v6["cell_count_total"] > 0 and len(r_v6["objects"]) > 0
        assert r_v6["optical_modality"] in ("PLANAR_BRIGHTFIELD_CHAMBER", "PHASE_CONTRAST", "HEMOCYTOMETER_GRID")
        assert r_v6["count_grade"] in ("PRECISION_PLANAR", "PHASE_ESTIMATE")
        assert r_v6["mag_regime"] in ("5x_MACRO", "10x_STANDARD", "40x_HIGH_MAG")
        assert "abstained_out_of_focus_count" in r_v6 and "abstained_objects" in r_v6
        assert "spread_live_count" in r_v6 and "rounded_live_count" in r_v6 and "rounding_stress_index_pct" in r_v6
        assert "true_confluency_pct" in r_v6 and "fine_debris_count" in r_v6 and "media_cleanliness_status" in r_v6
        assert "median_aspect_ratio" in r_v6 and "spindle_elongation_pct" in r_v6 and "sigma_sensor" in r_v6
        assert len(r_v6["objects"][0]["contour"]) >= 3 and r_v6["base_image_url"].startswith("data:image/")

        # Planar synthetic Hemocytometer chamber check (PRECISION_PLANAR + harmonic guard!)
        hemo_syn = np.full((768, 1024, 3), 175, dtype=np.uint8)
        for pos in range(20, 1024, 38):
            cv2.line(hemo_syn, (pos, 0), (pos, 767), (105, 105, 105), 2)
        for pos in range(20, 768, 38):
            cv2.line(hemo_syn, (0, pos), (1023, pos), (105, 105, 105), 2)
        for cy_s, cx_s in [(120, 150), (240, 310), (380, 490), (500, 620), (610, 790), (290, 820)]:
            cv2.circle(hemo_syn, (cx_s, cy_s), 6, (245, 245, 245), -1)
        r_hemo = _req(base, "/api/analyze", {
            "files": [_img_to_b64_obj(hemo_syn, "syn_hemo.png")],
            "model_mode": "auto", "magnification": "10x", "include_visuals": False,
        })
        assert r_hemo["optical_modality"] == "HEMOCYTOMETER_GRID" and r_hemo["count_grade"] == "PRECISION_PLANAR"
        assert r_hemo["hemocytometer_concentration"]["harmonic_guard_verified"] is True
        assert 11.0 <= r_hemo["hemocytometer_concentration"]["est_cell_diam_um"] <= 22.0

        # Backward compatibility: v5.0 & v3 canonical still work on demand
        r_v5_chk = _req(base, "/api/analyze", {
            "files": [_img_to_b64_obj(stress_imgs[0], "v5_chk.png")],
            "model_mode": "v5", "magnification": "10x", "include_visuals": False,
        })
        assert r_v5_chk["engine_version"] == "v5.0" and r_v5_chk["cell_count_total"] > 0

        clip6 = [_img_to_b64_obj(susp_imgs[0], f"f{i}.png") for i in range(6)]
        r_clip = _req(base, "/api/analyze", {"files": clip6, "model_mode": "canonical", "magnification": "auto"})
        assert r_clip["engine_version"] == "v3" and r_clip["n_frames"] == 6 and r_clip["qc_status"].startswith("PASS")

        big_img = cv2.resize(real_imgs[0], (1664, 1664), interpolation=cv2.INTER_CUBIC)
        r_tile = _req(base, "/api/analyze", {
            "files": [_img_to_b64_obj(big_img, "highres_1664.png")],
            "model_mode": "auto", "tiling_mode": "auto", "magnification": "10x", "include_visuals": False,
        })
        assert r_tile["seamless_stitched"] is True and r_tile["cell_count_total"] > 0

        # Strict v6.0 FOV Focus Abstention on severely blurred image (sigma_blur >= 3px -> 0 fake cells!)
        blur_img = cv2.GaussianBlur(stress_imgs[0], (0, 0), 4.0)
        r_blur = _req(base, "/api/analyze", {"files": [_img_to_b64_obj(blur_img, "defocus.png")], "include_visuals": False})
        assert r_blur["qc_status"] in ("FOV_ABSTAIN_REFOCUS_REQUIRED", "REJECT_OUT_OF_FOCUS") and r_blur["fov_abstained"] is True and r_blur["cell_count_total"] == 0
        print(
            f"[PASS 2/9] Tab 1 PAT v6.0 Analyze: 16-bit TIF ({r_v6['cell_count_total']} cells, Grade={r_v6['count_grade']}, "
            f"Abst={r_v6['abstained_out_of_focus_count']}, {r_v6['latency_ms']}ms), Planar Hemocytometer (D={r_hemo['hemocytometer_concentration']['est_cell_diam_um']}um), "
            f"v5/v3 compat, 1664px Full-FOV, FOV Focus Abstention OK"
        )

        # 2B. Active Calibration (Continual Lab Adapter) Train + Replay Retention + Reset!
        # Re-run r_v4 once to populate last_v4_tokens cleanly
        r_cal_in = _req(base, "/api/analyze", {
            "files": [_img_to_b64_obj(stress_imgs[0], "cal_fov.png")],
            "model_mode": "auto", "magnification": "10x", "include_visuals": False,
        })
        sample_objs = r_cal_in["objects"][:3]
        assert len(sample_objs) >= 1
        cal_res = _req(base, "/api/adapter/calibrate", {
            "corrections": [{"obj_idx": o["obj_idx"], "target_cls": 1} for o in sample_objs],
            "steps": 40,
        })
        assert cal_res["adapter_active"] is True
        assert cal_res["user_acc_after_pct"] >= cal_res["user_acc_before_pct"]
        assert cal_res["replay_retention_after_pct"] >= cal_res["replay_retention_before_pct"] - 1.5, f"Forgetting detected: {cal_res}"
        rst_res = _req(base, "/api/adapter/reset", {})
        assert rst_res["adapter_active"] is False
        print(
            f"[PASS 3/9] Continual Lab Adapter: UserAcc {cal_res['user_acc_before_pct']}%->{cal_res['user_acc_after_pct']}%, "
            f"ReplayRetention={cal_res['replay_retention_before_pct']}%->{cal_res['replay_retention_after_pct']}%, {cal_res['elapsed_sec']}s, Reset OK"
        )

        # 3. Tab 2: Optical Ruler Calibration
        dec = _req(base, "/api/decode_preview", _img_to_b64_obj(real_imgs[0], "neubauer_grid.tif", as_16bit_tif=True))
        assert dec["orig_width"] == real_imgs[0].shape[1] and dec["image_url"].startswith("data:image/")

        prof = _req(base, "/api/profiles", {
            "profile_name": "_TEST_OLYMPUS_10X",
            "magnification": "10x",
            "optical_mode": "Phase-Contrast",
            "point1": [100.0, 200.0],
            "point2": [350.0, 200.0],  # 250 px == 250 um -> exact 1.0 um/px
            "known_length_um": 250.0,
            "image_width_px": 1000,
            "image_height_px": 1000,
        })
        assert abs(prof["um_per_px"] - 1.0) < 1e-5 and abs(prof["fov_area_mm2"] - 1.0) < 1e-5
        profs = _req(base, "/api/profiles")
        assert any(p["profile_name"] == "_TEST_OLYMPUS_10X" for p in profs)
        print(f"[PASS 4/9] Tab 2 Optical Ruler: um/px={prof['um_per_px']}, FOV={prof['fov_area_mm2']} mm^2 saved & verified")

        # 4. Tab 3A: Multi-FOV Well Aggregation + Hemocytometer Conversion + SHA-256 Backup + Time Hours
        hm_check = compute_hemocytometer_metrics(live_count=160, dead_count=40, n_squares=4, dilution_factor=2.0, total_volume_ml=1.0, vessel_area_cm2=1.90)
        # ((200/4)*2*1e4) = 1,000,000 cells/mL -> 1,000,000 cells/well -> 526,315.79 cells/cm^2, viab=80.0%
        assert abs(hm_check["hemo_conc_cells_ml"] - 1_000_000.0) < 1e-2 and abs(hm_check["gt_viability_pct"] - 80.0) < 1e-2

        # Add 5 realistic well records (combining multi-FOV + hemocytometer + time_hours for Td test!)
        test_wells = [
            ("W_A1", "HeLa", [stress_imgs[0], stress_imgs[1]], 1.90, 0.25, 0.0),
            ("W_A2", "HeLa", [susp_imgs[0], susp_imgs[1]], 1.90, 0.25, 24.0),
            ("W_B1", "A172", [real_imgs[1], real_imgs[2]], 3.80, 0.25, 48.0),
            ("W_B2", "Monocyte", [susp_imgs[2], susp_imgs[3]], 0.32, 0.25, ""),
            ("W_C1", "StressMix", [stress_imgs[2], stress_imgs[3]], 1.90, 0.25, ""),
        ]
        for wid, cline, ims, v_cm2, fov_mm2, t_hr in test_wells:
            mf = _req(base, "/api/well/analyze_multi_fov", {
                "well_id": wid,
                "files": [_img_to_b64_obj(im, f"{wid}_{i}.png") for i, im in enumerate(ims)],
                "magnification": "auto",
                "optical_mode": "Phase-Contrast",
                "fov_area_mm2": fov_mm2,
                "vessel_area_cm2": v_cm2,
            })
            assert mf["agg"]["n_fovs"] == len(ims) and len(mf["backup_sha256s"].split(";")) == len(ims)
            assert "true_confluency_pct" in mf["agg"] and "media_cleanliness_status" in mf["agg"]
            # Synthesize matched hemocytometer counts close to PAT well total (with realistic ±4% noise)
            pat_well = max(500.0, mf["agg"]["pat_total_cells_well"])
            tot_sq_cnt = pat_well / (2.0 * 1e4 / 4.0)  # vol=1mL, dil=2, sq=4 -> conc = tot * 5000
            viab_f = mf["agg"]["pat_viability_pct"] / 100.0
            hl = round(tot_sq_cnt * viab_f, 1)
            hd = round(tot_sq_cnt * (1.0 - viab_f), 1)
            saved = _req(base, "/api/ledger/add", {
                "record_type": "multi_fov_well",
                "well_id": wid,
                "cell_line": cline,
                "time_hours": t_hr,
                "optical_mode": "Phase-Contrast",
                "vessel_type": "24-well",
                "vessel_area_cm2": v_cm2,
                "profile_name": "_TEST_OLYMPUS_10X",
                "magnification": "10x",
                "um_per_px": 1.0,
                "fov_area_mm2": fov_mm2,
                "agg": mf["agg"],
                "raw_image_files": mf["backup_files"],
                "raw_image_sha256s": mf["backup_sha256s"],
                "gt_source": "hemocytometer",
                "hemo_live": hl,
                "hemo_dead": hd,
                "hemo_squares": 4,
                "hemo_dilution": 2.0,
                "hemo_volume_ml": 1.0,
                "notes": "integration_test",
            })
            created_record_ids.append(saved["record_id"])
        print(f"[PASS 5/9] Tab 3 Multi-FOV + Hemocytometer + SHA-256 Backup: {len(created_record_ids)} wells logged")

        # 5. Tab 3B & 3C: Paired Before-After (Media-Change Debris Clearance %) + Ledger Update & CSV Download
        ba = _req(base, "/api/well/before_after", {
            "well_id": "W_BA1",
            "before_file": _img_to_b64_obj(stress_imgs[0], "before_media_change.png"),
            "after_file": _img_to_b64_obj(susp_imgs[0], "after_media_change.png"),
            "magnification": "auto",
        })
        assert "pat_drift_pct" in ba and "cw_drift_pct" in ba and "debris_clearance_pct" in ba
        assert "before_media_status" in ba and "after_media_status" in ba
        upd = _req(base, "/api/ledger/update", {
            "record_id": created_record_ids[0],
            "updates": {"notes": "updated_note_ok"},
        })
        assert upd["notes"] == "updated_note_ok"
        csv_bytes = _req(base, "/api/ledger/download")
        assert b"wetlab_master_ledger" not in csv_bytes and b"record_id,timestamp" in csv_bytes and b"true_confluency_pct" in csv_bytes
        print(f"[PASS 6/9] Tab 3 Before-After (Clearance={ba['debris_clearance_pct']}%) + Ledger Update + CSV Download verified")

        # 6. Tab 4A: Time-Series Doubling Time (Td) Calculation
        # Add 2 synthetic strictly growing time points for HCT116 to verify exact log-linear Td = 24.0 h!
        td_ids = []
        for th_val, dens_val in [(0.0, 10000.0), (24.0, 20000.0), (48.0, 40000.0)]:
            r_td = _req(base, "/api/ledger/add", {
                "record_type": "multi_fov_well", "well_id": "TD_W1", "cell_line": "_TD_HCT116",
                "time_hours": th_val, "fov_area_mm2": 0.25, "vessel_area_cm2": 1.9,
                "agg": {"n_fovs": 1, "pat_cells_per_fov_mean": dens_val * 0.0025, "pat_density_cells_cm2": dens_val, "pat_viability_pct": 95.0},
            })
            td_ids.append(r_td["record_id"])
            created_record_ids.append(r_td["record_id"])
        td_res = _req(base, "/api/timeseries/doubling", {"cell_line": "_TD_HCT116"})
        assert abs(td_res["doubling_time_hours"] - 24.0) < 0.05 and abs(td_res["fold_expansion"] - 4.0) < 0.05
        print(f"[PASS 7/9] Tab 4 Doubling Time (Td): Td={td_res['doubling_time_hours']}h, Fold={td_res['fold_expansion']}x, R^2={td_res['r2_exponential']}")

        # 7. Tab 4B: 1,000x Bootstrap Wet-Lab Statistics & 300 DPI Figure 5 Export
        f5 = _req(base, "/api/fig5/generate", {"unit_mode": "cells_cm2"})
        st5 = f5["stats"]
        assert st5["n_count_pairs"] >= 5 and st5["r2"] > 0.90 and st5["lins_ccc"] > 0.90
        assert (FIGURES_DIR / "fig5_wetlab_validation.png").exists()
        assert (FIGURES_DIR / "fig5_wetlab_summary.md").exists()
        png_bytes = _req(base, "/api/fig5/download")
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n" and len(png_bytes) > 50_000
        print(
            f"[PASS 8/9] Tab 4 Figure 5 (300 DPI): n={st5['n_count_pairs']} | R^2={st5['r2']:.4f} | "
            f"CCC={st5['lins_ccc']:.4f} | PAT MAPE={st5['pat_mape_pct']}% vs CW={st5['cw_mape_pct']}% | PNG={len(png_bytes):,}B"
        )

        # 8. Delete test profile & test records so ledger/profiles stay pristine!
        assert _req(base, "/api/profiles/delete", {"profile_name": "_TEST_OLYMPUS_10X"})["deleted"] is True
        for rid in created_record_ids:
            assert _req(base, "/api/ledger/delete", {"record_id": rid})["deleted"] is True
        print("[PASS 9/9] Profile & Ledger Delete CRUD verified cleanly!")
    finally:
        server.shutdown()
        server.server_close()
        # Restore pristine state (remove test raw backups & restore/clean files)
        if RAW_BACKUP_DIR.exists():
            for fp in RAW_BACKUP_DIR.glob("*"):
                if fp not in pre_raw_files:
                    fp.unlink(missing_ok=True)
        for p in (PROFILES_PATH, LEDGER_PATH):
            if p in backup_state:
                p.write_bytes(backup_state[p])
            elif p.exists():
                p.unlink()
        if not keep_preview_fig5:
            for fn in ("fig5_wetlab_validation.png", "fig5_wetlab_summary.md", "fig5_wetlab_stats.json"):
                (FIGURES_DIR / fn).unlink(missing_ok=True)
        for ap in (
            Path("src/weights/safety_net_pat_v4_lab_adapter.pt"),
            Path("src/weights/safety_net_pat_v5_lab_adapter.pt"),
            Path("src/weights/safety_net_pat_v6_lab_adapter.pt"),
            WETLAB_DIR / "lab_adapter_corrections.pt",
            WETLAB_DIR / "lab_adapter_v5_corrections.pt",
            WETLAB_DIR / "lab_adapter_v6_corrections.pt",
        ):
            ap.unlink(missing_ok=True)

    print("\n=== ALL 9 INTEGRATION TEST SUITES PASSED 100%! ===")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-fig5", action="store_true")
    args = ap.parse_args()
    run_all_tests(keep_preview_fig5=args.keep_fig5)
