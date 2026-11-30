"""
SafetyNet-PAT Wet-Lab Workbench Local Offline Web Server (src/lab_workbench.py).

Zero external web frameworks required (Python stdlib ThreadingHTTPServer + HTML5 Canvas UI).
Default inference engine: 1-View Canonical (src/weights/safety_net_pat_canonical.pt).

Launch:
  .venv\\Scripts\\python.exe -m src.lab_workbench [--port 8765] [--no-browser]
Or double-click launch_pat_workbench.bat in the project root.
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from src.workbench_core import (
    FIGURES_DIR,
    LEDGER_PATH,
    VESSEL_AREAS_CM2,
    WorkbenchEngine,
    aggregate_multi_fov_well,
    append_ledger_record,
    compute_doubling_time_from_ledger,
    compute_hemocytometer_metrics,
    decode_microscopy_bytes,
    delete_ledger_record,
    delete_profile,
    encode_bgr_to_data_url,
    ensure_wetlab_dirs,
    generate_wetlab_fig5_and_stats,
    load_profiles,
    read_ledger,
    save_profile,
    save_raw_backup,
    update_ledger_record,
)
from src.workbench_ui import WORKBENCH_HTML


def _decode_b64_file(obj: Dict[str, Any]) -> tuple[bytes, str]:
    raw = base64.b64decode(obj["data_b64"])
    fname = str(obj.get("filename", "image.png"))
    return raw, fname


def create_workbench_server(host: str = "127.0.0.1", port: int = 8765, engine: WorkbenchEngine | None = None) -> ThreadingHTTPServer:
    ensure_wetlab_dirs()
    eng = engine if engine is not None else WorkbenchEngine()
    # Warm up default engine (PAT v4.0 if available, else 1-View Canonical) once at startup
    _ = eng.get_status_info()

    class WorkbenchHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Concise server logs
            pass

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data: bytes, content_type: str, download_name: str = "") -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            try:
                if path in ("/", "/index.html"):
                    self._send_bytes(WORKBENCH_HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif path == "/api/status":
                    self._send_json(eng.get_status_info())
                elif path == "/api/profiles":
                    self._send_json(load_profiles())
                elif path == "/api/ledger":
                    self._send_json(read_ledger())
                elif path == "/api/ledger/download":
                    data = LEDGER_PATH.read_bytes() if LEDGER_PATH.exists() else b""
                    self._send_bytes(data, "text/csv; charset=utf-8", download_name="wetlab_master_ledger.csv")
                elif path == "/api/fig5/download":
                    fp = FIGURES_DIR / "fig5_wetlab_validation.png"
                    if not fp.exists():
                        self._send_json({"error": "Figure 5 not generated yet"}, HTTPStatus.NOT_FOUND)
                    else:
                        self._send_bytes(fp.read_bytes(), "image/png", download_name="fig5_wetlab_validation.png")
                else:
                    self._send_json({"error": f"Unknown route: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            try:
                body = self._read_json()

                if path == "/api/decode_preview":
                    raw, fname = _decode_b64_file(body)
                    img = decode_microscopy_bytes(raw, fname)
                    url, dsc = encode_bgr_to_data_url(img, max_dim=1280)
                    self._send_json(
                        {
                            "image_url": url,
                            "display_scale": dsc,
                            "orig_width": int(img.shape[1]),
                            "orig_height": int(img.shape[0]),
                            "filename": fname,
                        }
                    )
                elif path == "/api/analyze":
                    files_in = body.get("files", [])
                    if not files_in:
                        raise ValueError("No files uploaded")
                    frames = []
                    for fobj in files_in[:6]:
                        raw, fname = _decode_b64_file(fobj)
                        frames.append(decode_microscopy_bytes(raw, fname))
                    res = eng.analyze_frames(
                        frames=frames,
                        magnification=str(body.get("magnification", "auto")),
                        optical_mode=str(body.get("optical_mode", "Auto")),
                        alpha=float(body.get("alpha", 0.05)),
                        enable_vignette_crop=bool(body.get("enable_vignette_crop", True)),
                        enable_hud_mask=bool(body.get("enable_hud_mask", False)),
                        tiling_mode=str(body.get("tiling_mode", "auto")),
                        model_mode=str(body.get("model_mode", "auto")),
                        include_visuals=bool(body.get("include_visuals", True)),
                    )
                    self._send_json(res)
                elif path == "/api/adapter/calibrate":
                    res = eng.calibrate_lab_adapter(
                        corrections=list(body.get("corrections", [])),
                        steps=int(body.get("steps", 120)),
                    )
                    self._send_json(res)
                elif path == "/api/adapter/reset":
                    self._send_json(eng.reset_lab_adapter())
                elif path == "/api/timeseries/doubling":
                    res = compute_doubling_time_from_ledger(
                        cell_line=str(body.get("cell_line", "")),
                        well_id=str(body.get("well_id", "")),
                    )
                    self._send_json(res)
                elif path == "/api/profiles":
                    rec = save_profile(
                        profile_name=str(body.get("profile_name", "")),
                        magnification=str(body.get("magnification", "10x")),
                        optical_mode=str(body.get("optical_mode", "Brightfield")),
                        point1=tuple(body["point1"]),
                        point2=tuple(body["point2"]),
                        known_length_um=float(body["known_length_um"]),
                        image_width_px=int(body["image_width_px"]),
                        image_height_px=int(body["image_height_px"]),
                        notes=str(body.get("notes", "")),
                    )
                    self._send_json(rec)
                elif path == "/api/profiles/delete":
                    ok = delete_profile(str(body.get("profile_name", "")))
                    self._send_json({"deleted": ok})
                elif path == "/api/well/analyze_multi_fov":
                    files_in = body.get("files", [])
                    if not files_in:
                        raise ValueError("No FOV images uploaded")
                    well_id = str(body.get("well_id", "Well"))
                    mag = str(body.get("magnification", "auto"))
                    opt = str(body.get("optical_mode", "Phase-Contrast"))
                    fov_mm2 = float(body.get("fov_area_mm2", 0.25))
                    vessel_cm2 = float(body.get("vessel_area_cm2", 1.90))
                    m_mode = str(body.get("model_mode", "auto"))

                    fov_results = []
                    backup_files: List[str] = []
                    backup_shas: List[str] = []
                    for idx, fobj in enumerate(files_in[:5]):
                        raw, fname = _decode_b64_file(fobj)
                        bfn, sha = save_raw_backup(raw, fname, tag=f"{well_id}_fov{idx+1}")
                        backup_files.append(bfn)
                        backup_shas.append(sha)
                        img = decode_microscopy_bytes(raw, fname)
                        r = eng.analyze_frames(
                            [img], magnification=mag, optical_mode=opt,
                            enable_hud_mask=False, model_mode=m_mode, include_visuals=False,
                        )
                        fov_results.append(r)

                    agg = aggregate_multi_fov_well(fov_results, fov_area_mm2=fov_mm2, vessel_area_cm2=vessel_cm2)
                    self._send_json(
                        {
                            "agg": agg,
                            "per_fov": fov_results,
                            "backup_files": ";".join(backup_files),
                            "backup_sha256s": ";".join(backup_shas),
                        }
                    )
                elif path == "/api/well/before_after":
                    well_id = str(body.get("well_id", "Well"))
                    mag = str(body.get("magnification", "auto"))
                    opt = str(body.get("optical_mode", "Phase-Contrast"))
                    m_mode = str(body.get("model_mode", "auto"))
                    rb, fb = _decode_b64_file(body["before_file"])
                    ra, fa = _decode_b64_file(body["after_file"])
                    bf1, sh1 = save_raw_backup(rb, fb, tag=f"{well_id}_before")
                    bf2, sh2 = save_raw_backup(ra, fa, tag=f"{well_id}_after")
                    res_b = eng.analyze_frames([decode_microscopy_bytes(rb, fb)], magnification=mag, optical_mode=opt, enable_hud_mask=False, model_mode=m_mode, include_visuals=False)
                    res_a = eng.analyze_frames([decode_microscopy_bytes(ra, fa)], magnification=mag, optical_mode=opt, enable_hud_mask=False, model_mode=m_mode, include_visuals=False)
                    pat_drift = abs(res_a["cell_count_total"] - res_b["cell_count_total"]) / float(max(1, res_b["cell_count_total"])) * 100.0
                    cw_drift = abs(res_a["naive_unfiltered_count"] - res_b["naive_unfiltered_count"]) / float(max(1, res_b["naive_unfiltered_count"])) * 100.0
                    b_deb_tot = int(res_b["debris_count"]) + int(res_b.get("fine_debris_count", 0))
                    a_deb_tot = int(res_a["debris_count"]) + int(res_a.get("fine_debris_count", 0))
                    deb_clearance = ((b_deb_tot - a_deb_tot) / float(max(1, b_deb_tot))) * 100.0 if b_deb_tot > 0 else 0.0
                    # Optical Focus & Contrast Drift (%) between Before & After captures
                    b_foc = float(res_b.get("raw_laplacian_var", 0.0))
                    a_foc = float(res_a.get("raw_laplacian_var", 0.0))
                    focus_drift_pct = ((a_foc - b_foc) / max(1e-6, b_foc) * 100.0) if b_foc > 1e-3 else 0.0
                    b_std = float(res_b.get("gray_contrast_std", 0.0))
                    a_std = float(res_a.get("gray_contrast_std", 0.0))
                    contrast_drift_pct = ((a_std - b_std) / max(1e-6, b_std) * 100.0) if b_std > 1e-3 else 0.0
                    opt_drift_warn = bool(abs(focus_drift_pct) >= 15.0 or abs(contrast_drift_pct) >= 15.0)
                    b_confl = float(res_b.get("true_confluency_pct", 0.0))
                    a_confl = float(res_a.get("true_confluency_pct", 0.0))
                    self._send_json(
                        {
                            "before": res_b,
                            "after": res_a,
                            "pat_drift_pct": round(pat_drift, 2),
                            "cw_drift_pct": round(cw_drift, 2),
                            "optical_focus_drift_pct": round(focus_drift_pct, 2),
                            "optical_contrast_drift_pct": round(contrast_drift_pct, 2),
                            "optical_drift_warning": opt_drift_warn,
                            "before_true_confluency_pct": round(b_confl, 2),
                            "after_true_confluency_pct": round(a_confl, 2),
                            "delta_confluency_pp": round(a_confl - b_confl, 2),
                            "before_total_debris": b_deb_tot,
                            "after_total_debris": a_deb_tot,
                            "debris_clearance_pct": round(deb_clearance, 2),
                            "before_media_status": res_b.get("media_cleanliness_status", "CLEAN"),
                            "after_media_status": res_a.get("media_cleanliness_status", "CLEAN"),
                            "backup_files": f"{bf1};{bf2}",
                            "backup_sha256s": f"{sh1};{sh2}",
                        }
                    )
                elif path == "/api/ledger/add":
                    agg = body.get("agg", {})
                    fov_mm2 = float(body.get("fov_area_mm2", 0.25))
                    v_area = float(body.get("vessel_area_cm2", 1.90))
                    fov_cm2 = max(1e-9, fov_mm2 / 100.0) if fov_mm2 > 0 else 0.0
                    pat_mean = float(agg.get("pat_cells_per_fov_mean", 0.0))
                    naive_mean = float(agg.get("naive_cells_per_fov_mean", pat_mean))
                    pat_dens = float(agg.get("pat_density_cells_cm2", (pat_mean / fov_cm2) if fov_cm2 > 0 else 0.0))
                    naive_dens = float(agg.get("naive_density_cells_cm2", (naive_mean / fov_cm2) if fov_cm2 > 0 else 0.0))
                    pat_well = float(agg.get("pat_total_cells_well", pat_dens * v_area))

                    raw_files = str(body.get("raw_image_files", ""))
                    raw_shas = str(body.get("raw_image_sha256s", ""))
                    if body.get("backup_raw_file") and not raw_files:
                        rb, fb = _decode_b64_file(body["backup_raw_file"])
                        bf, sh = save_raw_backup(rb, fb, tag=str(body.get("well_id", "fov")))
                        raw_files, raw_shas = bf, sh

                    rec: Dict[str, Any] = {
                        "record_type": body.get("record_type", "multi_fov_well"),
                        "well_id": body.get("well_id", ""),
                        "cell_line": body.get("cell_line", ""),
                        "optical_mode": body.get("optical_mode", "Phase-Contrast"),
                        "vessel_type": body.get("vessel_type", "24-well"),
                        "vessel_area_cm2": round(v_area, 4),
                        "profile_name": body.get("profile_name", ""),
                        "magnification": body.get("magnification", "10x"),
                        "um_per_px": body.get("um_per_px", ""),
                        "fov_area_mm2": round(fov_mm2, 6),
                        "n_fovs": agg.get("n_fovs", 1),
                        "pat_cells_per_fov_mean": round(pat_mean, 3),
                        "pat_cells_per_fov_sd": round(float(agg.get("pat_cells_per_fov_sd", 0.0)), 3),
                        "naive_cells_per_fov_mean": round(naive_mean, 3),
                        "pat_density_cells_cm2": round(pat_dens, 2),
                        "naive_density_cells_cm2": round(naive_dens, 2),
                        "pat_total_cells_well": round(pat_well, 2),
                        "pat_viability_pct": agg.get("pat_viability_pct", 0.0),
                        "cw_viability_pct": agg.get("cw_viability_pct", 0.0),
                        "debris_count_mean": agg.get("debris_count_mean", 0.0),
                        "debris_index_mean": agg.get("debris_index_mean", 0.0),
                        "d_count_bias_pct": agg.get("d_count_bias_pct", 0.0),
                        "d_viab_bias_pp": agg.get("d_viab_bias_pp", 0.0),
                        "is_contaminated": agg.get("is_contaminated", False),
                        "min_conformal_p": agg.get("min_conformal_p", 1.0),
                        "gt_source": body.get("gt_source", "none"),
                        "gt_cells_per_fov": body.get("gt_cells_per_fov", ""),
                        "gt_viability_pct": body.get("gt_viability_pct", ""),
                        "before_pat_count": body.get("before_pat_count", ""),
                        "after_pat_count": body.get("after_pat_count", ""),
                        "before_naive_count": body.get("before_naive_count", ""),
                        "after_naive_count": body.get("after_naive_count", ""),
                        "before_pat_viab_pct": body.get("before_pat_viab_pct", ""),
                        "after_pat_viab_pct": body.get("after_pat_viab_pct", ""),
                        "time_hours": body.get("time_hours", ""),
                        "spread_live_mean": agg.get("spread_live_mean", ""),
                        "rounded_live_mean": agg.get("rounded_live_mean", ""),
                        "rounding_stress_index_pct": agg.get("rounding_stress_index_pct", ""),
                        "true_confluency_pct": agg.get("true_confluency_pct", ""),
                        "fine_debris_count_mean": agg.get("fine_debris_count_mean", ""),
                        "media_cleanliness_status": agg.get("media_cleanliness_status", ""),
                        "debris_clearance_pct": body.get("debris_clearance_pct", ""),
                        "raw_image_files": raw_files,
                        "raw_image_sha256s": raw_shas,
                        "notes": body.get("notes", ""),
                    }

                    if rec["gt_source"] == "hemocytometer" and body.get("hemo_live") is not None:
                        hl = float(body["hemo_live"])
                        hd = float(body.get("hemo_dead") or 0.0)
                        sq = float(body.get("hemo_squares") or 4.0)
                        dil = float(body.get("hemo_dilution") or 2.0)
                        vol = float(body.get("hemo_volume_ml") or 1.0)
                        hm = compute_hemocytometer_metrics(hl, hd, sq, dil, vol, v_area)
                        rec.update(
                            {
                                "hemo_live": hl,
                                "hemo_dead": hd,
                                "hemo_squares": sq,
                                "hemo_dilution": dil,
                                "hemo_volume_ml": vol,
                                **hm,
                            }
                        )

                    saved = append_ledger_record(rec)
                    self._send_json(saved)
                elif path == "/api/ledger/update":
                    upd = update_ledger_record(str(body["record_id"]), dict(body.get("updates", {})))
                    if upd is None:
                        self._send_json({"error": "Record not found"}, HTTPStatus.NOT_FOUND)
                    else:
                        self._send_json(upd)
                elif path == "/api/ledger/delete":
                    ok = delete_ledger_record(str(body["record_id"]))
                    self._send_json({"deleted": ok})
                elif path == "/api/fig5/generate":
                    res = generate_wetlab_fig5_and_stats(unit_mode=str(body.get("unit_mode", "auto")))
                    self._send_json(res)
                else:
                    self._send_json({"error": f"Unknown POST route: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), WorkbenchHandler)


def main() -> None:
    ap = argparse.ArgumentParser(description="SafetyNet-PAT Wet-Lab Workbench Local Server")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser")
    args = ap.parse_args()

    print("==================================================================", flush=True)
    print("  SafetyNet-PAT v4.0 Wet-Lab Workbench (100% Offline Local Engine)", flush=True)
    print("  Loading PAT v4.0 Seamless Full-FOV (6-State + Confluency + Adapter)...", flush=True)
    print("==================================================================", flush=True)

    server = create_workbench_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"[Workbench] Ready at {url}  (Press Ctrl+C to stop)", flush=True)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Workbench] Shutting down cleanly...", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
