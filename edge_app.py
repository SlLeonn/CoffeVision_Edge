"""Lightweight local Edge web server for Raspberry Pi 4 (1 GB RAM friendly).

Serves the offline single-page UI, smooth loopback MJPEG USB viewfinder, live
V4L2 camera controls, and single-photo YOLO11n inference through coffeevision.py
on a single loopback port without Streamlit/PyArrow/Pandas RAM overhead.
"""

import argparse
import base64
import csv
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
import platform
from threading import Lock, RLock
import time
from urllib.parse import parse_qs, urlparse

from dashboard.utils.inference import (
    EXPOSURE_ABS_KEYS,
    EXPOSURE_AUTO_KEYS,
    HARDWARE_SLIDER_CONTROLS,
    _load_engine,
    apply_image_adjustments,
    capture_usb_photo,
    get_usb_preview,
    list_usb_video_devices,
    list_v4l2_controls,
    photo_predict,
    set_v4l2_controls,
    stop_usb_preview,
)
from dashboard.utils.paths import ROOT, RUN, config, discover_models
from dashboard.utils.reports import (
    benchmark_reductions,
    benchmark_row,
    is_executorch_dir,
    model_stamp,
    parse_cli_json,
    validate_model_path,
)

UI_HTML = Path(__file__).resolve().parent / "edge_ui/index.html"
MAX_UPLOAD_BYTES = 35 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
EVAL_PNG_NAMES = (
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "BoxPR_curve.png",
    "BoxF1_curve.png",
    "BoxP_curve.png",
    "BoxR_curve.png",
    "results.png",
)


class EdgeModelManager:
    """Keeps at most one model resident in RAM and frees previous weights before switching."""

    def __init__(self, loader=_load_engine, predictor=photo_predict):
        self._loader = loader
        self._predictor = predictor
        self._lock = RLock()
        self._key = None
        self._model = None
        self._model_lock = None
        self._path_str = None

    @property
    def loaded_model_path(self):
        with self._lock:
            return self._path_str

    def unload(self):
        with self._lock:
            self._model = None
            self._model_lock = None
            self._key = None
            self._path_str = None
        gc.collect()

    def predict_image(self, model_path, image, cfg, device="cpu"):
        valid = validate_model_path(model_path)
        stamp = model_stamp(valid)
        key = (str(valid.resolve()), stamp)
        with self._lock:
            if self._key != key or self._model is None:
                self._model = None
                self._model_lock = None
                self._key = None
                self._path_str = None
                gc.collect()
                self._model, self._model_lock = self._loader(valid)
                self._key = key
                self._path_str = str(valid)
            return self._predictor(self._model, self._model_lock, image, cfg, device)


def _memory_summary_mib():
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    values = {}
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            try:
                values[parts[0][:-1]] = int(parts[1]) / 1024.0
            except ValueError:
                continue
    if "MemTotal" not in values:
        return None
    return {
        "total_mib": round(values["MemTotal"], 1),
        "available_mib": round(values.get("MemAvailable", 0.0), 1),
    }


def _read_csv_rows(path):
    if not path.is_file():
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream, skipinitialspace=True):
            row = {}
            for k, v in raw.items():
                key = k.strip()
                val = v.strip()
                if key == "epoch":
                    row[key] = int(float(val))
                else:
                    try:
                        row[key] = float(val)
                    except ValueError:
                        row[key] = val
            rows.append(row)
    rows.sort(key=lambda item: item.get("epoch", 0))
    return rows


def _encode_image_b64(image, fmt="JPEG", quality=85):
    buf = BytesIO()
    if fmt == "JPEG":
        image.convert("RGB").save(buf, format="JPEG", quality=quality)
    else:
        image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_int(value, default=None):
    if value is None or value == "" or value == "null":
        return default
    return int(value)


def _parse_float(value, default=1.0, *, min_val=None, max_val=None):
    if value is None or value == "":
        num = float(default)
    else:
        num = float(value)
    if not math.isfinite(num):
        raise ValueError("Se esperaba un número finito.")
    if min_val is not None:
        num = max(min_val, num)
    if max_val is not None:
        num = min(max_val, num)
    return num


def _resolve_asset_path(name):
    if "/" in name or "\\" in name or ".." in name:
        return None
    if name == "cultivo.svg":
        p = ROOT / "dashboard/assets/cultivo.svg"
        return (p, "image/svg+xml") if p.is_file() else None
    if name in EVAL_PNG_NAMES:
        p = RUN / name
        if not p.is_file():
            p = RUN / name.replace("Box", "")
        return (p, "image/png") if p.is_file() else None
    return None


def _build_status(manager):
    models = []
    for p in discover_models():
        try:
            label = str(p.relative_to(ROOT))
        except ValueError:
            label = str(p)
        models.append({
            "label": label,
            "path": str(p),
            "backend": "ExecuTorch" if is_executorch_dir(p) else "PyTorch",
        })
    cfg = config()
    return {
        "root": str(ROOT),
        "platform": platform.system(),
        "arch": platform.machine(),
        "memory": _memory_summary_mib(),
        "config": {
            "imgsz": int(cfg.get("imgsz", 640)),
            "confidence": float(cfg.get("confidence", 0.25)),
            "nms_iou": float(cfg.get("nms_iou", 0.70)),
        },
        "models": models,
        "loaded_model": manager.loaded_model_path,
        "cameras": list_usb_video_devices(),
        "artifacts": {
            "baseline_pt": (RUN / "weights/best.pt").is_file(),
            "executorch": any(m["backend"] == "ExecuTorch" for m in models),
            "results_csv": (RUN / "results.csv").is_file(),
            "epoch_map_csv": (RUN / "epoch-map.csv").is_file(),
        },
    }


def _build_metrics():
    pngs = []
    for name in EVAL_PNG_NAMES:
        resolved = _resolve_asset_path(name)
        if resolved is not None:
            pngs.append(name)
    args_path = RUN / "args.yaml"
    return {
        "results": _read_csv_rows(RUN / "results.csv"),
        "epoch_map": _read_csv_rows(RUN / "epoch-map.csv"),
        "args_yaml": args_path.read_text(encoding="utf-8") if args_path.is_file() else None,
        "plots": pngs,
    }


def _format_prediction_payload(image, annotated, data, ms, model_path):
    return {
        "width": data["width"],
        "height": data["height"],
        "detections": data["detections"],
        "ms": round(float(ms), 1),
        "model": str(model_path),
        "original_b64": _encode_image_b64(image, fmt="JPEG", quality=88),
        "annotated_b64": _encode_image_b64(annotated, fmt="PNG"),
    }


def create_server(
    host="127.0.0.1",
    port=8501,
    *,
    manager=None,
    stream=None,
    v4l2_lister=list_v4l2_controls,
    v4l2_setter=set_v4l2_controls,
    usb_capturer=capture_usb_photo,
):
    model_mgr = manager or EdgeModelManager()
    cam_stream = stream or get_usb_preview()
    stream_lock = Lock()
    active_streams = {"count": 0}

    class _ReusableServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, payload, status=200):
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            if length > MAX_UPLOAD_BYTES:
                raise ValueError("La solicitud supera el tamaño máximo permitido (35 MB).")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("El cuerpo JSON debe ser un objeto.")
            return data

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    html = UI_HTML.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(html)
                    return

                if path == "/api/status":
                    self._send_json(_build_status(model_mgr))
                    return

                if path == "/api/metrics":
                    self._send_json(_build_metrics())
                    return

                if path == "/api/camera/controls":
                    cam_idx = _parse_int(qs.get("cam", ["0"])[0], 0)
                    ctrls = v4l2_lister(cam_idx)
                    self._send_json({
                        "cam": cam_idx,
                        "controls": ctrls,
                        "auto_keys": list(EXPOSURE_AUTO_KEYS),
                        "abs_keys": list(EXPOSURE_ABS_KEYS),
                        "slider_meta": [list(item) for item in HARDWARE_SLIDER_CONTROLS],
                    })
                    return

                if path.startswith("/api/assets/"):
                    asset_name = path.removeprefix("/api/assets/")
                    resolved = _resolve_asset_path(asset_name)
                    if resolved is None:
                        self.send_error(404)
                        return
                    file_path, mime = resolved
                    blob = file_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(len(blob)))
                    self.send_header("Cache-Control", "max-age=60")
                    self.end_headers()
                    self.wfile.write(blob)
                    return

                if path == "/api/stream":
                    cam_idx = _parse_int(qs.get("cam", ["0"])[0], 0)
                    if cam_idx < 0:
                        raise ValueError("Índice de cámara inválido.")
                    width = _parse_int(qs.get("w", [None])[0], None)
                    height = _parse_int(qs.get("h", [None])[0], None)
                    quality = max(30, min(90, _parse_int(qs.get("q", ["55"])[0], 55)))
                    max_width = max(240, min(960, _parse_int(qs.get("mw", ["480"])[0], 480)))
                    gamma = _parse_float(qs.get("gamma", ["1.0"])[0], 1.0, min_val=0.1, max_val=5.0)
                    brightness = _parse_float(qs.get("brightness", ["1.0"])[0], 1.0, min_val=0.1, max_val=5.0)

                    with stream_lock:
                        cam_stream.start(cam_idx, width=width, height=height)
                        active_streams["count"] += 1

                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                    self.send_header("Pragma", "no-cache")
                    self.end_headers()

                    last_seq = -1
                    try:
                        while cam_stream.is_running:
                            seq = cam_stream.wait_for_frame(last_seq, timeout=1.0)
                            if seq == last_seq:
                                continue
                            last_seq = seq
                            jpeg = cam_stream.latest_jpeg(
                                quality=quality, max_width=max_width, gamma=gamma, brightness=brightness
                            )
                            if jpeg is None:
                                continue
                            header = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header + jpeg + b"\r\n")
                            self.wfile.flush()
                    except Exception:
                        return
                    finally:
                        with stream_lock:
                            active_streams["count"] = max(0, active_streams["count"] - 1)
                            if active_streams["count"] == 0:
                                cam_stream.stop()
                    return

                self.send_error(404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()

                if path == "/api/camera/stop":
                    with stream_lock:
                        cam_stream.stop()
                    self._send_json({"stopped": True})
                    return

                if path == "/api/camera/controls":
                    cam_idx = int(body.get("cam", 0))
                    if cam_idx < 0:
                        raise ValueError("Índice de cámara inválido.")
                    if body.get("reset"):
                        ctrls = v4l2_lister(cam_idx)
                        defaults = {k: info["default"] for k, info in ctrls.items() if "default" in info}
                        ok = v4l2_setter(cam_idx, defaults)
                        self._send_json({"ok": ok, "controls": v4l2_lister(cam_idx)})
                        return
                    updates = body.get("controls", {})
                    if not isinstance(updates, dict):
                        raise ValueError("controls debe ser un diccionario.")
                    ok = v4l2_setter(cam_idx, updates)
                    self._send_json({"ok": ok})
                    return

                if path == "/api/capture":
                    cam_idx = int(body.get("cam", 0))
                    if cam_idx < 0:
                        raise ValueError("Índice de cámara inválido.")
                    width = _parse_int(body.get("width"), None)
                    height = _parse_int(body.get("height"), None)
                    gamma = _parse_float(body.get("gamma", 1.0), 1.0, min_val=0.1, max_val=5.0)
                    brightness = _parse_float(body.get("brightness", 1.0), 1.0, min_val=0.1, max_val=5.0)
                    model_path = body.get("model") or str(RUN / "weights/best.pt")
                    device = str(body.get("device", "cpu"))
                    cfg = config()
                    cfg["confidence"] = _parse_float(body.get("confidence", cfg["confidence"]), cfg["confidence"], min_val=0.001, max_val=1.0)
                    cfg["nms_iou"] = _parse_float(body.get("nms_iou", cfg["nms_iou"]), cfg["nms_iou"], min_val=0.01, max_val=1.0)

                    with stream_lock:
                        active_cfg = getattr(cam_stream, "active_settings", None)
                        same_stream = cam_stream.is_running and (
                            active_cfg is None or active_cfg == (cam_idx, width, height)
                        )
                        if same_stream:
                            image = cam_stream.capture_rgb(gamma=gamma, brightness=brightness)
                        else:
                            if cam_stream.is_running:
                                cam_stream.stop()
                            image = apply_image_adjustments(
                                usb_capturer(cam_idx, width=width, height=height),
                                gamma=gamma,
                                brightness=brightness,
                            )
                    annotated, data, ms = model_mgr.predict_image(model_path, image, cfg, device)
                    self._send_json(_format_prediction_payload(image, annotated, data, ms, model_path))
                    return

                if path == "/api/predict":
                    raw_b64 = body.get("image_b64", "")
                    if not raw_b64:
                        raise ValueError("Falta la imagen (image_b64).")
                    if "," in raw_b64 and raw_b64.startswith("data:"):
                        raw_b64 = raw_b64.split(",", 1)[1]
                    raw_bytes = base64.b64decode(raw_b64, validate=True)
                    from PIL import Image, ImageOps

                    with Image.open(BytesIO(raw_bytes)) as opened:
                        if opened.width * opened.height > MAX_IMAGE_PIXELS:
                            raise ValueError("Imagen demasiado grande (máximo 25 MP).")
                        image = ImageOps.exif_transpose(opened).convert("RGB")
                    model_path = body.get("model") or str(RUN / "weights/best.pt")
                    device = str(body.get("device", "cpu"))
                    cfg = config()
                    cfg["confidence"] = _parse_float(body.get("confidence", cfg["confidence"]), cfg["confidence"], min_val=0.001, max_val=1.0)
                    cfg["nms_iou"] = _parse_float(body.get("nms_iou", cfg["nms_iou"]), cfg["nms_iou"], min_val=0.01, max_val=1.0)
                    annotated, data, ms = model_mgr.predict_image(model_path, image, cfg, device)
                    self._send_json(_format_prediction_payload(image, annotated, data, ms, model_path))
                    return

                if path == "/api/reports/evaluate":
                    files = body.get("files", [])
                    reports = []
                    for item in files:
                        d = parse_cli_json(item["content"])
                        reports.append({"name": item["name"], "data": d})
                    self._send_json({"reports": reports})
                    return

                if path == "/api/reports/benchmark":
                    files = body.get("files", [])
                    parsed_items = []
                    rows = []
                    for item in files:
                        d = parse_cli_json(item["content"])
                        parsed_items.append((item["name"], d))
                        rows.append(benchmark_row(item["name"], d))
                    base_idx = int(body.get("base_index", 0))
                    if parsed_items and not (0 <= base_idx < len(parsed_items)):
                        base_idx = 0
                    reductions = []
                    if len(parsed_items) >= 2:
                        _, base_data = parsed_items[base_idx]
                        for idx, (name, d) in enumerate(parsed_items):
                            if idx == base_idx:
                                continue
                            red = benchmark_reductions(base_data, d)
                            reductions.append({
                                "Comparado": f"#{idx + 1} · {name}",
                                **{k: (None if v is None else round(v, 2)) for k, v in red.items()},
                            })
                    self._send_json({
                        "rows": rows,
                        "base_index": base_idx,
                        "reductions": reductions,
                        "raw": [{"name": n, "data": d} for n, d in parsed_items],
                    })
                    return

                self.send_error(404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    server = _ReusableServer((host, int(port)), _Handler)
    return server


def main():
    parser = argparse.ArgumentParser(description="CoffeeVision Edge — servidor web local ultraliviano para Pi 4.")
    parser.add_argument("--host", default="127.0.0.1", help="Dirección de escucha (por defecto loopback 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8501, help="Puerto HTTP local (por defecto 8501).")
    args = parser.parse_args()
    server = create_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    print(f"CoffeeVision Edge (modo ultraliviano) activo en http://{args.host}:{actual_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_usb_preview()
        server.server_close()


if __name__ == "__main__":
    main()
