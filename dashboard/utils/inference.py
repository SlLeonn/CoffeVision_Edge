import atexit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, RLock, Thread
import time

from .reports import validate_model_path

_CTRL_LINE_RE = re.compile(
    r"^\s*([a-z0-9_]+)\s+0x[0-9a-f]+\s+\((int|bool|menu)\)\s*:\s*(.*)$"
)
_CTRL_NAME_RE = re.compile(r"^[a-z0-9_]+$")
_KV_RE = re.compile(r"\b(min|max|step|default|value)=(-?\d+)")

EXPOSURE_AUTO_KEYS = ("auto_exposure", "exposure_auto")
EXPOSURE_ABS_KEYS = ("exposure_time_absolute", "exposure_absolute")
HARDWARE_SLIDER_CONTROLS = (
    ("brightness", "Brillo (hardware)"),
    ("contrast", "Contraste (hardware)"),
    ("gain", "Ganancia (hardware)"),
    ("backlight_compensation", "Compensación contraluz"),
    ("gamma", "Gamma (hardware)"),
)


def _load_engine(path):
    from coffeevision import load_model

    model = load_model(validate_model_path(path))
    names = model.names
    actual = {
        int(k): str(v).lower()
        for k, v in (names.items() if isinstance(names, dict) else enumerate(names))
    }
    if actual != {0: "roya", 1: "coco", 2: "minador"}:
        raise ValueError(f"Checkpoint no corresponde a las tres clases de café: {actual}")
    return model, RLock()


def engine(path, stamp):
    import streamlit as st

    return _cached_engine(st)(str(path), stamp)


def _cached_engine(st):
    fn = getattr(_cached_engine, "_fn", None)
    if fn is None:
        @st.cache_resource(max_entries=1)
        def cached(path, stamp):
            return _load_engine(path)

        _cached_engine._fn = cached
        fn = cached
    return fn


def photo_predict(model, lock, image, cfg, device):
    from coffeevision import detections, predict

    with TemporaryDirectory() as d:
        p = Path(d) / "photo.png"
        image.save(p)
        with lock:
            t = time.perf_counter()
            result = predict(model, p, cfg, device)
            data = detections(result)
            ms = (time.perf_counter() - t) * 1000
            annotated = result.plot(pil=True)
    return annotated, data, ms


def list_usb_video_devices(dev_dir=Path("/dev"), system_name=None):
    """Return numerically sorted Linux /dev/videoN indices, or [0, 1, 2, 3] elsewhere."""
    os_name = platform.system() if system_name is None else system_name
    if os_name != "Linux":
        return [0, 1, 2, 3]
    devices = []
    for p in Path(dev_dir).glob("video*"):
        suffix = p.name.removeprefix("video")
        if suffix.isdigit():
            devices.append(int(suffix))
    return sorted(devices) or [0, 1, 2, 3]


def parse_v4l2_controls(text):
    """Parse `v4l2-ctl --list-ctrls` stdout into structured control metadata."""
    controls = {}
    for line in text.splitlines():
        match = _CTRL_LINE_RE.match(line)
        if not match:
            continue
        name, ctrl_type, rest = match.groups()
        entry = {"type": ctrl_type, "inactive": "inactive" in rest}
        for key, raw_val in _KV_RE.findall(rest):
            entry[key] = int(raw_val)
        if "value" in entry:
            controls[name] = entry
    return controls


def list_v4l2_controls(camera_index, runner=subprocess.run):
    """Query supported hardware V4L2 controls for `/dev/videoN` on Linux."""
    if platform.system() != "Linux" or shutil.which("v4l2-ctl") is None:
        return {}
    dev = f"/dev/video{int(camera_index)}"
    try:
        proc = runner(
            ["v4l2-ctl", "-d", dev, "--list-ctrls"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except OSError:
        return {}
    if proc.returncode != 0:
        return {}
    return parse_v4l2_controls(proc.stdout)


def set_v4l2_controls(camera_index, controls, runner=subprocess.run):
    """Apply V4L2 controls in safe order (auto_exposure before exposure_time_absolute)."""
    idx = int(camera_index)
    if idx < 0:
        raise ValueError(f"Índice de cámara inválido: {idx}")
    if not controls:
        return False
    for key in controls:
        if not isinstance(key, str) or not _CTRL_NAME_RE.fullmatch(key):
            raise ValueError(f"Nombre de control V4L2 inválido: {key!r}")
    if platform.system() != "Linux" or shutil.which("v4l2-ctl") is None:
        return False
    dev = f"/dev/video{idx}"
    ordered = []
    for key in EXPOSURE_AUTO_KEYS:
        if key in controls:
            ordered.append((key, int(controls[key])))
    for key, val in controls.items():
        if key not in EXPOSURE_AUTO_KEYS:
            ordered.append((key, int(val)))

    ok = True
    for key, val in ordered:
        try:
            proc = runner(
                ["v4l2-ctl", "-d", dev, f"--set-ctrl={key}={val}"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode != 0:
                ok = False
        except OSError:
            return False
    return ok


def apply_image_adjustments(image, *, gamma=1.0, brightness=1.0):
    """Apply optional software gamma and brightness correction to an RGB PIL.Image."""
    out = image
    if abs(float(gamma) - 1.0) > 1e-3:
        g = max(0.1, float(gamma))
        lut = [min(255, max(0, int(round(((i / 255.0) ** (1.0 / g)) * 255.0)))) for i in range(256)]
        out = out.point(lut * len(out.getbands()))
    if abs(float(brightness) - 1.0) > 1e-3:
        from PIL import ImageEnhance

        out = ImageEnhance.Brightness(out).enhance(max(0.1, float(brightness)))
    return out


def _open_usb_capture(idx, width, height, cv2):
    cap = None
    if platform.system() == "Linux" and hasattr(cv2, "CAP_V4L2"):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"No se pudo abrir la cámara USB índice {idx} (/dev/video{idx}). "
            "Verifica que esté conectada, no esté ocupada por otro proceso y que el usuario pertenezca al grupo 'video'."
        )
    # Prefer MJPG and minimal internal buffer to avoid USB 2.0 lag on Raspberry Pi 4.
    if hasattr(cv2, "VideoWriter_fourcc") and hasattr(cv2, "CAP_PROP_FOURCC"):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if hasattr(cv2, "CAP_PROP_FPS"):
        cap.set(cv2.CAP_PROP_FPS, 15)
    if width is not None and height is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    return cap


def capture_usb_photo(camera_index=0, width=None, height=None, warmup_frames=8, cv2_module=None):
    """Capture a single RGB still photo from a local USB camera (e.g. Raspberry Pi 4 /dev/videoN)."""
    cv2 = cv2_module
    if cv2 is None:
        import cv2 as _cv2

        cv2 = _cv2

    idx = int(camera_index)
    cap = _open_usb_capture(idx, width, height, cv2)
    try:
        for _ in range(max(0, int(warmup_frames))):
            cap.read()

        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(
                f"La cámara USB índice {idx} abrió pero no entregó ningún fotograma."
            )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        from PIL import Image

        return Image.fromarray(rgb)
    finally:
        cap.release()


class UsbCameraStream:
    """Lightweight background reader for a local USB viewfinder (no model inference)."""

    def __init__(self, frame_interval=0.04):
        self._frame_interval = frame_interval
        self._lock = Lock()
        self._cond = Condition(self._lock)
        self._stop = Event()
        self._thread = None
        self._settings = None
        self._cv2 = None
        self._latest_bgr = None
        self._frame_seq = 0
        self._jpeg_cache_key = None
        self._jpeg_cache_bytes = None
        self._error = None

    @property
    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    @property
    def active_settings(self):
        with self._lock:
            return self._settings

    @property
    def frame_seq(self):
        with self._lock:
            return self._frame_seq

    def wait_for_frame(self, last_seq, timeout=1.0):
        with self._cond:
            if self._frame_seq == last_seq and self.is_running:
                self._cond.wait(timeout=timeout)
            return self._frame_seq

    def start(self, camera_index=0, width=None, height=None, cv2_module=None):
        settings = (int(camera_index), width, height)
        with self._lock:
            if self.is_running and self._settings == settings:
                return
        self.stop()

        cv2 = cv2_module
        if cv2 is None:
            import cv2 as _cv2

            cv2 = _cv2

        cap = _open_usb_capture(settings[0], width, height, cv2)
        try:
            self._stop.clear()
            with self._lock:
                self._settings = settings
                self._cv2 = cv2
                self._latest_bgr = None
                self._jpeg_cache_key = None
                self._jpeg_cache_bytes = None
                self._error = None

            # Discard a few initial frames so sensor auto-exposure settles before first display.
            for _ in range(4):
                ok, frame = cap.read()
                if ok and frame is not None:
                    with self._cond:
                        self._latest_bgr = frame
                        self._frame_seq += 1
                        self._jpeg_cache_key = None
                        self._cond.notify_all()

            def reader():
                try:
                    while not self._stop.is_set():
                        ok_f, bgr = cap.read()
                        if ok_f and bgr is not None:
                            with self._cond:
                                self._latest_bgr = bgr
                                self._frame_seq += 1
                                self._jpeg_cache_key = None
                                self._error = None
                                self._cond.notify_all()
                        else:
                            with self._cond:
                                self._error = f"La cámara USB {settings[0]} dejó de entregar fotogramas."
                                self._cond.notify_all()
                            time.sleep(0.2)
                        if self._frame_interval > 0:
                            time.sleep(self._frame_interval)
                except Exception as exc:
                    with self._cond:
                        self._error = str(exc)
                        self._cond.notify_all()
                finally:
                    cap.release()

            t = Thread(target=reader, name="coffeevision-usb-preview", daemon=True)
            self._thread = t
            t.start()
        except Exception:
            cap.release()
            with self._cond:
                self._thread = None
                self._settings = None
                self._latest_bgr = None
                self._jpeg_cache_key = None
                self._jpeg_cache_bytes = None
            raise

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        with self._cond:
            self._thread = None
            self._settings = None
            self._latest_bgr = None
            self._jpeg_cache_key = None
            self._jpeg_cache_bytes = None
            self._error = None
            self._cond.notify_all()

    def latest_error(self):
        with self._lock:
            return self._error

    def latest_jpeg(self, quality=55, max_width=480, gamma=1.0, brightness=1.0):
        cache_key = (int(quality), int(max_width), round(float(gamma), 2), round(float(brightness), 2))
        with self._lock:
            bgr = self._latest_bgr
            cv2 = self._cv2
            seq = self._frame_seq
            if self._jpeg_cache_key == (seq, cache_key) and self._jpeg_cache_bytes is not None:
                return self._jpeg_cache_bytes
        if bgr is None or cv2 is None:
            return None
        frame = bgr
        if hasattr(frame, "shape") and len(frame.shape) >= 2 and frame.shape[1] > max_width:
            scale = max_width / float(frame.shape[1])
            frame = cv2.resize(frame, (int(max_width), max(1, int(frame.shape[0] * scale))))
        if abs(float(gamma) - 1.0) > 1e-3 or abs(float(brightness) - 1.0) > 1e-3:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            from io import BytesIO
            from PIL import Image

            adjusted = apply_image_adjustments(Image.fromarray(rgb), gamma=gamma, brightness=brightness)
            buf = BytesIO()
            adjusted.save(buf, format="JPEG", quality=int(quality))
            encoded = buf.getvalue()
        else:
            params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)] if hasattr(cv2, "IMWRITE_JPEG_QUALITY") else []
            ok, buf = cv2.imencode(".jpg", frame, params)
            if not ok:
                return None
            encoded = buf.tobytes()
        with self._lock:
            if self._frame_seq == seq:
                self._jpeg_cache_key = (seq, cache_key)
                self._jpeg_cache_bytes = encoded
        return encoded

    def capture_rgb(self, *, gamma=1.0, brightness=1.0):
        with self._lock:
            bgr = self._latest_bgr
            cv2 = self._cv2
        if bgr is None or cv2 is None:
            raise RuntimeError("Aún no hay ningún fotograma disponible en la vista previa.")
        frame = bgr.copy() if hasattr(bgr, "copy") else bgr
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        from PIL import Image

        return apply_image_adjustments(Image.fromarray(rgb), gamma=gamma, brightness=brightness)


_USB_PREVIEW = UsbCameraStream()
atexit.register(_USB_PREVIEW.stop)


def get_usb_preview():
    return _USB_PREVIEW


def stop_usb_preview():
    _USB_PREVIEW.stop()


class MjpegPreviewServer:
    """Loopback-only MJPEG HTTP server for smooth USB viewfinder streaming without ML inference."""

    def __init__(self, stream, host="127.0.0.1", port=None, frame_interval=0.06):
        self._stream = stream
        self._host = host
        self._requested_port = int(os.environ.get("COFFEEVISION_PREVIEW_PORT", 8502)) if port is None else int(port)
        self._frame_interval = frame_interval
        self._lock = Lock()
        self._server = None
        self._thread = None
        self._gamma = 1.0
        self._brightness = 1.0
        self._quality = 65
        self._max_width = 640

    @property
    def is_running(self):
        return self._server is not None and self._thread is not None and self._thread.is_alive()

    @property
    def port(self):
        return None if self._server is None else int(self._server.server_address[1])

    def set_adjustments(self, *, gamma=1.0, brightness=1.0, quality=65, max_width=640):
        with self._lock:
            self._gamma = float(gamma)
            self._brightness = float(brightness)
            self._quality = int(quality)
            self._max_width = int(max_width)

    def _adjustments(self):
        with self._lock:
            return self._gamma, self._brightness, self._quality, self._max_width

    def start(self):
        with self._lock:
            if self.is_running:
                return self.port
            parent = self

            class _ReusableHTTPServer(ThreadingHTTPServer):
                allow_reuse_address = True
                daemon_threads = True

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def do_GET(self):
                    path = self.path.split("?", 1)[0]
                    if path == "/health":
                        payload = json.dumps({
                            "running": parent._stream.is_running,
                            "port": parent.port,
                        }).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    if path != "/stream":
                        self.send_error(404)
                        return

                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                    self.send_header("Pragma", "no-cache")
                    self.end_headers()
                    try:
                        while parent.is_running and parent._stream.is_running:
                            gamma, brightness, quality, max_width = parent._adjustments()
                            jpeg = parent._stream.latest_jpeg(
                                quality=quality, max_width=max_width, gamma=gamma, brightness=brightness
                            )
                            if jpeg is not None:
                                header = (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                                )
                                self.wfile.write(header + jpeg + b"\r\n")
                                self.wfile.flush()
                            time.sleep(parent._frame_interval)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        return

            self._server = _ReusableHTTPServer((self._host, self._requested_port), _Handler)
            self._thread = Thread(
                target=self._server.serve_forever,
                kwargs={"poll_interval": 0.2},
                name="coffeevision-mjpeg-server",
                daemon=True,
            )
            self._thread.start()
            return self.port

    def stop(self):
        with self._lock:
            srv = self._server
            thread = self._thread
            self._server = None
            self._thread = None
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)


_MJPEG_SERVER = MjpegPreviewServer(_USB_PREVIEW)
atexit.register(_MJPEG_SERVER.stop)


def start_mjpeg_preview():
    _MJPEG_SERVER.start()
    return _MJPEG_SERVER


def stop_mjpeg_preview():
    _MJPEG_SERVER.stop()
