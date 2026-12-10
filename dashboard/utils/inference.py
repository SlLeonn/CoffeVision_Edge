import atexit
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from threading import Event, Lock, RLock, Thread
import time

from .reports import validate_model_path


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


def frame_predict(model, lock, bgr, cfg, device):
    from coffeevision import detections

    with lock:
        t = time.perf_counter()
        result = model.predict(
            bgr,
            imgsz=cfg["imgsz"],
            conf=cfg["confidence"],
            iou=cfg["nms_iou"],
            device=device,
            batch=1,
            rect=False,
            verbose=False,
        )[0]
        data = detections(result)
        annotated = result.plot()
        ms = (time.perf_counter() - t) * 1000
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
    if width is not None and height is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    return cap


def capture_usb_photo(camera_index=0, width=None, height=None, warmup_frames=4, cv2_module=None):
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

    def __init__(self, frame_interval=0.06):
        self._frame_interval = frame_interval
        self._lock = Lock()
        self._stop = Event()
        self._thread = None
        self._settings = None
        self._cv2 = None
        self._latest_bgr = None
        self._error = None

    @property
    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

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
        self._stop.clear()
        with self._lock:
            self._settings = settings
            self._cv2 = cv2
            self._latest_bgr = None
            self._error = None

        # Grab one initial frame before returning so the preview shows up promptly.
        ok, frame = cap.read()
        if ok and frame is not None:
            with self._lock:
                self._latest_bgr = frame

        def reader():
            try:
                while not self._stop.is_set():
                    ok_f, bgr = cap.read()
                    if ok_f and bgr is not None:
                        with self._lock:
                            self._latest_bgr = bgr
                            self._error = None
                    else:
                        with self._lock:
                            self._error = f"La cámara USB {settings[0]} dejó de entregar fotogramas."
                        time.sleep(0.2)
                    time.sleep(self._frame_interval)
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)
            finally:
                cap.release()

        t = Thread(target=reader, name="coffeevision-usb-preview", daemon=True)
        self._thread = t
        t.start()

    def stop(self):
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        with self._lock:
            self._thread = None
            self._settings = None
            self._latest_bgr = None
            self._error = None

    def latest_error(self):
        with self._lock:
            return self._error

    def latest_jpeg(self, quality=70):
        with self._lock:
            bgr = self._latest_bgr
            cv2 = self._cv2
        if bgr is None or cv2 is None:
            return None
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)] if hasattr(cv2, "IMWRITE_JPEG_QUALITY") else []
        ok, buf = cv2.imencode(".jpg", bgr, params)
        if not ok:
            return None
        return buf.tobytes()

    def capture_rgb(self):
        with self._lock:
            bgr = self._latest_bgr
            cv2 = self._cv2
        if bgr is None or cv2 is None:
            raise RuntimeError("Aún no hay ningún fotograma disponible en la vista previa.")
        frame = bgr.copy() if hasattr(bgr, "copy") else bgr
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        from PIL import Image

        return Image.fromarray(rgb)


_USB_PREVIEW = UsbCameraStream()
atexit.register(_USB_PREVIEW.stop)


def get_usb_preview():
    return _USB_PREVIEW


def stop_usb_preview():
    _USB_PREVIEW.stop()
