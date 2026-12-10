from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from threading import RLock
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


def capture_usb_photo(camera_index=0, width=None, height=None, warmup_frames=4, cv2_module=None):
    """Capture a single RGB still photo from a local USB camera (e.g. Raspberry Pi 4 /dev/videoN)."""
    cv2 = cv2_module
    if cv2 is None:
        import cv2 as _cv2

        cv2 = _cv2

    idx = int(camera_index)
    cap = None
    if platform.system() == "Linux" and hasattr(cv2, "CAP_V4L2"):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(idx)

    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"No se pudo abrir la cámara USB índice {idx} (/dev/video{idx}). "
                "Verifica que esté conectada, no esté ocupada por otro proceso y que el usuario pertenezca al grupo 'video'."
            )
        if width is not None and height is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

        # Discard initial frames so USB camera auto-exposure stabilizes.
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
