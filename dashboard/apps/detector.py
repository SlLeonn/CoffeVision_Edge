import base64
from collections import Counter
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

from utils.inference import (
    EXPOSURE_ABS_KEYS,
    EXPOSURE_AUTO_KEYS,
    HARDWARE_SLIDER_CONTROLS,
    apply_image_adjustments,
    capture_usb_photo,
    engine,
    frame_predict,
    get_usb_preview,
    list_usb_video_devices,
    list_v4l2_controls,
    photo_predict,
    set_v4l2_controls,
    start_mjpeg_preview,
    stop_usb_preview,
)
from utils.paths import ROOT, RUN, config, discover_models
from utils.reports import model_stamp, validate_model_path

USB_RESOLUTIONS = {
    "640 × 480 (recomendada Pi 4)": (640, 480),
    "1280 × 720": (1280, 720),
    "Predeterminada": (None, None),
}


def _select_model_path():
    found = discover_models()
    default_path = str(RUN / "weights/best.pt")
    options = []
    for p in found:
        try:
            label = str(p.relative_to(ROOT))
        except ValueError:
            label = str(p)
        options.append((label, str(p)))
    options.append(("Ruta personalizada…", None))
    choice = st.selectbox(
        "Modelo local (.pt o directorio ExecuTorch)",
        options,
        format_func=lambda item: item[0],
    )
    initial = choice[1] if choice[1] is not None else default_path
    raw = st.text_input(
        "Ruta de checkpoint local confiable (.pt o *_executorch_model)",
        initial,
    )
    return Path(raw).expanduser()


def _render_prediction_result(image, annotated, data, ms):
    left, right = st.columns(2)
    left.image(image, caption="Imagen original", width="stretch")
    right.image(annotated, caption="Detección del modelo", width="stretch")
    a, b, c = st.columns(3)
    a.metric("Cajas retenidas", len(data["detections"]))
    b.metric("Tiempo de predicción (UI)", f"{ms:.1f} ms")
    scores = [x["confidence"] for x in data["detections"]]
    c.metric("Confianza media", f"{sum(scores) / len(scores):.1%}" if scores else "—")
    st.caption(
        "Tiempo orientativo de una sola ejecución en interfaz; "
        "no sustituye el benchmark oficial en proceso aislado (`coffeevision.py benchmark`)."
    )
    if scores:
        counts = Counter(x["class_name"] for x in data["detections"])
        st.bar_chart(pd.Series(counts, name="Cajas"), color="#527C49")
    if data["detections"]:
        st.dataframe(data["detections"], width="stretch")
    else:
        st.info("Sin detecciones retenidas; esto no confirma que la hoja esté sana.")
    st.download_button(
        "Descargar detecciones JSON",
        json.dumps(data, indent=2, ensure_ascii=False),
        "detections.json",
        "application/json",
    )
    buf = BytesIO()
    annotated.save(buf, format="PNG")
    st.download_button("Descargar imagen anotada", buf.getvalue(), "prediction.png", "image/png")


def _run_photo_flow(image, image_bytes, path, cfg, device, auto_run=False):
    try:
        valid_path = validate_model_path(path)
        stamp = model_stamp(valid_path)
    except ValueError:
        valid_path = None
        stamp = None

    sig = hashlib.sha256(
        image_bytes + str((str(path), cfg, device, stamp)).encode()
    ).hexdigest()

    run_now = auto_run or st.button("Analizar imagen", type="primary")
    if run_now:
        try:
            if valid_path is None:
                validate_model_path(path)
            with st.spinner("Procesando imagen…"):
                model, lock = engine(str(valid_path.resolve()), stamp)
                annotated, data, ms = photo_predict(model, lock, image, cfg, device)
            st.session_state["photo_result"] = (sig, annotated, data, ms)
        except Exception as exc:
            st.session_state.pop("photo_result", None)
            st.error(f"No se pudo inferir: {exc}")

    cached = st.session_state.get("photo_result")
    if cached and cached[0] == sig:
        _, annotated, data, ms = cached
        _render_prediction_result(image, annotated, data, ms)
    else:
        st.image(image, caption="Imagen capturada · lista para analizar", width="stretch")


@st.fragment(run_every=0.35)
def _usb_live_viewfinder(sw_gamma, sw_brightness):
    stream = get_usb_preview()
    if not stream.is_running:
        return
    jpeg = stream.latest_jpeg(quality=65, max_width=640, gamma=sw_gamma, brightness=sw_brightness)
    err = stream.latest_error()
    if jpeg is not None:
        encoded = base64.b64encode(jpeg).decode("ascii")
        st.markdown(
            f'<img src="data:image/jpeg;base64,{encoded}" '
            f'style="width:100%;max-width:720px;border-radius:14px;border:1px solid #cdd9c7;display:block;" '
            f'alt="Vista previa USB en vivo" />',
            unsafe_allow_html=True,
        )
        st.caption("Vista previa en vivo de la cámara USB (el modelo NO se ejecuta hasta pulsar Capturar).")
    elif err:
        st.warning(err)
    else:
        st.info("Esperando primer fotograma de la cámara USB…")


def _render_usb_camera_controls(cam_idx):
    cache_key = f"v4l2_ctrls_{cam_idx}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = list_v4l2_controls(cam_idx)
    ctrls = st.session_state[cache_key]

    with st.expander("Brillo y exposición de la cámara USB (ajustar si se ve blanca o muy oscura)", expanded=True):
        if ctrls:
            if st.button("Restaurar valores de fábrica de la cámara", key=f"reset_v4l2_{cam_idx}"):
                defaults = {name: info["default"] for name, info in ctrls.items() if "default" in info}
                set_v4l2_controls(cam_idx, defaults)
                st.session_state[cache_key] = list_v4l2_controls(cam_idx)
                st.session_state.pop(f"v4l2_applied_{cam_idx}", None)
                st.rerun()

            desired = {}
            auto_key = next((k for k in EXPOSURE_AUTO_KEYS if k in ctrls), None)
            abs_key = next((k for k in EXPOSURE_ABS_KEYS if k in ctrls), None)

            auto_enabled = True
            if auto_key is not None:
                auto_info = ctrls[auto_key]
                auto_enabled = st.toggle(
                    "Exposición automática (desactívala para bajar la luz quemada)",
                    value=auto_info["value"] != 1,
                    key=f"ctrl_{cam_idx}_{auto_key}",
                )
                desired[auto_key] = 3 if auto_enabled else 1

            if abs_key is not None and not auto_enabled:
                info = ctrls[abs_key]
                desired[abs_key] = st.slider(
                    "Exposición manual (baja este valor si la imagen sale blanca)",
                    min_value=info["min"],
                    max_value=info["max"],
                    value=min(info["max"], max(info["min"], info["value"])),
                    step=max(1, info.get("step", 1)),
                    key=f"ctrl_{cam_idx}_{abs_key}",
                )

            cols = st.columns(2)
            col_i = 0
            for ctrl_name, label in HARDWARE_SLIDER_CONTROLS:
                if ctrl_name not in ctrls:
                    continue
                info = ctrls[ctrl_name]
                if "min" not in info or "max" not in info:
                    continue
                desired[ctrl_name] = cols[col_i % 2].slider(
                    label,
                    min_value=info["min"],
                    max_value=info["max"],
                    value=min(info["max"], max(info["min"], info["value"])),
                    step=max(1, info.get("step", 1)),
                    key=f"ctrl_{cam_idx}_{ctrl_name}",
                )
                col_i += 1

            applied_key = f"v4l2_applied_{cam_idx}"
            if desired and st.session_state.get(applied_key) != desired:
                set_v4l2_controls(cam_idx, desired)
                st.session_state[applied_key] = dict(desired)
        else:
            st.caption(
                "No se detectaron controles V4L2 de hardware para esta cámara "
                "(puedes usar los ajustes por software abajo)."
            )

        c1, c2 = st.columns(2)
        sw_gamma = c1.slider(
            "Gamma (software)", 0.30, 2.50, 1.00, 0.05,
            help="Menor a 1.0 oscurece tonos medios; mayor a 1.0 aclara.",
        )
        sw_brightness = c2.slider(
            "Brillo (software)", 0.25, 2.00, 1.00, 0.05,
            help="Solo ajusta después de capturar; si los blancos salen quemados, baja primero la exposición de hardware arriba.",
        )
    return sw_gamma, sw_brightness


def app():
    st.title("Explora la salud visual de la hoja")
    st.write("Selecciona una imagen o apunta una hoja con la cámara USB de la Raspberry Pi 4 para localizar daños visibles.")
    st.caption("Modelo local de tres clases (.pt o ExecuTorch) · misma ruta de predicción que la CLI · sin envío a la nube")

    path = _select_model_path()
    cfg = config()
    a, b, c = st.columns(3)
    cfg["confidence"] = a.slider("Confianza", 0.01, 1.0, float(cfg["confidence"]), 0.01)
    cfg["nms_iou"] = b.slider("IoU de NMS", 0.01, 1.0, float(cfg["nms_iou"]), 0.01)
    device = c.selectbox("Dispositivo", ["cpu", "0"], help="En Raspberry Pi 4 usa siempre 'cpu'. '0' requiere GPU CUDA.")
    st.caption("Umbrales exploratorios; congélalos en validación antes de la prueba final.")

    mode = st.radio(
        "Fuente",
        ["Archivo", "Cámara USB (Pi 4)", "Captura navegador", "Cámara en vivo (WebRTC)"],
        horizontal=True,
    )

    if mode != "Cámara USB (Pi 4)":
        stop_usb_preview()

    if mode == "Cámara USB (Pi 4)":
        st.info(
            "La vista previa en vivo muestra la cámara USB conectada a la Raspberry Pi 4 sin ejecutar el modelo. "
            "Ajusta la exposición/brillo en vivo si la imagen se ve quemada, y pulsa el botón para capturar y detectar."
        )
        devices = list_usb_video_devices()
        col1, col2, col3, col4 = st.columns([2, 2, 1.6, 1.4])
        cam_idx = col1.selectbox(
            "Dispositivo USB",
            devices,
            format_func=lambda idx: f"Cámara {idx} (/dev/video{idx})",
        )
        res_label = col2.selectbox("Resolución", list(USB_RESOLUTIONS))
        live_on = col3.toggle("Vista previa en vivo", value=True)
        auto_analyze = col4.checkbox("Analizar al capturar", value=True)
        width, height = USB_RESOLUTIONS[res_label]

        sw_gamma, sw_brightness = _render_usb_camera_controls(cam_idx)

        stream = get_usb_preview()
        compat_8501 = st.checkbox(
            "Modo compatibilidad (solo puerto 8501)",
            value=False,
            help="Desactívalo para usar el stream MJPEG fluido (~15–20 FPS) en el puerto 8502.",
        )
        if live_on:
            try:
                stream.start(cam_idx, width=width, height=height)
                if not compat_8501:
                    try:
                        mjpeg = start_mjpeg_preview()
                        mjpeg.set_adjustments(gamma=sw_gamma, brightness=sw_brightness, quality=65, max_width=640)
                        port = mjpeg.port
                        st.markdown(
                            f'<img src="http://127.0.0.1:{port}/stream?cam={cam_idx}&w={width}&h={height}" '
                            f'style="width:100%;max-width:720px;border-radius:14px;border:1px solid #cdd9c7;display:block;" '
                            f'alt="Vista previa MJPEG en vivo" />',
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            f"Vista previa MJPEG fluida en vivo (`http://127.0.0.1:{port}/stream`, sin ejecutar el modelo). "
                            f"Si accedes por SSH y no carga la imagen, abre el túnel con "
                            f"`ssh -N -L 8501:127.0.0.1:8501 -L {port}:127.0.0.1:{port} <usuario>@<ip-pi>` "
                            f"o marca «Modo compatibilidad (solo puerto 8501)»."
                        )
                    except OSError:
                        _usb_live_viewfinder(sw_gamma, sw_brightness)
                else:
                    _usb_live_viewfinder(sw_gamma, sw_brightness)
            except Exception as exc:
                stop_usb_preview()
                st.error(f"No se pudo iniciar la vista previa USB: {exc}")
        else:
            stop_usb_preview()

        captured_now = False
        btn_label = "Capturar foto y analizar" if auto_analyze else "Capturar foto (cámara USB)"
        if st.button(btn_label, type="primary"):
            try:
                if stream.is_running:
                    img = stream.capture_rgb(gamma=sw_gamma, brightness=sw_brightness)
                else:
                    with st.spinner(f"Capturando desde cámara USB {cam_idx}…"):
                        img = apply_image_adjustments(
                            capture_usb_photo(cam_idx, width=width, height=height),
                            gamma=sw_gamma,
                            brightness=sw_brightness,
                        )
                buf = BytesIO()
                img.save(buf, format="PNG")
                st.session_state["usb_capture"] = (img, buf.getvalue())
                captured_now = True
            except Exception as exc:
                st.error(f"No se pudo capturar desde la cámara USB: {exc}")

        usb_data = st.session_state.get("usb_capture")
        if usb_data is None:
            st.caption("Enfoca la hoja frente a la cámara USB y pulsa el botón para capturar y evaluar.")
            return
        st.divider()
        st.subheader("Fotografía capturada")
        image, raw_bytes = usb_data
        _run_photo_flow(image, raw_bytes, path, cfg, device, auto_run=captured_now and auto_analyze)
        return

    if mode == "Cámara en vivo (WebRTC)":
        st.info(
            "Modo opcional local que usa la cámara del navegador sin servidores externos. "
            "En Raspberry Pi 4 con cámara USB usa «Cámara USB (Pi 4)» para seguir el flujo oficial de fotografía local."
        )
        ice = []
        if (
            os.getenv("COFFEEVISION_TURN_URL")
            and os.getenv("COFFEEVISION_TURN_USER")
            and os.getenv("COFFEEVISION_TURN_PASSWORD")
        ):
            ice.append({
                "urls": [os.environ["COFFEEVISION_TURN_URL"]],
                "username": os.environ["COFFEEVISION_TURN_USER"],
                "credential": os.environ["COFFEEVISION_TURN_PASSWORD"],
            })
        try:
            valid_path = validate_model_path(path)
            stamp = model_stamp(valid_path)
        except ValueError as exc:
            st.warning(str(exc))
            return
        try:
            from streamlit_webrtc import WebRtcMode, webrtc_streamer
            import av
            import cv2
        except ModuleNotFoundError:
            st.warning(
                "El modo WebRTC es opcional y no está instalado (`streamlit-webrtc` / `av`). "
                "Usa «Cámara USB (Pi 4)» o instala `python -m pip install streamlit-webrtc` si lo necesitas."
            )
            return
        try:
            model, lock = engine(str(valid_path.resolve()), stamp)

            def callback(frame):
                bgr = frame.to_ndarray(format="bgr24")
                try:
                    out, data, ms = frame_predict(model, lock, bgr, cfg, device)
                    text = f"Detecciones: {len(data['detections'])} | {ms:.0f} ms | {1000 / max(ms, 0.001):.1f} FPS proc."
                    cv2.rectangle(out, (0, 0), (min(out.shape[1], 570), 32), (25, 45, 25), -1)
                    cv2.putText(out, text, (7, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                except Exception:
                    out = bgr.copy()
                    cv2.putText(out, "ERROR DE INFERENCIA", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                return av.VideoFrame.from_ndarray(out, format="bgr24")

            key = hashlib.sha256(str((valid_path, cfg, device)).encode()).hexdigest()[:16]
            webrtc_streamer(
                key="coffee-" + key,
                mode=WebRtcMode.SENDRECV,
                video_frame_callback=callback,
                media_stream_constraints={
                    "video": {"width": {"ideal": 640}, "height": {"ideal": 480}, "frameRate": {"ideal": 10, "max": 15}},
                    "audio": False,
                },
                rtc_configuration={"iceServers": ice},
                async_processing=True,
            )
            st.caption("FPS de procesamiento por fotograma, no tasa real de video ni benchmark oficial.")
        except Exception as exc:
            st.error(f"Cámara no disponible: {exc}")
        return

    uploaded = (
        st.file_uploader("Fotografía de hoja", type=["jpg", "jpeg", "png", "webp"])
        if mode == "Archivo"
        else st.camera_input("Captura una hoja desde el navegador")
    )
    if uploaded is None:
        return
    try:
        raw_bytes = uploaded.getvalue()
        image = ImageOps.exif_transpose(Image.open(BytesIO(raw_bytes))).convert("RGB")
        if image.width * image.height > 25_000_000:
            raise ValueError("Imagen demasiado grande (máximo 25 MP).")
    except Exception as exc:
        st.error(f"Imagen inválida: {exc}")
        return
    _run_photo_flow(image, raw_bytes, path, cfg, device, auto_run=False)
