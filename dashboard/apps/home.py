from pathlib import Path

import streamlit as st

from utils.paths import RUN, discover_models
from utils.plots import METRICS, results
from utils.reports import is_executorch_dir


def app():
    st.markdown(
        """<div class="cv-hero"><div class="cv-brand">DEL CULTIVO AL DATO · COFFEEVISION EDGE</div><h1>Una mirada inteligente al cafetal</h1><p>El café comienza en la hoja. CoffeeVision Edge explora cómo la visión artificial puede ayudar a localizar daños visibles en hojas de café, mediante YOLO11n y despliegue local en Raspberry Pi 4.</p></div>""",
        unsafe_allow_html=True,
    )
    st.image(str(Path(__file__).resolve().parents[1] / "assets/cultivo.svg"), width="stretch")
    st.caption("Ilustración del paisaje cafetero · Prototipo académico, no diagnóstico fitopatológico.")
    st.subheader("El proyecto en cifras")
    a, b, c = st.columns(3)
    a.metric("Clases objetivo", 3)
    b.metric("Imágenes oficiales", "2.315")
    c.metric("Entrada objetivo", "640 × 640")
    st.subheader("Flujo del proyecto")
    st.graphviz_chart(
        "digraph { rankdir=LR; node [shape=box style=rounded]; "
        "Dataset -> Entrenamiento -> Checkpoint; Checkpoint -> PyTorch; Checkpoint -> ExecuTorch; "
        "PyTorch -> Detector; ExecuTorch -> Detector; }"
    )
    try:
        df = results()
    except Exception as exc:
        st.error(str(exc))
        df = None
    if df is not None:
        st.subheader("Última época registrada · validación")
        cols = st.columns(4)
        for col, (key, label) in zip(cols, METRICS.items()):
            if key in df:
                col.metric(label, f"{df.iloc[-1][key]:.2%}")
    else:
        st.info("Conecta el repositorio para mostrar el CSV real de entrenamiento.")
    st.subheader("Estado de los artefactos locales")
    executorch_dirs = [p for p in discover_models() if is_executorch_dir(p)]
    statuses = [
        ("Checkpoint baseline (.pt)", (RUN / "weights/best.pt").is_file()),
        ("Exportación ExecuTorch (.pte)", bool(executorch_dirs)),
        ("Historial de entrenamiento", (RUN / "results.csv").is_file()),
        ("Curvas train/val AP", (RUN / "epoch-map.csv").is_file()),
    ]
    for name, ok in statuses:
        st.write(f"{name}: " + ("Disponible" if ok else "No disponible localmente"))
    st.info(
        "La evaluación final y el rendimiento en la Pi requieren evidencia experimental. "
        "Usa «06 · Detector» con «Cámara USB (Pi 4)» o «Archivo» para inferencia local por fotografía."
    )
