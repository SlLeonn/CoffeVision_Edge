import plotly.graph_objects as go
import streamlit as st

from utils.paths import RUN, config


def app():
    st.title("Modelo · YOLO11n")
    a, b, c = st.columns(3)
    a.metric("Parámetros de referencia", "2,6 M")
    b.metric("Complejidad de referencia", "6,5 GFLOPs")
    c.metric("Resolución base", "640 × 640")
    st.caption("Valores de arquitectura publicados para YOLO11n; no son mediciones de la Pi.")
    st.graphviz_chart(
        "digraph { rankdir=LR; node [shape=box style=rounded]; "
        "Imagen -> Letterbox -> Tensor -> Backbone -> Neck -> Head -> NMS -> Cajas; }"
    )
    st.write(
        "Backbone: extrae características. Neck: integra escalas. Head: predice cajas y clases. "
        "NMS elimina predicciones redundantes. Las cajas se restauran al tamaño original."
    )
    st.subheader("IoU · ejemplo didáctico")
    dx = st.slider("Desplazamiento horizontal", 0, 150, 25)
    inter = max(0, 100 - dx) * 70
    iou = inter / (14000 - inter)
    st.metric("Intersección / unión", f"{iou:.2%}")
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, y0=0, x1=100, y1=70, line_color="#377db0", fillcolor="rgba(55,125,176,.2)")
    fig.add_shape(type="rect", x0=dx, y0=0, x1=dx + 100, y1=70, line_color="#c48a36", fillcolor="rgba(196,138,54,.2)")
    fig.update_xaxes(range=[-10, 260])
    fig.update_yaxes(range=[-10, 80], scaleanchor="x")
    fig.update_layout(height=280)
    st.plotly_chart(fig, width="stretch")
    st.subheader("Configuración local de inferencia")
    st.json(config())
    if (RUN / "args.yaml").is_file():
        with st.expander("Configuración histórica del entrenamiento"):
            st.code((RUN / "args.yaml").read_text(), language="yaml")
