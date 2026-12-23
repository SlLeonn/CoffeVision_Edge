import pandas as pd
import plotly.express as px
import streamlit as st

from .paths import RUN

METRICS = {
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50–95",
    "metrics/precision(B)": "Precisión",
    "metrics/recall(B)": "Recall",
}


def results():
    p = RUN / "results.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p)
    df.columns = df.columns.str.strip()
    if "epoch" not in df or df.empty:
        raise ValueError("CSV sin épocas")
    return df.sort_values("epoch")


def chart(df, cols, title, ylabel):
    cols = {k: v for k, v in cols.items() if k in df}
    if not cols:
        st.info("Serie aún no disponible.")
        return
    fig = px.line(
        df.rename(columns=cols),
        x="epoch",
        y=list(cols.values()),
        title=title,
        labels={"epoch": "Época", "value": ylabel, "variable": "Serie"},
        color_discrete_sequence=["#326A45", "#B78342", "#607F8C", "#945C49"],
    )
    fig.update_layout(legend_title_text="", hovermode="x unified", margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig, width="stretch")
