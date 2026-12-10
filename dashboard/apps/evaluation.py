import streamlit as st

from utils.paths import RUN
from utils.reports import parse_cli_json


def app():
    st.title("Evaluación · calidad de detección")
    st.caption("Gráficas históricas del entrenamiento; no confundir con prueba final.")
    files = [
        ("Matriz de confusión", "confusion_matrix.png"),
        ("Matriz normalizada", "confusion_matrix_normalized.png"),
        ("Precision–Recall", "BoxPR_curve.png"),
        ("F1–confianza", "BoxF1_curve.png"),
        ("Precisión–confianza", "BoxP_curve.png"),
        ("Recall–confianza", "BoxR_curve.png"),
    ]
    for label, name in files:
        p = RUN / name
        if not p.is_file():
            p = RUN / name.replace("Box", "")
        with st.expander(label, expanded="Matriz" in label):
            if p.is_file():
                st.image(str(p), width="stretch")
            else:
                st.info("Artefacto no disponible localmente.")
    st.subheader("Informes JSON de evaluación")
    uploads = st.file_uploader("Importar salida del comando evaluate", type="json", accept_multiple_files=True)
    for f in uploads:
        try:
            d = parse_cli_json(f.getvalue().decode("utf-8", errors="replace"))
            st.write(f.name, "Partición:", d["split"])
            a, b = st.columns(2)
            for col, k in [(a, "map50"), (b, "map50_95")]:
                col.metric(k, "N/D" if d.get(k) is None else f"{d[k]:.2%}")
            st.dataframe([dict(clase=k, **v) for k, v in d["per_class"].items()], width="stretch")
            st.json(d["background"])
        except Exception as exc:
            st.error(f"{f.name}: {exc}")
    if not uploads:
        st.info("Importa los informes oficiales y de sensibilidad cuando estén disponibles.")
    st.warning("No ajustar umbrales usando test. La auditoría limita la independencia, especialmente para minador.")
