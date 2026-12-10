import pandas as pd
import plotly.express as px
import streamlit as st

from utils.reports import benchmark_reductions, benchmark_row, parse_cli_json


def app():
    st.title("Benchmark Edge · comparación de backends")
    st.write(
        "Importación de mediciones reales generadas en procesos separados en la Raspberry Pi 4. "
        "El dashboard no ejecuta benchmarks dentro del servidor."
    )
    files = st.file_uploader(
        "Informes JSON del comando benchmark",
        type="json",
        accept_multiple_files=True,
    )
    rows = []
    parsed_reports = []
    for f in files:
        try:
            d = parse_cli_json(f.getvalue().decode("utf-8", errors="replace"))
            rows.append(benchmark_row(f.name, d))
            parsed_reports.append((f.name, d))
            with st.expander(f.name):
                st.json(d)
        except Exception as exc:
            st.error(f"{f.name}: {exc}")

    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch")

        if len(parsed_reports) >= 2:
            st.subheader("Reducción relativa respecto a la línea base")
            default_idx = next(
                (i for i, (_, d) in enumerate(parsed_reports) if "executorch" not in str(d.get("model", "")).lower()),
                0,
            )
            base_idx = st.selectbox(
                "Informe de referencia (PyTorch)",
                list(range(len(parsed_reports))),
                index=default_idx,
                format_func=lambda i: f"#{i + 1} · {parsed_reports[i][0]} ({parsed_reports[i][1].get('model', '')})",
            )
            _, base_data = parsed_reports[base_idx]
            rel_rows = []
            for idx, (name, data) in enumerate(parsed_reports):
                if idx == base_idx:
                    continue
                red = benchmark_reductions(base_data, data)
                rel_rows.append({
                    "Comparado": f"#{idx + 1} · {name}",
                    **{k: (None if v is None else round(v, 2)) for k, v in red.items()},
                })
            st.dataframe(pd.DataFrame(rel_rows), width="stretch")
            st.caption(
                "Reducción porcentual: (Referencia − Comparado) / Referencia × 100. "
                "Un valor positivo indica mejora; un valor negativo indica regresión."
            )

        for k in ["Mediana (ms)", "p95 (ms)", "RSS pico (MiB)", "Artefacto (MiB)"]:
            st.plotly_chart(px.bar(df, x="Informe", y=k, color="Informe", title=k), width="stretch")
        st.warning(
            "Comparación descriptiva: verificar mismo checkpoint, foto, hardware, configuración, "
            "afinidad de CPU, temperatura y hashes antes de atribuir diferencias al backend."
        )
    else:
        st.info("Sin mediciones cargadas. No se presentan valores simulados.")

    st.code(
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 \\\n"
        "  python coffeevision.py benchmark --model runs/yolo11n-baseline/weights/best.pt data/photo.jpg | tail -n 1 > pytorch.json\n"
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 \\\n"
        "  python coffeevision.py benchmark --model artifacts/best_executorch_model data/photo.jpg | tail -n 1 > executorch.json",
        language="bash",
    )
    st.caption(
        "Ejecutar cada comando por separado en la Raspberry Pi 4 con la misma foto, CPU y archivo --config (p. ej. pi.toml). "
        "`tail -n 1` descarta posibles mensajes de diagnóstico previos al JSON final."
    )
