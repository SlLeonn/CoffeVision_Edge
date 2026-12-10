"""Pure-Python helpers for dashboard model validation and CLI JSON reports."""

import json
from pathlib import Path

REDUCTION_METRICS = (
    ("latency_median_ms", "Mediana (ms)"),
    ("latency_p95_ms", "p95 (ms)"),
    ("peak_rss_kib", "RSS pico (MiB)"),
    ("artifact_bytes", "Artefacto (MiB)"),
)


def is_executorch_dir(path):
    p = Path(path)
    return p.is_dir() and (p / "model.pte").is_file() and (p / "metadata.yaml").is_file()


def validate_model_path(path):
    p = Path(path).expanduser()
    if p.is_file() and p.suffix.lower() == ".pt":
        return p
    if is_executorch_dir(p):
        return p
    if p.is_dir():
        raise ValueError(
            f"Directorio ExecuTorch incompleto: {p}. Debe contener model.pte y metadata.yaml."
        )
    raise ValueError(
        f"Se requiere un checkpoint .pt local o un directorio ExecuTorch intacto: {p}"
    )


def model_stamp(path):
    p = validate_model_path(path)
    if p.is_file():
        st = p.stat()
        return ("pt", st.st_mtime_ns, st.st_size)
    parts = []
    for name in ("model.pte", "metadata.yaml"):
        st = (p / name).stat()
        parts.append((name, st.st_mtime_ns, st.st_size))
    return ("executorch", tuple(parts))


def parse_cli_json(text):
    """Parse JSON even when Ultralytics/PyTorch printed diagnostic lines before it."""
    raw = text.strip()
    if not raw:
        raise ValueError("Archivo vacío: no contiene JSON.")
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for line in reversed(raw.splitlines()):
        candidate = line.strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    raise ValueError("No se encontró un objeto JSON válido en la salida importada.")


def infer_backend_label(model_value):
    text = str(model_value).lower()
    if "executorch" in text or text.endswith(".pte"):
        return "ExecuTorch"
    return "PyTorch"


def benchmark_row(name, data):
    return {
        "Informe": name,
        "Backend": infer_backend_label(data["model"]),
        "Modelo": data["model"],
        "Mediana (ms)": float(data["latency_median_ms"]),
        "p95 (ms)": float(data["latency_p95_ms"]),
        "RSS pico (MiB)": float(data["peak_rss_kib"]) / 1024.0,
        "Artefacto (MiB)": float(data["artifact_bytes"]) / 1048576.0,
    }


def benchmark_reductions(baseline, candidate):
    """Return (baseline - candidate) / baseline * 100 for lower-is-better metrics."""
    out = {}
    for key, label in REDUCTION_METRICS:
        base_val = float(baseline[key])
        cand_val = float(candidate[key])
        out[label] = None if base_val <= 0 else (base_val - cand_val) / base_val * 100.0
    return out
