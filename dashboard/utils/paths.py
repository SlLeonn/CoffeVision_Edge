from pathlib import Path
import os
import tomllib

ROOT = Path(os.environ.get("COFFEEVISION_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()
RUN = ROOT / "runs/yolo11n-baseline"
DATA = ROOT / "data/CoffeeLeaf-CO_v2.1.0_data"


def config():
    cfg = dict(imgsz=640, confidence=0.25, nms_iou=0.70)
    for name in ("experiment.example.toml", "experiment.local.toml"):
        p = ROOT / name
        if p.is_file():
            with p.open("rb") as f:
                cfg.update(tomllib.load(f))
    custom = os.environ.get("COFFEEVISION_CONFIG")
    if custom:
        custom_path = Path(custom).expanduser()
        if not custom_path.is_file():
            raise FileNotFoundError(f"COFFEEVISION_CONFIG no encontrado: {custom_path}")
        with custom_path.open("rb") as f:
            cfg.update(tomllib.load(f))
    return cfg


def discover_models():
    """Return existing local fine-tuned checkpoints (.pt) and intact ExecuTorch export dirs."""
    found = []
    seen = set()

    def add(p):
        resolved = p.resolve()
        if resolved not in seen:
            seen.add(resolved)
            found.append(p)

    baseline = RUN / "weights/best.pt"
    if baseline.is_file():
        add(baseline)

    for base in (ROOT / "artifacts", ROOT / "runs", ROOT / "weights"):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*_executorch_model")):
            if (
                p.is_dir()
                and p.name != "yolo11n_executorch_model"
                and (p / "model.pte").is_file()
                and (p / "metadata.yaml").is_file()
            ):
                add(p)
        for p in sorted(base.rglob("*.pt")):
            if p.is_file() and p.name != "yolo11n.pt":
                add(p)
    return found
