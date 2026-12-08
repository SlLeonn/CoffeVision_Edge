"""Training notebook stages; imports do not initialize ML or touch artifacts."""

import csv
import hashlib
import json
import math
import os
import shutil
import sys
import sysconfig
import tempfile
from pathlib import Path

from coffeevision import CLASSES, SPLITS, evaluate, load_model, split_images

EVAL_KEYS = ("imgsz", "confidence", "nms_iou", "ap_confidence", "ap_nms_iou")
PI_KEYS = ("imgsz", "confidence", "nms_iou", "warmup", "repeats")


def prepare_notebook_runtime(config_dir, *, cuda_headers):
    if cuda_headers:
        include = Path(sysconfig.get_path("include"))
        if not (include / "Python.h").is_file():
            local = Path(sys.prefix) / "local-headers/usr/include"
            headers = local / include.name
            if not (headers / "Python.h").is_file():
                raise RuntimeError("Python.h missing; see WSL runtime prerequisites in docs/training-workflow.md")
            paths = os.environ.get("C_INCLUDE_PATH", "").split(os.pathsep)
            os.environ["C_INCLUDE_PATH"] = os.pathsep.join(dict.fromkeys(
                [str(headers), str(local), *(p for p in paths if p)]
            ))

    config_dir = config_dir.resolve()
    os.environ.update(YOLO_CONFIG_DIR=str(config_dir), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics.utils import AUTOINSTALL, ONLINE, USER_CONFIG_DIR

    if ONLINE or AUTOINSTALL or USER_CONFIG_DIR.parent.resolve() != config_dir:
        raise RuntimeError("Restart the kernel so Ultralytics loads the notebook's local configuration first")
    from matplotlib import get_data_path

    font = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    for name in ("Arial.ttf", "Arial.Unicode.ttf"):
        target = USER_CONFIG_DIR / name
        if not target.is_file():
            shutil.copyfile(font, target)


def verify_split_config(cfg):
    from ultralytics.data.utils import check_det_dataset

    data = Path(cfg["data"]).resolve()
    resolved = check_det_dataset(str(data), autodownload=False, split="test")
    for split in SPLITS:
        actual = resolved.get(split)
        expected = (data.parent / f"{split}.txt").resolve()
        if not isinstance(actual, str) or Path(actual).resolve() != expected or not expected.is_file():
            raise ValueError(f"dataset YAML {split} must resolve to the official {expected}")


def train_run(cfg, weights, run, *, smoke=False):
    verify_split_config(cfg)
    if run.exists():
        raise FileExistsError(f"{run} already exists; choose a fresh name or open the existing run")
    if not weights.is_file() or weights.suffix != ".pt":
        raise ValueError(f"provide a trusted local COCO .pt checkpoint: {weights}")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this notebook kernel; check the WSL GPU environment")
    model = load_model(weights)
    model.train(
        data=str(Path(cfg["data"]).resolve()), split="val", device=0, val=True,
        project=str(run.parent.resolve()), name=run.name, exist_ok=False,
        epochs=1 if smoke else cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["train_batch"],
        amp=True, workers=2, cache=False, patience=15, seed=cfg["seed"], deterministic=True,
        save_period=1, conf=cfg["ap_confidence"], iou=cfg["ap_nms_iou"],
    )
    return Path(model.trainer.save_dir)


def read_history(run):
    with (run / "results.csv").open(newline="", encoding="utf-8") as stream:
        rows = [
            {k.strip(): int(v) if k.strip() == "epoch" else float(v) for k, v in row.items()}
            for row in csv.DictReader(stream, skipinitialspace=True)
        ]
    if not rows or [row.get("epoch") for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("results.csv must contain consecutive one-based epochs")
    return rows


def epoch_checkpoints(run, history):
    pairs = [(row["epoch"], run / "weights" / f"epoch{row['epoch'] - 1}.pt") for row in history]
    for _, path in pairs:
        if not path.is_file():
            raise ValueError(f"missing checkpoint {path}; cannot label the paired AP curves")
    return pairs


def replay_epoch_ap(run, history, cfg):
    verify_split_config(cfg)
    rows = []
    for epoch, checkpoint in epoch_checkpoints(run, history):
        model = load_model(checkpoint)
        row = {"epoch": epoch}
        for split in ("train", "val"):
            metrics = model.val(
                data=str(Path(cfg["data"]).resolve()), split=split, imgsz=cfg["imgsz"],
                batch=cfg["train_batch"], device=0, workers=2, augment=False, rect=False,
                conf=cfg["ap_confidence"], iou=cfg["ap_nms_iou"], plots=False,
                project=str(run.resolve()), name="curve-eval", exist_ok=True,
            )
            row[f"{split}/map50_95"] = float(metrics.box.map)
        rows.append(row)
    with (run / "epoch-map.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def export_options(cfg, precision):
    if precision not in (32, 8):
        raise ValueError("use ExecuTorch FP32 (32) or INT8 (8)")
    options = {"format": "executorch", "imgsz": cfg["imgsz"], "batch": 1, "quantize": precision}
    if precision == 8:
        options.update(data=str(Path(cfg["data"]).resolve()), split="train", fraction=1.0)
    return options


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value, *, mode="w"):
    with path.open(mode, encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def export_variant(checkpoint, destination, cfg, precision):
    verify_split_config(cfg)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; keep each export separate")
    options = export_options(cfg, precision)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "source.pt"
        shutil.copy2(checkpoint, staged)
        artifact = Path(load_model(staged).export(**options))
        # Verify the pair before moving a complete bundle to its final name.
        write_json(artifact / "provenance.json", {
            "checkpoint_sha256": digest(staged), "imgsz": cfg["imgsz"], "precision": precision,
            "calibration_split": options.get("split"),
            "calibration_list_sha256": digest(Path(cfg["data"]).resolve().parent / "train.txt") if precision == 8 else None,
            "model.pte": digest(artifact / "model.pte"),
            "metadata.yaml": digest(artifact / "metadata.yaml"),
        })
        artifact.rename(destination)
    return destination


def candidate_state(model, checkpoint, cfg):
    verify_split_config(cfg)
    root = Path(cfg["data"]).resolve().parent
    source = digest(checkpoint)
    if model.is_dir():
        if list(model.rglob("*.pte")) != [model / "model.pte"]:
            raise ValueError("export directory must contain exactly one model.pte and no other .pte")
        provenance = json.loads((model / "provenance.json").read_text())
        if provenance["checkpoint_sha256"] != source or provenance["imgsz"] != cfg["imgsz"]:
            raise ValueError("export does not match the selected checkpoint and input size")
        if provenance["precision"] == 8 and provenance["calibration_list_sha256"] != digest(root / "train.txt"):
            raise ValueError("INT8 export does not match the current training calibration split")
        files = {name: digest(model / name) for name in ("model.pte", "metadata.yaml")}
        if any(provenance[name] != value for name, value in files.items()):
            raise ValueError("export files differ from recorded provenance")
        files["provenance.json"] = digest(model / "provenance.json")
    else:
        if digest(model) != source:
            raise ValueError("PyTorch variant must be the selected checkpoint")
        files = {model.name: source}
    return {
        "variant": model.name, "artifact_sha256": files, "checkpoint_sha256": source,
        "split_sha256": {split: digest(root / f"{split}.txt") for split in SPLITS},
        "dataset_yaml_sha256": digest(Path(cfg["data"])), **{key: cfg[key] for key in EVAL_KEYS},
    }


def validate_variant(model, checkpoint, cfg, report):
    state = candidate_state(model, checkpoint, cfg)
    scores = evaluate(load_model(model), cfg, Path(cfg["data"]).resolve(), "val", "cpu")
    write_json(report, {"state": state, "val": scores})
    return scores


def freeze_candidate(validation, frozen, state):
    receipt = json.loads(validation.read_text())
    if receipt["state"] != state or not isinstance(receipt["val"], dict):
        raise ValueError("run validation again for this variant, split and settings before freezing")
    write_json(frozen, receipt, mode="x")


def require_frozen(frozen, state):
    if json.loads(frozen.read_text())["state"] != state:
        raise ValueError("candidate, evaluation settings or dataset lists differ from the frozen selection")


def write_pi_config(path, cfg):
    values = {key: cfg[key] for key in PI_KEYS}
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values.values()):
        raise ValueError("Pi configuration values must be finite numbers")
    path.write_text("".join(f"{key} = {value}\n" for key, value in values.items()), encoding="utf-8")


def sensitivity_data(data, audit_csv, directory):
    data = data.resolve()
    with audit_csv.open(newline="", encoding="utf-8") as stream:
        excluded = {row["stem"] for row in csv.DictReader(stream)}
    test = list(split_images(data.parent, "test"))
    retained = [p for p in test if p.stem not in excluded]
    if not excluded or len(test) - len(retained) != len(excluded) or not retained:
        raise ValueError("audit stems must be non-empty, match the official test, and leave a filtered test")
    filtered = directory / "test-without-audited-copies.txt"
    filtered.write_text("".join(f"{p}\n" for p in retained), encoding="utf-8")
    yaml = directory / "audit-dataset.yaml"
    # JSON is YAML-compatible and avoids mutating the official dataset config.
    write_json(yaml, {
        "path": str(data.parent), "train": "train.txt", "val": "val.txt",
        "test": str(filtered.resolve()), "names": list(CLASSES),
    })
    return yaml, {"official_images": len(test), "filtered_images": len(retained)}


def final_evaluation(model, checkpoint, cfg, frozen, *, audit_csv=None):
    require_frozen(frozen, candidate_state(model, checkpoint, cfg))
    data = Path(cfg["data"]).resolve()
    paths = {"official": data}
    denominators = None
    if audit_csv is not None:
        paths["without_audited_copies"], denominators = sensitivity_data(data, audit_csv, frozen.parent)
    detector = load_model(model)
    report = {name: evaluate(detector, cfg, path, "test", "cpu") for name, path in paths.items()}
    write_json(frozen.parent / "test-report.json", {
        "scores": report, "audit_denominators": denominators,
    })
    return report
