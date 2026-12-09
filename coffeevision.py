"""CoffeeVision Edge command line."""

import argparse
import json
import math
import os
import platform
import statistics
import time
import tomllib
from pathlib import Path

CLASSES = ("roya", "coco", "minador")
SPLITS = ("train", "val", "test")
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def split_images(root, split):
    entries = [line.strip() for line in (root / f"{split}.txt").read_text().splitlines() if line.strip()]
    if not entries:
        raise ValueError(f"{split}.txt: empty split")
    for entry in entries:
        path = Path(entry)
        if path.parent != Path("images") or not (root / path).is_file():
            raise ValueError(f"{split}.txt: expected an existing flat image, got {entry}")
        if path.suffix.lower() not in PHOTO_SUFFIXES:
            raise ValueError(f"{split}.txt: unsupported image extension: {entry}")
        yield root / path


def label_path(image):
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def validate_dataset(root):
    summary, seen, labels = {}, set(), set()
    for split in SPLITS:
        images = background = 0
        for image in split_images(root, split):
            label = label_path(image)
            if label in labels:
                raise ValueError(f"{split}.txt: repeated image or label stem: {image.name}")
            seen.add(image)
            labels.add(label)
            images += 1
            rows = label.read_text().splitlines()
            background += not any(row.strip() for row in rows)
            for line, row in enumerate(rows, 1):
                if not row.strip():
                    continue
                location = f"{label.relative_to(root)}:{line}"
                try:
                    cls, x, y, w, h = row.split()
                    cls, x, y, w, h = int(cls), float(x), float(y), float(w), float(h)
                except ValueError as exc:
                    raise ValueError(f"{location}: expected class cx cy width height") from exc
                if cls not in range(len(CLASSES)):
                    raise ValueError(f"{location}: class ID {cls} outside 0..{len(CLASSES) - 1}")
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"{location}: invalid normalized box")
        summary[split] = {"images": images, "background": background}
    if seen != {p for p in (root / "images").iterdir() if p.is_file()}:
        raise ValueError("images/: flat image inventory differs from the split lists")
    if labels != set((root / "labels").glob("*.txt")):
        raise ValueError("labels/: label inventory differs from the split lists")
    return summary


def load_model(path):
    if not path.exists():
        raise ValueError(f"model not found: {path}; provide local weights or an ExecuTorch export")
    from ultralytics import YOLO

    return YOLO(str(path), task="detect")


def predict(model, photo, cfg, device="cpu"):
    if not photo.is_file() or photo.suffix.lower() not in PHOTO_SUFFIXES:
        raise ValueError(f"expected a local JPEG, PNG or WebP photo: {photo}")
    results = model.predict(
        str(photo), imgsz=cfg["imgsz"], conf=cfg["confidence"], iou=cfg["nms_iou"],
        device=device, batch=1, rect=False, verbose=False,
    )
    if len(results) != 1:
        raise ValueError(f"expected one decoded photo: {photo}")
    return results[0]


def detections(result):
    height, width = result.orig_shape
    rows = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        rows.append({
            "xyxy": box.xyxy.tolist()[0],
            "class_id": class_id, "class_name": result.names[class_id],
            "confidence": float(box.conf[0]),
        })
    return {"width": int(width), "height": int(height), "detections": rows}


def evaluate(model, cfg, data, split, device):
    from ultralytics.data.utils import check_det_dataset

    dataset = check_det_dataset(str(data), autodownload=False, split=split)
    split_file = Path(dataset[split])
    metrics = model.val(
        data=str(data), split=split, imgsz=cfg["imgsz"], device=device, rect=False,
        conf=cfg["ap_confidence"], iou=cfg["ap_nms_iou"], plots=False,
        project=cfg["runs"], name=f"eval-{split}",
    )
    box = metrics.box
    indices = {int(cls): i for i, cls in enumerate(box.ap_class_index)}
    per_class = {}
    for cls, name in dataset["names"].items():
        i = indices.get(cls)
        per_class[name] = {
            "instances": int(metrics.nt_per_class[cls]),
            "ap50": None if i is None else float(box.ap50[i]),
            "ap50_95": None if i is None else float(box.ap[i]),
        }
    backgrounds = affected = false_boxes = 0
    for entry in split_file.read_text().splitlines():
        if not entry.strip():
            continue
        image = split_file.parent / entry.strip()
        if not label_path(image).read_text().strip():
            backgrounds += 1
            count = len(predict(model, image, cfg, device).boxes)
            affected += count > 0
            false_boxes += count
    return {
        "split": split,
        "map50": float(box.map50) if indices else None,
        "map50_95": float(box.map) if indices else None,
        "per_class": per_class,
        "background": {
            "images": backgrounds, "images_with_detections": affected, "false_boxes": false_boxes,
            "fraction_with_detections": affected / backgrounds if backgrounds else None,
        },
    }


def latency_summary(samples):
    ordered = sorted(samples)
    return {
        "latency_median_ms": statistics.median(ordered),
        "latency_p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def benchmark(path, photo, cfg):
    if platform.system() != "Linux" or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("benchmark requires Linux and single-CPU affinity (use taskset)")
    import resource

    import cv2
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    model = load_model(path)
    for _ in range(cfg["warmup"]):
        detections(predict(model, photo, cfg))
    samples = []
    for _ in range(cfg["repeats"]):
        start = time.perf_counter_ns()
        detections(predict(model, photo, cfg))
        samples.append((time.perf_counter_ns() - start) / 1e6)
    files = path.rglob("*") if path.is_dir() else (path,)
    return {
        **latency_summary(samples),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "artifact_bytes": sum(file.stat().st_size for file in files if file.is_file()),
        "model": str(path), "image": str(photo), "imgsz": cfg["imgsz"], "batch": 1,
        "confidence": cfg["confidence"], "nms_iou": cfg["nms_iou"],
        "warmup": cfg["warmup"], "repeats": cfg["repeats"],
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "torch_intra_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "opencv_threads": cv2.getNumThreads(),
    }


def capture_photo(camera_index, output_path):
    """Capture a single still frame from a local camera and save it to output_path."""
    import cv2

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"unable to open camera index {camera_index}")
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise ValueError(f"failed to read a frame from camera index {camera_index}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), frame):
        raise ValueError(f"failed to write captured photo: {output_path}")
    return output_path


def run_model_command(args, cfg):
    command = args.command
    if command == "benchmark":
        return benchmark(args.model, args.photo, cfg)
    if command in ("train", "evaluate"):
        data = Path(cfg["data"]).resolve()
        if not data.is_file():
            raise ValueError(f"dataset YAML not found: {data}")
    if command in ("train", "export") and not (args.model.is_file() and args.model.suffix == ".pt"):
        raise ValueError(f"{command} requires a local PyTorch .pt checkpoint")
    model = load_model(args.model)
    if command == "train":
        model.train(
            data=str(data), project=cfg["runs"], device=args.device, val=True,
            imgsz=cfg["imgsz"], epochs=cfg["epochs"], batch=cfg["train_batch"],
            seed=cfg["seed"], save_period=1,
        )
        return {"run_directory": str(model.trainer.save_dir)}
    if command == "evaluate":
        return evaluate(model, cfg, data, args.split, args.device)
    if command == "export":
        if args.model.with_name(f"{args.model.stem}_executorch_model").exists():
            raise ValueError("export directory already exists; choose a fresh checkpoint location")
        return {"export_directory": str(model.export(
            format="executorch", imgsz=cfg["imgsz"], batch=1, quantize=32,
        ))}
    if command == "predict":
        return detections(predict(model, args.photo, cfg))
    if command == "capture":
        photo = capture_photo(args.camera, args.out)
        return detections(predict(model, photo, cfg))

    import gradio as gr

    def run_prediction(photo_path):
        result = predict(model, Path(photo_path), cfg)
        return result.plot(pil=True), detections(result)

    def demo_upload(photo):
        if photo is None:
            raise gr.Error("Upload or capture a photo first.")
        return run_prediction(photo)

    def demo_pi_camera():
        try:
            photo = capture_photo(args.camera, Path("captures/latest.jpg"))
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        return run_prediction(photo)

    with gr.Blocks(title="CoffeeVision Edge", analytics_enabled=False) as app:
        gr.Markdown("# CoffeeVision Edge")
        with gr.Row():
            with gr.Column():
                photo_input = gr.Image(
                    type="filepath", image_mode=None, sources=["upload", "webcam"], label="Photo",
                )
                analyze_btn = gr.Button("Analyze Photo", variant="primary")
                pi_cam_btn = gr.Button("Capture from Pi USB Camera")
            with gr.Column():
                annotated_output = gr.Image(label="Detections")
                json_output = gr.JSON(label="JSON")
        analyze_btn.click(fn=demo_upload, inputs=photo_input, outputs=[annotated_output, json_output])
        pi_cam_btn.click(fn=demo_pi_camera, inputs=None, outputs=[annotated_output, json_output])

    app.launch(server_name=args.server_name, server_port=args.server_port, share=False)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Check the official split lists and YOLO labels; no ML dependencies.")
    validate.add_argument("root", type=Path, help="Extracted CoffeeLeaf-CO data directory.")
    for name, help_text in {
        "train": "Fine-tune local COCO weights on the prepared dataset (GPU).",
        "evaluate": "Report AP and background false positives (weights and dataset required).",
        "export": "Export local .pt weights to ExecuTorch FP32 (Linux x86-64 host).",
        "predict": "Predict one local photo (weights or exported model required).",
        "capture": "Capture one photo from a local camera and predict.",
        "benchmark": "Measure one backend per process on the Pi (weights and photo required).",
        "demo": "Open the local photo/webcam demo (weights and Gradio required).",
    }.items():
        command = commands.add_parser(name, help=help_text, description=help_text)
        command.add_argument("--model", type=Path, required=True, help="Local checkpoint or export directory.")
        command.add_argument("--config", type=Path, default=Path("experiment.example.toml"))
        if name in ("predict", "benchmark"):
            command.add_argument("photo", type=Path)
        if name in ("capture", "demo"):
            command.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0).")
        if name == "capture":
            command.add_argument("--out", type=Path, default=Path("captures/latest.jpg"), help="Where to save the captured frame.")
        if name == "demo":
            command.add_argument("--server-name", default="127.0.0.1", help="Bind host for the Gradio UI (use 0.0.0.0 for LAN/Wi-Fi).")
            command.add_argument("--server-port", type=int, default=7860, help="Bind port for the Gradio UI.")
        if name in ("train", "evaluate"):
            command.add_argument("--device", default="0" if name == "train" else "cpu")
        if name == "evaluate":
            command.add_argument("--split", choices=SPLITS, default="val", help="Use test only for the final report.")
    args = parser.parse_args()
    try:
        if args.command == "validate":
            output = validate_dataset(args.root)
        else:
            with args.config.open("rb") as stream:
                cfg = tomllib.load(stream)
            output = run_model_command(args, cfg)
        if output is not None:
            print(json.dumps(output, allow_nan=False))
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}; install the ML or demo requirements from the README")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
