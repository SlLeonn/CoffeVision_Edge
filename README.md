# CoffeeVision Edge

Single-photo detection of visible coffee-leaf damage for a Digital Image Processing final project. Target: a Raspberry Pi 4 running locally; first model: COCO-pretrained YOLO11n fine-tuned on CoffeeLeaf-CO. See the [specification and plan](docs/spec.md) for the audit, evaluation and on-device comparison.

Working as a group? Start with the [team plan for the December 11 presentation](docs/project-plan.md), the [SDD workflow and tool setup](docs/sdd.md), and the [repository instructions](AGENTS.md).

## 1. Set up Ubuntu or WSL

Use Ubuntu 24.04 (native or WSL2) with Python 3.12. The skeleton and dataset checks only need Python 3.11+; install the ML dependencies when you are ready to run a model.

```sh
sudo apt update && sudo apt install -y python3-venv libgl1 libglib2.0-0t64
python3 -m venv .venv
. .venv/bin/activate
python -m unittest discover -s tests -v
python coffeevision.py --help
```

Choose the requirements file for the task, then run `python -m pip check`:

| Work | Install with `python -m pip install -r …` |
|---|---|
| Run the WSL training notebook, interactive plots and edge exports | `requirements-notebook.txt` |
| Train/evaluate or run PyTorch on the Pi | `requirements.txt` |
| Export on x86-64 Linux or run `.pte` on the Pi | `requirements-executorch.txt` |
| Run the local demo with a `.pt` checkpoint | `requirements-demo.txt` |

For GPU training on WSL2, set up the host GPU driver and verify GPU visibility inside WSL before using `--device 0`. For the Pi use a 64-bit OS (`uname -m` must show `aarch64`) and a Python version matching the pinned wheels. The pins were checked against published metadata and release files; installing and running the stack on the Pi is still a smoke-test milestone.

## 2. Prepare the data and weights

1. Download `CoffeeLeaf-CO_v2.1.0_data.zip` and `SHA256SUMS.txt` from [Zenodo v2.1.0](https://doi.org/10.5281/zenodo.24691602), not the older per-image split. Compare the archive SHA-256 against its line in `SHA256SUMS.txt`, then extract so `data/CoffeeLeaf-CO_v2.1.0_data/` directly contains `dataset.yaml`, the three split lists and the flat `images/` and `labels/` folders. Preserve the upstream structure and attribution (CC BY 4.0).
2. Save official [COCO YOLO11n weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) as `weights/yolo11n.pt` when ready for the smoke test. Use only trusted, local checkpoint files; inference does not fetch them. Keep photos, model files and outputs in `data/`, `weights/`, `artifacts/` and `runs/`, all ignored by Git.
3. Run `python coffeevision.py validate data/CoffeeLeaf-CO_v2.1.0_data`. This checks flat file/list coverage, paths, image extensions (JPEG, PNG, WebP), stems, label syntax and class range, and counts empty labels; it does not decode images or reproduce the audit. Compare split counts to the [official README](https://zenodo.org/records/24691602/files/README.md).

Defaults are in `experiment.example.toml`. Copy it to the ignored `experiment.local.toml` and pass `--config experiment.local.toml` to use different paths or settings. Run commands from the repository root.

## 3. Train from the notebook

In the activated WSL environment, start JupyterLab from the repository root:

```sh
python -m pip install -r requirements-notebook.txt
python -m pip check
jupyter lab
```

Open [`training.ipynb`](training.ipynb), enable `RUN_SMOKE` for one full epoch, then use `RUN_TRAIN` for the baseline after the GPU check. Start with batch 4 on a 4 GiB RTX 2050; if it runs out of memory try 2, then 1. If re-running a cell, disable completed training or export stages first. The notebook produces interactive train/validation curves, compares FP32 and INT8 exports on validation, then explicitly freezes a candidate before final test. Follow the [training specification](docs/training-workflow.md) for stages and artifact paths. The defaults run without training, downloading or evaluating test.

## 4. Use the CLI separately when needed

```sh
# Optional separate compatibility smoke test: Linux x86-64, no dataset or GPU needed.
python coffeevision.py export --model weights/yolo11n.pt

# On the Pi: copy the checkpoint, the entire export directory and a positive example photo first.
python coffeevision.py predict --model weights/yolo11n.pt data/photo.jpg
python coffeevision.py predict --model weights/yolo11n_executorch_model data/photo.jpg

# Direct CLI alternative; the notebook is the recommended training interface.
python coffeevision.py train --device 0 --model weights/yolo11n.pt

# Substitute your actual selected checkpoint path. Default split is val.
python coffeevision.py evaluate --model runs/train/weights/best.pt --split val
```

For each saved epoch checkpoint, run `evaluate` with `--split train` and `--split val` to build both AP curves; pair the epoch numbers with losses from `results.csv`. Evaluate `--split test` only after freezing model and thresholds. For the audit sensitivity run, create a separate YAML and test list locally: use the same absolute dataset root, resolve the new test list to an absolute path, and put absolute image paths in it after omitting the audit stems. Point a separate TOML config at that YAML and rerun the final test command. See the [protocol](docs/spec.md#experiment-and-evaluation).

After exporting the selected checkpoint, benchmark on the Pi. If using notebook artifacts, copy the bundle and pass its `pi.toml` via `--config` for all variants; use `selected.pt` and the complete `fp32_executorch_model` and `int8_executorch_model` directories. Run each command separately on the same allowed CPU (substitute a different CPU number for `2` if needed). For example, with the standalone CLI export:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 \
  python coffeevision.py benchmark --model runs/train/weights/best.pt data/photo.jpg
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 \
  python coffeevision.py benchmark --model runs/train/weights/best_executorch_model data/photo.jpg
```

For the local demo, run `python coffeevision.py demo --model runs/train/weights/best.pt`. Open the loopback URL shown in the terminal and upload one photo; the UI displays marked boxes and the same detection object as `predict`. This is not a published Space. The model commands may print diagnostic lines before their final JSON; `validate` emits only JSON on success.

No training, benchmark measurements or hardware results are included in the skeleton.
