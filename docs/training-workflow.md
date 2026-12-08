# Training and edge deployment notebook

Use `training.ipynb` from the repository root on WSL/Linux. Train on the GPU; export on the Linux host; run inference and measure performance on the Pi. The shared notebook preserves the executed session with `RUN_TRAIN = True`; set it to `False` before inspecting or running cells. Local copies of the official dataset and COCO checkpoint are inputs, not notebook dependencies to download implicitly.

## Requirements and acceptance

1. **Reproducible training.** Validate the official CoffeeLeaf-CO v2.1.0 layout. Run an optional one-epoch smoke job separate from the baseline. Train YOLO11n at 640 pixels on the training split, with validation for early stopping and checkpoint selection; record resolved trainer settings, losses and an epoch checkpoint per row. For the observed RTX 2050 (4 GiB), start at batch 4 with AMP and no image cache, and reduce batch if needed rather than silently changing image size. These are starting settings, not measured performance.
2. **Interactive evidence.** Plot `box`, `cls`, `dfl` train vs. validation losses from `results.csv`. Re-evaluate every matching epoch checkpoint on train and validation without augmentation, using the same settings, to plot comparable mAP50–95. Save numerical data independently of notebook outputs.
3. **Deployment handoff.** Use the same selected `.pt` for both FP32 and post-training INT8 XNNPACK exports, with fixed input size and batch one. Use only training images for INT8 calibration; default to the full train split to avoid bias from taking the first sorted entries. Keep both export directories intact, record digests and supply a Pi TOML with frozen thresholds. Use FP32 if INT8 fails to export, run, or meet the team's validation and Pi criteria.
4. **Holdout protection.** Score only train/validation during development. Use validation AP per class and false positives on backgrounds to select a variant and thresholds. Freeze one variant and verify its content, settings and split files before an explicitly enabled final test. Run the optional audit sensitivity check separately without changing weights or thresholds. Do not claim independence or use test results to retune.

## Implementation plan

- T1: Notebook controls, local input validation, one-epoch smoke and GPU baseline.
- T2: Interactive plots and exact CSV↔checkpoint epoch matching; verify on synthetic artifacts.
- T3: FP32/INT8 export, validation, frozen final report and Pi handoff; verify guardrails with fixtures. Training, real model export, and Pi timing remain separate runs requiring actual artifacts and hardware.

## Research behind these settings

- [Ultralytics training options](https://docs.ultralytics.com/modes/train/) and the [pinned trainer source](https://github.com/ultralytics/ultralytics/blob/v8.4.227/ultralytics/engine/trainer.py): the training CSV is one-based, but `epochN.pt` is zero-based. The scoring flow checks the correspondence explicitly. The smoke run exercises the same shape and batch as the baseline.
- [Ultralytics ExecuTorch export](https://docs.ultralytics.com/integrations/executorch/) and [XNNPACK quantization](https://docs.pytorch.org/executorch/stable/backends/xnnpack/xnnpack-quantization.html): YOLO11 detection host export is documented for FP32 and INT8. INT8 calibration is not a second training run. The `.pte` has a fixed input shape and raw output; copy its metadata and use the shared predictor to handle NMS and original-image boxes. Host compatibility does not prove Pi 4 compatibility.
- [CoffeeLeaf-CO v2.1.0](https://doi.org/10.5281/zenodo.24691602): the authors' YOLOv8m is a comparison reference, not our checkpoint or our metrics. Keep the grouped split and disclose the [audit limitations](spec.md#research-and-decisions).

## Run it

Prepare the dataset and COCO checkpoint as described in the [README](../README.md), then install the notebook profile in the active environment and open `training.ipynb` in JupyterLab. Set `CONFIG`, `WEIGHTS` and the run paths at the top. Enable only the stage you want to execute, in notebook order. To revisit a completed run, leave training off and point `RUN` at its directory. New training requires a fresh run directory. For the published audit sensitivity check, obtain `audit_v1_test_exclusion_list.csv` separately from Zenodo and set `AUDIT_CSV`.

### WSL runtime prerequisites

- Use the development headers matching the Python interpreter running the kernel. Triton's NVIDIA driver shim can require `Python.h` during validation even with model compilation off. Install the matching distribution headers, or unpack the matching trusted headers package under `<venv>/local-headers` (containing `usr/include/pythonX.Y/Python.h`). The notebook configures that local include path for the C compiler when needed; it does not modify system packages.
- Before an enabled ML stage, the notebook sets Ultralytics offline and disables auto-installation, then places Matplotlib's bundled font in the actual Ultralytics config directory. This prevents the observed implicit font download, but is not a network sandbox. If you already imported Ultralytics with another configuration, restart the kernel before running an enabled stage.

On the Pi, copy the selected `.pt` and the desired intact export directories plus the generated `pi.toml`. Install the same inference profile and use `predict` and `benchmark` as in the README, with `--config` pointing to that file. Compare the `.pt`, FP32 and INT8 on the same photo and Pi, with the same CPU affinity and fresh process for each. Record hardware, package versions, latency median/p95, peak RSS and disk bytes; [see the benchmark protocol](spec.md#benchmark-protocol). Prefer FP32 if there is no verified INT8 gain at acceptable validation performance.
