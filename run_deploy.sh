#!/usr/bin/env bash
set -euo pipefail

# Auto-detect target environment unless COFFEEVISION_ENV is explicitly set ("pi" or "desktop")
if [ -z "${COFFEEVISION_ENV:-}" ]; then
  if [ "$(uname -m)" = "aarch64" ] || grep -qi "Raspberry Pi" /proc/device-tree/model 2>/dev/null; then
    COFFEEVISION_ENV="pi"
  else
    COFFEEVISION_ENV="desktop"
  fi
fi

export COFFEEVISION_ENV
echo "CoffeeVision Edge environment: ${COFFEEVISION_ENV} ($(uname -m))"

# Reuse existing Python environment if dependencies are already installed (e.g. container)
if python3 -c "import torch, torchvision, cv2, ultralytics, gradio" >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif [ -d ".venv" ]; then
  # Reuse already-created local virtual environment
  . .venv/bin/activate
  PYTHON_BIN="python"
else
  # First-time bare-metal setup
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update && sudo apt-get install -y python3-venv libgl1 libglib2.0-0t64
  fi
  python3 -m venv .venv
  . .venv/bin/activate
  python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
  python -m pip install -r requirements-demo.txt
  PYTHON_BIN="python"
fi

if [ "${COFFEEVISION_ENV}" = "pi" ]; then
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  ls /dev/video* >/dev/null 2>&1 || echo "Warning: no /dev/video* camera found; image upload remains available."
  HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
  [ -n "${HOST_IP}" ] && echo "Open from another PC on the same Wi-Fi: http://${HOST_IP}:7860"
  exec "${PYTHON_BIN}" coffeevision.py demo \
    --model runs/yolo11n-baseline/weights/best.pt \
    --server-name 0.0.0.0 \
    --server-port 7860 \
    --camera 0
else
  exec "${PYTHON_BIN}" coffeevision.py demo \
    --model runs/yolo11n-baseline/weights/best.pt \
    --server-name 127.0.0.1 \
    --server-port 7860 \
    --camera 0
fi
