#!/usr/bin/env bash
set -euo pipefail

# One-command bare-metal setup and launch script for Raspberry Pi 4 (64-bit).
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR="${ROOT_DIR}/.venv"
MODEL_PATH="${MODEL_PATH:-runs/yolo11n-baseline/weights/best.pt}"
CAMERA_INDEX="${CAMERA_INDEX:-0}"
PORT="${PORT:-7860}"

if [ ! -f "${VENV_DIR}/.installed" ]; then
    echo "[1/4] Installing system dependencies..."
    sudo apt-get update
    sudo apt-get install -y python3-venv libgl1 libglib2.0-0t64

    echo "[2/4] Creating Python virtual environment (.venv)..."
    python3 -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/python" -m pip install --upgrade pip

    echo "[3/4] Installing CPU-only PyTorch and demo dependencies..."
    "${VENV_DIR}/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2
    "${VENV_DIR}/bin/python" -m pip install -r requirements-demo.txt
    touch "${VENV_DIR}/.installed"
else
    echo "[1/4] Using existing .venv environment (delete .venv/.installed to reinstall)."
fi

echo "[4/4] Checking USB camera and starting CoffeeVision Edge web UI..."
if ls /dev/video* >/dev/null 2>&1; then
    echo "Detected camera devices: $(ls /dev/video* | tr '\n' ' ')"
else
    echo "Warning: no /dev/video* device found; USB capture will fail until a camera is connected."
fi

PI_IP="$(hostname -I | awk '{print $1}')"
echo "Open in browser from any PC on the same Wi-Fi: http://${PI_IP:-<pi-ip>}:${PORT}"

exec "${VENV_DIR}/bin/python" coffeevision.py demo \
    --model "${MODEL_PATH}" \
    --server-name 0.0.0.0 \
    --server-port "${PORT}" \
    --camera "${CAMERA_INDEX}"
