#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

WITH_EXECUTORCH=1
WITH_STREAMLIT=0
for arg in "$@"; do
  case "$arg" in
    --no-executorch) WITH_EXECUTORCH=0 ;;
    --with-streamlit) WITH_STREAMLIT=1 ;;
  esac
done

echo "=== CoffeeVision Edge · Raspberry Pi 4 setup ==="
ARCH="$(uname -m)"
if [ "$ARCH" != "aarch64" ]; then
  echo "ERROR: Se requiere Raspberry Pi OS 64-bit (aarch64); detectado: $ARCH" >&2
  exit 1
fi

PY_OK="$(python3 -c 'import sys; print(int(sys.version_info >= (3, 11)))')"
if [ "$PY_OK" != "1" ]; then
  echo "ERROR: Se requiere Python 3.11 o superior; detectado: $(python3 --version)" >&2
  exit 1
fi

GLIB_PKG="libglib2.0-0t64"
if ! apt-cache show "$GLIB_PKG" >/dev/null 2>&1; then
  GLIB_PKG="libglib2.0-0"
fi

echo "[1/5] Instalando paquetes del sistema (git, venv, OpenCV runtime, v4l-utils)..."
sudo apt update
sudo apt install -y git python3-venv python3-pip libgl1 "$GLIB_PKG" v4l-utils

if ! id -nG "$USER" | tr ' ' '\n' | grep -qx "video"; then
  echo "[2/5] Agregando usuario '$USER' al grupo 'video' para cámara USB..."
  sudo usermod -aG video "$USER"
  NEED_RELOGIN=1
else
  NEED_RELOGIN=0
fi

echo "[3/5] Preparando entorno virtual .venv..."
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

PIP_TMP="$PWD/.pip-tmp"
mkdir -p "$PIP_TMP"
trap 'rm -rf "$PIP_TMP"' EXIT
export TMPDIR="$PIP_TMP"

BASE_PIP_OPTS=(--no-cache-dir --timeout 120 --retries 15)
python -m pip install "${BASE_PIP_OPTS[@]}" --upgrade pip
PIP_OPTS=("${BASE_PIP_OPTS[@]}" --resume-retries 15)

echo "[4/5] Instalando PyTorch CPU (evita /tmp pequeño y librerías CUDA en la Pi 4)..."
if ! python -m pip install "${PIP_OPTS[@]}" "torch==2.15.0" "torchvision==0.29.2" --index-url https://download.pytorch.org/whl/cpu; then
  echo "Aviso: no se encontró wheel CPU en download.pytorch.org; continuando con requirements..."
fi

if [ "$WITH_EXECUTORCH" = "0" ]; then
  python -m pip install "${PIP_OPTS[@]}" --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
else
  python -m pip install "${PIP_OPTS[@]}" --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-executorch.txt
fi

if [ "$WITH_STREAMLIT" = "1" ]; then
  python -m pip install "${PIP_OPTS[@]}" -r requirements-dashboard.txt
fi

echo "[5/5] Verificando entorno y pruebas rápidas..."
python -m pip check
python -m unittest tests/test_dashboard.py tests/test_edge_app.py tests/test_inference.py -v

echo ""
echo "Dispositivos de video detectados:"
ls -l /dev/video* 2>/dev/null || echo "  (Ninguno detectado aún; conecta la cámara USB)"

echo ""
echo "=== Listo ==="
if [ "$NEED_RELOGIN" = "1" ]; then
  echo "IMPORTANTE: cierra y vuelve a abrir la sesión SSH (o reinicia) para activar permisos de cámara USB."
fi
echo "Para arrancar la interfaz ultraliviana ejecuta:"
echo "  ./scripts/pi4-run.sh"
