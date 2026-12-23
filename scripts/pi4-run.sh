#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x ".venv/bin/python" ]; then
  echo "ERROR: No existe .venv. Ejecuta primero: ./scripts/pi4-setup.sh" >&2
  exit 1
fi

PI_IP="$(hostname -I | awk '{print $1}')"

if [ "${1:-}" = "--streamlit" ]; then
  shift
  echo "Iniciando CoffeeVision Edge (modo Streamlit) en http://127.0.0.1:8501 (MJPEG en :8502) ..."
  echo "Túnel SSH: ssh -N -L 8501:127.0.0.1:8501 -L 8502:127.0.0.1:8502 $USER@$PI_IP"
  exec .venv/bin/python -m streamlit run dashboard/main.py "$@"
fi

echo "Iniciando CoffeeVision Edge (modo ultraliviano para Pi 4) en http://127.0.0.1:8501 ..."
echo "Si entras desde otro PC por SSH usa UN solo túnel:"
echo "  ssh -N -L 8501:127.0.0.1:8501 $USER@$PI_IP"
exec .venv/bin/python edge_app.py --host 127.0.0.1 --port 8501 "$@"
