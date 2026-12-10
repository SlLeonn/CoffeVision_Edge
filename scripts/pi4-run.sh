#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x ".venv/bin/python" ]; then
  echo "ERROR: No existe .venv. Ejecuta primero: ./scripts/pi4-setup.sh" >&2
  exit 1
fi

echo "Iniciando CoffeeVision Edge en http://127.0.0.1:8501 (visor MJPEG en :8502) ..."
echo "Si entras desde otro PC por SSH usa:"
echo "  ssh -N -L 8501:127.0.0.1:8501 -L 8502:127.0.0.1:8502 $USER@$(hostname -I | awk '{print $1}')"
exec .venv/bin/python -m streamlit run dashboard/main.py "$@"
