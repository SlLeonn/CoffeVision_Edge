# CoffeeVision Edge — dashboard local (Streamlit)

Interfaz local de siete páginas integrada en la raíz del repositorio para la Raspberry Pi 4 (64-bit `aarch64`) o entorno local con Python 3.11+ (referencia: 3.12). No reemplaza la CLI (`coffeevision.py`); reutiliza `coffeevision.load_model`, `coffeevision.predict`, `coffeevision.detections` y `coffeevision.validate_dataset`.

## Instalación y ejecución rápida en Raspberry Pi 4 (64-bit, desde cero)

```sh
sudo apt update && sudo apt install -y git
git clone --branch dev/interface https://github.com/SlLeonn/CoffeVision_Edge.git
cd CoffeVision_Edge
bash scripts/pi4-setup.sh
bash scripts/pi4-run.sh
```

`scripts/pi4-setup.sh` verifica `aarch64` y Python 3.11+, detecta automáticamente `libglib2.0-0t64` (Trixie) o `libglib2.0-0` (Bookworm), añade el usuario al grupo `video` para la cámara USB, crea `.venv`, instala PyTorch CPU (evitando descargas CUDA), ExecuTorch y el dashboard, y corre `pip check` + pruebas rápidas. Si no quieres instalar ExecuTorch todavía, pasa `bash scripts/pi4-setup.sh --no-executorch`.

## Instalación manual en Raspberry Pi 4 (64-bit)

1. Verificar arquitectura 64-bit y permisos de cámara USB:
   ```sh
   uname -m   # debe mostrar aarch64
   ls /dev/video*
   sudo usermod -aG video "$USER"   # reiniciar sesión si el usuario no pertenecía a video
   ```
2. Instalar dependencias del sistema (en Raspberry Pi OS Bookworm usar `libglib2.0-0` en lugar de `libglib2.0-0t64`):
   ```sh
   sudo apt update && sudo apt install -y git python3-venv libgl1 libglib2.0-0t64
   ```
3. Crear entorno virtual e instalar inferencia + dashboard:
   ```sh
   python3 -m venv .venv
   . .venv/bin/activate
   python -m pip install -r requirements-executorch.txt
   python -m pip install -r requirements-dashboard.txt
   python -m pip check
   ```
   - Si solo vas a correr checkpoints PyTorch (`.pt`) sin ExecuTorch, usa `requirements.txt` en lugar de `requirements-executorch.txt`.
   - En ARM64, si `pip install` intenta descargar paquetes CUDA innecesarios para `torch`, prueba primero `python -m pip install --dry-run -r requirements.txt` o instala `torch==2.15.0 torchvision==0.29.2` con `--index-url https://download.pytorch.org/whl/cpu` y luego el resto de dependencias.
   - El modo opcional **Cámara en vivo (WebRTC)** requiere además `python -m pip install "streamlit-webrtc>=0.63,<1"` (no es necesario para la cámara USB en la Pi 4).
4. Iniciar el dashboard **desde la raíz del repositorio** para cargar `.streamlit/config.toml` (`127.0.0.1:8501`):
   ```sh
   python -m streamlit run dashboard/main.py
   ```
   - Si la Pi 4 tiene escritorio local, abre `http://127.0.0.1:8501`.
   - Si operas la Pi 4 por SSH desde un portátil, abre un túnel SSH (puerto `8501` para el dashboard y `8502` para la vista previa MJPEG fluida) y entra a `http://127.0.0.1:8501`:
     ```sh
     ssh -N -L 8501:127.0.0.1:8501 -L 8502:127.0.0.1:8502 <usuario>@<ip-o-hostname-pi>
     ```

## Cámara USB en la Raspberry Pi 4

En **06 · Detector**, elige el modo **Cámara USB (Pi 4)**:
- Muestra una **vista previa en vivo** de `/dev/videoN` directamente desde la Raspberry Pi mediante OpenCV **sin ejecutar el modelo en cada fotograma** (bajo consumo de CPU y ancho de banda JPEG ligero).
- Al pulsar **Capturar foto y analizar**, toma el fotograma actual sin compresión y ejecuta el detector una sola vez por la misma ruta `coffeevision.predict` que una foto cargada. Al cambiar de modo o de página, la cámara se libera automáticamente.
- Funciona tanto en Raspberry Pi OS Desktop como en modo *headless* mediante túnel SSH (sin necesidad de HTTPS ni WebRTC).
- Para evaluar una imagen entregada por el docente en la demo en vivo, usa el modo **Archivo**.

## Modelos y artefactos

- El detector acepta checkpoints locales `.pt` (por defecto `runs/yolo11n-baseline/weights/best.pt`) y directorios exportados de ExecuTorch intactos (`*_executorch_model` con `model.pte` y `metadata.yaml`), validando que las clases sean `{0: roya, 1: coco, 2: minador}`.
- Variables de entorno opcionales: `COFFEEVISION_ROOT` (otro directorio raíz del repo) y `COFFEEVISION_CONFIG` (archivo TOML con umbrales congelados, p. ej. `pi.toml`).
- **05 · Evaluación** y **07 · Benchmark Edge** importan salidas JSON reales de `coffeevision.py evaluate` y `coffeevision.py benchmark` (incluso si Ultralytics imprimió líneas de diagnóstico antes del JSON final) y calculan la reducción porcentual `(PyTorch − ExecuTorch) / PyTorch × 100`. No se muestran valores simulados ni se ejecuta benchmark oficial dentro de Streamlit.
