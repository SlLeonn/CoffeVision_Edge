# CoffeeVision Edge — interfaz local para Raspberry Pi 4

El repositorio ofrece **dos interfaces locales** vinculadas a `127.0.0.1:8501` que comparten la misma ruta `coffeevision.load_model` / `coffeevision.predict` / `coffeevision.detections`:

1. **`edge_app.py` (recomendada en Raspberry Pi 4 de 1 GB RAM):** servidor HTTP ultraliviano en Python puro (`ThreadingHTTPServer` + HTML/JS offline en `edge_ui/index.html`). Evita cargar Streamlit, PyArrow, Pandas y Plotly en RAM, y sirve el **visor MJPEG local**, los **controles V4L2 de exposición/brillo en vivo** y la detección en **un solo puerto (`8501`)**.
2. **`dashboard/main.py` (opcional en PC/portátil):** dashboard multipágina en Streamlit (útil en equipos con 8+ GB de RAM; en Pi 4 de 1 GB puede generar paginación en swap).

## Instalación y arranque rápido en Raspberry Pi 4 (64-bit, desde cero)

```sh
sudo apt update && sudo apt install -y git
git clone --branch dev/interface https://github.com/SlLeonn/CoffeVision_Edge.git
cd CoffeVision_Edge
./scripts/pi4-setup.sh
./scripts/pi4-run.sh
```

- `scripts/pi4-setup.sh` verifica `aarch64` y Python 3.11+, instala `libgl1`, `libglib2.0-0t64`/`libglib2.0-0` y `v4l-utils`, agrega el usuario al grupo `video`, usa un `TMPDIR` en disco + `--no-cache-dir`, instala PyTorch CPU + ExecuTorch y valida las pruebas locales. (Flags opcionales: `--no-executorch`, `--with-streamlit`.)
- `scripts/pi4-run.sh` inicia `edge_app.py` en `127.0.0.1:8501`. (Flag opcional: `--streamlit`.)

## Acceso desde tu PC por SSH (un solo puerto)

```sh
ssh -N -L 8501:127.0.0.1:8501 <usuario>@<ip-o-hostname-pi>
```

Luego abre **`http://127.0.0.1:8501`** en el navegador de tu PC.

## Cámara USB y controles de exposición en la Pi 4

En **01 · Detector USB / Foto**:
- Pulsa **Iniciar cámara** para ver el stream MJPEG fluido (`/api/stream`, sin ejecutar YOLO en cada cuadro).
- Ajusta **Exposición automática / manual**, **Brillo**, **Contraste** y **Ganancia** (hardware V4L2) en vivo si la imagen sale sobreexpuesta u oscura.
- Pulsa **Capturar foto y analizar** para ejecutar YOLO una sola vez sobre el fotograma sin compresión (`.pt` o directorio `*_executorch_model`).
- Para evaluar una imagen entregada por el docente, cambia a **Subir archivo**.

## Benchmark oficial en la Pi 4

Detén `edge_app.py` (`Ctrl+C`) antes de correr las mediciones oficiales de `coffeevision.py benchmark` para dejar libre la CPU y la RAM, y luego importa los archivos `.json` generados en **05 · Benchmark Edge** para ver las tablas absolutas y la reducción porcentual `(Referencia − Comparado) / Referencia × 100`.
