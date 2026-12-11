# CoffeeVision Edge — Despliegue en Raspberry Pi 4 (`deploy`)

Esta rama agrega la captura por cámara y el paso a paso para correr CoffeeVision Edge bare-metal en la **Raspberry Pi 4 oficial (SO de 64 bits, `aarch64`)** usando el modelo base compartido (`runs/yolo11n-baseline/weights/best.pt`).

## Paso 1. Ubicar la Raspberry Pi 4 y entrar por SSH (desde tu PC)

Con la Raspberry Pi 4 conectada a tu red local (por cable Ethernet o Wi-Fi):

```sh
# Verifica si la Pi responde por nombre mDNS
ping -c 2 raspberrypi.local

# Si .local no responde, lista los dispositivos en tu red actual para ubicar su IP
ip neigh

# Conéctate por SSH redirigiendo el puerto 7860 para la web (te pedirá la contraseña del usuario de la Pi)
ssh -L 7860:localhost:7860 <usuario>@<ip-de-la-pi>
```

## Paso 2. (Opcional, dentro de la Pi) Conectarla a un Wi-Fi 2.4 GHz / hotspot del celular

Una vez dentro de la Raspberry Pi 4, si necesitas conectarla a otra red Wi-Fi 2.4 GHz:

```sh
# Escanea las redes Wi-Fi disponibles
nmcli device wifi rescan && nmcli device wifi list

# Conecta la Raspberry Pi al Wi-Fi 2.4 GHz (reemplaza NOMBRE_WIFI y CONTRASENA_WIFI)
sudo nmcli device wifi connect "NOMBRE_WIFI" password "CONTRASENA_WIFI" ifname wlan0

# Muestra la IP actual de la Raspberry Pi
hostname -I
```

## Paso 3. Clonar la rama y arrancar en un solo comando (dentro de la Pi)

```sh
# Clona únicamente la rama deploy del repositorio y entra a la carpeta del proyecto
git clone -b deploy https://github.com/SlLeonn/CoffeVision_Edge.git
cd CoffeVision_Edge

# Detecta automáticamente la Raspberry Pi (COFFEEVISION_ENV=pi), instala .venv + dependencias la primera vez y abre la web
bash run_deploy.sh
```

> [!NOTE]
> `run_deploy.sh` detecta `COFFEEVISION_ENV=pi` en `aarch64` / Raspberry Pi (o `desktop` en `x86_64`), instala PyTorch versión CPU (evitando 2+ GB de CUDA), reutiliza `.venv/` en los siguientes arranques, revisa `/dev/video*` e imprime la URL `http://<ip-de-la-pi>:7860`. Puedes forzar el modo manualmente con `COFFEEVISION_ENV=pi` o `COFFEEVISION_ENV=desktop`.

<details>
<summary>Comandos manuales paso a paso (lo que ejecuta run_deploy.sh por dentro)</summary>

```sh
# Actualiza apt e instala soporte de entornos virtuales (venv) y librerías gráficas de OpenCV
sudo apt update && sudo apt install -y python3-venv libgl1 libglib2.0-0t64

# Crea un entorno virtual aislado de Python en .venv/ (no consume RAM ni CPU extra al ejecutar el modelo)
python3 -m venv .venv

# Activa el entorno virtual para la sesión actual de terminal
. .venv/bin/activate

# Instala primero PyTorch y TorchVision versión CPU para evitar descargar más de 2 GB de librerías NVIDIA CUDA que la Pi no usa
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2

# Instala el resto de dependencias de la demo local (ultralytics, opencv-python, gradio)
python -m pip install -r requirements-demo.txt
```

</details>

## Paso 4. Ejecutar la detección de objetos (dentro de la Pi)

### Opción A: Página web por Wi-Fi usando la cámara USB conectada a la Raspberry Pi

Conecta la cámara USB a la Raspberry Pi 4 e inicia el servidor web:

```sh
# Verifica que la Raspberry Pi detectó la cámara USB (normalmente /dev/video0 -> --camera 0)
ls /dev/video*

# Inicia el servidor web local de Gradio en el puerto 7860 abierto a la red Wi-Fi usando la cámara USB de la Pi
python coffeevision.py demo --model runs/yolo11n-baseline/weights/best.pt --server-name 0.0.0.0 --server-port 7860 --camera 0
```

- Desde **otro PC conectado al mismo Wi-Fi**, abre **`http://<ip-de-la-pi>:7860`** en el navegador (con la IP que mostró `hostname -I`).
- Haz clic en **"Capture from Pi USB Camera"** para tomar la foto directamente con la cámara USB conectada a la Raspberry Pi y ver la imagen detectada y el JSON (sin necesitar túnel SSH). También puedes subir una foto con **"Analyze Photo"**.

### Opción B: Captura directa desde cámara USB (CLI)

Conecta una cámara USB (`/dev/video0`) a la Raspberry Pi 4 y ejecuta:

```sh
# Toma una foto desde la cámara índice 0 (/dev/video0), la guarda en captures/latest.jpg e imprime el JSON de detecciones
python coffeevision.py capture --model runs/yolo11n-baseline/weights/best.pt --camera 0 --out captures/latest.jpg
```

## Paso 5. Medir tiempo de procesamiento en Raspberry Pi 4

Para una demo interactiva foto a foto en campo, el objetivo recomendado en la Raspberry Pi 4 física es mantener la latencia por debajo de **1–2 segundos por imagen** (comparando `.pt` vs ExecuTorch `.pte`):

```sh
# Fija la ejecución a un solo núcleo de CPU (núcleo 2) con 1 hilo en PyTorch/OpenCV para medir mediana y p95 reproducibles
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 \
  python coffeevision.py benchmark --model runs/yolo11n-baseline/weights/best.pt captures/latest.jpg
```

## Paso 6. Comparación de variantes del modelo (contenedor ARM64)

Tamaño en disco y detecciones de muestra (`minador.png`, `conf >= 0.25`) observadas en los tres formatos probados:

| Formato | Tamaño en disco | Detecciones en `minador.png` | Mayor confianza |
|---|---|---|---|
| PyTorch FP32 (`.pt`) | 5.3 MB | 23 | 0.892 |
| ExecuTorch FP32 (`.pte`) | 10.1 MB | 23 | 0.892 |
| ExecuTorch INT8 (`.pte`, 1,618 imgs `train`) | 4.1 MB | 21 | 0.893 |

![Comparación de variantes del modelo YOLO11n](imagenes/model_comparison.png)
