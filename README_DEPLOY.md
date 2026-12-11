# CoffeeVision Edge — Raspberry Pi 4 Deployment (`deploy`)

This branch adds camera capture and step-by-step instructions to run CoffeeVision Edge bare-metal on the **official Raspberry Pi 4 (64-bit OS, `aarch64`)** using the shared baseline checkpoint (`runs/yolo11n-baseline/weights/best.pt`).

## Step 1. Find the Raspberry Pi 4 and connect via SSH (from your PC)

With the Raspberry Pi 4 connected to your local network (Ethernet or Wi-Fi):

```sh
# Check if the Pi responds by mDNS hostname
ping -c 2 raspberrypi.local

# If .local does not resolve, list devices on your current local network to find its IP
ip neigh

# Connect via SSH forwarding port 7860 for the web UI (enter the Pi password when prompted)
ssh -L 7860:localhost:7860 <user>@<pi-ip>
```

## Step 2. (Optional, inside the Pi) Connect to a 2.4 GHz Wi-Fi / phone hotspot

Once logged in inside the Raspberry Pi 4, if you need to connect it to another 2.4 GHz Wi-Fi network:

```sh
# Scan available Wi-Fi networks
nmcli device wifi rescan && nmcli device wifi list

# Connect to a 2.4 GHz Wi-Fi network (replace WIFI_NAME and WIFI_PASSWORD)
sudo nmcli device wifi connect "WIFI_NAME" password "WIFI_PASSWORD" ifname wlan0

# Print the Raspberry Pi's current IP address
hostname -I
```

## Step 3. Clone the branch and launch with one command (inside the Pi)

```sh
# Clone only the deploy branch of the repository and enter the project folder
git clone -b deploy https://github.com/SlLeonn/CoffeVision_Edge.git
cd CoffeVision_Edge

# Auto-detects the Raspberry Pi (COFFEEVISION_ENV=pi), installs .venv + dependencies on first run, and starts the web UI
bash run_deploy.sh
```

> [!NOTE]
> `run_deploy.sh` automatically sets `COFFEEVISION_ENV=pi` on `aarch64` / Raspberry Pi (or `desktop` on `x86_64`), installs CPU-only PyTorch so it skips 2+ GB of CUDA libraries, reuses `.venv/` on subsequent runs, checks `/dev/video*`, and prints the exact `http://<pi-ip>:7860` URL. You can override the mode with `COFFEEVISION_ENV=pi` or `COFFEEVISION_ENV=desktop`.

<details>
<summary>Manual step-by-step commands (what run_deploy.sh runs internally)</summary>

```sh
# Update apt and install Python venv support plus OpenCV shared libraries
sudo apt update && sudo apt install -y python3-venv libgl1 libglib2.0-0t64

# Create an isolated Python virtual environment in .venv/ (no runtime RAM/CPU overhead)
python3 -m venv .venv

# Activate the virtual environment for the current shell session
. .venv/bin/activate

# Install CPU-only PyTorch and TorchVision first so pip does not download 2+ GB of unused NVIDIA CUDA libraries
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2

# Install the remaining local demo dependencies (ultralytics, opencv-python, gradio)
python -m pip install -r requirements-demo.txt
```

</details>

## Step 4. Run object detection (inside the Pi)

### Option A: Web UI over Wi-Fi using the USB camera plugged into the Raspberry Pi

Plug the USB camera into the Raspberry Pi 4 and start the web server:

```sh
# Verify the USB camera is detected (usually /dev/video0 -> --camera 0)
ls /dev/video*

# Start the local Gradio web server on port 7860 bound to all interfaces (Wi-Fi/LAN) using the Pi's USB camera
python coffeevision.py demo --model runs/yolo11n-baseline/weights/best.pt --server-name 0.0.0.0 --server-port 7860 --camera 0
```

- From **any PC connected to the same Wi-Fi**, open **`http://<pi-ip>:7860`** in your browser (using the IP printed by `hostname -I`).
- Click **"Capture from Pi USB Camera"** to take a photo directly with the USB camera plugged into the Raspberry Pi and view the detected lesions and JSON (no SSH tunnel required). You can also upload a local photo with **"Analyze Photo"**.

### Option B: Direct USB Camera Capture (CLI)

Connect a USB camera (`/dev/video0`) to the Raspberry Pi 4 and run:

```sh
# Grab one frame from camera index 0 (/dev/video0), save it to captures/latest.jpg, and print the detection JSON
python coffeevision.py capture --model runs/yolo11n-baseline/weights/best.pt --camera 0 --out captures/latest.jpg
```

## Step 5. Measure processing time on Raspberry Pi 4

For an interactive single-photo field demo, aim for an on-device inference latency under **1–2 seconds per image** (and compare PyTorch `.pt` vs ExecuTorch `.pte` on the physical Pi 4):

```sh
# Pin execution to a single CPU core (core 2) with 1 PyTorch/OpenCV thread to measure repeatable median and p95 latency
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 \
  python coffeevision.py benchmark --model runs/yolo11n-baseline/weights/best.pt captures/latest.jpg
```

## Step 6. Model Variants Comparison (ARM64 Container)

Observed artifact size and sample detections (`minador.png`, `conf >= 0.25`) across the three tested formats:

| Format | Artifact Size | `minador.png` Detections | Top Confidence |
|---|---|---|---|
| PyTorch FP32 (`.pt`) | 5.3 MB | 23 | 0.892 |
| ExecuTorch FP32 (`.pte`) | 10.1 MB | 23 | 0.892 |
| ExecuTorch INT8 (`.pte`, 1,618 train imgs) | 4.1 MB | 21 | 0.893 |

![YOLO11n Model Variants Comparison](imagenes/model_comparison.png)
