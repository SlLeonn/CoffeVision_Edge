FROM python:3.12-slim-bookworm

ARG REQ_FILE=requirements-demo.txt

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-demo.txt requirements-executorch.txt ./
RUN pip install --no-cache-dir --default-timeout=300 --progress-bar off \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2
RUN pip install --no-cache-dir --default-timeout=300 --progress-bar off -r "${REQ_FILE}"

COPY coffeevision.py experiment.example.toml ./
COPY runs/yolo11n-baseline/weights/best.pt runs/yolo11n-baseline/weights/best.pt

EXPOSE 7860

CMD ["python", "coffeevision.py", "demo", "--model", "runs/yolo11n-baseline/weights/best.pt", "--server-name", "0.0.0.0", "--server-port", "7860"]
