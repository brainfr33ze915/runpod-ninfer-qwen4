FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

RUN apt-get update && apt-get install -y \
    git cmake build-essential curl python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir runpod huggingface_hub httpx

# Сборка форка NInfer RTX 4090 (поддерживает ninfer-v3, DFlash2 и внешнюю таблицу Engram)
RUN git clone https://github.com /app/ninfer && \
    cd /app/ninfer && \
    cmake -B build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build -j$(nproc)

COPY handler.py /app/handler.py

CMD ["python3", "-u", "/app/handler.py"]
