FROM ghcr.io/spk-c/ninfer-all-rtx4090:v0.1.21-cuda12.9

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /app

RUN test -x /opt/ninfer/multi/ninfer-serve

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir runpod huggingface_hub httpx \
    && rm -rf /var/lib/apt/lists/*

COPY handler.py /app/handler.py

# Override the NInfer image entrypoint so Runpod starts the worker process.
ENTRYPOINT []
CMD ["python3", "-u", "/app/handler.py"]
