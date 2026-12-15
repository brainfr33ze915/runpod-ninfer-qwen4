FROM ghcr.io/iamwavecut/ninfer-all:cuda12.9@sha256:8a586ba1ac26132bdcb064c728ac40e7d3c9d3339cfe57f33cbfd95bad5d2e5c

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/opt/venv/bin:${PATH}"
ENV MODEL_REPO=SPK1337/Qwen4-35B-A3B-Uncensored-MTP-DFlash2-Vision-NInfer-v3 \
    MODEL_FILE=Qwen4-Heretic-UD-IQ3_S-Vision-MTP-DFlash2-Q8_0.ninfer \
    NGRAM_FILE=Qwen4-Engram-IQ4_NL.ninfer
ENV HF_HOME=/tmp/ninfer-hf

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
