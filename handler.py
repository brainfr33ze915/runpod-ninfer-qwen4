import os
import subprocess
import time
import httpx
import runpod
from huggingface_hub import hf_hub_download

REPO = os.environ["MODEL_REPO"]
CACHE = "/runpod-volume/hf_cache"
URL = "http://127.0.0.1:8080"
NINFER_SERVER = os.environ.get("NINFER_SERVER", "/opt/ninfer/multi/ninfer-serve")

def start_server():
    os.makedirs(CACHE, exist_ok=True)
    model_f = hf_hub_download(REPO, os.environ["MODEL_FILE"], cache_dir=CACHE)
    ngram_f = hf_hub_download(REPO, os.environ["NGRAM_FILE"], cache_dir=CACHE)

    subprocess.Popen([
        NINFER_SERVER,
        model_f,
        "--ngram-table", ngram_f,
        "--model-id", "qwen4-35b-a3b",
        "--host", "127.0.0.1",
        "--port", "8080",
        "--max-context", os.environ.get("MAX_CONTEXT", "204800"),
        "--spec", os.environ.get("SPEC_MODE", "dflash2"),
        "--draft-tokens", os.environ.get("DRAFT_TOKENS", "6"),
        "--draft-min-p", "0.6",
        "--expert-residency", "host",
        "--expert-cache-mib", "12000",
        "--ngram-residency", "ram",
        "--kv-dtype", "int8",
        "--host-cache-mib", "4096"
    ])

    for _ in range(300):
        try:
            r = httpx.get(f"{URL}/v1/models", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            time.sleep(1)
    raise RuntimeError("ninfer-serve failed to start within 300s")

start_server()

async def handler(job):
    inp = job["input"]
    route = inp.get("openai_route", "/v1/chat/completions")
    payload = inp.get("openai_input", inp)

    async with httpx.AsyncClient(timeout=600.0) as client:
        if payload.get("stream", False):
            async with client.stream("POST", f"{URL}{route}", json=payload) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        yield line + "\n\n"
        else:
            resp = await client.post(f"{URL}{route}", json=payload)
            yield resp.json()

if __name__ == "__main__":
    runpod.serverless.start({
        "handler": handler,
        "return_aggregate_stream": True
    })
