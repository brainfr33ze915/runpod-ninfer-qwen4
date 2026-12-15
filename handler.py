import os
import subprocess
import time
import httpx
import runpod
from huggingface_hub import hf_hub_download

REPO = os.environ["MODEL_REPO"]
CACHE = "/runpod-volume/hf_cache"
PORT = os.environ.get("NINFER_SERVER_PORT", "18080")
URL = f"http://127.0.0.1:{PORT}"
NINFER_SERVER = os.environ.get("NINFER_SERVER", "/opt/ninfer/multi/ninfer-serve")

def start_server():
    os.makedirs(CACHE, exist_ok=True)
    model_f = hf_hub_download(REPO, os.environ["MODEL_FILE"], cache_dir=CACHE)
    ngram_f = hf_hub_download(REPO, os.environ["NGRAM_FILE"], cache_dir=CACHE)

    server = subprocess.Popen([
        NINFER_SERVER,
        model_f,
        "--ngram-table", ngram_f,
        "--model-id", "qwen4-35b-a3b",
        "--host", "127.0.0.1",
        "--port", PORT,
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

    deadline = time.monotonic() + 300
    last_error = "no response"
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"ninfer-serve exited with code {server.returncode}")
        try:
            r = httpx.get(f"{URL}/v1/models", timeout=2.0, trust_env=False)
            if r.status_code == 200:
                return
            last_error = f"HTTP {r.status_code}"
        except httpx.RequestError as exc:
            last_error = str(exc)
        time.sleep(1)
    raise RuntimeError(f"ninfer-serve not ready at {URL} after 300s: {last_error}")

start_server()

async def handler(job):
    inp = job["input"]
    route = inp.get("openai_route", "/v1/chat/completions")
    payload = inp.get("openai_input", inp)

    async with httpx.AsyncClient(timeout=600.0, trust_env=False) as client:
        if payload.get("stream", False):
            async with client.stream("POST", f"{URL}{route}", json=payload) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        yield line + "\n\n"
        else:
            resp = await client.post(f"{URL}{route}", json=payload)
            resp.raise_for_status()
            yield resp.json()

if __name__ == "__main__":
    runpod.serverless.start({
        "handler": handler,
        "return_aggregate_stream": True
    })
