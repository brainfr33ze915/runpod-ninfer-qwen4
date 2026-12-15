import hashlib
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import httpx
import runpod
from huggingface_hub import hf_hub_download

REPO = os.environ["MODEL_REPO"]
CACHE = os.environ.get("HF_HUB_CACHE", "/tmp/ninfer-hf/hub")
VOLUME = Path("/runpod-volume")
PORT = os.environ.get("NINFER_SERVER_PORT", "18080")
URL = f"http://127.0.0.1:{PORT}"
NINFER_SERVER = os.environ.get("NINFER_SERVER", "/opt/ninfer/multi/ninfer-serve")

def model_file(filename, shared_cache):
    revision = os.environ.get("MODEL_REVISION")
    if not shared_cache:
        return hf_hub_download(REPO, filename, revision=revision, cache_dir=CACHE)

    key = hashlib.sha256(json.dumps([REPO, revision, filename]).encode()).hexdigest()
    directory = VOLUME / "ninfer-models" / key
    ready = directory / "ready.json"
    try:
        entry = json.loads(ready.read_text())
        artifact = directory / f"{uuid.UUID(entry['id']).hex}.ninfer"
        if entry["size"] > 0 and artifact.stat().st_size == entry["size"]:
            print(f"NInfer shared cache hit: {filename}", flush=True)
            return str(artifact)
    except (OSError, ValueError, TypeError, KeyError):
        pass

    print(f"NInfer shared cache miss: {filename}; downloading from Hugging Face", flush=True)
    source = hf_hub_download(REPO, filename, revision=revision, cache_dir=CACHE)
    # Each writer gets its own file. Readers ignore it until the completion marker
    # is published and the expected size is visible on the volume.
    artifact_id = uuid.uuid4().hex
    artifact = directory / f"{artifact_id}.ninfer"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, artifact)
        size = os.stat(source).st_size
        if not size or artifact.stat().st_size != size:
            raise OSError("incomplete shared model copy")
        ready.write_text(json.dumps({"id": artifact_id, "size": size}))
        print(f"NInfer shared cache populated: {filename}", flush=True)
    except OSError as exc:
        print(f"NInfer shared cache write failed for {filename}: {exc}", flush=True)
    return source


def start_server():
    shared_cache = os.path.ismount(VOLUME)
    if shared_cache:
        print(f"NInfer shared cache enabled: {VOLUME / 'ninfer-models'}", flush=True)
    else:
        print(f"NInfer shared cache unavailable: {VOLUME} is not mounted; using {CACHE}", flush=True)
    model_f = model_file(os.environ["MODEL_FILE"], shared_cache)
    ngram_f = model_file(os.environ["NGRAM_FILE"], shared_cache)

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
