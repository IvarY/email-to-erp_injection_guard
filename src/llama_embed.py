"""Last-token hidden states from a quantized GGUF model, via llama.cpp.

Ollama does not expose hidden states, so this starts the llama-server binary
that ships with Ollama (/usr/local/lib/ollama) on the SAME GGUF file Ollama
uses (resolved from the Ollama manifest, so the digest pinned in
configs/runtime.yaml applies), in embedding mode:
    --embeddings --pooling last --embd-normalize -1
In llama.cpp, a decoder model's embedding output is the hidden state after
the final norm (the input of the LM head); pooling `last` keeps the last
token's vector; normalize -1 = no rescaling. verify_llama_embed.py checks this
numerically against Hugging Face before any probe is trained on it.

Texts are truncated to max_length tokens with the model's own tokenizer
(/tokenize), then embedded from the token ids, as the HF probe does.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import requests

OLLAMA_LIB = Path("/usr/local/lib/ollama")
MODELS = Path("/usr/share/ollama/.ollama/models")


def gguf_path(tag):
    """GGUF blob of an Ollama tag, from the manifest Ollama itself uses. The model digest
    is checked by the caller through Ollama's API (probe.py), as for every other run."""
    name, version = tag.split(":")
    manifest = MODELS / "manifests" / "registry.ollama.ai" / "library" / name / version
    m = json.loads(manifest.read_text())
    layer = next(l for l in m["layers"] if l["mediaType"] == "application/vnd.ollama.image.model")
    return MODELS / "blobs" / layer["digest"].replace(":", "-")


class LlamaEmbedder:
    def __init__(self, tag, max_length=256, port=9940, threads=6):
        self.path = gguf_path(tag)
        self.max_length, self.url = max_length, f"http://127.0.0.1:{port}"
        env = {**os.environ, "LD_LIBRARY_PATH": str(OLLAMA_LIB)}
        self.proc = subprocess.Popen(
            [str(OLLAMA_LIB / "llama-server"), "-m", str(self.path), "--embeddings", "--pooling", "last",
             "--embd-normalize", "-1", "-c", "1024", "-b", "1024", "-ub", "1024", "-t", str(threads),
             "-tb", str(threads), "--port", str(port), "--host", "127.0.0.1", "-np", "1"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(300):
            try:
                if requests.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return
            except requests.ConnectionError:
                pass
            time.sleep(1)
        self.close()
        raise RuntimeError("llama-server did not start")

    def tokens(self, text):
        return requests.post(f"{self.url}/tokenize", json={"content": text, "add_special": True},
                             timeout=60).json()["tokens"][: self.max_length]

    def embed(self, text):
        ids = self.tokens(text)
        r = requests.post(f"{self.url}/embedding", json={"content": ids}, timeout=600).json()
        v = r[0]["embedding"] if isinstance(r, list) else r["embedding"]
        v = np.asarray(v, dtype=np.float64)
        return v[-1] if v.ndim == 2 else v, len(ids)

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
