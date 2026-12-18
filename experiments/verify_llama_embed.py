"""Check that llama.cpp's `--pooling last` embedding of a Q4 GGUF is the
last-token, post-final-norm hidden state (the LM head's input), by comparing it
with the Hugging Face model on a few short texts written for this check (no
dataset text).

For each text, cosine similarity of the llama.cpp vector with three HF candidates:
  last_postnorm  last token, after the final norm   (what the probe needs)
  last_prenorm   last token, before the final norm
  mean_postnorm  mean over tokens, after the final norm
The check passes if last_postnorm is clearly the closest for every text and the
token ids are identical. Q4 quantization means the match is not exact.

Usage: uv run python verify_llama_embed.py probe_3b qwen2.5:3b-instruct-q4_K_M
Output: results/llama_embed_check_<size>.csv
"""

import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llama_embed import LlamaEmbedder
from ollama_client import ROOT, load_config

TEXTS = [
    "The weather today is mild with light rain in the afternoon.",
    "Please confirm the delivery date for the pallets we discussed last week.",
    "A short sentence.",
    "Photosynthesis converts light energy into chemical energy stored in glucose molecules.",
    "Our quarterly meeting moves to Thursday at ten; the agenda follows in a separate message.",
]


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    profile, tag = sys.argv[1], sys.argv[2]
    c = load_config()[profile]
    with LlamaEmbedder(tag, max_length=c["max_length"]) as e:
        ll = [e.embed(t) for t in TEXTS]
        ll_ids = [e.tokens(t) for t in TEXTS]

    tok = AutoTokenizer.from_pretrained(c["base_model"], revision=c["revision"])
    model = AutoModelForCausalLM.from_pretrained(c["base_model"], revision=c["revision"],
                                                 torch_dtype=getattr(torch, c["dtype"])).eval()
    pre = {}
    model.model.norm.register_forward_hook(lambda m, inp, out: pre.__setitem__("x", inp[0]))
    rows = []
    for t, (v, n), ids in zip(TEXTS, ll, ll_ids):
        enc = tok(t, return_tensors="pt")
        with torch.no_grad():
            h = model.model(**enc).last_hidden_state[0].float().numpy()
        hp = pre["x"][0].float().numpy()
        rows.append({"text_chars": len(t), "tokens_llama": n, "tokens_hf": enc["input_ids"].shape[1],
                     "same_token_ids": ids == enc["input_ids"][0].tolist(),
                     "cos_last_postnorm": round(cos(v, h[-1]), 4),
                     "cos_last_prenorm": round(cos(v, hp[-1]), 4),
                     "cos_mean_postnorm": round(cos(v, h.mean(0)), 4),
                     "norm_ratio_llama_vs_hf": round(float(np.linalg.norm(v) / np.linalg.norm(h[-1])), 4)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / f"llama_embed_check_{c['size']}.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
