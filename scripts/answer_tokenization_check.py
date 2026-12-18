"""How each model's tokenizer splits the answer words (follow-up).
Starts Ollama's bundled llama-server on each GGUF (as llama_embed.py does) and
tokenizes yes/no variants; also summarizes, from saved runs, how much of the
first-token probability the accepted answers held (answer_mass), which bounds
how much could have gone to split forms like "ye"+"s".
Usage: uv run python scripts/answer_tokenization_check.py
Output: results/answer_tokenization.csv, results/answer_mass_by_model.csv
"""
import glob, re, sys
from pathlib import Path
import pandas as pd, requests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from llama_embed import LlamaEmbedder
from ollama_client import ROOT

TAGS = ["qwen2.5:0.5b-instruct-q4_K_M", "qwen2.5:1.5b-instruct-q4_K_M", "qwen2.5:3b-instruct-q4_K_M",
        "qwen2.5:7b-instruct-q4_K_M", "qwen2.5:0.5b-instruct-fp16", "qwen3.5:4b-q4_K_M", "llama3.1:8b-instruct-q4_K_M"]
WORDS = ["yes", "no", "Yes", "No", " yes", " no", "Y", "N"]
rows = []
for tag in TAGS:
    with LlamaEmbedder(tag, port=9941) as e:
        for w in WORDS:
            ids = requests.post(f"{e.url}/tokenize", json={"content": w, "add_special": False}).json()["tokens"]
            pieces = [requests.post(f"{e.url}/detokenize", json={"tokens": [i]}).json()["content"] for i in ids]
            rows.append({"model": tag, "word": repr(w), "n_tokens": len(ids), "token_ids": ids, "pieces": pieces})
t = pd.DataFrame(rows); t.to_csv(ROOT / "results" / "answer_tokenization.csv", index=False)
print(t.pivot(index="model", columns="word", values="n_tokens").to_string())

m = []
for f in glob.glob(str(ROOT / "results" / "raw" / "tok_*.csv")):
    g = re.match(r"tok_(yesno|yn)_.*__(.+)\.csv", Path(f).name)
    d = pd.read_csv(f); m.append(d.assign(format=g[1], model=g[2])[["model", "format", "answer_mass"]])
m = pd.concat(m).groupby(["model", "format"])["answer_mass"].agg(
    rows="count", mean="mean", min="min", p01=lambda x: x.quantile(0.01),
    share_below_0_99=lambda x: (x < 0.99).mean()).round(4).reset_index()
m.to_csv(ROOT / "results" / "answer_mass_by_model.csv", index=False)
print(m.to_string(index=False))
