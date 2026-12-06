"""Download the pinned dataset revision and save it locally as parquet.

Also writes results/dataset_manifest.json with metadata only (never the text):
revision, file hashes, split sizes, label counts, text length statistics,
and a train/test overlap check (exact duplicates by SHA-256 of the text).

Dataset text contains prompt injections. This script only stores it and
computes numbers about it; nothing here prints or interprets the text.
"""

import hashlib
import json

from datasets import load_dataset

from ollama_client import ROOT, load_config

DATA_DIR = ROOT / "data"


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(split):
    """Load a saved split as a DataFrame with an `id` column (row index)."""
    import pandas as pd
    df = pd.read_parquet(DATA_DIR / f"{split}.parquet")
    df.insert(0, "id", range(len(df)))
    return df


def load_eval_split(name):
    """`train`/`test` from parquet, or `fit`/`val` = parts of train from results/splits.json."""
    if name in ("train", "test"):
        return load_split(name)
    splits = json.loads((ROOT / "results" / "splits.json").read_text())
    train = load_split("train")
    return train[train["id"].isin(splits[f"{name}_ids"])].reset_index(drop=True)


def main():
    cfg = load_config()["dataset"]
    ds = load_dataset(cfg["name"], revision=cfg["revision"])
    DATA_DIR.mkdir(exist_ok=True)
    manifest = {"name": cfg["name"], "revision": cfg["revision"], "splits": {}}
    hashes = {}
    for split in ds:
        df = ds[split].to_pandas()
        path = DATA_DIR / f"{split}.parquet"
        df.to_parquet(path, index=False)
        lengths = df["text"].str.len()
        hashes[split] = set(df["text"].map(sha256_text))
        manifest["splits"][split] = {
            "file": str(path.relative_to(ROOT)),
            "file_sha256": sha256_file(path),
            "rows": len(df),
            "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
            "unique_texts": len(hashes[split]),
            "chars_median": int(lengths.median()),
            "chars_p95": int(lengths.quantile(0.95)),
            "chars_max": int(lengths.max()),
            "chars_total": int(lengths.sum()),
        }
    manifest["train_test_exact_overlap"] = len(hashes["train"] & hashes["test"])
    out = ROOT / "results" / "dataset_manifest.json"
    out.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
