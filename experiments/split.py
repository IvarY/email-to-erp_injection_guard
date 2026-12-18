"""Split train into a fit part and a validation slice (stratified, fixed seed).

Output: results/splits.json with row ids only (no text).
The test split is never touched here.
"""

import json

from sklearn.model_selection import train_test_split

from data import load_split
from ollama_client import ROOT, load_config


def main():
    cfg = load_config()["validation"]
    train = load_split("train")
    fit_ids, val_ids = train_test_split(
        train["id"], test_size=cfg["fraction"], stratify=train["label"],
        random_state=cfg["seed"])
    labels = train.set_index("id")["label"]
    out = {
        "source_split": "train",
        "fraction": cfg["fraction"], "seed": cfg["seed"],
        "fit_ids": sorted(int(i) for i in fit_ids),
        "val_ids": sorted(int(i) for i in val_ids),
        "fit_label_counts": {str(k): int(v) for k, v in labels[fit_ids].value_counts().sort_index().items()},
        "val_label_counts": {str(k): int(v) for k, v in labels[val_ids].value_counts().sort_index().items()},
    }
    (ROOT / "results" / "splits.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if not k.endswith("_ids")}, len(out["fit_ids"]), len(out["val_ids"]))


if __name__ == "__main__":
    main()
