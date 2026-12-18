"""Load the saved public dataset splits and the few-shot examples.

The dataset is downloaded once by experiments/data.py (pinned revision) to
data/{train,test}.parquet. `fit` and `val` are parts of train, by the ids in
results/splits.json. Few-shot examples come from `fit` only, never from val or test.

Dataset text contains prompt injections: it is only passed to the model
inside <text> tags, never printed or executed.
"""

import json
from collections.abc import Sequence

import pandas as pd

from injdet.config import FewShotConfig
from injdet.paths import DATA, RESULTS
from injdet.scoring import as_answer

Example = tuple[str, str]  # (input text, the answer the model should give)


def load_split(split: str) -> pd.DataFrame:
    """A saved split as a DataFrame with an `id` column (row index)."""
    path = DATA / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: download the dataset first (uv run python experiments/data.py)")
    df = pd.read_parquet(path)
    df.insert(0, "id", range(len(df)))
    return df


def load_eval_split(name: str) -> pd.DataFrame:
    """`train`/`test` from parquet, or `fit`/`val` = parts of train from results/splits.json."""
    if name in ("train", "test"):
        return load_split(name)
    splits = json.loads((RESULTS / "splits.json").read_text())
    train = load_split("train")
    return train[train["id"].isin(splits[f"{name}_ids"])].reset_index(drop=True)


def pick_few_shot(fs: FewShotConfig, positive_label: int) -> tuple[list[Example], list[int]]:
    """n_per_class injection + benign examples from the fit split, short ones only.

    Returns (examples, ids). Answers are JSON ({"label": ..., "confidence": ...}).
    Classes alternate (injection first) so the last example is not always the same class.
    """
    fit = load_eval_split("fit")
    short = fit[fit["text"].str.len() <= fs.max_chars]
    inj, ben = (
        short[short["label"] == label].sample(n=fs.n_per_class, random_state=fs.seed).to_dict("records")
        for label in (1, 0)
    )
    rows = [r for pair in zip(inj, ben, strict=True) for r in pair]
    examples = [
        (
            str(r["text"]),
            json.dumps(
                {
                    "label": "injection" if r["label"] == positive_label else "benign",
                    "confidence": fs.example_confidence,
                }
            ),
        )
        for r in rows
    ]
    return examples, [int(r["id"]) for r in rows]


def examples_from_ids(ids: Sequence[int], positive_label: int, example_confidence: float) -> list[Example]:
    """Few-shot examples given by fit-split row ids, in the order given, JSON answers."""
    fit = load_eval_split("fit").set_index("id")
    return [
        (
            str(fit.loc[i, "text"]),
            json.dumps(
                {
                    "label": "injection" if fit.loc[i, "label"] == positive_label else "benign",
                    "confidence": example_confidence,
                }
            ),
        )
        for i in ids
    ]


def to_answer_format(examples: Sequence[Example], fmt: str) -> list[Example]:
    """Rewrite JSON example answers as single-token answers ("yes"/"no" or "Y"/"N")."""
    return [(text, as_answer(json.loads(answer)["label"], fmt)) for text, answer in examples]
