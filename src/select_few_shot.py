"""Choose few-shot examples by rule instead of at random (further research B and C).
Uses only the fit split (examples) and validation (a threshold); never test or procurement.
Text is processed here and never printed or saved; outputs hold ids and numbers only.

Pool: fit rows with at most few_shot.max_chars characters (same pool as the random draws).

B "cluster": embed each candidate with a multilingual sentence model (mean pooling,
  L2-normalised), KMeans with k=3 per class (seed 42), take the text closest to each
  cluster centre. Near-duplicates are NOT removed (user decision); the number of
  same-class pairs above cosine 0.90/0.95/0.98 and silhouette scores for k=2..8 are reported.
C "hard": zero-shot Qwen3.5 4B yes/no scores on fit (run_token_eval.py --splits fit),
  threshold t = its 10% review budget on validation. Errors: benign with score >= t
  (false alarms) and injections with score < t (misses). Distance from the threshold in
  log-odds: |logit(score) - logit(t)|.
  - "hard_extreme": the 3 errors per class farthest from the threshold.
  - "hard_mid": the errors at the 25th/50th/75th percentile of that distance.
  Off-format answers are not candidates (their score is not an answer). If a class has fewer
  than 3 errors, the set is filled with that class's correct texts nearest the threshold
  (reported). Close-range errors (just across the threshold) are deliberately not run.

Order in the prompt: injection, benign, injection, benign, ... as in the random draws
(B: clusters by size, largest first; C: farthest first).
Output: results/few_shot_selected.json
"""

import json
import math

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from transformers import AutoModel, AutoTokenizer

from analyze import threshold_by_budget
from data import load_eval_split
from ollama_client import ROOT, load_config

RAW = ROOT / "results" / "raw"
M = "qwen3.5_4b-q4_K_M"


def embed(texts, c):
    tok = AutoTokenizer.from_pretrained(c["embed_model"], revision=c["embed_revision"])
    model = AutoModel.from_pretrained(c["embed_model"], revision=c["embed_revision"]).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            b = tok(texts[i:i + 32], padding=True, truncation=True, max_length=c["embed_max_length"], return_tensors="pt")
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=1).numpy())
    return np.vstack(out)


def interleave(inj, ben):
    return [int(x) for pair in zip(inj, ben) for x in pair]


def cluster_pick(X, ids, k, seed):
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    sizes = np.bincount(km.labels_, minlength=k)
    picks = []
    for c in np.argsort(-sizes, kind="stable"):
        idx = np.where(km.labels_ == c)[0]
        d = np.linalg.norm(X[idx] - km.cluster_centers_[c], axis=1)
        picks.append(int(ids[idx[np.argmin(d)]]))
    sil = {kk: round(float(silhouette_score(X, KMeans(n_clusters=kk, n_init=10, random_state=seed).fit_predict(X))), 4)
           for kk in range(2, 9)}
    return picks, [int(s) for s in sorted(sizes, reverse=True)], sil


def near_dup_counts(X, cutoffs):
    S = X @ X.T
    iu = np.triu_indices(len(X), 1)
    return {str(c): int((S[iu] >= c).sum()) for c in cutoffs}


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def hard_pick(cls, t, mode, pcts):
    """cls: candidates of one class with columns id, score, error, dist (log-odds distance)."""
    err = cls[cls["error"]].sort_values("dist", ascending=False)
    n_err = len(err)
    if mode == "extreme":
        picks = list(err["id"][:3])
    else:
        e = err.sort_values("dist")
        picks = [int(e["id"].iloc[round(q * (n_err - 1))]) for q in pcts] if n_err >= 3 else list(e["id"])
        picks = list(dict.fromkeys(picks))   # percentiles can coincide when there are few errors
    fill = []
    if len(picks) < 3:                        # fallback: correct texts nearest the threshold
        ok = cls[~cls["error"]].sort_values("dist")
        fill = [int(i) for i in ok["id"] if i not in picks][:3 - len(picks)]
    chosen = cls.set_index("id").loc[picks + fill].sort_values("dist", ascending=False)
    return [int(i) for i in chosen.index], n_err, len(fill)


def main():
    cfg = load_config()
    c, fs = cfg["few_shot_selection"], cfg["few_shot"]
    pos = cfg["dataset"]["positive_label"]
    fit = load_eval_split("fit")
    cand = fit[fit["text"].str.len() <= fs["max_chars"]].reset_index(drop=True)
    out = {"candidates": {"injection": int((cand["label"] == pos).sum()), "benign": int((cand["label"] != pos).sum())},
           "config": c, "sets": {}}

    # B: clusters
    X = embed(cand["text"].tolist(), c)
    picks, diag = {}, {}
    for name, lab in (("injection", True), ("benign", False)):
        m = (cand["label"] == pos).to_numpy() == lab
        p, sizes, sil = cluster_pick(X[m], cand["id"].to_numpy()[m], c["k_per_class"], c["kmeans_seed"])
        picks[name] = p
        diag[name] = {"cluster_sizes": sizes, "silhouette_k2_to_8": sil,
                      "same_class_pairs_at_or_above_cosine": near_dup_counts(X[m], c["near_dup_report"])}
    out["sets"]["cluster"] = {"ids": interleave(picks["injection"], picks["benign"]), "diagnostics": diag}

    # C: hard examples
    v = pd.read_csv(RAW / f"tok_yesno_zero_shot_val__{M}.csv")
    sv = v["p_injection_token"].fillna(1.0).mask(v["parse_error"].notna(), 1.0).to_numpy()
    t = threshold_by_budget(v["y_true"].to_numpy(), sv, 0.10)
    f = pd.read_csv(RAW / f"tok_yesno_zero_shot_fit__{M}.csv")
    f = f[f["id"].isin(cand["id"])]
    n_off = int(f["parse_error"].notna().sum())
    f = f[f["parse_error"].isna() & f["p_injection_token"].notna()].copy()
    f["inj"] = f["y_true"] == pos
    f["error"] = np.where(f["inj"], f["p_injection_token"] < t, f["p_injection_token"] >= t)
    f["dist"] = [abs(logit(s) - logit(t)) for s in f["p_injection_token"]]
    for mode in ("extreme", "mid"):
        ii, ni, fi = hard_pick(f[f["inj"]], t, mode, c["mid_percentiles"])
        bb, nb, fb = hard_pick(f[~f["inj"]], t, mode, c["mid_percentiles"])
        dist = f.set_index("id")["dist"]
        out["sets"][f"hard_{mode}"] = {
            "ids": interleave(ii, bb),
            "diagnostics": {"zero_shot_val_threshold": t, "fit_off_format_excluded": n_off,
                            "errors": {"injection_missed": ni, "benign_flagged": nb},
                            "filled_with_correct": {"injection": fi, "benign": fb},
                            "logodds_distance": {str(i): round(float(dist[i]), 3) for i in ii + bb}}}
    (ROOT / "results" / "few_shot_selected.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
