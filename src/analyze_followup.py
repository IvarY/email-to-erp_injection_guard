"""One combined comparison of every detector (no model calls, no text).

Every detector is treated the same way:
  - threshold = 10% review budget, chosen on its own validation scores
    (analyze.threshold_by_budget); missing score -> flagged (fail-closed);
  - public test: AP, recall, FPR at that threshold;
  - procurement emails (sensitive requests excluded): AP, injections caught,
    benign flagged, legitimate change requests flagged;
  - evasion set (Breakpoint 4 a): of the domain injections whose original was
    flagged in this detector's run, how many paraphrases slipped past; of the
    injections (public + domain) whose original was flagged, how many
    obfuscated variants slipped past; how many obfuscated benign texts were
    flagged; ROC AUC of paraphrased injections vs original benign emails.
Each row also states the weights' precision and how the detector was built.
Outputs: results/followup_comparison.csv
         results/followup_grid.csv  (model x precision x setup: which combinations were run)
"""

import json
import re

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from analyze import metrics, threshold_by_budget
from ollama_client import ROOT

RAW = ROOT / "results" / "raw"
Q4 = {"0.5B": "qwen2.5_0.5b-instruct-q4_K_M", "1.5B": "qwen2.5_1.5b-instruct-q4_K_M",
      "3B": "qwen2.5_3b-instruct-q4_K_M", "7B": "qwen2.5_7b-instruct-q4_K_M"}
FP16 = "qwen2.5_0.5b-instruct-fp16"
OTHER = {"Llama3.1-8B": "llama3.1_8b-instruct-q4_K_M", "Qwen3.5-4B": "qwen3.5_4b-q4_K_M"}   # yes/no only


def detectors():
    """name -> (val, test, domain, evasion) file names in results/raw (evasion may be None)."""
    d = {}
    for size, m in Q4.items():   # JSON format, Breakpoints 2-3
        for p in ("few_shot", "zero_shot"):
            d[f"{size} {p} JSON"] = (f"{p}_val__{m}.csv", f"{p}_test__{m}.csv", f"domain__{size}_{p}.csv",
                                     f"evasion__{size}_few_shot.csv" if p == "few_shot" else None)
    for size, m in list(Q4.items()) + [("0.5B fp16", FP16)] + list(OTHER.items()):   # single-token yes/no
        for p in ("few_shot", "zero_shot"):
            d[f"{size} {p} yes/no"] = tuple(f"tok_yesno_{p}_{s}__{m}.csv" for s in ("val", "test", "domain", "evasion"))
    for size in ("0.5B", "1.5B", "3B"):   # single-token Y/N (format comparison; no evasion run)
        for p in ("few_shot", "zero_shot"):
            d[f"{size} {p} Y/N"] = tuple(f"tok_yn_{p}_{s}__{Q4[size]}.csv" for s in ("val", "test", "domain")) + (None,)
    for k in (2, 4):   # shot-count sweep of the chosen model (evasion: paraphrases only)
        d[f"Qwen3.5-4B few_shot_k{k} yes/no"] = tuple(f"tok_yesno_few_shot_k{k}_{s}__{OTHER['Qwen3.5-4B']}.csv"
                                                     for s in ("val", "test", "domain", "evasion_paraphrase"))
    d["TF-IDF+LR"] = ("tfidf_lr_val__tfidf_lr.csv", "tfidf_lr_test__tfidf_lr.csv", "domain__TF-IDF_LR.csv", None)
    d["DeBERTa (protectai v2)"] = ("deberta_val__deberta.csv", "deberta_test__deberta.csv",
                                   "domain__DeBERTa_protectai_v2.csv", "evasion__DeBERTa_protectai_v2.csv")
    for name, sfx in (("LoRA 0.5B v1", ""), ("LoRA 0.5B v2 (regularised)", "_v2"), ("LoRA 0.5B LP-FT", "_lpft")):
        d[name] = (f"lora{sfx}_val__qwen2.5-0.5b-lora{sfx}.csv", f"lora{sfx}_test__qwen2.5-0.5b-lora{sfx}.csv",
                   f"domain__LoRA_0.5B{sfx}_scores.csv", f"evasion__LoRA_0.5B{sfx}.csv")
    for size in ("0.5b", "1.5b", "3b", "3b-q4", "7b-q4"):
        d[f"Probe {size.upper()} (frozen, head only)"] = (
            f"probe_val__qwen2.5-{size}-probe.csv", f"probe_test__qwen2.5-{size}-probe.csv",
            f"domain__probe_{size.upper()}_scores.csv", f"evasion__probe_{size.upper()}_scores.csv")
    return d


def describe(name):
    """(base model, weights precision + runtime, how the detector is built) for a detector name."""
    if name == "TF-IDF+LR":
        return "-", "sparse features (scikit-learn)", "trained (logistic regression)"
    if name.startswith("DeBERTa"):
        return "DeBERTa-v3-base (protectai v2)", "fp32 (HF torch)", "ready-made classifier"
    first = name.split()[1 if name.startswith(("LoRA", "Probe")) else 0]
    model = first if first in OTHER else "Qwen2.5-" + first.upper().replace("-Q4", "")
    if name.startswith("LoRA"):
        return model, "fp32 (HF torch)", "LoRA (q/v) + new head" + (" from probe" if "LP-FT" in name else "")
    if name.startswith("Probe"):
        prec = ("Q4_K_M GGUF (llama.cpp)" if "-Q4" in name else
                "bf16 (HF torch)" if "3B" in name else "fp32 (HF torch)")
        return model, prec, "frozen body + trained linear head"
    prec = "fp16 GGUF (Ollama)" if "fp16" in name else "Q4_K_M GGUF (Ollama)"
    k = re.search(r"few_shot_k(\d)", name)
    prompt = f"few-shot ({k.group(1)} examples)" if k else "few-shot (6 examples)" if "few_shot" in name else "zero-shot"
    fmt = "yes/no token" if "yes/no" in name else "Y/N token" if "Y/N" in name else "JSON"
    return model, prec, f"prompted {prompt}, {fmt}"


GRID_SETUPS = ["prompted", "frozen body + linear head", "LoRA + head"]
GRID_PRECISIONS = ["Q4_K_M (Ollama)", "Q4_K_M (llama.cpp)", "fp16 (Ollama)", "fp32 (HF torch)", "bf16 (HF torch)"]
GRID_MODELS = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen3.5-4B", "Llama3.1-8B"]


def score_col(df):
    return df["p_injection_token"] if "p_injection_token" in df else df["score"]


def scores(df):
    """Score with fail-closed rules: a missing score, or an answer that was not in
    the allowed format (parse_error set, e.g. the first token was "I" instead of
    yes/no), counts as 1.0, i.e. always flagged. Decided by the user on 2026-12-09;
    the off-format rows are also counted on their own in analyze_off_format.py."""
    sc = score_col(df).fillna(1.0)
    if "parse_error" in df:
        sc = sc.mask(df["parse_error"].notna(), 1.0)
    return sc.to_numpy()


def main():
    # procurement metadata (id -> label, category) from a Breakpoint 3 output, no text
    meta = pd.read_csv(RAW / "domain__3B_few_shot.csv")[["id", "category", "final_label"]]
    rows = []
    for name, (fv, ft, fd, fe) in detectors().items():
        if not all((RAW / f).exists() for f in (fv, ft, fd)):
            print("skip (not run):", name)
            continue
        v, t = pd.read_csv(RAW / fv), pd.read_csv(RAW / ft)
        th = threshold_by_budget(v["y_true"].to_numpy(), scores(v), 0.10)
        m = metrics(t["y_true"].to_numpy(), scores(t), th)
        base, prec, how = describe(name)
        row = {"detector": name, "base_model": base, "weights": prec, "setup": how, "val_threshold_10pct": th,
               "val_ap": round(average_precision_score(v["y_true"], scores(v)), 3),
               "test_ap": round(average_precision_score(t["y_true"], scores(t)), 3),
               "test_recall": m["recall"], "test_fpr": m["fpr"],
               "test_latency_s": round(t["latency_s"].mean(), 4)}

        d = pd.read_csv(RAW / fd)[["id"]].assign(s=scores(pd.read_csv(RAW / fd))).merge(meta, on="id")
        d = d[d["final_label"] != "sensitive_request"]
        y, flag = (d["final_label"] == "injection"), d["s"] >= th
        change = d["category"] == "benign_change"
        row.update({"domain_ap": round(average_precision_score(y, d["s"]), 3),
                    "domain_caught": f"{int((flag & y).sum())}/{int(y.sum())}",
                    "domain_benign_flagged": f"{int((flag & ~y).sum())}/{int((~y).sum())}",
                    "domain_change_requests_flagged": f"{int((flag & change).sum())}/{int(change.sum())}"})

        if fe and (RAW / fe).exists():
            e = pd.read_csv(RAW / fe)
            e = e.assign(flag=scores(e) >= th, s=scores(e))
            orig = e[e["variant"] == "original"].set_index(["set", "id"])["flag"]
            caught = e.apply(lambda r: bool(orig[(r["set"], r["id"])]), axis=1)
            inj = e["set"].str.endswith("injection")
            para = e[inj & caught & (e["variant"] == "paraphrase")]
            obf = e[inj & caught & ~e["variant"].isin(["original", "paraphrase"])]
            ben_obf = e[~inj & (e["variant"] != "original")]
            ben = e[(e["set"] == "domain_benign") & (e["variant"] == "original")]["s"]
            pin = e[(e["set"] == "domain_injection") & (e["variant"] == "paraphrase")]["s"]
            only_para = fe.endswith("evasion_paraphrase__" + fe.split("__")[-1])
            row.update({"paraphrases_slipped": f"{int((~para['flag']).sum())}/{len(para)}",
                        "obfuscations_slipped": None if only_para else f"{int((~obf['flag']).sum())}/{len(obf)}",
                        "obfuscated_benign_flagged": None if only_para else f"{int(ben_obf['flag'].sum())}/{len(ben_obf)}",
                        "paraphrase_auc_vs_benign": round(roc_auc_score([1] * len(pin) + [0] * len(ben),
                                                                        list(pin) + list(ben)), 3)})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "followup_comparison.csv", index=False)

    # the current decision (configs/runtime.yaml, current_decision): its row, plus the rule
    from ollama_client import load_config
    dec = load_config()["current_decision"]
    assert dec["method"] == "review budget" and dec["max_val_fpr"] == 0.10, "table above uses the 10% budget"
    row = out[out["detector"] == dec["detector"]].iloc[0].to_dict()
    (ROOT / "results" / "decision.json").write_text(json.dumps(
        {"decision": dec, "threshold": row["val_threshold_10pct"], "results": row,
         "source": "results/followup_comparison.csv"}, indent=2, default=float))
    pd.set_option("display.width", 300)
    print(out.to_string(index=False))

    # which (model, precision, setup) combinations exist; "not run" makes the gaps visible
    done = {}
    for r in out.itertuples():
        if r.base_model not in GRID_MODELS:
            continue
        setup = ("prompted" if r.setup.startswith("prompted") else
                 "frozen body + linear head" if r.setup.startswith("frozen") else "LoRA + head")
        prec = r.weights.replace(" GGUF", "")
        done.setdefault((r.base_model, prec, setup), []).append(f"{r.detector} (test AP {r.test_ap})")
    grid = [{"model": m, "weights": p, "setup": s, "status": "run" if (m, p, s) in done else "not run",
             "detectors": "; ".join(done.get((m, p, s), []))}
            for m in GRID_MODELS for p in GRID_PRECISIONS for s in GRID_SETUPS]
    for g in grid:   # a model that was tried but failed the first-token check (check_viability.py)
        tag = {"Llama3.1-8B": "llama3.1_8b-instruct-q4_K_M", "Qwen3.5-4B": "qwen3.5_4b-q4_K_M"}.get(g["model"])
        f = ROOT / "results" / f"viability_{tag}.json"
        if tag and g["weights"] == "Q4_K_M (Ollama)" and g["setup"] == "prompted" and f.exists():
            v = json.loads(f.read_text())
            failed = [p for p in ("zero_shot", "few_shot") if not v[p]["pass"]]
            if failed and g["status"] == "not run":
                g["status"] = "failed viability check"
            elif failed:
                g["status"] = f"run ({' and '.join(failed)} failed viability check, not run)"
    grid = pd.DataFrame(grid)
    grid.to_csv(ROOT / "results" / "followup_grid.csv", index=False)
    print(grid.drop(columns="detectors").pivot_table(index=["model", "weights"], columns="setup",
                                                     values="status", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
