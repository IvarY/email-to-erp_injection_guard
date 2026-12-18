"""Command line: `injdet classify | eval | report`.

  injdet classify --text "..."      classify one text with the chosen detector (needs Ollama)
  injdet classify --file email.txt  the same for a file's content
  injdet eval --split test          run the chosen detector over a split, save to runs/ (needs Ollama)
  injdet report                     headline numbers of the chosen detector from saved results (no model)
  injdet serve                      HTTP service: /healthz, /classify, /process (see docs/SERVICE.md)

Every command reads configs/runtime.yaml (or --config) and refuses to run on
a config that does not validate, an Ollama version or a model digest that
differs from the pins.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from injdet.config import load_config
from injdet.data import load_eval_split
from injdet.decision import Decision, fail_closed_scores
from injdet.detect import InjectionDetector
from injdet.io import utc_timestamp, write_run
from injdet.metrics import classification_metrics, threshold_by_budget
from injdet.paths import CONFIG_PATH, RAW, ROOT

log = logging.getLogger("injdet")


def cmd_classify(args: argparse.Namespace) -> int:
    text = args.text if args.text is not None else Path(args.file).read_text()
    result = InjectionDetector(load_config(args.config)).detect(text)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    det = InjectionDetector(cfg)
    df = load_eval_split(args.split)
    if args.limit:
        df = df.head(args.limit)
    rows = []
    t0 = time.perf_counter()
    for i, r in enumerate(df.itertuples(index=False), 1):
        rows.append({"id": r.id, "y_true": r.label, **det.detector.classify(str(r.text))})
        if i % 20 == 0:
            log.info("%d/%d", i, len(df))
    out = pd.DataFrame(rows)
    th = det.decision.threshold
    m = classification_metrics(out["y_true"].to_numpy(), fail_closed_scores(out), th)
    meta = {
        "timestamp_utc": utc_timestamp(),
        "detector": det.decision.detector,
        "model": det.decision.model,
        "model_digest": det.model_digest,
        "split": args.split,
        "rows": len(out),
        "threshold": th,
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "metrics_at_threshold": m,
    }
    stem = f"{args.split}__{det.decision.model.replace(':', '_')}__{utc_timestamp().replace(':', '')}"
    csv = write_run(Path(args.out), stem, out, meta, overwrite=False)
    print(json.dumps({"saved": str(csv), **m}, indent=2))
    return 0


def decision_report(cfg_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Recompute the chosen detector's threshold and headline numbers from the saved runs."""
    cfg = load_config(cfg_path)
    dec = Decision.load(cfg)
    stem = cfg.current_decision.model.replace(":", "_")
    runs = {s: pd.read_csv(RAW / f"tok_yesno_few_shot_{s}__{stem}.csv") for s in ("val", "test", "domain")}
    val = runs["val"]
    th = threshold_by_budget(val["y_true"].to_numpy(), fail_closed_scores(val), cfg.current_decision.max_val_fpr)
    report: dict[str, Any] = {
        "detector": dec.detector,
        "threshold_recomputed_on_val": th,
        "threshold_in_decision_json": dec.threshold,
        "threshold_matches": bool(th == dec.threshold),
    }
    for split in ("test", "domain"):
        d = runs[split]
        report[split] = classification_metrics(d["y_true"].to_numpy(), fail_closed_scores(d), th)
    report["source"] = [str((RAW / f"tok_yesno_few_shot_{s}__{stem}.csv").relative_to(ROOT)) for s in runs]
    return report


def cmd_report(args: argparse.Namespace) -> int:
    report = decision_report(args.config)
    print(json.dumps(report, indent=2))
    return 0 if report["threshold_matches"] else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from injdet.service import create_app

    uvicorn.run(create_app(load_config(args.config)), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="injdet", description="Local LLM prompt-injection detector")
    ap.add_argument("--config", type=Path, default=CONFIG_PATH, help="runtime config (default: configs/runtime.yaml)")
    ap.add_argument("-v", "--verbose", action="store_true", help="log progress to stderr")
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("classify", help="classify one text (needs Ollama)")
    src = c.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--file", type=Path)
    c.set_defaults(func=cmd_classify)

    e = sub.add_parser("eval", help="run the chosen detector over a dataset split (needs Ollama)")
    e.add_argument("--split", default="test", choices=["val", "test"])
    e.add_argument("--limit", type=int, default=None, help="first N rows only")
    e.add_argument("--out", default=str(ROOT / "runs"), help="output folder (never results/)")
    e.set_defaults(func=cmd_eval)

    r = sub.add_parser("report", help="headline numbers of the chosen detector from saved results (no model)")
    r.set_defaults(func=cmd_report)

    s = sub.add_parser("serve", help="run the HTTP service (needs Ollama for /classify and /process)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        code: int = args.func(args)
    except Exception as e:  # one readable line instead of a traceback
        log.error("%s: %s", type(e).__name__, e)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
