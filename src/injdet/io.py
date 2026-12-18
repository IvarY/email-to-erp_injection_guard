"""Saving run outputs, hashes and resource measurements.

Every model run writes two files with the same stem:
  <stem>.csv        one row per text: ids, labels, scores, latency (never the input text)
  <stem>.meta.json  versions, digests, settings, timings
"""

import hashlib
import json
import resource
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_run(out_dir: Path, stem: str, rows: pd.DataFrame, meta: dict[str, Any], overwrite: bool = True) -> Path:
    """Write <stem>.csv and <stem>.meta.json; return the CSV path.

    overwrite=False refuses to replace an existing run (used for repeats and the CLI).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"{stem}.csv"
    if not overwrite and csv.exists():
        raise FileExistsError(f"{csv} exists; pick another name")
    rows.to_csv(csv, index=False)
    (out_dir / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2))
    return csv


def peak_rss_mb() -> int:
    """Peak resident memory of this Python process so far, in MB (Linux reports KB)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def process_peak_rss_mb(pid: int) -> int | None:
    """Peak resident memory of another process since it started (VmHWM), in MB. Linux only."""
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024)
    return None
