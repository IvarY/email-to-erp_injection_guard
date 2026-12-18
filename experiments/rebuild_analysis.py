"""Rebuild every summary table and plot from the saved per-run outputs (no model calls).

Runs the analysis scripts in dependency order (analyze.py writes the thresholds
that later steps read, analyze_followup.py writes results/decision.json, ...).
Takes seconds. Used by `make reproduce-analysis` and by tests/test_results_rebuild.py,
which runs it on a copy of results/ and checks the tables come out byte for byte the same.

Usage: uv run python experiments/rebuild_analysis.py
       (INJDET_ROOT=/some/copy to work on a copy of the repository's configs/ and results/)
"""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (script, arguments) in the order they must run.
# Not here: metrics.py (Breakpoint 1 snapshot, made before results/raw held the later
# models' runs) and the scripts that need the dataset text, a model or Ollama.
STEPS: list[tuple[str, ...]] = [
    ("analyze.py",),
    ("determinism.py", "zero_shot_test", "qwen2.5_1.5b-instruct-q4_K_M"),
    ("determinism.py", "zero_shot_test", "qwen2.5_3b-instruct-q4_K_M"),
    ("schema_check.py",),
    ("analyze_domain.py",),
    ("analyze_evasion.py",),
    ("analyze_token_format.py",),
    ("analyze_followup.py",),
    ("analyze_off_format.py",),
    ("analyze_shots.py",),
    ("analyze_draws.py",),
    ("analyze_evasion_4bpick.py",),
    ("make_master_table.py",),
    ("plot_sensitivity.py",),
    ("mcnemar.py",),
    ("repeatability.py",),
    ("pipeline_domain.py",),
]


def main() -> int:
    for step in STEPS:
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, *step], cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"
        print(f"{' '.join(step):60s} {status} {time.perf_counter() - t0:5.1f} s", flush=True)
        if r.returncode:
            print(r.stderr, file=sys.stderr)
            return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
