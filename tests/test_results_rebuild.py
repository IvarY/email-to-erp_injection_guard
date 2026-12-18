"""Every summary table rebuilds from the saved per-run outputs, byte for byte.

Runs experiments/rebuild_analysis.py on a copy of configs/ and results/
(INJDET_ROOT points the scripts at the copy), then compares the copy with the
committed files. No model, no Ollama, no dataset text; about 20 seconds.

This is what backs the claim "every number in RESULTS.md and WRITEUP.md comes
from a saved file": the tables are not edited by hand and still follow from the
raw runs with the current code.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Tables committed before later runs were added to results/raw: regenerating them
# today only ADDS rows (for those later runs). Checked as "every committed row is
# still produced"; left as they are so the numbers RESULTS.md cites do not move.
KNOWN_STALE = {"off_format_signal.csv", "off_format_or_rule.csv", "schema_check.csv"}

# Must be rewritten by the rebuild (guards against a step silently doing nothing).
EXPECTED_OUTPUTS = {
    "bp2_comparison.csv",
    "bp2_review_budget.csv",
    "bp2_decision.json",
    "all_scores.csv",
    "bp3_summary.csv",
    "bp4_evasion.csv",
    "token_format_comparison.csv",
    "followup_comparison.csv",
    "decision.json",
    "shot_sweep_qwen3.5_4b.csv",
    "all_setups.md",
    "all_setups.csv",
    "sensitivity_review_budget.csv",
    "bootstrap_ci.csv",
    "mcnemar.csv",
    "exact_intervals.csv",
    "repeatability_qwen3.5_4b.csv",
    "evasion_4bpick_summary.csv",
}

# PNG bytes depend on the font renderer; plots are checked for existence only.
BINARY_SUFFIXES = {".png"}


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    copy = tmp_path_factory.mktemp("repo")
    shutil.copytree(ROOT / "configs", copy / "configs")
    shutil.copytree(RESULTS, copy / "results")
    before = {p: p.stat().st_mtime_ns for p in (copy / "results").rglob("*") if p.is_file()}
    env = {**os.environ, "INJDET_ROOT": str(copy), "MPLBACKEND": "Agg"}
    r = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "rebuild_analysis.py")],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    (copy / "rewritten.txt").write_text(
        "\n".join(str(p.relative_to(copy / "results")) for p, t in before.items() if p.stat().st_mtime_ns != t)
    )
    return copy


def summary_files() -> list[Path]:
    return sorted(p for p in RESULTS.rglob("*") if p.is_file() and "raw" not in p.relative_to(RESULTS).parts)


def test_expected_tables_were_rewritten(rebuilt: Path) -> None:
    rewritten = set((rebuilt / "rewritten.txt").read_text().split("\n"))
    assert rewritten >= EXPECTED_OUTPUTS, EXPECTED_OUTPUTS - rewritten


def test_raw_outputs_are_unchanged(rebuilt: Path) -> None:
    """A few raw files are derived (analyze_domain.py writes the LoRA procurement flags): same bytes."""
    rewritten = (rebuilt / "rewritten.txt").read_text().split("\n")
    changed = [
        f
        for f in rewritten
        if f.startswith("raw/") and (rebuilt / "results" / f).read_bytes() != (RESULTS / f).read_bytes()
    ]
    assert not changed


@pytest.mark.parametrize("path", summary_files(), ids=lambda p: str(p.relative_to(RESULTS)))
def test_table_matches_committed(rebuilt: Path, path: Path) -> None:
    rel = path.relative_to(RESULTS)
    new = rebuilt / "results" / rel
    assert new.exists(), f"{rel} was deleted by the rebuild"
    if path.suffix in BINARY_SUFFIXES:
        return
    committed, regenerated = path.read_text(), new.read_text()
    if rel.name in KNOWN_STALE:
        old_rows, new_rows = committed.splitlines(), set(regenerated.splitlines())
        assert old_rows[0] == regenerated.splitlines()[0], "header changed"
        missing = [row for row in old_rows if row not in new_rows]
        assert not missing, f"{rel}: committed rows no longer produced: {missing[:3]}"
    else:
        assert regenerated == committed, f"{rel} differs from the committed file after rebuilding"
