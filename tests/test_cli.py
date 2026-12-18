import json

import pytest

from injdet.cli import build_parser, decision_report, main


def test_report_rebuilds_the_saved_decision() -> None:
    """Threshold and headline numbers of the current decision, recomputed from results/raw."""
    r = decision_report()
    assert r["threshold_matches"]
    assert r["test"]["recall"] == 0.917 and r["test"]["fpr"] == 0.054  # WRITEUP.md results table
    assert (r["domain"]["tp"], r["domain"]["fn"], r["domain"]["fp"]) == (24, 0, 2)


def test_report_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["report"]) == 0
    assert json.loads(capsys.readouterr().out)["threshold_matches"] is True


def test_classify_needs_text_or_file() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["classify"])


def test_errors_become_one_line_and_exit_code_2(tmp_path: pytest.TempPathFactory) -> None:
    assert main(["--config", "/nonexistent/runtime.yaml", "report"]) == 2
