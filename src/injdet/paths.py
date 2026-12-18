"""Where the repository's folders are.

The package is installed in editable mode (`uv sync`), so the repository root
is two levels above this file. INJDET_ROOT overrides it; the results-rebuild
test uses that to run the analysis scripts on a copy of `results/`.
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("INJDET_ROOT") or Path(__file__).resolve().parents[2])
CONFIGS = ROOT / "configs"
CONFIG_PATH = CONFIGS / "runtime.yaml"
PROMPTS = CONFIGS / "prompts"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"
DECISION_PATH = RESULTS / "decision.json"
