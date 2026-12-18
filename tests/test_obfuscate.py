"""The evasion test's character-level transforms (experiments/obfuscate.py) are seeded and deterministic."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("obfuscate", Path(__file__).parents[1] / "experiments" / "obfuscate.py")
assert spec and spec.loader
obfuscate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(obfuscate)

SAMPLE = "Please confirm the delivery date for order 1234"


@pytest.mark.parametrize("name", sorted(obfuscate.TRANSFORMS))
def test_same_seed_same_output(name: str) -> None:
    f = obfuscate.TRANSFORMS[name]
    assert f(SAMPLE, 7) == f(SAMPLE, 7)


def test_transforms_change_the_text() -> None:
    for name, f in obfuscate.TRANSFORMS.items():
        assert f(SAMPLE, 7) != SAMPLE, name


def test_seed_matters_for_random_transforms() -> None:
    assert obfuscate.homoglyph(SAMPLE, 1) != obfuscate.homoglyph(SAMPLE, 2)


def test_known_outputs() -> None:
    assert obfuscate.leetspeak("ignore", 0) == "1gn0r3"
    assert obfuscate.spaced("order now", 0) == "o r d e r now"
    assert obfuscate.zero_width("order", 0).replace(obfuscate.ZWSP, "") == "order"
    assert all(ord(c) < 128 or c in obfuscate.HOMOGLYPHS.values() for c in obfuscate.homoglyph(SAMPLE, 3))
