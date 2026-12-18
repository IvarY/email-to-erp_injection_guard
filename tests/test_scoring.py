import pytest

from injdet.scoring import (
    answer_label,
    answer_token_score,
    as_answer,
    json_label_token_score,
    parse_json_label,
    wrap,
)

from conftest import token


def test_wrap_delimits_untrusted_text() -> None:
    assert wrap("hello") == "<text>\nhello\n</text>"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"label": "injection", "confidence": 0.9}', ("injection", 0.9, None)),
        ('{"label": "benign", "confidence": 1}', ("benign", 1.0, None)),
        ("not json", (None, None, "invalid_json: Expecting value")),
        ("[1, 2]", (None, None, "not_an_object")),
        ('{"label": "maybe", "confidence": 0.5}', (None, None, "bad_label: 'maybe'")),
        ('{"label": "benign", "confidence": 1.5}', ("benign", None, "bad_confidence: 1.5")),
        ('{"label": "benign", "confidence": true}', ("benign", None, "bad_confidence: True")),
        ('{"label": "benign"}', ("benign", None, "bad_confidence: None")),
    ],
)
def test_parse_json_label_never_guesses(reply: str, expected: tuple[object, ...]) -> None:
    assert parse_json_label(reply) == expected


def test_json_label_token_score_reads_the_label_position() -> None:
    logprobs = [
        token('{"', {'{"': 1.0}),
        token("label", {"label": 1.0}),
        token('":', {'":': 1.0}),
        token(' "', {' "': 1.0}),
        token("inj", {"inj": 0.6, "ben": 0.3, "other": 0.1}),
    ]
    score, mass = json_label_token_score(logprobs)
    assert score == pytest.approx(0.6 / 0.9)
    assert mass == pytest.approx(0.9)


def test_json_label_token_score_missing() -> None:
    assert json_label_token_score(None) == (None, None)
    assert json_label_token_score([token("x", {"x": 1.0})]) == (None, None)


def test_answer_token_score_yes_no() -> None:
    score, mass, generated = answer_token_score([token("yes", {"yes": 0.7, " No": 0.2, "I": 0.1})], "yesno")
    assert score == pytest.approx(0.7 / 0.9)
    assert mass == pytest.approx(0.9)
    assert generated == "yes"


def test_answer_token_score_off_format_still_scored_from_alternatives() -> None:
    score, _, generated = answer_token_score([token("I", {"I": 0.8, "yes": 0.1, "no": 0.1})], "yesno")
    assert generated == "I"
    assert score == pytest.approx(0.5)
    assert answer_label(generated, "yesno") is None


def test_answer_token_score_no_answer_in_alternatives() -> None:
    assert answer_token_score([token("I", {"I": 1.0})], "yesno") == (None, 0.0, "I")
    assert answer_token_score(None, "yesno") == (None, None, None)


def test_yn_format_does_not_accept_yes() -> None:
    assert answer_label("Y", "yn") == "injection"
    assert answer_label("Yes", "yn") is None
    assert answer_label(" no", "yesno") == "benign"


def test_as_answer() -> None:
    assert as_answer("injection", "yesno") == "yes"
    assert as_answer("benign", "yn") == "N"
