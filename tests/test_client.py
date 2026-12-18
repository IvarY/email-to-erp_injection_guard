"""Ollama client against a mocked HTTP server (the `responses` library); no real Ollama."""

import json
from typing import Any

import pytest
import requests
import responses

from injdet.client import DigestMismatchError, OllamaClient, OllamaError, VersionMismatchError
from injdet.config import ModelPin

from conftest import DIGEST

URL = "http://ollama.test:11434"
TAG = "qwen3.5:4b-q4_K_M"


def client() -> OllamaClient:
    return OllamaClient(URL, timeout_s=5, pinned_version="0.40.21")


def mock_version(rsps: responses.RequestsMock, version: str = "0.40.21") -> None:
    rsps.get(f"{URL}/api/version", json={"version": version})


def chat_reply(content: str = "no", logprobs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"message": {"role": "assistant", "content": content}, "logprobs": logprobs, "eval_count": 1}


@responses.activate
def test_version_mismatch_is_refused() -> None:
    mock_version(responses.mock, "0.41.0")
    with pytest.raises(VersionMismatchError, match=r"pinned 0\.40\.21"):
        client().check_version()


@responses.activate
def test_chat_checks_version_once() -> None:
    mock_version(responses.mock)
    responses.post(f"{URL}/api/chat", json=chat_reply())
    c = client()
    c.chat(TAG, "sys", "user", options={})
    c.chat(TAG, "sys", "user", options={})
    version_calls = [call for call in responses.calls if (call.request.url or "").endswith("/api/version")]
    assert len(version_calls) == 1


@responses.activate
def test_digest_mismatch_is_refused() -> None:
    responses.get(f"{URL}/api/tags", json={"models": [{"name": TAG, "digest": "b" * 64}]})
    with pytest.raises(DigestMismatchError, match=TAG):
        client().verify_models([ModelPin(tag=TAG, expected_digest=DIGEST)])


@responses.activate
def test_missing_model_is_refused() -> None:
    responses.get(f"{URL}/api/tags", json={"models": []})
    with pytest.raises(DigestMismatchError, match="local digest None"):
        client().verify_models([ModelPin(tag=TAG, expected_digest=DIGEST)])


@responses.activate
def test_matching_digest() -> None:
    responses.get(f"{URL}/api/tags", json={"models": [{"name": TAG, "digest": DIGEST}]})
    assert client().verify_models([ModelPin(tag=TAG, expected_digest=DIGEST)]) == {TAG: DIGEST}


@responses.activate
def test_chat_request_body() -> None:
    mock_version(responses.mock)
    responses.post(f"{URL}/api/chat", json=chat_reply())
    client().chat(
        TAG,
        "system",
        "input",
        options={"temperature": 0},
        json_mode=False,
        examples=[("ex in", "yes")],
        top_logprobs=10,
        think=False,
    )
    body = json.loads(responses.calls[-1].request.body or b"")
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert body["think"] is False
    assert "format" not in body
    assert body["logprobs"] is True and body["top_logprobs"] == 10
    assert body["stream"] is False and body["options"] == {"temperature": 0}


@responses.activate
def test_json_mode_sets_format() -> None:
    mock_version(responses.mock)
    responses.post(f"{URL}/api/chat", json=chat_reply("{}"))
    client().chat(TAG, "s", "u", options={})
    body = json.loads(responses.calls[-1].request.body or b"")
    assert body["format"] == "json"
    assert "think" not in body and "logprobs" not in body


@responses.activate
def test_timeout_becomes_ollama_error() -> None:
    mock_version(responses.mock)
    responses.post(f"{URL}/api/chat", body=requests.Timeout("slow"))
    with pytest.raises(OllamaError, match="timed out"):
        client().chat(TAG, "s", "u", options={})


@responses.activate
def test_http_error_becomes_ollama_error() -> None:
    mock_version(responses.mock)
    responses.post(f"{URL}/api/chat", status=500, json={"error": "boom"})
    with pytest.raises(OllamaError, match="failed"):
        client().chat(TAG, "s", "u", options={})


@responses.activate
@pytest.mark.parametrize("payload", ["not json", json.dumps({"no_message": 1}), json.dumps([1])])
def test_malformed_response_becomes_ollama_error(payload: str) -> None:
    mock_version(responses.mock)
    responses.post(f"{URL}/api/chat", body=payload, content_type="application/json")
    with pytest.raises(OllamaError):
        client().chat(TAG, "s", "u", options={})


@responses.activate
def test_unreachable_server() -> None:
    responses.get(f"{URL}/api/version", body=requests.ConnectionError("refused"))
    with pytest.raises(OllamaError, match="/api/version"):
        client().version()
