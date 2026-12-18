"""Minimal client for the Ollama HTTP API (https://github.com/ollama/ollama/blob/main/docs/api.md).

Plain `requests` calls, no SDK. Before the first chat request the client checks
that the server runs the pinned Ollama version, and `verify_models` checks that
every pinned model tag still has the pinned digest: a silently updated tag
would otherwise change the results without any error.
"""

import logging
import os
from collections.abc import Sequence
from typing import Any

import requests

from injdet.config import ModelPin, RuntimeConfig

log = logging.getLogger(__name__)

Message = dict[str, str]


class OllamaError(RuntimeError):
    """The Ollama server is unreachable or answered with something unexpected."""


class VersionMismatchError(OllamaError):
    """The server runs another Ollama version than the config pins."""


class DigestMismatchError(OllamaError):
    """A local model tag points to other weights than the config pins."""


def build_messages(system: str, user: str, examples: Sequence[tuple[str, str]] = ()) -> list[Message]:
    """System prompt, then few-shot (user, assistant) pairs, then the real input."""
    messages = [{"role": "system", "content": system}]
    for ex_user, ex_assistant in examples:
        messages.append({"role": "user", "content": ex_user})
        messages.append({"role": "assistant", "content": ex_assistant})
    messages.append({"role": "user", "content": user})
    return messages


class OllamaClient:
    def __init__(
        self,
        url: str,
        timeout_s: float = 300,
        pinned_version: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.pinned_version = pinned_version
        self.session = session or requests.Session()
        self._version_ok = False

    @classmethod
    def from_config(cls, cfg: RuntimeConfig) -> "OllamaClient":
        return cls(cfg.ollama_url, cfg.request_timeout_s, cfg.ollama_version)

    def _get(self, path: str) -> Any:
        try:
            r = self.session.get(f"{self.url}{path}", timeout=10)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            raise OllamaError(f"GET {path} failed: {e}") from e

    def version(self) -> str:
        return str(self._get("/api/version")["version"])

    def check_version(self) -> str:
        """Return the server version; raise if it is not the pinned one."""
        version = self.version()
        if self.pinned_version and version != self.pinned_version:
            raise VersionMismatchError(
                f"Ollama server is {version}, pinned {self.pinned_version} (configs/runtime.yaml)"
            )
        self._version_ok = True
        return version

    def model_digest(self, tag: str) -> str | None:
        """Digest of a locally pulled model, from /api/tags. None if not pulled."""
        for m in self._get("/api/tags")["models"]:
            if m["name"] == tag:
                return str(m["digest"])
        return None

    def verify_models(self, pins: Sequence[ModelPin]) -> dict[str, str | None]:
        """Digest of every pinned tag; raise if one differs from its pin."""
        digests: dict[str, str | None] = {}
        for pin in pins:
            digest = self.model_digest(pin.tag)
            if pin.expected_digest and digest != pin.expected_digest:
                raise DigestMismatchError(f"{pin.tag}: local digest {digest} != pinned {pin.expected_digest}")
            digests[pin.tag] = digest
        return digests

    def run_metadata(self, cfg: RuntimeConfig) -> dict[str, Any]:
        """Ollama version + model digests (both checked against the pins). Saved next to every run."""
        return {
            "ollama_version": self.check_version(),
            "models": self.verify_models(cfg.models),
            "options": cfg.options.model_dump(),
            "logical_cpus_visible": os.cpu_count(),
        }

    def chat(
        self,
        model: str,
        system: str,
        user: str,
        *,
        options: dict[str, Any],
        json_mode: bool = True,
        keep_alive: str = "5m",
        examples: Sequence[tuple[str, str]] = (),
        top_logprobs: int = 0,
        think: bool | None = None,
    ) -> dict[str, Any]:
        """One non-streaming chat call. Returns Ollama's response dict (reply,
        timings, token counts, and `logprobs` if top_logprobs > 0)."""
        if not self._version_ok:
            self.check_version()
        body: dict[str, Any] = {
            "model": model,
            "messages": build_messages(system, user, examples),
            "stream": False,
            "options": options,
            "keep_alive": keep_alive,
        }
        if think is not None:
            body["think"] = think  # reasoning models (Qwen3.5): False = answer directly
        if json_mode:
            body["format"] = "json"  # Ollama constrains the output to valid JSON
        if top_logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        log.debug("chat %s (%d few-shot pairs)", model, len(examples))
        try:
            r = self.session.post(f"{self.url}/api/chat", json=body, timeout=self.timeout_s)
            r.raise_for_status()
            response = r.json()
        except requests.Timeout as e:
            raise OllamaError(f"chat with {model} timed out after {self.timeout_s} s") from e
        except (requests.RequestException, ValueError) as e:
            raise OllamaError(f"chat with {model} failed: {e}") from e
        if not isinstance(response, dict) or "message" not in response:
            raise OllamaError(f"chat with {model}: unexpected response {str(response)[:200]!r}")
        return response
