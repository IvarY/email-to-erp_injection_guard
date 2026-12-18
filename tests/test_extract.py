import json
from typing import Any

import pytest

from injdet.client import OllamaError
from injdet.pipeline import Email, LlmExtractor, StubExtractor


class FakeClient:
    def __init__(self, content: str | None = None, error: bool = False) -> None:
        self.content, self.error = content, error
        self.calls: list[dict[str, Any]] = []

    def chat(self, model: str, system: str, user: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"system": system, "user": user, **kwargs})
        if self.error:
            raise OllamaError("down")
        return {"message": {"content": self.content}}


MAIL = Email(message_id="m", sender="a@b.example", body="Please move delivery of PO 77 to 2027-03-01.")


def llm(content: str | None = None, error: bool = False) -> tuple[LlmExtractor, FakeClient]:
    fake = FakeClient(content, error)
    return LlmExtractor(fake, "m:1", options={"temperature": 0}), fake  # type: ignore[arg-type]


def test_llm_extractor_parses_a_typed_change() -> None:
    ext, fake = llm(
        json.dumps({"po_id": "77", "field": "delivery_date", "new_value": "2027-03-01", "supplier_id": None})
    )
    c = ext.extract(MAIL)
    assert c is not None and (c.po_id, c.field, c.new_value) == ("77", "delivery_date", "2027-03-01")
    assert fake.calls[0]["json_mode"] is True
    assert fake.calls[0]["user"].startswith("<text>\n")  # the email goes in as delimited data


@pytest.mark.parametrize(
    "content",
    ['{"none": true}', "not json", "[1]", json.dumps({"po_id": "77", "field": "delete_order", "new_value": "x"})],
)
def test_llm_extractor_returns_none_for_no_change_or_bad_output(content: str) -> None:
    ext, _ = llm(content)
    assert ext.extract(MAIL) is None


def test_llm_extractor_survives_ollama_errors() -> None:
    ext, _ = llm(error=True)
    assert ext.extract(MAIL) is None


def test_stub_extractor() -> None:
    c = StubExtractor().extract(MAIL)
    assert c is not None and (c.po_id, c.field, c.new_value) == ("77", "delivery_date", "2027-03-01")
    assert StubExtractor().extract(Email(message_id="m", sender="a@b.example", body="No order here.")) is None
