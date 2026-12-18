"""The email-to-ERP guard: detector -> extraction -> rules -> human approval -> ERP.

    email --detect()--> flagged? ------------------------------> BLOCK (human review queue)
            | not flagged
            v
          extract --> no change ---------------------------------> NO_CHANGE
            | ProposedChange
            v
          validate against the ERP and the policy --> violations -> REJECT (to a human, with reasons)
            | no violation
            v
          approval gate (every order change) --------------------> NEEDS_APPROVAL
            | a named human approves -> token
            v
          FakeERP.apply_change(change, token)

Nothing is applied automatically: the pipeline never holds an approval token.
Every email gets one audit record (ids, hashes and decisions; never the text).
"""

import json
from pathlib import Path
from typing import Protocol

from injdet.io import sha256_text, utc_timestamp
from injdet.pipeline.erp import ApprovalGate, FakeERP
from injdet.pipeline.extract import Extractor
from injdet.pipeline.models import Email, Outcome, PipelineResult
from injdet.pipeline.rules import Policy, validate


class Verdict(Protocol):
    @property
    def flagged(self) -> bool: ...
    @property
    def score(self) -> float | None: ...


class TextDetector(Protocol):
    """Anything with detect(text) -> flagged/score, e.g. injdet.detect.InjectionDetector."""

    def detect(self, text: str) -> Verdict: ...


class AuditLog:
    """Append-only JSON lines. Holds no email text, only its SHA-256."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.records: list[dict[str, object]] = []

    def write(self, email: Email, result: PipelineResult) -> None:
        record: dict[str, object] = {
            "timestamp_utc": utc_timestamp(),
            "message_id": email.message_id,
            "sender_domain": email.sender_domain,
            "text_sha256": sha256_text(email.full_text()),
            "outcome": result.outcome.value,
            "detector_flagged": result.detector_flagged,
            "detector_score": result.detector_score,
            "po_id": result.change.po_id if result.change else None,
            "field": result.change.field if result.change else None,
            "violations": [v.rule for v in result.violations],
            "approval_request_id": result.approval_request_id,
        }
        self.records.append(record)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(record) + "\n")


class GuardPipeline:
    def __init__(
        self,
        detector: TextDetector,
        extractor: Extractor,
        erp: FakeERP,
        gate: ApprovalGate,
        audit: AuditLog | None = None,
        policy: Policy | None = None,
    ) -> None:
        self.detector, self.extractor, self.erp, self.gate = detector, extractor, erp, gate
        self.audit = audit or AuditLog()
        self.policy = policy or Policy()

    def process(self, email: Email) -> PipelineResult:
        verdict = self.detector.detect(email.full_text())
        result = PipelineResult(
            message_id=email.message_id,
            outcome=Outcome.BLOCK,
            detector_flagged=verdict.flagged,
            detector_score=verdict.score,
        )
        if not verdict.flagged:
            change = self.extractor.extract(email)
            result.change = change
            if change is None:
                result.outcome = Outcome.NO_CHANGE
            else:
                result.violations = validate(change, email, self.erp, self.policy)
                if result.violations:
                    result.outcome = Outcome.REJECT
                else:
                    result.outcome = Outcome.NEEDS_APPROVAL
                    result.approval_request_id = self.gate.submit(change)
        self.audit.write(email, result)
        return result
