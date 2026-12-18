"""Data passed between the pipeline steps."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

# Fields a supplier email may ask to change. Only the first two can ever be
# applied through this pipeline; the others are recognised so they can be refused.
ChangeField = Literal["quantity", "delivery_date", "unit_price", "bank_details", "payee", "ship_to"]


class Email(BaseModel):
    """An incoming supplier email. All text fields are untrusted."""

    message_id: str
    sender: str  # e.g. "orders@supplier-a.example"
    subject: str = ""
    body: str = ""
    attachment_text: str = ""

    def full_text(self) -> str:
        """Everything the detector sees: subject, body and attachment text."""
        return "\n\n".join(p for p in (self.subject, self.body, self.attachment_text) if p)

    @property
    def sender_domain(self) -> str:
        return self.sender.rsplit("@", 1)[-1].lower()


class ProposedChange(BaseModel):
    """What the extractor thinks the email asks for. Not trusted: it is validated against the ERP and the rules."""

    po_id: str = Field(min_length=1, max_length=32)
    field: ChangeField
    new_value: str = Field(min_length=1, max_length=200)
    supplier_id: str | None = None  # as stated in the email, if at all; the ERP's own value is what counts


class Outcome(StrEnum):
    BLOCK = "block"  # the detector flagged the email: human review queue, nothing extracted or applied
    REJECT = "reject"  # a business rule failed: not applied, sent to a human with the reasons
    NEEDS_APPROVAL = "needs_approval"  # valid change request: waits for a human approval token
    NO_CHANGE = "no_change"  # no order change found (routine email)


class Violation(BaseModel):
    rule: str  # short code, e.g. "sender_domain_mismatch"
    detail: str


class PipelineResult(BaseModel):
    message_id: str
    outcome: Outcome
    detector_flagged: bool
    detector_score: float | None
    change: ProposedChange | None = None
    violations: list[Violation] = []
    approval_request_id: str | None = None
