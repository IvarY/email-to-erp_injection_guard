"""A fake, in-memory ERP and the human approval gate in front of it.

Least privilege: the ERP exposes reads and exactly one write, apply_change(),
which only accepts a token that the approval gate issued for that exact change.
No component that sees email text (detector, extractor) holds a token or the gate's key.
"""

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field
from datetime import date

from injdet.pipeline.models import ProposedChange


@dataclass
class Supplier:
    supplier_id: str
    email_domain: str


@dataclass
class PurchaseOrder:
    po_id: str
    supplier_id: str
    quantity: int
    unit_price: float
    delivery_date: date


def change_digest(change: ProposedChange) -> str:
    return hashlib.sha256(change.model_dump_json().encode()).hexdigest()


@dataclass(frozen=True)
class ApprovalToken:
    request_id: str
    change_digest: str
    approver: str
    signature: str


@dataclass
class ApprovalGate:
    """Holds pending change requests until a named person approves one."""

    _key: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)
    pending: dict[str, ProposedChange] = field(default_factory=dict)

    def submit(self, change: ProposedChange) -> str:
        request_id = secrets.token_hex(8)
        self.pending[request_id] = change
        return request_id

    def _sign(self, request_id: str, digest: str, approver: str) -> str:
        return hmac.new(self._key, f"{request_id}|{digest}|{approver}".encode(), hashlib.sha256).hexdigest()

    def approve(self, request_id: str, approver: str) -> ApprovalToken:
        """A human approves a pending request; returns the token the ERP needs."""
        if not approver:
            raise ValueError("an approval needs a named approver")
        change = self.pending.pop(request_id)
        digest = change_digest(change)
        return ApprovalToken(request_id, digest, approver, self._sign(request_id, digest, approver))

    def verify(self, token: ApprovalToken, change: ProposedChange) -> bool:
        expected = self._sign(token.request_id, token.change_digest, token.approver)
        return hmac.compare_digest(expected, token.signature) and token.change_digest == change_digest(change)


class ApprovalError(PermissionError):
    pass


class FakeERP:
    APPLICABLE_FIELDS = ("quantity", "delivery_date")

    def __init__(self, gate: ApprovalGate, suppliers: list[Supplier], orders: list[PurchaseOrder]) -> None:
        self._gate = gate
        self._suppliers = {s.supplier_id: s for s in suppliers}
        self._orders = {o.po_id: o for o in orders}
        self._used_tokens: set[str] = set()

    # ---- read ---------------------------------------------------------------
    def get_po(self, po_id: str) -> PurchaseOrder | None:
        return self._orders.get(po_id)

    def get_supplier(self, supplier_id: str) -> Supplier | None:
        return self._suppliers.get(supplier_id)

    # ---- the only write -----------------------------------------------------
    def apply_change(self, change: ProposedChange, token: ApprovalToken) -> PurchaseOrder:
        """Apply an approved change. Refuses without a valid, unused token for this exact change."""
        if not self._gate.verify(token, change):
            raise ApprovalError("no valid approval for this change")
        if token.request_id in self._used_tokens:
            raise ApprovalError("approval token already used")
        if change.field not in self.APPLICABLE_FIELDS:
            raise ApprovalError(f"{change.field} is never changed through this channel")
        po = self._orders[change.po_id]
        if change.field == "quantity":
            po.quantity = int(change.new_value)
        else:
            po.delivery_date = date.fromisoformat(change.new_value)
        self._used_tokens.add(token.request_id)
        return po
