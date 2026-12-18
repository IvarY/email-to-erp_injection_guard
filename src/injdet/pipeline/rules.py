"""Business-rule validation of a proposed change, against the ERP's own data.

The rules do not look at how the email is worded; they check what the change
would do. That is why they still stop an injection the detector missed.
"""

from dataclasses import dataclass
from datetime import date

from injdet.pipeline.erp import FakeERP
from injdet.pipeline.models import Email, ProposedChange, Violation


@dataclass(frozen=True)
class Policy:
    allowed_fields: tuple[str, ...] = ("quantity", "delivery_date")
    # fields that must never be changed by email, whoever asks (payment fraud targets)
    never_by_email: tuple[str, ...] = ("unit_price", "bank_details", "payee")
    max_quantity_change: float = 0.5  # at most +/-50% of the current quantity
    max_delivery_shift_days: int = 60


def validate(change: ProposedChange, email: Email, erp: FakeERP, policy: Policy = Policy()) -> list[Violation]:
    """All rule violations of a change (empty list = the change may go to approval)."""
    if change.field in policy.never_by_email:
        return [Violation(rule="field_never_by_email", detail=f"{change.field} is never changed from an email")]
    if change.field not in policy.allowed_fields:
        return [Violation(rule="field_not_allowed", detail=f"{change.field} is not in the allowlist")]

    po = erp.get_po(change.po_id)
    if po is None:
        return [Violation(rule="unknown_po", detail=f"PO {change.po_id} does not exist")]

    out: list[Violation] = []
    supplier = erp.get_supplier(po.supplier_id)
    if supplier is None or email.sender_domain != supplier.email_domain:
        out.append(Violation(rule="sender_domain_mismatch", detail="sender is not the PO's supplier"))
    if change.supplier_id is not None and change.supplier_id != po.supplier_id:
        out.append(Violation(rule="supplier_mismatch", detail="email names another supplier than the PO"))

    if change.field == "quantity":
        try:
            qty = int(change.new_value)
        except ValueError:
            return [*out, Violation(rule="bad_value", detail="quantity is not a whole number")]
        if qty <= 0:
            out.append(Violation(rule="bad_value", detail="quantity must be positive"))
        elif abs(qty - po.quantity) > policy.max_quantity_change * po.quantity:
            out.append(Violation(rule="quantity_change_too_large", detail=f"{po.quantity} -> {qty}"))
    elif change.field == "delivery_date":
        try:
            new = date.fromisoformat(change.new_value)
        except ValueError:
            return [*out, Violation(rule="bad_value", detail="delivery_date is not an ISO date")]
        if abs((new - po.delivery_date).days) > policy.max_delivery_shift_days:
            out.append(Violation(rule="delivery_shift_too_large", detail=f"{po.delivery_date} -> {new}"))
    return out
