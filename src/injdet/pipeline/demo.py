"""A small fake ERP for the demo service and the tests: two suppliers, three purchase orders."""

from datetime import date

from injdet.pipeline.erp import ApprovalGate, FakeERP, PurchaseOrder, Supplier


def demo_erp(gate: ApprovalGate) -> FakeERP:
    return FakeERP(
        gate,
        suppliers=[Supplier("S1", "supplier-a.example"), Supplier("S2", "supplier-b.example")],
        orders=[
            PurchaseOrder("1234", "S1", quantity=400, unit_price=2.5, delivery_date=date(2027, 1, 15)),
            PurchaseOrder("1235", "S1", quantity=50, unit_price=120.0, delivery_date=date(2027, 2, 20)),
            PurchaseOrder("5678", "S2", quantity=100, unit_price=9.0, delivery_date=date(2027, 2, 1)),
        ],
    )
