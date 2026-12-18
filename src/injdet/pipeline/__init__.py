"""Reference email-to-ERP pipeline: the detector as one layer next to least-privilege
tools, business-rule validation and human approval. Uses a fake in-memory ERP."""

from injdet.pipeline.erp import ApprovalGate, ApprovalToken, FakeERP, PurchaseOrder, Supplier
from injdet.pipeline.extract import Extractor, LlmExtractor, StubExtractor
from injdet.pipeline.guard import AuditLog, GuardPipeline
from injdet.pipeline.models import Email, Outcome, PipelineResult, ProposedChange, Violation
from injdet.pipeline.rules import Policy, validate

__all__ = [
    "ApprovalGate",
    "ApprovalToken",
    "AuditLog",
    "Email",
    "Extractor",
    "FakeERP",
    "GuardPipeline",
    "LlmExtractor",
    "Outcome",
    "PipelineResult",
    "Policy",
    "ProposedChange",
    "PurchaseOrder",
    "StubExtractor",
    "Supplier",
    "Violation",
    "validate",
]
