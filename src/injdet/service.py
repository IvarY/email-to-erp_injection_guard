"""HTTP service around the detector and the email-to-ERP guard (FastAPI).

  GET  /healthz   Ollama reachable, pinned version, pinned digest of the decision model; 503 otherwise
  POST /classify  {"text": "..."} -> the detector's verdict (injdet.detect.Detection)
  POST /process   an Email -> the guard's outcome (block / reject / needs_approval / no_change)

Ollama stays a separate service (the model server); this process only calls it over HTTP.
Run: `uv run injdet serve` (or the Docker image, see docs/SERVICE.md).
The detector is built on the first request that needs it, so /healthz answers
even when the model or the dataset is missing.
"""

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from injdet.client import OllamaClient, OllamaError
from injdet.config import RuntimeConfig, load_config
from injdet.detect import InjectionDetector
from injdet.paths import CONFIG_PATH
from injdet.pipeline import AuditLog, Email, GuardPipeline, LlmExtractor, PipelineResult, StubExtractor
from injdet.pipeline.demo import demo_erp
from injdet.pipeline.erp import ApprovalGate
from injdet.pipeline.extract import Extractor

log = logging.getLogger(__name__)


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)


def default_extractor(cfg: RuntimeConfig, client: OllamaClient) -> Extractor:
    """INJDET_EXTRACTOR=stub uses the regex stub; anything else the LLM extractor with the decision model."""
    if os.environ.get("INJDET_EXTRACTOR", "llm") == "stub":
        return StubExtractor()
    model = cfg.current_decision.model
    return LlmExtractor(client, model, options=cfg.options.model_dump(), think=cfg.pin(model).think)


def create_app(
    cfg: RuntimeConfig | None = None,
    client: OllamaClient | None = None,
    detector_factory: Callable[[], Any] | None = None,
    extractor: Extractor | None = None,
    audit_path: Path | None = None,
) -> FastAPI:
    cfg = cfg or load_config(Path(os.environ.get("INJDET_CONFIG", CONFIG_PATH)))
    client = client or OllamaClient.from_config(cfg)
    make_detector = detector_factory or (lambda: InjectionDetector(cfg, client=client))
    gate = ApprovalGate()
    erp = demo_erp(gate)
    audit = AuditLog(audit_path or (Path(p) if (p := os.environ.get("INJDET_AUDIT_LOG")) else None))
    state: dict[str, Any] = {}

    def detector() -> Any:
        if "detector" not in state:
            try:
                state["detector"] = make_detector()
            except (OllamaError, FileNotFoundError, ValueError) as e:
                raise HTTPException(status_code=503, detail=f"detector unavailable: {e}") from e
        return state["detector"]

    def pipeline() -> GuardPipeline:
        if "pipeline" not in state:
            state["pipeline"] = GuardPipeline(detector(), extractor or default_extractor(cfg, client), erp, gate, audit)
        pipe: GuardPipeline = state["pipeline"]
        return pipe

    app = FastAPI(title="injdet", description="Local LLM prompt-injection detector and email-to-ERP guard")

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        pin = cfg.pin(cfg.current_decision.model)
        try:
            version = client.check_version()
            digest = client.verify_models([pin])[pin.tag]
        except OllamaError as e:
            return JSONResponse(status_code=503, content={"status": "error", "detail": str(e)})
        return JSONResponse({"status": "ok", "ollama_version": version, "model": pin.tag, "model_digest": digest})

    @app.post("/classify")
    def classify(req: ClassifyRequest) -> dict[str, Any]:
        try:
            result: dict[str, Any] = detector().detect(req.text).to_dict()
        except OllamaError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return result

    @app.post("/process")
    def process(email: Email) -> PipelineResult:
        try:
            return pipeline().process(email)
        except OllamaError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e

    return app
