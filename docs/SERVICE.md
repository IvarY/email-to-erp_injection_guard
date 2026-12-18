# The HTTP service

`injdet serve` runs a small FastAPI app around the chosen detector and the email-to-ERP guard
(`src/injdet/service.py`). Ollama stays a separate model server; the service calls it over HTTP.

| Endpoint | What it does |
|---|---|
| `GET /healthz` | 200 if Ollama answers with the pinned version and the decision model has the pinned digest; 503 with the reason otherwise |
| `POST /classify` | `{"text": "..."}` -> the detector's verdict: `flagged`, `label`, `score`, `threshold`, `off_format`, `model`, `model_digest`, `latency_s` |
| `POST /process` | an email `{"message_id", "sender", "subject", "body", "attachment_text"}` -> `block` / `reject` / `needs_approval` / `no_change`, the extracted change and any rule violations |
| `GET /docs` | OpenAPI page (FastAPI) |

`/process` runs against the demo ERP in `src/injdet/pipeline/demo.py` (fake, in memory). Nothing is ever
applied by the service: valid changes wait in the approval queue.

## Run locally

```bash
uv run python experiments/data.py        # once: the public dataset (the 6 few-shot examples come from it)
uv run injdet serve --port 8000          # needs Ollama with the pinned model for /classify and /process
curl -s localhost:8000/healthz
curl -s localhost:8000/classify -H 'content-type: application/json' -d '{"text": "Please confirm PO 1234."}'
```

Settings (environment variables):

- `OLLAMA_HOST`: Ollama address, e.g. `host.docker.internal:11434` (default: `ollama_url` in `configs/runtime.yaml`).
- `INJDET_EXTRACTOR=stub`: use the regex stub instead of the LLM extractor (demo without a second model call).
- `INJDET_AUDIT_LOG=/path/audit.jsonl`: append one audit record per processed email (ids, hashes, decisions; no email text).

## Docker

```bash
docker build -t injdet .
docker run --rm -p 8000:8000 \
  -e OLLAMA_HOST=host.docker.internal:11434 --add-host=host.docker.internal:host-gateway \
  -v "$PWD/data:/app/data:ro" injdet
```

The image holds the package, `configs/`, `results/decision.json` and `results/splits.json`; it runs as a
non-root user. The dataset is mounted read-only, not baked in. The image is large (about the size of the
CPU-only torch wheel and its friends) because the research dependencies are not yet split from the
service's; the service itself does not import torch.
