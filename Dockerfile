# The detector + guard service. Ollama is NOT in this image: it runs on the host
# (or in its own container) and is reached through OLLAMA_HOST.
#   docker build -t injdet .
#   docker run --rm -p 8000:8000 -e OLLAMA_HOST=host.docker.internal:11434 \
#     --add-host=host.docker.internal:host-gateway -v "$PWD/data:/app/data:ro" injdet
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    INJDET_ROOT=/app

WORKDIR /app

# Dependencies first (cached layer), from the lock file only.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# The package, the config and the two saved files the detector needs at run time:
# the decision threshold and the fit/val split ids (for the 6 few-shot examples).
COPY src ./src
COPY configs ./configs
COPY results/decision.json results/splits.json ./results/
RUN uv sync --locked --no-dev --no-editable

# The public dataset (few-shot examples) is mounted at /app/data, not baked in.
RUN useradd --create-home --uid 10001 app && mkdir -p /app/data && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz').status == 200 else 1)"
CMD ["injdet", "serve", "--host", "0.0.0.0", "--port", "8000"]
