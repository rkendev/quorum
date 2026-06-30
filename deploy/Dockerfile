# Quorum API image. Bundles the pinned embedding model offline so query
# embedding and `make load` run with no Hugging Face fetch at request time.
#
# Build context is the repository root:
#   docker build -f deploy/Dockerfile -t quorum-api .
# Or via flyctl with deploy/fly.api.toml (build.dockerfile points here).

FROM python:3.11-slim AS base

# Build deps for psycopg/sentence-transformers wheels; curl for the uv installer.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Pinned uv for reproducible, frozen installs.
COPY --from=ghcr.io/astral-sh/uv:0.6.9 /uv /uvx /bin/

WORKDIR /app

# HF cache lives inside the image so the baked model ships with it.
ENV HF_HOME=/app/.hf_cache \
    PYTHONUNBUFFERED=1 \
    PORT=8080

# Dependency layer first for caching: resolve against the committed lockfile.
# torch is pinned to the PyTorch CPU wheel index in pyproject.toml / uv.lock, so
# this frozen sync pulls torch-*+cpu and none of the CUDA/nvidia runtime wheels
# (the VPS is CPU-only). No GPU build step is needed.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Application sources and the committed corpus snapshot / artifacts.
COPY src ./src
COPY examples ./examples
COPY data ./data
COPY tools ./tools
COPY eval ./eval
COPY migrations ./migrations
COPY alembic.ini ./alembic.ini
RUN uv sync --frozen --no-dev

# Bake the pinned embedding model into the image (offline at runtime).
RUN uv run python -m quorum.ingest.bake_embedding_model

EXPOSE 8080

# uvicorn serves the FastAPI app; PORT is overridable by the platform.
CMD ["sh", "-c", "uv run uvicorn quorum.api.app:app --host 0.0.0.0 --port ${PORT}"]
