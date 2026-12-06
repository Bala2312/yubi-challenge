# Sentinel - AI Voice Agent Safety & Invariant Verification (Yubi PS4)
# Reproducible image: exact Python patch version, fully pinned transitive lockfile
# installed with --no-deps, embedding weights pinned to an immutable revision and
# SHA-256 verified at build time; runtime is fully offline.
FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SENTINEL_ONNX_THREADS=2

WORKDIR /app

# 1) Dependencies (cached layer): exact resolved set, then a consistency check.
COPY requirements.lock ./
RUN pip install --no-deps -r requirements.lock && pip check

# 2) Pinned embedding weights (cached layer; hash-verified, fails the build on mismatch).
COPY src/__init__.py src/__init__.py
COPY src/core src/core
COPY src/models/__init__.py src/models/embeddings.py src/models/
COPY configs/embedding.lock configs/embedding.lock
RUN python -c "from src.models.embeddings import ensure_model; print(ensure_model())"

# 3) Application code, configs, committed model + sample data.
COPY src ./src
COPY configs ./configs
COPY data ./data
COPY artifacts/models ./artifacts/models
COPY benchmarks ./benchmarks
COPY tests ./tests
COPY pyproject.toml README.md ./

# Least privilege: run as an unprivileged user; only runtime dirs are writable.
RUN useradd --create-home --uid 10001 sentinel \
    && mkdir -p artifacts/runs benchmarks/results \
    && chown -R sentinel:sentinel artifacts/runs benchmarks/results
USER sentinel

# Runtime never touches the network.
ENV SENTINEL_OFFLINE=1

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz',timeout=2).status==200 else 1)"

# Default: one-command end-to-end audit of the sample set, then serve the API + dashboard.
CMD ["python", "-m", "src.main", "demo", "--serve"]
