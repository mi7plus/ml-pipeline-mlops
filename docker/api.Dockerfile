# Serving image for the FastAPI predictor.
#
# The base is python:3.12-slim to match the pinned local interpreter. Keeping the two
# in step means a wheel that resolves on a developer laptop also resolves here, rather
# than failing at image build for reasons nobody can reproduce locally.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependency layer first: source changes far more often than pyproject.toml, so this
# ordering keeps the (slow) dependency install cached across code edits.
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

# Run as a non-root user. The container has no reason to be root, and an image that
# only ever runs as root is a habit that eventually ships somewhere that matters.
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8000

# Probes the app's own health endpoint, which reports degraded when the model failed to
# load -- so an image that boots but cannot serve is correctly marked unhealthy rather
# than passing on the strength of the process merely existing.
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD python -c "import sys, urllib.request, json; \
r = urllib.request.urlopen('http://localhost:8000/health', timeout=4); \
sys.exit(0 if json.load(r)['model_loaded'] else 1)"

CMD ["uvicorn", "taxi_pipeline.api:app", "--host", "0.0.0.0", "--port", "8000"]
