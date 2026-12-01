FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src:/app \
    MODELS_ROOT=/models

WORKDIR /app

# Dependencies first so source edits do not invalidate this layer.
COPY requirements.txt constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt

COPY pyproject.toml ./
COPY src/ src/
COPY api/ api/
COPY configs/ configs/
COPY scripts/ scripts/
COPY examples/ examples/

ARG GIT_SHA=local
ENV GIT_SHA=${GIT_SHA}

RUN useradd -u 1000 -m app \
    && mkdir -p /models /mlflow /app/data /app/reports /app/splits \
    && chown -R app /models /mlflow /app
USER app

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
