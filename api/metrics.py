"""Prometheus metrics and the request-counting middleware."""

from __future__ import annotations

import time

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

HTTP_REQUESTS = Counter(
    "http_requests_total", "HTTP requests by route template", ["route", "method", "status"]
)
HTTP_DURATION = Histogram(
    "http_request_duration_seconds", "HTTP request duration by route template", ["route"]
)
CHURN_SCORE = Histogram(
    "churn_score",
    "Calibrated churn score of served predictions",
    ["model_version"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
PREDICTIONS = Counter(
    "churn_predictions", "Served predictions by risk level", ["risk_level", "model_version"]
)
MODEL_INFO = Gauge("model_info", "Loaded model bundle (1 when loaded)", ["model_version"])


def init_series() -> None:
    for route in ("/predict", "/explain"):
        for status in ("200", "503"):
            HTTP_REQUESTS.labels(route, "POST", status).inc(0)


def install(app: FastAPI) -> None:
    @app.middleware("http")
    async def record(request: Request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)
        status = 500
        start = time.perf_counter()
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            HTTP_REQUESTS.labels(route, request.method, str(status)).inc()
            HTTP_DURATION.labels(route).observe(time.perf_counter() - start)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
