"""FastAPI app factory. The process always starts; a missing bundle means 503, never a crash."""

from __future__ import annotations

import logging
import math
import re
import threading
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api import metrics
from api.schemas import CustomerFeatures, ExplainResponse, PredictResponse, ReadyResponse
from api.settings import Settings
from churn.bundle import Bundle, load_bundle, predict_proba, risk_level
from churn.explain import build_explainer, explain_one
from churn.rules import suggest_action

# One inference at a time: concurrent pandas/sklearn calls in the threadpool contend
# for the GIL and lower throughput; serialising them keeps p95 low under load.
_INFER_LOCK = threading.Lock()

log = logging.getLogger("churn.api")
VERSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def require_bundle(request: Request) -> Bundle:
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail="model bundle not loaded")
    return bundle


BundleDep = Annotated[Bundle, Depends(require_bundle)]


def _json_safe(value):
    """NaN/inf echoed back in a 422 body would make the default handler fail with a 500."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's default 422 body, made safe for non-finite inputs."""
    return JSONResponse(
        status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))}
    )


def _load(app: FastAPI, settings: Settings) -> None:
    app.state.bundle = None
    app.state.explainer = None
    app.state.load_error = None
    version = settings.model_version
    try:
        if not version or not VERSION_RE.fullmatch(version):
            raise ValueError(f"MODEL_VERSION {version!r} is unset or invalid")
        bundle = load_bundle(settings.models_root / version)
        explainer = build_explainer(bundle.model_type, bundle.model, bundle.background)
    except Exception as exc:  # any failure leaves the app up and not ready
        app.state.load_error = f"{type(exc).__name__}: {exc}"
        log.error("model bundle not loaded: %s", app.state.load_error)
        return
    app.state.bundle = bundle
    app.state.explainer = explainer
    metrics.MODEL_INFO.labels(bundle.version).set(1)
    metrics.set_model_quality(bundle.version, bundle.metadata.get("metrics_val", {}))
    metrics.init_business_series(bundle.version)
    metrics.init_drift(bundle.version, bundle.reference)
    log.info("loaded bundle %s (%s)", bundle.version, bundle.model_type)


def create_app(settings: Settings | None = None) -> FastAPI:
    import torch  # after churn, which loads xgboost first

    settings = settings or Settings.from_env()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(1)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        metrics.MODEL_INFO.clear()
        metrics.MODEL_QUALITY.clear()
        metrics.FEATURE_REFERENCE.clear()
        metrics.init_series()
        _load(app, settings)
        yield

    app = FastAPI(title="Churn API", version=settings.git_sha, lifespan=lifespan)
    app.state.settings = settings
    app.state.bundle = None
    app.state.load_error = "not started"
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    metrics.install(app)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready", response_model=ReadyResponse, response_model_exclude_none=True)
    def ready(request: Request):
        bundle = request.app.state.bundle
        if bundle is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "model_version": settings.model_version,
                    "error": request.app.state.load_error,
                },
            )
        return {"status": "ready", "model_version": bundle.version}

    @app.post("/predict", response_model=PredictResponse)
    def predict(customer: CustomerFeatures, bundle: BundleDep) -> PredictResponse:
        row = customer.model_dump()
        with _INFER_LOCK:
            score = float(predict_proba(bundle, pd.DataFrame([row]))[0])
        level = risk_level(score, bundle.metadata)
        action = suggest_action(row, level, bundle.metadata["rule_params"])
        metrics.CHURN_SCORE.labels(bundle.version).observe(score)
        metrics.PREDICTIONS.labels(level, bundle.version).inc()
        metrics.record_business(row, level, action, bundle.version)
        metrics.record_drift(row, score, bundle.reference, bundle.version)
        return PredictResponse(
            churn_score=score,
            risk_level=level,
            threshold=bundle.metadata["threshold"],
            model_version=bundle.version,
            suggested_action=action,
        )

    @app.post("/explain", response_model=ExplainResponse)
    def explain(
        request: Request,
        customer: CustomerFeatures,
        bundle: BundleDep,
        top_k: Annotated[int, Query(ge=1, le=20)] = 5,
    ) -> ExplainResponse:
        try:
            payload = explain_one(
                bundle, customer.model_dump(), request.app.state.explainer, top_k=top_k
            )
        except Exception as exc:
            log.error("explainer failed: %s", type(exc).__name__)
            raise HTTPException(status_code=503, detail="explainer failed") from exc
        return ExplainResponse(model_version=bundle.version, **payload)

    return app


app = create_app()
