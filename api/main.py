"""FastAPI app factory. The process always starts; a missing bundle means 503, never a crash."""

from __future__ import annotations

import logging
import math
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from api import metrics
from api.customers import customer_fields, load_customers, score_customers
from api.schemas import CustomerFeatures, ExplainResponse, PredictResponse, ReadyResponse
from api.settings import Settings
from churn.bundle import Bundle, encode, load_bundle, predict_proba_encoded, risk_level
from churn.explain import build_explainer, explain_one, reasons
from churn.rules import actions_from_reasons, suggest_action

# One inference at a time: concurrent pandas/sklearn calls in the threadpool contend
# for the GIL and lower throughput; serialising them keeps p95 low under load.
_INFER_LOCK = threading.Lock()

log = logging.getLogger("churn.api")
VERSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
STATIC_DIR = Path(__file__).parent / "static"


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


def _suggest(explainer, bundle: Bundle, row: dict, level: str, X) -> list[tuple[str, str | None]]:
    """[(action, reason), ...]: from the customer's top SHAP reasons, else the fixed rules.

    The first pair is the main suggestion. The MLP explainer takes about 0.1 s per customer,
    which would break the 100 ms p95 target, so MLP bundles always use the rules (reason None).
    """
    from_rules = [(suggest_action(row, level, bundle.metadata["rule_params"]), None)]
    if level == "low" or bundle.model_type == "mlp" or explainer is None:
        return from_rules
    try:
        ranked = reasons(bundle, explainer, X)
    except Exception as exc:  # a broken explainer must not break /predict
        log.error("explainer failed in /predict: %s", type(exc).__name__)
        return from_rules
    return actions_from_reasons(ranked.items()) or from_rules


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
        if bundle.model_type == "mlp":
            # The first PermutationExplainer call compiles (about 2 s); pay that at start-up so
            # the first /explain is as fast as the rest (about 0.1 s).
            reasons(bundle, explainer, bundle.background[:1])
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
    app.state.customers = None
    app.state.customer_scores = None  # (model version, rows)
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
    def predict(request: Request, customer: CustomerFeatures, bundle: BundleDep) -> PredictResponse:
        row = customer.model_dump()
        with _INFER_LOCK:  # one lock for scoring and SHAP: queue once, not twice
            X = encode(bundle.preprocessor, pd.DataFrame([row]))
            score = float(predict_proba_encoded(bundle, X)[0])
            level = risk_level(score, bundle.metadata)
            suggestions = _suggest(request.app.state.explainer, bundle, row, level, X)
        (action, reason) = suggestions[0]
        second_action, second_reason = suggestions[1] if len(suggestions) > 1 else (None, None)
        metrics.CHURN_SCORE.labels(bundle.version).observe(score)
        metrics.PREDICTIONS.labels(level, bundle.version).inc()
        metrics.record_business(row, level, action, bundle.version, score)
        metrics.record_drift(row, score, bundle.reference, bundle.version)
        return PredictResponse(
            churn_score=score,
            risk_level=level,
            threshold=bundle.metadata["threshold"],
            model_version=bundle.version,
            suggested_action=action,
            main_reason=reason,
            second_action=second_action,
            second_reason=second_reason,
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

    def get_customers() -> pd.DataFrame:
        path = settings.customers_csv
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="customer list not configured")
        if app.state.customers is None:
            app.state.customers = load_customers(path)
        return app.state.customers

    @app.get("/customers", include_in_schema=False)
    def customers_list(bundle: BundleDep) -> list[dict]:
        """Every customer with score and risk level, highest risk first (cached per model)."""
        customers = get_customers()
        cached = app.state.customer_scores
        if cached is None or cached[0] != bundle.version:
            with _INFER_LOCK:
                cached = (bundle.version, score_customers(bundle, customers))
            app.state.customer_scores = cached
        return cached[1]

    @app.get("/customers/{customer_id}", include_in_schema=False)
    def customer_detail(customer_id: str) -> dict:
        fields = customer_fields(get_customers(), customer_id)
        if fields is None:
            raise HTTPException(status_code=404, detail="customer not found")
        return fields

    @app.get("/ui", include_in_schema=False)
    def ui() -> FileResponse:
        """One page for the care team: score, SHAP waterfall and suggested action."""
        # no-cache: a redeploy must not leave the care team on a stale page
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
