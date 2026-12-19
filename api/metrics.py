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

# Business metrics for the dashboard's business row. Labels are low-cardinality categories only,
# never a customer identifier.
SEGMENT_PREDICTIONS = Counter(
    "churn_segment_predictions",
    "Served predictions by risk level, contract type and tenure band",
    ["risk_level", "contract", "tenure_band", "model_version"],
)
MONTHLY_CHARGES = Counter(
    "churn_scored_monthly_charges",
    "Sum of MonthlyCharges of scored customers (revenue exposure), by risk level and contract",
    ["risk_level", "contract", "model_version"],
)
ACTIONS = Counter(
    "churn_suggested_actions",
    "Suggested retention actions handed to the care team",
    ["action", "risk_level", "model_version"],
)
CAMPAIGN_COST = Counter(
    "churn_campaign_cost_dollars",
    "Cost of calling every medium/high-risk customer scored (call + offer, src/churn/campaign.py)",
    ["model_version"],
)
CAMPAIGN_SAVED = Counter(
    "churn_campaign_expected_saved_dollars",
    "Revenue expected to be kept by calling them (churn score x success rate x months kept)",
    ["model_version"],
)
MODEL_QUALITY = Gauge(
    "model_validation_metric",
    "Validation metric of the loaded bundle (from metadata.json)",
    ["model_version", "metric"],
)

QUALITY_METRICS = ("ap", "roc_auc", "precision", "recall", "lift_at_10")

# Drift: live requests counted into the bins of the bundle's reference.json; Prometheus compares
# the live shares with the reference shares (PSI recording rules in alerts.yml). Labels are a
# field name and a bin (decile index or category), never a customer value beyond that.
FEATURE_BINS = Counter(
    "churn_feature_bin",
    "Served requests by input field and reference bin (field _score = the churn score)",
    ["feature", "bin", "model_version"],
)
FEATURE_REFERENCE = Gauge(
    "churn_feature_reference_share",
    "Share of each bin in the training reference of the loaded bundle",
    ["feature", "bin", "model_version"],
)


def init_drift(version: str, reference: dict | None) -> None:
    if not reference:
        return
    for feature, spec in reference["features"].items():
        for bin_, share in spec["shares"].items():
            FEATURE_REFERENCE.labels(feature, bin_, version).set(float(share))
            FEATURE_BINS.labels(feature, bin_, version).inc(0)


def record_drift(row: dict, score: float, reference: dict | None, version: str) -> None:
    if not reference:
        return
    from churn.drift import bin_row

    for feature, bin_ in bin_row(row, score, reference).items():
        FEATURE_BINS.labels(feature, bin_, version).inc()


def tenure_band(tenure: int) -> str:
    if tenure <= 6:
        return "0-6 months"
    if tenure <= 24:
        return "7-24 months"
    return "25+ months"


def record_business(row: dict, level: str, action: str, version: str, score: float) -> None:
    from churn import campaign

    contract = str(row["Contract"])
    monthly = float(row["MonthlyCharges"])
    SEGMENT_PREDICTIONS.labels(level, contract, tenure_band(int(row["tenure"])), version).inc()
    MONTHLY_CHARGES.labels(level, contract, version).inc(monthly)
    ACTIONS.labels(action, level, version).inc()
    if level != "low":  # above the threshold: the care team would call this customer
        CAMPAIGN_COST.labels(version).inc(campaign.call_cost(monthly))
        CAMPAIGN_SAVED.labels(version).inc(campaign.expected_saved(score, monthly))


CONTRACTS = ("Month-to-month", "One year", "Two year")
RISK_LEVELS = ("low", "medium", "high")
TENURE_BANDS = ("0-6 months", "7-24 months", "25+ months")


def init_business_series(version: str) -> None:
    """Create every business series at 0 when a bundle loads.

    Prometheus' increase() cannot count the first value of a series it has never seen at 0, so
    without this the first scoring run after a restart would be under-counted on the dashboard.
    """
    from churn import rules

    actions = (
        rules.ROUTINE,
        rules.LONGER_CONTRACT,
        rules.BETTER_PLAN,
        rules.ONBOARDING,
        rules.TECH_SUPPORT,
        rules.DEFAULT,
        rules.AUTO_PAY,
    )
    for level in RISK_LEVELS:
        for contract in CONTRACTS:
            MONTHLY_CHARGES.labels(level, contract, version).inc(0)
            for band in TENURE_BANDS:
                SEGMENT_PREDICTIONS.labels(level, contract, band, version).inc(0)
        for action in actions:
            ACTIONS.labels(action, level, version).inc(0)
        PREDICTIONS.labels(level, version).inc(0)
    CAMPAIGN_COST.labels(version).inc(0)
    CAMPAIGN_SAVED.labels(version).inc(0)


def set_model_quality(version: str, metrics_val: dict) -> None:
    for name in QUALITY_METRICS:
        if metrics_val.get(name) is not None:
            MODEL_QUALITY.labels(version, name).set(float(metrics_val[name]))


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
