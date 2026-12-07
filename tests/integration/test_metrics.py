import re

import pytest
from prometheus_client.parser import text_string_to_metric_families


def _has_series(samples, route, status):
    return any(
        s.name == "http_requests_total"
        and s.labels["route"] == route
        and s.labels["status"] == status
        and s.labels["method"] == "POST"
        for s in samples
    )


def _samples(text):
    out = []
    for fam in text_string_to_metric_families(text):
        out.extend(fam.samples)
    return out


def test_route_labels_and_series(make_client, example):
    with make_client("test-fixture-lr") as c:
        assert c.post("/predict", json=example).status_code == 200
        assert c.get("/no/such/path").status_code == 404
        assert c.post("/predict", json={"bad": 1}).status_code == 422
        c.get("/metrics")
        text = c.get("/metrics").text
    samples = _samples(text)
    routes = {s.labels["route"] for s in samples if s.name == "http_requests_total"}
    assert "unmatched" in routes
    assert routes <= {
        "/predict",
        "/explain",
        "/health",
        "/ready",
        "/docs",
        "/ui",
        "/customers",
        "/customers/{customer_id}",
        "unmatched",
    }
    assert "/metrics" not in routes
    assert re.search(r'http_requests_total\{.*route="/predict".*status="422".*\}', text)
    # Pre-initialised at startup, even though no /explain request was made (counters are
    # process-wide, so other tests may already have moved them off 0).
    assert _has_series(samples, "/explain", "503")
    assert _has_series(samples, "/explain", "200")
    assert re.search(r'model_info\{model_version="test-fixture-lr"\} 1\.0', text)
    assert "churn_score_bucket" in text
    assert "churn_predictions_total" in text
    assert "http_request_duration_seconds_bucket" in text


def test_model_info_absent_when_not_loaded(make_client):
    with make_client("missing-version") as c:
        text = c.get("/metrics").text
    assert not [s for s in _samples(text) if s.name == "model_info"]
    assert _has_series(_samples(text), "/predict", "503")


def test_preinitialised_series_start_at_zero():
    from prometheus_client import CollectorRegistry, Counter

    import api.metrics as m

    registry = CollectorRegistry()
    fresh = Counter("http_requests", "x", ["route", "method", "status"], registry=registry)
    original = m.HTTP_REQUESTS
    m.HTTP_REQUESTS = fresh
    try:
        m.init_series()
    finally:
        m.HTTP_REQUESTS = original
    value = registry.get_sample_value(
        "http_requests_total", {"route": "/explain", "method": "POST", "status": "503"}
    )
    assert value == 0.0


def test_business_metrics(make_client, example):
    with make_client("test-fixture-lr") as c:
        body = c.post("/predict", json=example).json()
        text = c.get("/metrics").text
    samples = _samples(text)
    level, action = body["risk_level"], body["suggested_action"]
    seg = [s for s in samples if s.name == "churn_segment_predictions_total"]
    assert any(
        s.labels["risk_level"] == level
        and s.labels["contract"] == example["Contract"]
        and s.labels["tenure_band"] == "0-6 months"
        and s.value >= 1
        for s in seg
    )
    rev = [s for s in samples if s.name == "churn_scored_monthly_charges_total"]
    assert any(
        s.labels["risk_level"] == level and s.value >= example["MonthlyCharges"] for s in rev
    )
    acts = [s for s in samples if s.name == "churn_suggested_actions_total"]
    assert any(s.labels["action"] == action for s in acts)
    quality = {
        s.labels["metric"]
        for s in samples
        if s.name == "model_validation_metric" and s.labels["model_version"] == "test-fixture-lr"
    }
    assert {"ap", "roc_auc", "recall"} <= quality
    for s in seg + rev + acts:
        assert set(s.labels) <= {"risk_level", "contract", "tenure_band", "action", "model_version"}


def test_tenure_band():
    from api.metrics import tenure_band

    assert [tenure_band(t) for t in (0, 6, 7, 24, 25, 72)] == [
        "0-6 months",
        "0-6 months",
        "7-24 months",
        "7-24 months",
        "25+ months",
        "25+ months",
    ]


def test_business_series_preinitialised(make_client):
    with make_client("test-fixture-xgb") as c:
        text = c.get("/metrics").text
    seg = [
        s
        for s in _samples(text)
        if s.name == "churn_segment_predictions_total"
        and s.labels["model_version"] == "test-fixture-xgb"
    ]
    assert len(seg) == 27  # 3 risk levels x 3 contracts x 3 tenure bands


def test_drift_bins_counted_against_reference(make_client, example):
    from churn.drift import bin_row

    with make_client("test-fixture-xgb") as c:
        ref = c.app.state.bundle.reference
        before = _samples(c.get("/metrics").text)
        score = c.post("/predict", json=example).json()["churn_score"]
        after = _samples(c.get("/metrics").text)

    def value(samples, feature, bin_):
        return next(
            (
                s.value
                for s in samples
                if s.name == "churn_feature_bin_total"
                and s.labels["feature"] == feature
                and s.labels["bin"] == bin_
                and s.labels["model_version"] == "test-fixture-xgb"
            ),
            0.0,
        )

    bins = bin_row(example, score, ref)
    for feature in ("Contract", "tenure", "_score"):
        assert value(after, feature, bins[feature]) == value(before, feature, bins[feature]) + 1
    refs = [s for s in after if s.name == "churn_feature_reference_share"]
    assert {s.labels["feature"] for s in refs} == set(ref["features"])
    contract = {s.labels["bin"]: s.value for s in refs if s.labels["feature"] == "Contract"}
    assert abs(sum(contract.values()) - 1) < 1e-9
    assert all("customerID" not in s.labels for s in after)


def test_bundle_without_reference_serves_without_drift(make_client, models_root, tmp_path, example):
    import shutil

    root = tmp_path / "models"
    shutil.copytree(models_root / "test-fixture-lr", root / "test-fixture-lr")
    (root / "test-fixture-lr" / "reference.json").unlink()
    with make_client("test-fixture-lr", root) as c:
        assert c.app.state.bundle.reference is None
        assert c.post("/predict", json=example).status_code == 200


def test_campaign_counts_only_medium_and_high():
    from prometheus_client import CollectorRegistry, Counter

    import api.metrics as m
    from churn import campaign

    registry = CollectorRegistry()
    cost = Counter("cost", "x", ["model_version"], registry=registry)
    saved = Counter("saved", "x", ["model_version"], registry=registry)
    original = m.CAMPAIGN_COST, m.CAMPAIGN_SAVED
    m.CAMPAIGN_COST, m.CAMPAIGN_SAVED = cost, saved
    row = {"Contract": "Month-to-month", "tenure": 3, "MonthlyCharges": 80.0}
    try:
        m.record_business(row, "low", "No action", "v", 0.1)
        m.record_business(row, "high", "Offer a longer contract", "v", 0.8)
    finally:
        m.CAMPAIGN_COST, m.CAMPAIGN_SAVED = original
    assert registry.get_sample_value("cost_total", {"model_version": "v"}) == campaign.call_cost(80)
    assert registry.get_sample_value("saved_total", {"model_version": "v"}) == pytest.approx(
        campaign.expected_saved(0.8, 80)
    )
