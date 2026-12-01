import re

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
    assert routes <= {"/predict", "/explain", "/health", "/ready", "/docs", "unmatched"}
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
