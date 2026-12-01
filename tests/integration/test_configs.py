import json

import yaml

from churn.config import REPO_ROOT

MON = REPO_ROOT / "monitoring"


def _yaml(path):
    return yaml.safe_load((REPO_ROOT / path).read_text())


def test_prometheus_and_alerts():
    prom = _yaml("monitoring/prometheus/prometheus.yml")
    assert prom["global"] == {"scrape_interval": "15s", "evaluation_interval": "15s"}
    assert prom["rule_files"] == ["/etc/prometheus/alerts.yml"]
    job = prom["scrape_configs"][0]
    assert job["job_name"] == "churn-api" and job["static_configs"][0]["targets"] == ["api:8000"]
    alerts = _yaml("monitoring/prometheus/alerts.yml")
    rules = {r["alert"]: r for g in alerts["groups"] for r in g["rules"]}
    assert set(rules) == {"ApiDown", "HighErrorRate"}
    assert all(r["for"] == "1m" for r in rules.values())
    assert "/predict|/explain" in rules["HighErrorRate"]["expr"]


def test_grafana_provisioning_and_dashboard():
    ds = _yaml("monitoring/grafana/provisioning/datasources/prometheus.yml")
    assert ds["datasources"][0]["uid"] == "prometheus"
    prov = _yaml("monitoring/grafana/provisioning/dashboards/dashboards.yml")
    assert prov["providers"][0]["options"]["path"] == "/etc/grafana/dashboards"
    dash = json.loads((MON / "grafana/dashboards/churn-api.json").read_text())
    assert dash["id"] is None and dash["uid"] == "churn-api"
    assert len(dash["panels"]) >= 7
    for panel in dash["panels"]:
        assert panel["datasource"]["uid"] == "prometheus"
        for target in panel["targets"]:
            assert target["datasource"]["uid"] == "prometheus"
    titles = {p["title"] for p in dash["panels"]}
    assert {"Requests/s by route", "Model version", "Firing alerts"} <= titles


def test_compose():
    compose = _yaml("docker-compose.yml")
    services = compose["services"]
    assert set(services) == {"api", "mlflow", "prometheus", "grafana", "trainer"}
    assert "5001:5000" in services["mlflow"]["ports"]
    for name, svc in services.items():
        deps = svc.get("depends_on", [])
        assert "api" not in deps, name
    assert services["trainer"]["profiles"] == ["train"]
    assert services["api"]["volumes"] == ["./models:/models:ro"]


def test_env_example_keys():
    keys = {
        line.split("=", 1)[0]
        for line in (REPO_ROOT / ".env.example").read_text().splitlines()
        if "=" in line
    }
    assert keys == {"MODEL_VERSION", "IMAGE_REPO", "IMAGE_TAG", "GF_SECURITY_ADMIN_PASSWORD"}


def test_workflows_parse():
    for name in ("ci.yml", "release.yml", "deploy.yml"):
        wf = _yaml(f".github/workflows/{name}")
        assert wf["jobs"], name


def test_executive_dashboard():
    dash = json.loads((MON / "grafana/dashboards/churn-executive.json").read_text())
    assert dash["id"] is None and dash["uid"] == "churn-executive"
    for panel in dash["panels"]:
        assert panel["datasource"]["uid"] == "prometheus"
        for target in panel["targets"]:
            assert target["datasource"]["uid"] == "prometheus"
    titles = {p["title"] for p in dash["panels"]}
    assert {
        "Customers scored",
        "Monthly revenue at risk",
        "Recommended actions (high and medium risk)",
        "Known issues and limits",
    } <= titles
    exprs = " ".join(t["expr"] for p in dash["panels"] for t in p["targets"])
    for metric in (
        "churn_segment_predictions_total",
        "churn_scored_monthly_charges_total",
        "churn_suggested_actions_total",
        "model_validation_metric",
    ):
        assert metric in exprs
    assert "customer" not in exprs.lower().replace("customers", "")


def test_dashboards_are_generated_from_script():
    import subprocess
    import sys

    before = {p.name: p.read_text() for p in (MON / "grafana/dashboards").glob("*.json")}
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts/build_dashboard.py")], check=True)
    after = {p.name: p.read_text() for p in (MON / "grafana/dashboards").glob("*.json")}
    assert before == after, "dashboard JSON is stale: run scripts/build_dashboard.py"
