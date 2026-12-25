import json

import yaml

from churn.config import REPO_ROOT

MON = REPO_ROOT / "monitoring"


def _yaml(path):
    return yaml.safe_load((REPO_ROOT / path).read_text())


def test_prometheus_and_alerts():
    prom = _yaml("monitoring/prometheus/prometheus.yml")
    assert prom["global"] == {"scrape_interval": "15s", "evaluation_interval": "5s"}
    api_job = next(j for j in prom["scrape_configs"] if j["job_name"] == "churn-api")
    assert api_job["scrape_interval"] == "5s"  # demo value: ApiDown reaches Telegram in ~25 s
    assert prom["rule_files"] == ["/etc/prometheus/alerts.yml"]
    jobs = {j["job_name"]: j["static_configs"][0]["targets"] for j in prom["scrape_configs"]}
    assert jobs == {"churn-api": ["api:8000"], "churn-ops": ["ops-exporter:9101"]}
    targets = prom["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"]
    assert targets == ["alertmanager:9093"]
    alerts = _yaml("monitoring/prometheus/alerts.yml")
    all_rules = [r for g in alerts["groups"] for r in g["rules"]]
    rules = {r["alert"]: r for r in all_rules if "alert" in r}
    records = {r["record"] for r in all_rules if "record" in r}
    assert set(rules) == {
        "ApiDown",
        "HighErrorRate",
        "FeatureDrift",
        "ScoreDrift",
        "RetrainFailed",
        "DeployFailed",
    }
    assert rules["ApiDown"]["for"] == "15s"
    assert rules["HighErrorRate"]["for"] == "1m"
    assert "/predict|/explain" in rules["HighErrorRate"]["expr"]
    assert "churn:feature_psi:15m" in records
    assert "churn:feature_psi:15m" in rules["FeatureDrift"]["expr"]
    # the PSI rule refuses to report on low traffic (no traffic must not look like drift)
    psi = next(r for r in all_rules if r.get("record") == "churn:feature_psi:15m")
    assert "churn:drift_volume:15m >= 100" in psi["expr"]
    assert (MON / "prometheus/tests/drift_test.yml").is_file()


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
    assert {"Most drifted fields (PSI, last 15 min)", "Last retrain", "Last auto-deploy"} <= titles


def test_deploy_desired_state():
    text = (REPO_ROOT / "deploy/production.env").read_text()
    keys = dict(line.split("=", 1) for line in text.splitlines() if line and line[0] != "#")
    assert set(keys) == {"IMAGE_REPO", "IMAGE_TAG", "MODEL_ALIAS"}
    assert keys["MODEL_ALIAS"] in {"champion", "challenger"}
    release = _yaml(".github/workflows/release.yml")
    push = release[True]["push"]  # PyYAML reads the "on" key as True
    assert "deploy/production.env" in push["paths-ignore"]  # a merged deploy PR must not loop


def test_compose():
    compose = _yaml("docker-compose.yml")
    services = compose["services"]
    assert set(services) == {
        "api",
        "mlflow",
        "prometheus",
        "grafana",
        "trainer",
        "retrainer",
        "ops-exporter",
        "alertmanager",
    }
    am = services["alertmanager"]
    assert am["ports"] == ["9093:9093"]
    assert am["environment"]["TELEGRAM_BOT_TOKEN"] == "${TELEGRAM_BOT_TOKEN:-}"  # never in git
    assert services["retrainer"]["profiles"] == ["ops"]
    assert "./ops/status:/app/ops/status:ro" in services["ops-exporter"]["volumes"]
    assert "5001:5000" in services["mlflow"]["ports"]
    for name, svc in services.items():
        deps = svc.get("depends_on", [])
        assert "api" not in deps, name
    assert services["trainer"]["profiles"] == ["train"]
    assert services["api"]["volumes"] == ["./models:/models:ro", "./data/raw:/data:ro"]


def test_env_example_keys():
    keys = {
        line.split("=", 1)[0]
        for line in (REPO_ROOT / ".env.example").read_text().splitlines()
        if "=" in line
    }
    assert keys == {
        "MODEL_VERSION",
        "IMAGE_REPO",
        "IMAGE_TAG",
        "GF_SECURITY_ADMIN_PASSWORD",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
    }


def test_workflows_parse():
    for name in ("ci.yml", "release.yml", "deploy.yml", "retrain.yml", "serve-model.yml"):
        wf = _yaml(f".github/workflows/{name}")
        assert wf["jobs"], name


def test_retrain_runs_only_by_hand_or_schedule():
    """A self-hosted runner must never be started by a pull request (code from forks)."""
    wf = _yaml(".github/workflows/retrain.yml")
    triggers = wf.get("on", wf.get(True))  # PyYAML reads the key `on` as True
    assert set(triggers) == {"workflow_dispatch", "schedule"}
    assert "self-hosted" in wf["jobs"]["retrain"]["runs-on"]
    serve = _yaml(".github/workflows/serve-model.yml")
    assert set(serve.get("on", serve.get(True))) == {"workflow_dispatch"}
    assert "self-hosted" in serve["jobs"]["serve"]["runs-on"]
    for name in ("ci.yml", "release.yml", "deploy.yml"):
        for job in _yaml(f".github/workflows/{name}")["jobs"].values():
            assert "self-hosted" not in str(job.get("runs-on", "")), name


def test_release_rehearses_before_proposing_deploy():
    jobs = _yaml(".github/workflows/release.yml")["jobs"]
    assert jobs["rehearse-deploy"]["uses"] == "./.github/workflows/deploy.yml"
    assert jobs["propose-deploy"]["needs"] == "rehearse-deploy"
    deploy = _yaml(".github/workflows/deploy.yml")
    assert "workflow_call" in deploy[True]


def test_dashboard_business_row():
    dash = json.loads((MON / "grafana/dashboards/churn-api.json").read_text())
    assert [p.name for p in (MON / "grafana/dashboards").glob("*.json")] == ["churn-api.json"]
    titles = {p["title"] for p in dash["panels"]}
    assert {
        "Customers scored",
        "Monthly revenue at risk",
        "Expected profit",
        "Recommended actions (high and medium risk)",
    } <= titles
    exprs = " ".join(t["expr"] for p in dash["panels"] for t in p["targets"])
    for metric in (
        "churn_segment_predictions_total",
        "churn_scored_monthly_charges_total",
        "churn_suggested_actions_total",
        "churn_campaign_cost_dollars_total",
    ):
        assert metric in exprs
    assert "customer" not in exprs.lower().replace("customers", "")
    cells = [(g["x"], g["y"], g["w"], g["h"]) for g in (p["gridPos"] for p in dash["panels"])]
    for a in range(len(cells)):  # no two panels overlap
        for b in range(a + 1, len(cells)):
            (x1, y1, w1, h1), (x2, y2, w2, h2) = cells[a], cells[b]
            assert x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1, (a, b)


def test_dashboards_are_generated_from_script():
    import subprocess
    import sys

    before = {p.name: p.read_text() for p in (MON / "grafana/dashboards").glob("*.json")}
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts/build_dashboard.py")], check=True)
    after = {p.name: p.read_text() for p in (MON / "grafana/dashboards").glob("*.json")}
    assert before == after, "dashboard JSON is stale: run scripts/build_dashboard.py"


def test_alertmanager_sends_to_telegram():
    root = REPO_ROOT / "monitoring/alertmanager"
    raw = (root / "alertmanager.yml").read_text()
    cfg = yaml.safe_load(raw.replace("__RECEIVER__", "telegram").replace("__CHAT_ID__", "-100123"))
    assert cfg["route"]["receiver"] == "telegram"
    tg = {r["name"]: r for r in cfg["receivers"]}["telegram"]["telegram_configs"][0]
    assert tg["chat_id"] == -100123 and tg["send_resolved"] is True
    assert tg["bot_token_file"] == "/tmp/telegram_bot_token" and "bot_token" not in tg
    template = (root / "telegram.tmpl").read_text()
    alerts = _yaml("monitoring/prometheus/alerts.yml")
    names = [r["alert"] for g in alerts["groups"] for r in g["rules"] if "alert" in r]
    for name in names:  # every alert has a title, an impact and an action
        assert template.count(f'"{name}"') == 3, name
    assert tg["parse_mode"] == "HTML" and "| html" in template  # values are escaped
    assert "TELEGRAM_BOT_TOKEN=\n" in (REPO_ROOT / ".env.example").read_text()
