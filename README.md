# Customer Churn Prediction & Retention (DDM501, Topic 3)

Predict which telco customers are likely to churn, explain the score, suggest a retention action,
and run it as a monitored, versioned service: E00 baseline + 4 experiments, one FastAPI service,
one Docker Compose stack (api, mlflow, prometheus, grafana + `trainer` profile), one CI/CD pipeline,
one Grafana dashboard. Build contract: [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md).

## Problem

A telco wants to rank customers by churn risk so a retention team can call the right ones first.
Input: 17 account and service fields of one customer. Output: calibrated `churn_score`,
`risk_level` (low / medium / high), the decision `threshold`, the serving `model_version` and a
`suggested_action`. `/explain` returns the top SHAP contributions on the log-odds scale.

## Quickstart

Fresh clone (needs Python 3.11, Docker, internet):

```bash
cp .env.example .env
make setup data train up smoke
```

| URL | Service |
| --- | --- |
| http://localhost:8000/docs | API (Swagger) |
| http://localhost:5001 | MLflow (host port 5001; 5000 is AirPlay on macOS) |
| http://localhost:9090/alerts | Prometheus alerts |
| http://localhost:3000 | Grafana, dashboard "Churn API" (admin / `GF_SECURITY_ADMIN_PASSWORD`) |

Offline development (no Docker):

```bash
make setup && make lint && make test        # synthetic fixtures only
make data                                   # downloads + verifies the IBM CSV
make train-local VERSION=dev1 MODEL=xgb     # development check; never v1/v2
MODEL_VERSION=dev1 .venv/bin/uvicorn api.main:app --port 8000
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' --data @examples/customer.json
```

Makefile targets: `setup data lint test test-real fixture train-local train evaluate-test build up
down smoke load demo-warmup switch promcheck freeze`.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) (component and `/predict` sequence diagrams, bundle
contract, release model). Code: `src/churn` (data, features, train, evaluate, bundle, explain,
rules), `api/` (FastAPI app), `monitoring/`, `scripts/`, `.github/workflows/`.

## Results

Validation split (n = 1056), local development run `dev2`; Brier is in-sample (Platt fitted on
the same split). Final `v1` numbers come from `make train VERSION=v1` (`reports/metrics_val.json`).

| Exp | Model | Val AP | Val ROC-AUC | Val F1 @ threshold | Lift@10% | Test AP (95% CI) |
| --- | --- | --- | --- | --- | --- | --- |
| E00 | prior baseline | 0.265 | 0.500 | n/a | 1.17 | TBD |
| E01 | logistic regression | 0.641 | 0.839 | 0.628 | 2.63 | TBD |
| E02 | XGBoost | 0.649 | 0.839 | 0.643 | 2.78 | TBD |
| E03 | MLP (3 seeds) | 0.659 ± 0.007 | 0.839 | 0.631 | 2.81 | TBD |
| E04 | MLP + pos_weight (3 seeds) | 0.650 ± 0.009 | 0.835 | 0.626 | 2.81 | TBD |

Champion rule: best validation AP, simplest model within 0.01 → E02 XGBoost in the `dev2` run,
threshold 0.350. Test numbers are filled once, after the human review, from
`reports/test_metrics.json` (`make evaluate-test`). Details: [docs/MODEL_CARD.md](docs/MODEL_CARD.md),
`reports/experiments.csv`, `reports/feature_ablation.md`, `reports/fairness_val.md`.

## Tests and coverage

`make test` runs ~150 offline tests (unit, data, model, integration) on synthetic fixture bundles
(`test-fixture-{lr,xgb,mlp}`) built by the real training code, with a 75% coverage gate over
`src/churn` + `api` (currently about 93%). `make test-real` checks the real CSV (row counts, split
sizes, preprocessor width). CI also runs a container smoke test and checks that the image contains
no CUDA wheels.

## Monitoring and alert evidence

- Metrics: `http_requests_total{route,method,status}`, `http_request_duration_seconds`,
  `churn_score`, `churn_predictions_total{risk_level,model_version}`, `model_info{model_version}`.
- Alerts (Prometheus evaluates, Grafana only displays `ALERTS`): `ApiDown` (`up == 0` for 1m) and
  `HighErrorRate` (5xx ratio on `/predict` + `/explain` > 1% for 1m).
- Evidence screenshots: `docs/evidence/` (TBD). Measured fire / resolve times:
  [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) (TBD). Load test: `reports/load_test.md` (TBD).

## Rollback

```bash
make switch VERSION=v1     # checks models/v1/metadata.json, rewrites .env, restarts api,
                           # asserts /ready reports v1, appends a row to docs/RELEASES.md
```

Code rollback: set `IMAGE_TAG=<previous sha>` in `.env` and `docker compose up -d --wait api`.
Never export `MODEL_VERSION` in the shell; `.env` is the release manifest. Production deploy is
manual; `.github/workflows/deploy.yml` is a rehearsal on a hosted runner.

## Limitations

- Snapshot data, not a 30-day forecast.
- Single validation split; the calibration Brier on validation is in-sample.
- 71 duplicate feature rows can fall into different splits (`n_dup_features` in `data/manifest.json`).
- 1m alert windows are demo values (5m in production).
- Single container: a few seconds of downtime on a model switch.
- No auth/TLS; no cross-field request validation.
- Deploy is manual; `deploy.yml` is a rehearsal.
- Bundles are reproducible only inside the trainer image.
- Retention suggestions are unproven hypotheses.
- Out of scope: Kubernetes, Postgres, Alertmanager, hyper-parameter search, SMOTE, Streamlit, drift
  detection, batch endpoint, model registry.

## Dataset attribution

IBM Telco Customer Churn sample data from
[IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d)
(Apache-2.0), pinned to commit `1fd6fd70906479be1712e64cfc0ea89f58466629`. The CSV is downloaded by
`make data` and not redistributed in this repository.

## Team contributions

| Member | Area | Main contributions |
| --- | --- | --- |
| TBD (A) | data, tests, CI | TBD |
| TBD (B) | modeling, explain, fairness, rules, model card | TBD |
| TBD (C) | API, Docker, monitoring, release | TBD |
