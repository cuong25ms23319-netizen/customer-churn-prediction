# Customer Churn Prediction & Retention (DDM501, Topic 3)

Predict which telco customers are likely to churn, explain the score, suggest a retention action,
and run it as a monitored, versioned service: E00 baseline + 4 experiments, one FastAPI service,
one Docker Compose stack (api, mlflow, prometheus, grafana + `trainer` profile), one CI/CD pipeline,
one Grafana dashboard.

## Problem

A telco wants to rank customers by churn risk so a retention team can call the right ones first.
Input: 17 account and service fields of one customer. Output: calibrated `churn_score`,
`risk_level` (low / medium / high), the decision `threshold`, the serving `model_version` and a
`suggested_action`. `/explain` returns the top SHAP contributions on the log-odds scale.
`suggested_action` follows the customer's main SHAP reason (`main_reason`), e.g. a
month-to-month contract leads to "Discuss a longer-term contract"; low-risk customers, MLP bundles
and customers with no actionable reason fall back to the fixed rules in `src/churn/rules.py`.
`/ui` is the care-team page: every customer in a list, highest risk first, filterable by risk
level and contract and searchable by ID. Clicking a customer shows the score, suggested action,
main reason and SHAP waterfall, and a what-if form (change the contract or plan and re-score). The
list comes from `GET /customers` (the CSV in `CUSTOMERS_CSV`, scored once per model version;
gender, SeniorCitizen and Churn are never returned) and does not count in the business metrics; a
click calls `/predict`, so it does.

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
down smoke load demo-warmup switch promcheck promtest freeze`; automation: `registry register promote
fetch-model drift-backfill drift-demo retrain retrainer deploy-once` (see MLOps automation below).

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) (component and `/predict` sequence diagrams, bundle
contract, release model).
Interactive system diagram (open in a browser; click a component or a flow):
[docs/presentation/system_architecture.html](docs/presentation/system_architecture.html).

## Project structure

```text
.
├── src/churn/              training and model code (installed as the `churn` package)
│   ├── data.py             load the raw CSV, validate it, fixed train/val/test split
│   ├── features.py         the 3 engineered features and the encoder, shared with the API
│   ├── train.py            experiments E00–E04, champion choice, quality gate, bundle export
│   ├── evaluate.py         calibration, threshold, bootstrap CIs, fairness, the one-time test run
│   ├── bundle.py           save / load / score a model bundle (models/<version>/)
│   ├── explain.py          SHAP on the log-odds scale
│   ├── rules.py            suggested action from the main SHAP reason
│   ├── campaign.py         retention campaign costs (profit report and executive dashboard)
│   ├── registry.py         MLflow registry: register, promote, fetch by alias
│   ├── artifacts.py        model card, validation plots and reports attached to the MLflow run
│   ├── drift.py            reference profile and PSI
│   ├── retrain.py          weekly retrain job; produces a challenger, never promotes it
│   ├── ops_status.py       retrain / deploy status exported to Prometheus
│   ├── synthetic.py        fake data and fixture bundles for tests
│   └── config.py           read the YAML configs
├── api/                    FastAPI service
│   ├── main.py             /health /ready /predict /explain /customers /ui /metrics
│   ├── schemas.py          request and response models
│   ├── metrics.py          Prometheus metrics (HTTP, business, drift)
│   ├── customers.py        customer list behind /ui
│   ├── settings.py         environment settings
│   └── static/index.html   care-team page (/ui)
├── configs/                train.yaml (experiments), schema.yaml (data contract), fixture.yaml
├── data/                   manifest.json pins the dataset hash; raw/ is filled by `make data`
├── splits/split_v1.json    frozen row ids of the train / val / test split
├── models/                 trained bundles (not in git; `make train` or `make fetch-model`)
├── scripts/                one-off and operational scripts
│   ├── download_data.py    fetch the IBM CSV and check its hash
│   ├── profit_curve.py     threshold by profit          ─┐
│   ├── survival_curve.py   Kaplan–Meier by contract       │ analysis reports,
│   ├── shap_report.py      SHAP summary and senior gap    │ validation data only
│   ├── try_anomaly.py      E05 autoencoder, E06 OC-SVM  ─┘
│   ├── build_dashboard.py  generate the Grafana dashboard JSON
│   ├── score_portfolio.py  score every customer through the API (executive dashboard)
│   ├── load_test.py        p95 latency check
│   ├── drift_traffic.py    normal or shifted traffic for the drift demo
│   ├── switch_model.sh     change the served model version (manual rollback)
│   ├── deploy_agent.sh     pull-based deploy with automatic rollback
│   └── smoke.sh, demo_traffic.sh, make_*.py
├── monitoring/
│   ├── prometheus/         scrape config, alert and PSI rules, rule tests
│   └── grafana/            provisioning and the two dashboards
├── deploy/production.env   desired production state (image tag, model alias)
├── tests/                  unit, data, model, integration, ops; real/ needs the real CSV
├── reports/                experiment tables, metrics, fairness, load test, figures
├── notebooks/              churn_story.ipynb, the data story
├── docs/
│   ├── MODEL_CARD.md, RELEASES.md, DEMO_SCRIPT.md, SOLUTION_PROPOSAL.md
│   ├── evidence/           Grafana screenshots used in this README
│   └── presentation/       slides, speaker transcript, MLflow flow diagrams, Q&A
├── .github/workflows/      ci.yml (lint, tests, image smoke), release.yml (publish image),
│                           deploy.yml (deploy rehearsal)
├── Dockerfile, docker-compose.yml, Makefile
└── requirements.txt, requirements-dev.txt, constraints.txt, pyproject.toml
```

## Results

Validation split (n = 1056), official `v1` run (`make train VERSION=v1` in the trainer container,
2026-12-01, `reports/metrics_val.json`). Brier is in-sample (Platt fitted on the same split).

| Exp | Model (imbalance handling) | Val AP | Val ROC-AUC | Val F1 @ threshold | Lift@10% | Test AP (95% CI) |
| --- | --- | --- | --- | --- | --- | --- |
| E00 | prior baseline | 0.265 | 0.500 | n/a | 1.17 | 0.265 [0.238, 0.293] |
| E01 | logistic regression (class weight) | 0.641 | 0.839 | 0.628 | 2.63 | 0.649 [0.587, 0.703] |
| E02 | XGBoost (scale_pos_weight) | 0.668 | 0.846 | 0.640 | 2.70 | **0.659 [0.601, 0.714]** |
| E03 | MLP, standard BCE (3 seeds) | 0.656 ± 0.011 | 0.839 | 0.633 | 2.81 | 0.650 [0.592, 0.703] |
| E04 | MLP, weighted BCE (3 seeds) | 0.650 ± 0.009 | 0.835 | 0.626 | 2.81 | 0.652 [0.593, 0.705] |
| E05 | Autoencoder (reconstruction, research) | 0.283 | 0.502 | n/a | 1.00 | not run (test locked) |
| E06 | One-Class SVM (one-class, research) | 0.282 | 0.506 | n/a | 1.21 | not run (test locked) |

E05 and E06 are research experiments (`make anomaly`, `reports/anomaly_baselines.md`,
`reports/experiments_research.csv`): trained on non-churners of the train split only, scored on
validation, never on the locked test split. They did not replace the serving model.

Deep learning follow-up (`make dl-research`, `reports/dl_research.md`): 2 × 5-fold CV on
train + val. Trained neural nets (MLP + numeric embeddings, TabM) only tie XGBoost and
FT-Transformer trails it. Pretrained tabular transformers (TabPFN v2, TabICL) beat it on all
10 folds (+0.016 to +0.017 AP, about 4 SE). XGBoost stays the API champion for latency and exact
SHAP; TabPFN v2 is the candidate for batch scoring.

Champion rule: best validation AP, simplest model within 0.01 → E02 XGBoost (`models/v1`),
threshold 0.321. `models/v2` is the E03 MLP (val AP 0.661, seed 42), kept for the promote /
rollback demo.

Test split (n = 1057), evaluated once on 2026-12-05 (`make evaluate-test VERSION=v1`,
`reports/test_metrics.json`, 95% bootstrap CIs). Champion E02 at threshold 0.321: ROC-AUC 0.837
[0.811, 0.860], precision 0.528, recall 0.736, F1 0.615, lift@10% 2.96 [2.61, 3.30], Brier 0.139
[0.127, 0.150]. All three targets are met: Brier <= 0.145, Brier skill 0.29 >= 0.25, lift@10%
>= 2.5. Test AP (0.659) is close to validation AP (0.668); the CIs of all four experiments
overlap, so the test set does not separate them. Fairness on validation + test pooled
(`reports/fairness_test.md`): SeniorCitizen FPR gap +0.16 [+0.09, +0.23], flagged.
Details: [docs/MODEL_CARD.md](docs/MODEL_CARD.md), `reports/experiments.csv`,
`reports/feature_ablation.md`, `reports/fairness_val.md`, `reports/fairness_test.md`.

**SHAP** (`make shap`, `reports/shap_report.md`, validation split): contract type, tenure,
internet service, tech support and monthly charges drive the model most. Tenure stops pushing risk
up from month 18; monthly charges push it up from roughly $95. Among customers who did not churn,
seniors score higher mainly through contract, internet service and tech support, not age (the
model never sees age): this explains the SeniorCitizen FPR gap below.

**Threshold by profit** (`make profit`, `reports/profit_curve.md`, validation split): assume a
call costs $10 plus one month's bill as a retention offer, 30% of called churners stay, and a
kept customer is worth 12 months of `MonthlyCharges`. Profit vs doing nothing: calling everyone
≈ $0, the current threshold 0.32 → $26,266, the best threshold 0.40 → $26,514. The curve is
flat between about 0.25 and 0.42, so the F1-based threshold is already close to the best. If
only 20% stay, the best threshold moves to 0.42 and earns $9,495 vs $6,487 at 0.32. The costs are
illustrative and the numbers are optimistic (threshold and calibration were fitted on the same
split).

**Compared with published work.** Studies on the same IBM Telco data with a clean train/test
split usually report ROC-AUC around 0.84–0.85; ours is 0.846 (validation) and 0.837 (test).
Results above 0.9 usually come from oversampling (SMOTE) before the split or from leakage. Profit
as the selection criterion follows the churn literature (EMPC: Verbraken et al., IEEE TKDE 2013;
ProfTree: Höppner et al., EJOR 2020); we use a simpler fixed-cost version.

**Tried and not used.**

- Churn as anomaly detection, E05 autoencoder and E06 One-Class SVM (`make anomaly`,
  `reports/anomaly_baselines.md`): trained on non-churners only, they reach validation ROC-AUC
  0.50–0.51 (Isolation Forest 0.41) vs 0.846 for XGBoost. Churners are not unusual customers: new month-to-month
  customers are common and often leave.
- SMOTE: not used; the threshold and Platt calibration already handle the 26% churn rate.

**How long customers stay** (`make survival`, `reports/survival.md`, Kaplan–Meier on the train
split): 69% of month-to-month customers are still there after 12 months and 57% after 24; one- and
two-year contracts stay at 98–100%. This supports "offer a longer contract" as the main action.
Descriptive only: the data is a single snapshot.

**Campaign view.** The Executive dashboard row "Is a retention campaign worth it?" applies the
same cost assumptions (`src/churn/campaign.py`) to every customer scored: customers to call, cost,
expected revenue kept and expected profit. `/predict` also returns a second action
(`second_action`, `second_reason`) when a second actionable reason raises the risk.

**Presentation notebook:** [`notebooks/churn_story.ipynb`](notebooks/churn_story.ipynb) tells the
story above in Vietnamese from the saved reports (no retraining, test split not re-scored).

**Future work.** The actions are hypotheses. Measuring them needs an A/B test (call half of the
high-risk customers) and then an uplift model that targets the customers a call actually changes.

## Tests and coverage

`make test` runs ~200 offline tests (unit, data, model, integration) on synthetic fixture bundles
(`test-fixture-{lr,xgb,mlp}`) built by the real training code, with a 75% coverage gate over
`src/churn` + `api` (currently about 93%). `make test-real` checks the real CSV (row counts, split
sizes, preprocessor width). CI also runs a container smoke test and checks that the image contains
no CUDA wheels.

## Monitoring and alert evidence

- Metrics: `http_requests_total{route,method,status}`, `http_request_duration_seconds`,
  `churn_score`, `churn_predictions_total{risk_level,model_version}`, `model_info{model_version}`.
- Alerts (Prometheus evaluates, Grafana only displays `ALERTS`): `ApiDown` (`up == 0` for 1m),
  `HighErrorRate` (5xx ratio on `/predict` + `/explain` > 1% for 1m), `FeatureDrift` / `ScoreDrift`
  (PSI > 0.2 vs the training reference, 15m window, at least 100 requests), `RetrainFailed`,
  `DeployFailed`. Rules are unit-tested with `promtool test rules` (`make promtest`, CI).
- Dashboards (Grafana `http://localhost:3000`, both generated by `scripts/build_dashboard.py`;
  edit the script, not the JSON):
  - **Churn - Executive** (home page, for the senior management team): customers scored,
    high-risk customers, monthly revenue at risk, risk by contract and tenure, recommended
    actions, trend, model trust (AP, recall, lift) and known issues in plain language. Its data
    comes from scoring the customer list through the API:
    `python scripts/score_portfolio.py` (run daily; no customer IDs or sensitive columns are sent).
  - **Churn API** (operations): KPI cards, risk mix, latency vs SLO, error rate, status codes,
    model timeline, firing alerts, process resources.
- Drift metrics: `churn_feature_bin_total{feature,bin}`, `churn_feature_reference_share{feature,bin}`;
  recording rule `churn:feature_psi:15m`.
- Business metrics (labels are categories only, never a customer ID):
  `churn_segment_predictions_total{risk_level,contract,tenure_band}`,
  `churn_scored_monthly_charges_total{risk_level,contract}`,
  `churn_suggested_actions_total{action,risk_level}`, `model_validation_metric{metric}`.
- Evidence screenshots: `docs/evidence/`. Measured fire / resolve times:
  [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md). Load test: [reports/load_test.md](reports/load_test.md)
  (p95 83.2 ms with SHAP-based actions on 2026-12-07; earlier runs 84–93 ms; 0 errors).

## MLOps automation

| Piece | How | Run |
| --- | --- | --- |
| Model registry | MLflow registry `churn-model`; every bundle is a version; alias `champion` = what production serves, `challenger` = newest gated model. Fetch verifies golden rows. | `make registry`, `make promote MV=4 REASON="..."`, `make fetch-model` |
| Run artifacts | Each champion run carries `model_card.md`, data lineage (source sha256, split, schema), config, validation plots (PR, calibration, confusion matrix, threshold sweep), SHAP, fairness and the locked test results. Training logs them; older runs are backfilled without retraining. | `make mlflow-artifacts VERSION=v1` |
| Drift detection | Each bundle stores `reference.json` (training deciles, category shares, validation score distribution; aggregates only). The API counts requests into the same bins; Prometheus computes PSI per field. Measures input and score drift, not accuracy (no labels after serving). | `make drift-demo MODE=drift` (alert fires in ~2 min), `python -m churn.drift report --version v1 --csv <file>` |
| Scheduled retrain | `retrainer` service (profile `ops`), Mondays 02:00 UTC. No-op unless `data/incoming/*.csv` changed. Quality gate vs the champion on the same validation set (AP within 0.01, senior FPR gap not worse by > 0.05, golden rows). Passing model becomes `challenger`; a person promotes. The test split stays locked. | `make retrainer`, `make retrain`, demo data: `python scripts/make_incoming_sample.py` |
| Automatic deploy | GitOps, pull-based: `deploy/production.env` (image tag + model alias) on `main` is the desired state. `scripts/deploy_agent.sh` (cron, every 5 min) resolves the alias, recreates `api`, checks `/ready` and the smoke test, and rolls back on failure. `release.yml` can open the deploy PR (`AUTO_DEPLOY_PR=true`). | `make deploy-once`; cron line in the script header |

Automation status (last retrain, last deploy) is exported by `ops-exporter` and shown in the
"Drift & automation" row of the Churn API dashboard.

## Rollback

```bash
make switch VERSION=v1     # checks models/v1/metadata.json, rewrites .env, restarts api,
                           # asserts /ready reports v1, appends a row to docs/RELEASES.md
```

Code rollback: set `IMAGE_TAG=<previous sha>` in `.env` and `docker compose up -d --wait api`.
Never export `MODEL_VERSION` in the shell; `.env` is the release manifest. After every release,
`release.yml` runs `.github/workflows/deploy.yml` as a rehearsal on a hosted runner (pull the new
image, start it, smoke test it); the deploy PR is opened only if the rehearsal passes.

## Limitations

- Snapshot data, not a 30-day forecast.
- Single validation split; the calibration Brier on validation is in-sample.
- 71 duplicate feature rows can fall into different splits (`n_dup_features` in `data/manifest.json`).
- 1m alert windows are demo values (5m in production).
- Single container: a few seconds of downtime on a model switch.
- No auth/TLS; no cross-field request validation.
- Automatic deploy targets the single host running Compose (pull agent); there is no separate
  production cluster. `deploy.yml` is a rehearsal on a hosted runner, not a real deploy.
- Drift is measured on inputs and scores only; accuracy after serving needs labels we do not get.
- The public dataset never changes, so retraining is demonstrated with sample files in
  `data/incoming/` built from training rows.
- Bundles are reproducible only inside the trainer image.
- Retention suggestions are unproven hypotheses.
- Out of scope: Kubernetes, Postgres, Alertmanager, hyper-parameter search, SMOTE, Streamlit,
  batch endpoint, canary traffic split.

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
