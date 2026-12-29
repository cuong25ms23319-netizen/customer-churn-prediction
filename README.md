# Customer Churn Prediction & Retention (DDM501, Topic 3)

Predict which telco customers are likely to churn, explain the score, suggest a retention action,
and run it as a monitored, versioned service: E00 baseline + 5 experiments (the production model
is E07, a neural network distilled from a pretrained tabular transformer), one FastAPI service,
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
The current production model (v5, E07) is a neural bundle, so `/predict` uses the rules and
`main_reason` is empty; `/explain` and `/ui` still show SHAP.
`/ui` is the care-team page: every customer in a list, highest risk first, filterable by risk
level and contract and searchable by ID. Clicking a customer shows the score, suggested action,
main reason and SHAP waterfall, and a what-if form (change the contract or plan and re-score). The
list comes from `GET /customers` (the CSV in `CUSTOMERS_CSV`, scored once per model version;
gender, SeniorCitizen and Churn are never returned) and does not count in the business metrics; a
click calls `/predict`, so it does.

## Quickstart

Fresh clone (needs Python 3.11, Docker, internet):

```bash
cp .env.example .env                  # MODEL_VERSION=v5
make setup data train up smoke        # trains v5: E00-E04 and E07 (production)
make train VERSION=v1 MODEL=xgb       # optional: the XGBoost bundle used for rollback
```

Or skip training and use the published bundles (`models/` is not in git): download
`churn-model-v5.tar.gz` and `churn-model-v1.tar.gz` from the GitHub release `models-v5` into
`dist/`, then `make model-install` (checks them against `deploy/model-release.sha256` and unpacks
them into `models/`) and `make up`. After training a new bundle, `make model-pack` builds the
archives and the checksum file for the next release.

`make train` does not need TabICL: the teacher's scores for the train split are committed in
`splits/teacher_tabicl_split_v1.json`. To recompute them, see `scripts/distill_teacher.py`.

| URL | Service |
| --- | --- |
| http://localhost:8000/docs | API (Swagger) |
| http://localhost:5001 | MLflow (host port 5001; 5000 is AirPlay on macOS) |
| http://localhost:9090/alerts | Prometheus alerts |
| http://localhost:9093 | Alertmanager: firing alerts; sends them to Telegram when a bot token is set ([docs/ALERT_RUNBOOK.md](docs/ALERT_RUNBOOK.md)) |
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
down smoke load demo-warmup switch promcheck promtest freeze distill dl-research`; automation: `registry register promote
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
│   ├── train.py            experiments E00–E04 and E07 (distilled MLP-PLR), champion choice, gate, bundle export
│   ├── evaluate.py         calibration, threshold, bootstrap CIs, fairness, the one-time test run
│   ├── bundle.py           save / load / score a model bundle (models/<version>/)
│   ├── explain.py          SHAP on the log-odds scale
│   ├── rules.py            suggested action from the main SHAP reason
│   ├── campaign.py         retention campaign costs (profit report and dashboard)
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
├── splits/                 split_v1.json: frozen row ids of train / val / test;
│                           teacher_tabicl_split_v1.json: TabICL soft labels for E07
├── models/                 trained bundles (not in git; `make train` or `make fetch-model`)
├── scripts/                one-off and operational scripts
│   ├── download_data.py    fetch the IBM CSV and check its hash
│   ├── profit_curve.py     threshold by profit          ─┐
│   ├── survival_curve.py   Kaplan–Meier by contract       │ analysis reports,
│   ├── shap_report.py      SHAP summary and senior gap    │ validation data only
│   ├── try_anomaly.py      E05 autoencoder, E06 OC-SVM  ─┘
│   ├── oneclass_contrastive.py  one-class + contrastive research (CV, no test)
│   ├── distill_teacher.py  TabICL out-of-fold scores for the train split (needs `tabicl`)
│   ├── distill_benchmark.py  E07 vs XGBoost on 10 CV folds, with fair baselines
│   ├── error_analysis.py   error overlap, segments, learning curves, call budgets (CV)
│   ├── build_dashboard.py  generate the Grafana dashboard JSON
│   ├── score_portfolio.py  score every customer through the API (dashboard business row)
│   ├── load_test.py        p95 latency check
│   ├── drift_traffic.py    normal or shifted traffic for the drift demo
│   ├── switch_model.sh     change the served model version (manual rollback)
│   ├── deploy_agent.sh     pull-based deploy with automatic rollback
│   └── smoke.sh, demo_traffic.sh, make_*.py
├── monitoring/
│   ├── prometheus/         scrape config, alert and PSI rules, rule tests
│   └── grafana/            provisioning and the dashboard
├── deploy/production.env   desired production state (image tag, model alias)
├── tests/                  unit, data, model, integration, ops; real/ needs the real CSV
├── reports/                experiment tables, metrics, fairness, load test, figures
├── notebooks/              churn_story.ipynb, the data story
├── docs/
│   ├── MODEL_CARD.md, RELEASES.md, DEMO_SCRIPT.md, SOLUTION.md, ALERT_RUNBOOK.md
│   ├── evidence/           Grafana screenshots used in this README
│   └── presentation/       slides, speaker transcript, MLflow flow diagrams, Q&A
├── .github/workflows/      ci.yml (lint, tests, image smoke), release.yml (publish image),
│                           deploy.yml (deploy rehearsal), retrain.yml (continuous training
│                           on a self-hosted runner, docs/CT_GITHUB_ACTIONS.md)
├── Dockerfile, docker-compose.yml, Makefile
└── requirements.txt, requirements-dev.txt, constraints.txt, pyproject.toml
```

## Results

Validation split (n = 1056), official `v5` run (`make train VERSION=v5` in the trainer container,
2026-12-19, `reports/metrics_val.json`). E00–E04 reproduce the `v1` run of 2026-12-01 exactly.
Brier is in-sample (Platt fitted on the same split).

| Exp | Model (imbalance handling) | Val AP | Val ROC-AUC | Val F1 @ threshold | Lift@10% | Test AP (95% CI) |
| --- | --- | --- | --- | --- | --- | --- |
| E00 | prior baseline | 0.265 | 0.500 | n/a | 1.17 | 0.265 [0.238, 0.293] |
| E01 | logistic regression (class weight) | 0.641 | 0.839 | 0.628 | 2.63 | 0.649 [0.587, 0.703] |
| E02 | XGBoost (scale_pos_weight) | 0.668 | 0.846 | 0.640 | 2.70 | 0.659 [0.601, 0.714] |
| E03 | MLP, standard BCE (3 seeds) | 0.656 ± 0.011 | 0.839 | 0.633 | 2.81 | 0.650 [0.592, 0.703] |
| E04 | MLP, weighted BCE (3 seeds) | 0.650 ± 0.009 | 0.835 | 0.626 | 2.81 | 0.652 [0.593, 0.705] |
| **E07** | **MLP-PLR × 5, distilled from TabICL (production, `v5`)** | **0.669** | **0.848** | **0.643** | **2.74** | not run (test locked) |
| E05 | Autoencoder (reconstruction, research) | 0.283 | 0.502 | n/a | 1.00 | not run (test locked) |
| E06 | One-Class SVM (one-class, research) | 0.282 | 0.506 | n/a | 1.21 | not run (test locked) |

E05 and E06 are research experiments (`make anomaly`, `reports/anomaly_baselines.md`,
`reports/experiments_research.csv`): trained on non-churners of the train split only, scored on
validation, never on the locked test split.

**Production model: E07.** The course asks for a deep learning model. E07 is knowledge
distillation: TabICL, a pretrained tabular transformer, scores every training customer
out-of-fold (`scripts/distill_teacher.py`, output committed in `splits/`), and five MLPs with
periodic numeric embeddings (MLP-PLR, one per seed) learn those scores instead of the 0/1 labels.
The bundle serves the mean of the five logits. TabICL itself is not served: it needs the training
set at prediction time and takes seconds on CPU.

Evidence (`make distill`, `reports/distillation.md`; 2 × 5-fold CV on train + val, test not used):

| Model | CV AP | CV ROC-AUC |
| --- | --- | --- |
| TabICL, used directly (teacher) | 0.673 | 0.853 |
| **E07: MLP-PLR × 5, distilled** | **0.672** | **0.852** |
| XGBoost, tuned (18 configs) | 0.668 | 0.850 |
| MLP-PLR × 5 on 0/1 labels | 0.667 | 0.849 |
| XGBoost, production config, 5 seeds | 0.665 | 0.849 |
| XGBoost, production config, 1 seed | 0.657 | 0.847 |

How to read it: E07 has the highest AP of the models that can be served, but the gain over a
tuned XGBoost is +0.005 AP with a corrected 95% interval of [−0.007, +0.017]. The data supports
"on par with XGBoost, slightly higher on average", not "better". An XGBoost student taught by the
same TabICL scores reaches the same AP (0.672), so the gain comes from the teacher's soft labels.
E07 was chosen because it is the deep learning model that matches or exceeds every baseline;
XGBoost `v1` stays as the baseline and the rollback target (`make switch VERSION=v1`).

Champion rule: `--model auto` exports the experiment named in `configs/train.yaml`
(`selection.production: E07`), which the CV study above decided. When the teacher scores are
missing or cover under 90% of the training rows, E07 is skipped and the older rule applies: best
validation AP, simplest model within 0.01. A retrain (`make retrain`) trains E07 only: TabICL
first scores the new training customers (`src/churn/teacher.py`), so coverage stays at 100%. `v5` threshold: 0.366. Earlier deep learning benchmark (FT-Transformer, TabM, TabPFN v2):
`make dl-research`, `reports/dl_research.md`.

Test split (n = 1057), evaluated once on 2026-12-05 (`make evaluate-test VERSION=v1`,
`reports/test_metrics.json`, 95% bootstrap CIs), for E00–E04 only. XGBoost `v1` (E02) at threshold 0.321: ROC-AUC 0.837
[0.811, 0.860], precision 0.528, recall 0.736, F1 0.615, lift@10% 2.96 [2.61, 3.30], Brier 0.139
[0.127, 0.150]. All three targets are met: Brier <= 0.145, Brier skill 0.29 >= 0.25, lift@10%
>= 2.5. Test AP (0.659) is close to validation AP (0.668); the CIs of all four experiments
overlap, so the test set does not separate them. E07 was built after that run and has not been
scored on the test split: the split is used once, and its interval (about ±0.06 AP) could not
confirm a 0.005 gain anyway. Fairness: for XGBoost `v1`, validation + test pooled
(`reports/fairness_test.md`), SeniorCitizen FPR gap +0.16 [+0.09, +0.23], flagged; for E07 on
validation (`reports/fairness_val.md`) the same gap is +0.18 [+0.09, +0.28], also flagged.
Details: [docs/MODEL_CARD.md](docs/MODEL_CARD.md), `reports/experiments.csv`,
`reports/feature_ablation.md`, `reports/fairness_val.md`, `reports/fairness_test.md`.

**SHAP** (`make shap`, `reports/shap_report.md`, validation split, `v5`): contract type, tenure,
internet service, total charges and monthly charges drive the model most. Tenure stops pushing
risk up from about month 26. Among customers who did not churn, seniors score higher mainly
through contract, internet service and monthly charges, not age (the model never sees age): this
explains the SeniorCitizen FPR gap below. XGBoost `v1` gave the same top three drivers.

**Threshold by profit** (`make profit`, `reports/profit_curve.md`, validation split): assume a
call costs $10 plus one month's bill as a retention offer, 30% of called churners stay, and a
kept customer is worth 12 months of `MonthlyCharges`. Profit vs doing nothing: calling everyone
≈ $0, the current threshold 0.37 → $26,649 (330 calls), the best threshold 0.27 → $26,774. The
curve is flat over that range, so the F1-based threshold is already close to the best. If only
20% stay, the best threshold moves to 0.45 and earns $9,883 vs $8,429 at 0.37. The costs are
illustrative and the numbers are optimistic (threshold and calibration were fitted on the same
split).

**Compared with published work.** Studies on the same IBM Telco data with a clean train/test
split usually report ROC-AUC around 0.84–0.85; ours is 0.848 for E07 on validation (0.852 in CV)
and, for XGBoost `v1`, 0.846 on validation and 0.837 on test.
Results above 0.9 usually come from oversampling (SMOTE) before the split or from leakage. Profit
as the selection criterion follows the churn literature (EMPC: Verbraken et al., IEEE TKDE 2013;
ProfTree: Höppner et al., EJOR 2020); we use a simpler fixed-cost version.

**Tried and not used.**

- Churn as anomaly detection, E05 autoencoder and E06 One-Class SVM (`make anomaly`,
  `reports/anomaly_baselines.md`): trained on non-churners only, they reach validation ROC-AUC
  0.50–0.51 (Isolation Forest 0.41) vs 0.846 for XGBoost. Churners are not unusual customers: new month-to-month
  customers are common and often leave.
- One-class + contrastive learning (`make oneclass-cl`, `reports/oneclass_contrastive.md`):
  Deep SVDD, L_OC + λ·L_CL (λ = 0.1, 1, 10), two-stage contrastive + OC-SVM, Deep SAD and
  supervised contrastive, on the same 10 CV folds as the deep learning study. The contrastive
  term does stop the representation collapse, but the best no-label variant reaches AP 0.31
  (random 0.265) against 0.657 for XGBoost; Deep SAD and supervised contrastive do not beat
  XGBoost either. Contrastive
  pre-training only helps with 100–200 labelled customers (+0.01 AP over logistic regression).
- SupCon + distillation (`reports/supcon_kd.md`, `make supcon-kd`): seven contrastive variants on
  top of E07, none better (all within 0.002 AP). Related papers: `docs/RELATED_WORK.md`.
- Class imbalance (`reports/imbalance.md`, `make imbalance`): weights, focal loss, resampling and
  SMOTE were compared on the CV folds. None improves AP; they only shift the threshold and distort
  the probabilities, so the 26.5% churn rate is handled by the metric (AP), Platt calibration and
  the threshold. SMOTE before the split inflates AP from 0.66 to 0.90.

**How long customers stay** (`make survival`, `reports/survival.md`, Kaplan–Meier on the train
split): 69% of month-to-month customers are still there after 12 months and 57% after 24; one- and
two-year contracts stay at 98–100%. This supports "offer a longer contract" as the main action.
Descriptive only: the data is a single snapshot.

**Campaign view.** The dashboard row "Business impact" applies the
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
- Alerts (Prometheus evaluates, Grafana only displays `ALERTS`): `ApiDown` (`up == 0` for 15s, API scraped every 5s),
  `HighErrorRate` (5xx ratio on `/predict` + `/explain` > 1% for 1m), `FeatureDrift` / `ScoreDrift`
  (PSI > 0.2 vs the training reference, 15m window, at least 100 requests), `RetrainFailed`,
  `DeployFailed`. Rules are unit-tested with `promtool test rules` (`make promtest`, CI).
  What to do when one fires: [docs/ALERT_RUNBOOK.md](docs/ALERT_RUNBOOK.md) (Vietnamese).
- Dashboard (Grafana `http://localhost:3000`, one dashboard, **Churn API**, generated by
  `scripts/build_dashboard.py`; edit the script, not the JSON). Rows: KPI cards, risk mix,
  business impact, service performance (latency vs SLO, error rate, status codes), model and
  platform (model timeline, firing alerts, resources), drift and automation. The business impact
  row (customers scored, high-risk customers, monthly revenue at risk, campaign cost and expected
  profit, recommended actions) gets its data from scoring the customer list through the API:
  `python scripts/score_portfolio.py` (no customer IDs or sensitive columns are sent).
- Drift metrics: `churn_feature_bin_total{feature,bin}`, `churn_feature_reference_share{feature,bin}`;
  recording rule `churn:feature_psi:15m`.
- Business metrics (labels are categories only, never a customer ID):
  `churn_segment_predictions_total{risk_level,contract,tenure_band}`,
  `churn_scored_monthly_charges_total{risk_level,contract}`,
  `churn_suggested_actions_total{action,risk_level}`, `model_validation_metric{metric}`.
- Evidence screenshots: `docs/evidence/`. Measured fire / resolve times:
  [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md). Load test: [reports/load_test.md](reports/load_test.md)
  (`v5`: p95 91.6 ms, 126 requests/s, 0 errors on 2026-12-19; XGBoost `v1` with SHAP-based actions:
  83.2 ms on 2026-12-07).

## MLOps automation

| Piece | How | Run |
| --- | --- | --- |
| Model registry | MLflow registry `churn-model`; every bundle is a version; alias `champion` = what production serves, `challenger` = newest gated model. Fetch verifies golden rows. | `make registry`, `make promote MV=4 REASON="..."`, `make fetch-model` |
| Run artifacts | Each champion run carries `model_card.md`, data lineage (source sha256, split, schema), config, validation plots (PR, calibration, confusion matrix, threshold sweep), SHAP, fairness and the locked test results. Training logs them; older runs are backfilled without retraining. | `make mlflow-artifacts VERSION=v1` |
| Drift detection | Each bundle stores `reference.json` (training deciles, category shares, validation score distribution; aggregates only). The API counts requests into the same bins; Prometheus computes PSI per field. Measures input and score drift, not accuracy (no labels after serving). | `make drift-demo MODE=drift` (alert fires in ~2 min), `python -m churn.drift report --version v1 --csv <file>` |
| Scheduled retrain | `retrainer` service (profile `ops`), Mondays 02:00 UTC. No-op unless `data/incoming/*.csv` changed. Quality gate vs the champion on the same validation set (AP within 0.01, senior FPR gap not worse by > 0.05, golden rows). Passing model becomes `challenger`; a person promotes. The test split stays locked. | `make retrainer`, `make retrain`, demo data: `python scripts/make_incoming_sample.py`; from GitHub: Actions → retrain (`retrain.yml`, self-hosted runner, see `docs/CT_GITHUB_ACTIONS.md`) |
| Automatic deploy | GitOps, pull-based: `deploy/production.env` (image tag + model alias) on `main` is the desired state. `scripts/deploy_agent.sh` (cron, every 5 min) resolves the alias, recreates `api`, checks `/ready` and the smoke test, and rolls back on failure. `release.yml` can open the deploy PR (`AUTO_DEPLOY_PR=true`). | `make deploy-once`; `make update-model` serves the current `champion` without git; `make demo-console` gives a page with one button per demo step; cron line in the script header |

Automation status (last retrain, last deploy) is exported by `ops-exporter` and shown in the
"Drift & automation" row of the Churn API dashboard.

## Rollback

```bash
make switch VERSION=v1     # back to XGBoost: checks models/v1/metadata.json, rewrites .env,
                           # restarts api, asserts /ready reports v1, appends a row to
                           # docs/RELEASES.md. `make switch VERSION=v5` returns to E07.
```

Code rollback: set `IMAGE_TAG=<previous sha>` in `.env` and `docker compose up -d --wait api`.
Never export `MODEL_VERSION` in the shell; `.env` is the release manifest. After every release,
`release.yml` runs `.github/workflows/deploy.yml` as a rehearsal on a hosted runner (pull the new
image, start it, smoke test it); the deploy PR is opened only if the rehearsal passes.

## Responsible AI

- Fairness: SeniorCitizen FPR gap flagged and reported, gender gaps inconclusive; the retrain gate
  rejects a model that widens the senior gap (`reports/fairness_val.md`).
- Explainability: SHAP per customer in `/explain` and `/ui` (`reports/shap_report.md`).
- Data privacy and ethical considerations: [docs/MODEL_CARD.md](docs/MODEL_CARD.md#data-privacy)
  (data minimisation, no IDs or protected attributes in model inputs, metrics or responses;
  human in the loop; known gaps such as missing auth and TLS).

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
| Nguyễn Huy Cường (lead) | modeling, deep learning, CT | XGBoost baseline, TabICL teacher, distilled MLP-PLR v5, experiments, MLflow registry, retrain |
| Lê Lâm Vĩnh | business value, responsible AI | EDA, profit and budget analysis, SHAP, fairness, model card, slides |
| Nguyễn Đức Minh Khoa | MLOps platform | data pipeline, tests, Docker, CI/CD, API, monitoring, alerting, deploy and rollback |

Full roles and responsibilities: [CONTRIBUTING.md](CONTRIBUTING.md).
