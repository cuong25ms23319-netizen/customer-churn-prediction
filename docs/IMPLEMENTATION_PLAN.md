# Implementation Plan — Customer Churn Prediction & Retention (DDM501, Topic 3)

Nov 30, 2026 · consolidates `SOLUTION_PROPOSAL.md` + `docs/reviews/review_{ds,mlops,delivery}.md` · status: approved for build

This file is the single source of truth for the build. Where it differs from the proposal or a review, this file wins. Everything needed to build is restated here; the reviews do not have to be read. Scope is unchanged from the proposal: one dataset, E00 baseline + 4 experiments, one FastAPI service, one Docker Compose stack (api, mlflow, prometheus, grafana + `trainer` profile), one CI/CD pipeline, one dashboard. Not built: Kubernetes, Postgres, Alertmanager, hyper-parameter search, SMOTE, Streamlit, drift worker, batch endpoint, auth/TLS, registry.

Step tags: **[OFFLINE]** runs with no network and no Docker once `make setup` has been done; **[NET]** needs internet; **[DOCKER]** needs a running Docker daemon; **[GH]** needs the GitHub remote / Actions; **[HUMAN]** cannot be done by an agent.

Build-machine facts checked on 2026-11-30: `python3.11` is installed (the default `python3` is 3.14, never use it); Docker CLI is installed but the daemon was not running; `gh` and `promtool` are not installed; GNU Make is 3.81 (no Make 4 features). Every pin in §3.2 exists on PyPI; `torch==2.15.0+cpu` and `xgboost-cpu==3.2.0` have Linux x86_64 and aarch64 wheels; both container image tags exist on Docker Hub; the dataset URL answers 200. Nothing was installed, downloaded or run beyond those lookups.

## 1. Decisions log

### 1.1 Conflicts between reviews (resolved)

| ID | Conflict | Decision | Why |
| --- | --- | --- | --- |
| X1 | Pin set: DS (numpy 1.26, sklearn 1.5, xgboost 2.1, torch 2.5, mlflow 2.19) vs MLOps (numpy 2.4, sklearn 1.9, xgboost 3.2, torch 2.15, mlflow 3.18) | MLOps set (§3.2). If `pip install` cannot resolve, stop and report; never loosen a pin silently. | Only set that was pip-resolved for 3.11 and has a CPU-only wheel strategy; the DS set was explicitly not install-tested. |
| X2 | CPU torch: `--index-url` replacing PyPI (Delivery) vs `--extra-index-url` + `+cpu` pin with platform markers (MLOps); one requirements file incl. dev tools (MLOps) vs runtime/dev split (Delivery) | `--extra-index-url` + markers; split into `requirements.txt` (image) and `requirements-dev.txt` | One runtime file works in Linux amd64/arm64 containers, CI and macOS arm64 venvs; the image stays free of test tools. |
| X3 | Metadata key names (`mlp` vs `arch`, `risk_bands` vs `threshold_high`, `feature_columns` vs `feature_names`, `xgboost` vs `xgb`) | Keys of §2.3: `arch`, `threshold` + `threshold_high` (no `risk_bands`), `raw_columns` / `model_columns` / `feature_names` / `feature_groups`, `model_type` in `lr`/`xgb`/`mlp` | One vocabulary; matches fixture names `test-fixture-{lr,xgb,mlp}`. |
| X4 | SHAP scale: raw logit (MLOps) vs scaled by Platt (DS) | Compute on the raw logit, return `phi = a * phi_raw`, `base = a * base_raw + b` | Contributions must sum to `logit(churn_score)`, the number the user sees. |
| X5 | Category validation: static `Literal` (MLOps) vs enums generated from `schema.yaml` (Delivery) | Static `Literal` types + parity test | Readable Swagger, no file I/O at import; the test gives the same guarantee. |
| X6 | Expected dataset hash stored in `schema.yaml` (Delivery) vs recorded on first download | Recorded on first download into tracked `data/manifest.json`; URL pinned to a commit | `schema.yaml` stays an immutable contract; the manifest is the lock file. |
| X7 | `demo_traffic.sh` (MLOps) vs `demo_errors.sh` + `load_test.py --rps` (Delivery) | One script, `scripts/demo_traffic.sh`; `load_test.py` stays a pure closed-loop load test | Errors come from the missing bundle, not from a different request. |
| X8 | Live demo alert: HighErrorRate (MLOps) vs ApiDown live and HighErrorRate recorded (Delivery) | ApiDown live; HighErrorRate rehearsed and recorded in Phase 3, live only in Q&A | ApiDown needs no traffic and is deterministic inside the 6-minute slot. Both must pass the Phase 3 DoD. |
| X9 | CI/release shape: `workflow_call` + container smoke (MLOps) vs one workflow or `workflow_run`, no container start in CI (Delivery) | `ci.yml` exposes `workflow_call` and runs a container smoke step; `release.yml` calls it and publishes with `needs: ci` | Keeps the proposal's three workflow files; no image without green tests; `CMD` and mounts are executed. |
| X10 | `deploy.yml`: self-hosted runner (MLOps) vs rehearsal on a hosted runner (Delivery) | Hosted-runner rehearsal using the MLOps step sequence (bundle check, `.env` rewrite, `--wait`, version assert) | No self-hosted runner exists; this gives executed CD evidence. README says production deploy is manual. |
| X11 | Gate in `churn.train` (MLOps) vs `evaluate.check_gate` (Delivery); fairness in `fairness.py` (Delivery) vs `evaluate.py` (DS); `predict_proba` returns `float` (Delivery) vs array (DS) | Gate and fairness live in `evaluate.py`; `predict_proba` returns `np.ndarray` of shape `(n,)` | No extra module; one scoring function for API (n=1) and offline evaluation. |
| X12 | Week 1 "no calibration / threshold" (Delivery) vs contract with calibration frozen in week 1 (DS, MLOps) | `fit_platt`, `select_threshold`, `check_gate` are built in Phase 1; MLP, SHAP, rules, bootstrap, fairness in Phase 2 | Avoids placeholder metadata that must be migrated later; the three functions are about 60 lines. |
| X13 | Hard-coded deployment values (MLOps): `MODELS_ROOT` default `/models`, image `ghcr.io/<org>/churn-api` | Code default `MODELS_ROOT=models`, the Dockerfile sets `/models`; Compose uses `image: ${IMAGE_REPO:-churn-api}:${IMAGE_TAG:-local}` | Local runs and CI need no env var; no org name in the repo (workflows set `IMAGE_REPO` from the lower-cased owner). |

### 1.2 Accepted findings (DS = review_ds, ML = review_mlops, DL = review_delivery)

| ID | Decision | Source |
| --- | --- | --- |
| A01 | `scripts/download_data.py` fetches the commit-pinned IBM raw CSV; SHA-256 recorded on first download, verified afterwards; `make data`. | DL-D01 |
| A02 | Raw CSV read with `dtype=str, keep_default_na=False`; blank `TotalCharges` legal only when `tenure == 0` (set to 0.0); any other non-numeric token fails. | DS-F5 |
| A03 | `validate` reports every failed check; exact-count asserts (7,043 / 1,869 / 11) only with `strict=True` on the real file. No de-duplication; `n_dup_features` logged in the manifest and in limitations. | DS §2.1, DS-F17 |
| A04 | Split: sort by `customerID`, stratified, seed 42, sizes 4930 / 1056 / 1057; `splits/split_v1.json` and `data/manifest.json` are tracked. | DS §2.2, DL-D02 |
| A05 | `OneHotEncoder(categories=<schema lists>)`; assert `input_dim == 45`; imputers stay as a guard; all 17 API fields required. | DS-F16, DS-F18 |
| A06 | `charge_ratio = 1.0` when `tenure == 0` or `TotalCharges <= 0`, else formula, clip [0.5, 2.0]. | DS-F11 |
| A07 | `feature_version` + 5 golden rows in metadata; the loader recomputes them and fails on a deviation > 1e-5. | DS-F6 |
| A08 | Every model exposes `predict_logit`; XGBoost early-stopping args go in the constructor; export a refit at `best_iteration + 1`. | DS §2.2, DS-F13 |
| A09 | Candidates E01–E04; MLP compared by mean validation AP over 3 seeds; exported MLP is always seed 42; E00 threshold metrics are `null` ("n/a"). | DS-F14, DS-F18 |
| A10 | Order: select the model on raw-logit AP, fit Platt on validation logits, pick the threshold on calibrated validation scores. Platt is mandatory (`LogisticRegression(C=1e6)`, assert `a > 0`); the `risk_score` fallback is deleted. Validation Brier is labelled "in-sample". The champion never changes after the test run. | DS-F10, DS-F16 |
| A11 | Threshold = max-F1 point among validation thresholds with recall >= 0.70 and precision >= 0.50 (tie: higher threshold); fallback global max F1; report `[t_lo, t_hi]`. | DS-F3 |
| A12 | Risk bands: `low` if `p < threshold`; `high` if `p >= threshold_high`; else `medium`; `threshold_high = max(threshold, P90 of calibrated validation scores)`. | DS-F4 |
| A13 | "Feature ablation", not "proof": ΔAP with a paired bootstrap CI on validation; "no measurable gain" is an accepted result; the 0.01 margin is a tie-break convention. | DS-F7 |
| A14 | Targets: Brier <= 0.145 and Brier skill score vs prior >= 0.25; lift@10% >= 2.5; "met" = the test point estimate meets the target; the CI is always printed. | DS-F15 |
| A15 | Fairness on validation only in Phase 2 (exploratory); the pooled validation + test table is produced inside the single test run, report-only. `evaluate_test` refuses to run twice. Experiment evidence is persisted in tracked `reports/`. | DS-F2, DS §2.2, DL-D21 |
| A16 | SHAP: column-to-feature map built from encoder categories (never string splitting); 20 explainable features; MLP explainer seeded, residual reported instead of asserted. | DS-F9, DS-F12 |
| A17 | The gate is `evaluate.check_gate`, called by `train`; failure exits non-zero and exports nothing; unit-tested in CI. | DL-D18, ML-F24 |
| A18 | The trainer refuses to overwrite `models/<version>/` without `--force`; `v1`/`v2` are produced only by `make train` (trainer container). | ML-F23, DL-D13 |
| A19 | Bundle = 4 files; metadata gains `calibration`, `arch`, `lib_versions`; `background.npy` for every model type; `model.pt` is a `state_dict` loaded with `torch.load(path, map_location="cpu", weights_only=True)`. | DS-F1, ML-F3, ML-F6 |
| A20 | The loader fails (API answers 503) on: missing file or key, `version` != directory name, `input_dim` mismatch, `feature_version` mismatch, categories != `schema.yaml`, golden deviation. A `lib_versions` mismatch only warns. | ML-F22, ML-F23, DS-F6 |
| A21 | `MODELS_ROOT` + `MODEL_VERSION`; `create_app(settings)` factory; bundle loaded in lifespan. The process always starts: on load failure `/ready`, `/predict`, `/explain` return 503 JSON while `/health` and `/metrics` stay 200. | ML-F10, ML-F5 |
| A22 | Metrics middleware: route template or `unmatched`, status recorded in `finally`, `/metrics` is a plain GET route and is not counted; `/predict` and `/explain` series pre-initialised at startup. | ML-F11, ML-F4, DL-D07 |
| A23 | Categories asserted equal across `schema.yaml`, Pydantic `Literal`s and `metadata.json`; the API score equals offline `predict_proba` to 1e-6. | ML-F22, DL-D06 |
| A24 | `pyproject.toml` packages `churn` from `src/`; pytest `pythonpath = ["src", "."]`; image uses `PYTHONPATH=/app/src:/app`; one `add_features` for train and serve. | ML-F12, DL-D12 |
| A25 | Contracts in §2 are frozen in Phase 0. The Phase 1 "stub" is the real app on a fixture bundle with final schemas; only `/explain` (501) and `suggested_action` (constant) are stubbed. | DL-D04 |
| A26 | Fixture bundles are built by the same `churn.train` + `save_bundle` code on 300 synthetic rows, in three types (`lr`, `xgb`, `mlp`); bundle and API tests are parametrized over them. | DL-D05, ML-F14 |
| A27 | CPU-only wheels (`torch==2.15.0+cpu`, `xgboost-cpu` on Linux); `python:3.11-slim`; requirements layer before the source copy; pip and buildx caches in CI. | ML-F7, ML-F18, DL-D11 |
| A28 | MLflow server runs from the project image with `--allowed-hosts`, host port 5001 (5000 is AirPlay on macOS). Healthchecks use `python -c urllib...` (slim has no curl); no service depends on `api`. `ARG GIT_SHA` feeds `metadata.git_sha`. | ML-F8, ML-F9, ML-F17, ML-F19 |
| A29 | Alerts: `rate(...[1m])`, `for: 1m`, `evaluation_interval: 15s`, error rule filtered to `/predict` and `/explain`, proper `groups:` wrapper; 5m is noted as the production value. Demos use continuous traffic (2 req/s), never a burst; `make demo-warmup` fills the panels beforehand. | ML-F1, ML-F2, ML-F4, ML-F20, DL-D07, DL-D08, DL-D09 |
| A30 | Grafana: datasource provisioned with `uid: prometheus`; hand-written dashboard JSON with `"id": null`, `"uid": "churn-api"`; panel 4 is an instant heatmap-format query; panel 6 shows the `model_version` label. | ML-F15, ML-F21 |
| A31 | `ci.yml` adds `docker compose config`, a promtool check, the image build and a container smoke step. | ML-F13, DL-D19 |
| A32 | Deploy and rollback always rewrite `.env`, check `models/<version>/metadata.json`, use `up -d --wait`, then assert `/ready` reports the requested version. Never export `MODEL_VERSION` in the shell. | ML-F16, ML-F23 |
| A33 | The `Makefile` is the only entry point used by README, CI and the demo; `make switch` wraps `scripts/switch_model.sh` and appends a row to `docs/RELEASES.md`. `.gitignore` and `.dockerignore` as in §3.3; data and models reach containers only as volumes. | DL-D13, DL-D09, DL-D23, DL-D02 |
| A34 | Load test: stdlib threads + `httpx`, 10 clients, 10 s warm-up, 60 s measured, writes `reports/load_test.md`, exit 1 if p95 >= 100 ms or any 5xx. | ML-F24, DL-D22 |
| A35 | Coverage gate `--cov-fail-under=75` over `src/churn` + `api`; tests land with the code they test; extra tests for split, threshold picker, 503 without bundle, unknown-path label, config syntax. | DL-D12, DL-D15, DL-D19 |
| A36 | Docs: `ARCHITECTURE.md` with a Mermaid component diagram and a `/predict` sequence diagram; `docs/MODEL_CARD.md`; `docs/DEMO_SCRIPT.md`; `docs/evidence/`; fixed README section list; dataset attribution (IBM repo, Apache-2.0). | DL-D14, DL-D17, DL-D23 |
| A37 | Fresh-clone quickstart is `make setup data train up smoke`; `models/v1` and `models/v2` are attached to the final tag. Wording: "E00 baseline + 4 experiments"; Prometheus evaluates alerts, Grafana only displays `ALERTS`. | DL-D03, DS-F16, ML-F20, DL-D22 |

### 1.3 Rejected or deferred

| Finding | Status | Reason |
| --- | --- | --- |
| DS §2.4 pin set; DL-D06 generated enums; DL-D20 single-workflow release; ML `risk_bands` key and raw-logit SHAP output | rejected | X1, X5, X9, X3, X4. |
| DL-D01 expected hash inside `schema.yaml`, `--skip-download` flag | changed | X6; the manual-copy fallback is `--local <path>`. |
| ML-F16 self-hosted deploy runner | deferred | X10; no host. Listed in limitations. |
| DL-D15/D16/D17 team split, branch protection, doc owners | humans | Not buildable; see §7. |
| Proposal: `PermutationExplainer` as an open alternative | fixed rule | `GradientExplainer` is used. Switch to `PermutationExplainer(seed=42)` only if the Phase 2 MLP case of `test_explain` cannot pass on the pinned versions, and record it in `explain.MLP_EXPLAINER`. |
| HPO, SMOTE, focal loss, isotonic, embeddings, OOF, Streamlit, batch, drift, Postgres, Alertmanager, auth/TLS | out of scope | Unchanged from the proposal; listed in README limitations. |

## 2. Contracts (frozen in Phase 0)

### 2.1 `configs/schema.yaml`

```yaml
# Keep every "No" / "Yes" quoted: PyYAML parses bare No/Yes as booleans.
version: 1
data:
  url: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/1fd6fd70906479be1712e64cfc0ea89f58466629/data/Telco-Customer-Churn.csv
  path: data/raw/telco.csv
  expected: {n_rows: 7043, n_churn: 1869, n_blank_total_charges: 11}
  churn_rate_range: [0.20, 0.35]
raw_columns: [customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines,
  InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies,
  Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, Churn]
id: customerID
target: {name: Churn, negative: "No", positive: "Yes"}
audit_only: {gender: ["Female", "Male"], SeniorCitizen: ["0", "1"]}   # never model inputs, never API fields
numeric_raw:                      # enforced by validation and by Pydantic
  tenure:         {min: 0, max: 72, integer: true}
  MonthlyCharges: {min_exclusive: 0, max: 150}
  TotalCharges:   {min: 0}
categorical:                      # key order = encoder order; values are exact strings
  Partner:          ["No", "Yes"]
  Dependents:       ["No", "Yes"]
  PhoneService:     ["No", "Yes"]
  MultipleLines:    ["No", "No phone service", "Yes"]
  InternetService:  ["DSL", "Fiber optic", "No"]
  OnlineSecurity:   ["No", "No internet service", "Yes"]
  OnlineBackup:     ["No", "No internet service", "Yes"]
  DeviceProtection: ["No", "No internet service", "Yes"]
  TechSupport:      ["No", "No internet service", "Yes"]
  StreamingTV:      ["No", "No internet service", "Yes"]
  StreamingMovies:  ["No", "No internet service", "Yes"]
  Contract:         ["Month-to-month", "One year", "Two year"]
  PaperlessBilling: ["No", "Yes"]
  PaymentMethod:    ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"]
```

Derived lists, fixed in `features.py`:
- Request fields = `raw_columns` in metadata (17, dataset order): `Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges`.
- `model_columns` (20): `tenure, MonthlyCharges, TotalCharges, total_services, support_services, charge_ratio`, then the 14 categoricals in schema order. Encoded width 6 + 39 = 45, float32.
- `SERVICE_COLS` (9): `PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies`; a column counts when its value is not in `{"No", "No internet service", "No phone service"}`. `SUPPORT_COLS` (4): `OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport`; count of `== "Yes"`.

### 2.2 API

Routes: `GET /health`, `GET /ready`, `POST /predict`, `POST /explain`, `GET /metrics`, `GET /docs`. The body of `/predict` and `/explain` is identical: exactly the 17 fields, all required, `extra="forbid"`. Types: `tenure: int` 0..72; `MonthlyCharges: float` in (0, 150]; `TotalCharges: float` >= 0; floats `allow_inf_nan=False`; the 14 categoricals are `Literal[...]` with the lists of §2.1. `/explain` takes the query parameter `top_k` (int 1..20, default 5). `examples/customer.json` (also the Swagger example):

```json
{"Partner": "No", "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
 "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
 "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
 "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 191.0}
```

```text
POST /predict 200  {"churn_score": 0.7812, "risk_level": "high", "threshold": 0.31, "model_version": "v1",
                    "suggested_action": "Discuss a longer-term contract"}
POST /explain 200  {"model_version": "v1", "churn_score": 0.7812, "unit": "log-odds", "base_value": -1.42,
                    "logit": 1.2735, "residual": 0.0, "note": "Model contributions on the log-odds scale; not causes.",
                    "contributions": [{"feature": "Contract", "value": "Month-to-month", "shap": 0.83}]}
GET /ready    200  {"status": "ready", "model_version": "v1"}
GET /ready    503  {"status": "not_ready", "model_version": "v9", "error": "<reason>"}
GET /health   200  {"status": "ok"}
```

- Response values above are illustrative. `/predict` returns exactly those five fields; `churn_score` is the unrounded calibrated probability. `/explain` contributions are sorted by `|shap|` descending and cut to `top_k` (20 possible features).
- An invalid body with a loaded bundle returns 422 (FastAPI default body). With no bundle, `/predict` and `/explain` return 503 `{"detail": "model bundle not loaded"}` from a dependency, even for an invalid body. An explainer failure returns 503 on `/explain` only. Phase 1 only: `/explain` returns 501 `{"detail": "not implemented"}`.
- `risk_level` follows A12. `suggested_action` is the first matching rule; the strings are frozen:

| # | Condition | `suggested_action` |
| --- | --- | --- |
| 1 | `risk_level == "low"` | `Routine care: no retention action needed` |
| 2 | `high` and `Contract == "Month-to-month"` | `Discuss a longer-term contract` |
| 3 | `high` and `MonthlyCharges >= rule_params.monthly_charges_p75` | `Review for a better-fitting service plan` |
| 4 | `tenure <= 6` | `Check onboarding experience` |
| 5 | `TechSupport == "No"` | `Offer tech support services` |
| 6 | otherwise | `Review account with the customer` |

### 2.3 Model bundle `models/<version>/`

| File | Content |
| --- | --- |
| `preprocessor.joblib` | Fitted `ColumnTransformer`; input = the 20 `model_columns`, output `(n, 45)` float32 |
| `model.joblib` or `model.pt` | `lr`: `LogisticRegression`; `xgb`: refit `XGBClassifier`; `mlp`: `state_dict` only |
| `background.npy` | 100 preprocessed train rows, float32, `default_rng(42).choice(n_train, 100, replace=False)` |
| `metadata.json` | Keys below; all required |
| `candidates/` (optional) | Written only by full runs (`--model auto`); ignored by the API loader; read only by `evaluate_test` (§4.5) |

```json
{
  "bundle_format": 1, "version": "v1", "model_type": "lr", "experiment_id": "E01", "feature_version": 1,
  "input_dim": 45, "raw_columns": ["17 names"], "model_columns": ["20 names"],
  "feature_names": ["45 names from get_feature_names_out()"], "feature_groups": ["45 entries, 20 unique"],
  "categories": {"Partner": ["No", "Yes"], "...": "all 14 keys, equal to schema.yaml"},
  "arch": null,
  "calibration": {"method": "platt", "a": 1.0, "b": 0.0},
  "threshold": 0.31, "threshold_high": 0.62, "threshold_rule": "constrained_f1", "threshold_interval": [0.27, 0.36],
  "rule_params": {"monthly_charges_p75": 89.85},
  "metrics_val": {"ap": 0.0, "roc_auc": 0.0, "brier_in_sample": 0.0, "precision": 0.0, "recall": 0.0,
                  "f1": 0.0, "recall_at_10": 0.0, "lift_at_10": 0.0},
  "golden": [{"input": {"...": "the 17 fields"}, "churn_score": 0.123456}],
  "lib_versions": {"python": "", "numpy": "", "pandas": "", "scikit-learn": "", "xgboost": "", "torch": "", "shap": ""},
  "git_sha": "local", "mlflow_run_id": null, "split_id": "split_v1", "seed": 42, "created_at": "2026-12-01T00:00:00Z"
}
```

- `model_type`: `lr` | `xgb` | `mlp`. `arch`: `null` for `lr`/`xgb`, `{"hidden": [64, 32], "dropout": 0.2}` for `mlp`.
- `threshold_rule`: `constrained_f1` | `max_f1`; `threshold_interval` is `null` under `max_f1`. `mlflow_run_id` may be `null`. Numbers above are placeholders.
- `golden`: exactly 5 rows = the first 5 validation rows by sorted `customerID`, with their calibrated scores.
- Scoring: `churn_score = sigmoid(a * predict_logit(x) + b)`.

### 2.4 Environment variables

| Variable | Used by | Default | Notes |
| --- | --- | --- | --- |
| `MODEL_VERSION` | api | none (required) | Must match `^[A-Za-z0-9._-]+$`; unset or invalid means not ready (503), never a crash |
| `MODELS_ROOT` | api, trainer | `models` (image: `/models`) | Bundle directory is `$MODELS_ROOT/$MODEL_VERSION` |
| `LOG_LEVEL` | api | `INFO` | |
| `GIT_SHA` | image | `local` | Build arg; copied into `metadata.git_sha` |
| `MLFLOW_TRACKING_URI` | trainer | unset | `http://mlflow:5000` in Compose. Unset or `--no-mlflow`: no MLflow calls, `mlflow_run_id: null` |
| `IMAGE_REPO`, `IMAGE_TAG` | compose | `churn-api`, `local` | Release sets `ghcr.io/<owner-lowercase>/churn-api` and the full git SHA |
| `GF_SECURITY_ADMIN_PASSWORD` | grafana | `admin` | Local demo only |

`.env.example`: `MODEL_VERSION=v1`, `IMAGE_REPO=churn-api`, `IMAGE_TAG=local`, `GF_SECURITY_ADMIN_PASSWORD=admin`. `.env` is the release manifest and is not tracked.

### 2.5 Metrics

| Metric | Type | Labels | Notes |
| --- | --- | --- | --- |
| `http_requests_total` | Counter | `route`, `method`, `status` | `route` = path template or `unmatched`; `/metrics` not counted |
| `http_request_duration_seconds` | Histogram (default buckets) | `route` | |
| `churn_score` | Histogram, buckets 0.1, 0.2, ... 1.0 | `model_version` | Observed after calibration |
| `churn_predictions_total` | Counter | `risk_level`, `model_version` | |
| `model_info` | Gauge = 1 | `model_version` | Set only after a successful load; absent otherwise |

At app start call `.labels(route, "POST", status).inc(0)` for `route` in `/predict`, `/explain` and `status` in `200`, `503`. Uvicorn runs one worker (no multiprocess mode).

### 2.6 Prometheus and alert rules (final)

`monitoring/prometheus/prometheus.yml`: `global: {scrape_interval: 15s, evaluation_interval: 15s}`; `rule_files: [/etc/prometheus/alerts.yml]`; one scrape config `job_name: churn-api`, `metrics_path: /metrics`, `static_configs: [{targets: ["api:8000"]}]`. `monitoring/prometheus/alerts.yml` in full:

```yaml
groups:
  - name: churn-api
    rules:
      - alert: ApiDown
        expr: up{job="churn-api"} == 0
        for: 1m
        labels: {severity: critical}
        annotations: {summary: churn-api target is down}
      - alert: HighErrorRate
        expr: |
          (
            sum(rate(http_requests_total{job="churn-api",route=~"/predict|/explain",status=~"5.."}[1m]))
            or vector(0)
          )
          /
          clamp_min(sum(rate(http_requests_total{job="churn-api",route=~"/predict|/explain"}[1m])), 0.001)
          > 0.01
        for: 1m
        labels: {severity: warning}
        annotations: {summary: 5xx ratio on /predict and /explain above 1% over 1m}
```

Expected timings (modelled, to be measured in Phase 3): ApiDown fires about 75 s after `stop api`; HighErrorRate fires about 1m25 after the switch to a missing version under continuous traffic and resolves 40–60 s after the fix.

### 2.7 Grafana dashboard `monitoring/grafana/dashboards/churn-api.json`

Hand-written JSON: `"id": null`, `"uid": "churn-api"`, `"title": "Churn API"`, refresh `10s`, every panel `"datasource": {"type": "prometheus", "uid": "prometheus"}`. Logical panel 6 is two Grafana panel objects (7 objects in total).

| # | Title | Type | Query |
| --- | --- | --- | --- |
| 1 | Requests/s by route | timeseries | `sum by (route) (rate(http_requests_total[1m]))` |
| 2 | Error rate % | timeseries | the HighErrorRate ratio of §2.6 without `> 0.01`, `* 100` |
| 3 | p95 /predict (s) | timeseries | `histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{route="/predict"}[5m])))` |
| 4 | churn_score distribution | bargauge | `sum by (le) (increase(churn_score_bucket[1h]))`, instant, `format: heatmap`, legend `{{le}}` |
| 5 | High-risk share | stat | `sum(rate(churn_predictions_total{risk_level="high"}[15m])) / sum(rate(churn_predictions_total[15m]))` |
| 6a | Model version | stat | `model_info`, legend `{{model_version}}`, text mode `name` |
| 6b | Firing alerts | table | `ALERTS{alertstate="firing"}`, instant |

Provisioning: `provisioning/datasources/prometheus.yml` (`apiVersion: 1`; `name: Prometheus`, `uid: prometheus`, `type: prometheus`, `access: proxy`, `url: http://prometheus:9090`, `isDefault: true`) and `provisioning/dashboards/dashboards.yml` (`apiVersion: 1`; provider `type: file`, `options.path: /etc/grafana/dashboards`, `allowUiUpdates: false`).

## 3. Repo layout

### 3.1 File tree

```text
.github/workflows/{ci.yml,release.yml,deploy.yml}
api/{__init__.py,settings.py,schemas.py,metrics.py,main.py}
configs/{schema.yaml,train.yaml,fixture.yaml}
data/manifest.json                      # tracked (written by make data)
data/raw/.gitkeep                       # telco.csv lands here, untracked
docs/{IMPLEMENTATION_PLAN.md,MODEL_CARD.md,RELEASES.md,DEMO_SCRIPT.md}   docs/reviews/ (existing, do not edit)
docs/evidence/.gitkeep                  # NN-what.png screenshots [HUMAN]
examples/{customer.json,customer_low.json}
models/.gitkeep                         # bundles, untracked
monitoring/prometheus/{prometheus.yml,alerts.yml}
monitoring/grafana/provisioning/{datasources/prometheus.yml,dashboards/dashboards.yml}
monitoring/grafana/dashboards/churn-api.json
reports/                                # tracked: metrics_val.json, experiments.csv, feature_ablation.md, fairness_val.md,
                                        # test_metrics.json, fairness_test.md, load_test.md, figures/*.png
scripts/{download_data.py,make_fixture_bundle.py,load_test.py,smoke.sh,switch_model.sh,demo_traffic.sh}
splits/split_v1.json                    # tracked (written by the first training run on real data)
src/churn/{__init__.py,config.py,data.py,features.py,synthetic.py,train.py,evaluate.py,bundle.py,explain.py,rules.py}
tests/conftest.py
tests/unit/{test_features.py,test_split.py,test_threshold.py,test_evaluate.py,test_rules.py}
tests/data/{test_validation.py,test_download.py}
tests/model/{test_bundle.py,test_train.py,test_gate.py,test_explain.py,test_evaluate_test.py}
tests/integration/{test_api.py,test_metrics.py,test_parity.py,test_configs.py}
tests/real/test_real_data.py            # marker "real"; skipped without data/raw/telco.csv
Dockerfile  docker-compose.yml  Makefile  pyproject.toml  requirements.txt  requirements-dev.txt  constraints.txt
.gitignore  .dockerignore  .env.example  README.md  ARCHITECTURE.md  CONTRIBUTING.md  SOLUTION_PROPOSAL.md
```

### 3.2 Dependencies (Python 3.11 everywhere: venv, image, CI)

`requirements.txt`, one requirement per line. First line `--extra-index-url https://download.pytorch.org/whl/cpu`, then the plain pins `fastapi==0.165.0`, `uvicorn==0.54.0`, `pydantic==2.14.4`, `prometheus-client==0.26.0`, `mlflow==3.18.0`, `shap==0.51.0`, `scikit-learn==1.9.1`, `pandas==3.1.1`, `numpy==2.4.6`, `joblib==1.6.0`, `pyyaml==6.0.4`, `matplotlib==3.11.2`, and four marker lines: `torch==2.15.0+cpu ; sys_platform == "linux"`, `torch==2.15.0 ; sys_platform != "linux"`, `xgboost-cpu==3.2.0 ; sys_platform == "linux"`, `xgboost==3.2.0 ; sys_platform != "linux"`.

- `requirements-dev.txt`: `-r requirements.txt`, `pytest==9.2.0`, `pytest-cov==7.0.0`, `httpx==0.29.0`, `ruff==0.17.6`.
- `constraints.txt`: committed with one comment line in Phase 0; filled by `make freeze` (`pip freeze` inside the built image) at the end of Phase 1; used by the Dockerfile and CI (`-c constraints.txt`), not by the macOS venv.
- Version notes: torch 2.15.0 has no macOS x86_64 wheel (Intel Mac users work inside the container); on macOS `xgboost` needs `brew install libomp`; with pandas 3 string columns are not `object` dtype, so cast categoricals with `.astype(object)` before the encoder; do not pass `penalty=` to `LogisticRegression`; do not use `CalibratedClassifierCV(cv="prefit")`.

### 3.3 Config files

- `pyproject.toml`: setuptools; `[project] name = "churn"`, `requires-python = ">=3.11,<3.12"`, no dependencies (the requirements files own them); `[tool.setuptools.packages.find] where = ["src"]`; `[tool.pytest.ini_options] testpaths = ["tests"]`, `pythonpath = ["src", "."]`, `markers = ["real: needs the real dataset"]`, `addopts = "-q -m 'not real'"`; `[tool.coverage.run] source = ["src/churn", "api"]`; `[tool.ruff] line-length = 100`, `target-version = "py311"`, lint select `E, F, I, B, UP`.
- `.gitignore`: `data/raw/*`, `!data/raw/.gitkeep`, `models/*`, `!models/.gitkeep`, `mlruns/`, `mlflow.db`, `.env`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `.ruff_cache/`, `.coverage`, `htmlcov/`, `.venv/`. Tracked on purpose: `data/manifest.json`, `splits/split_v1.json`, `reports/**`, `.env.example`, `constraints.txt`.
- `.dockerignore`: `.git`, `.venv`, `data/`, `models/`, `mlruns/`, `docs/`, `tests/`, `reports/`, `splits/`, `**/__pycache__`.
- `Dockerfile`: `FROM python:3.11-slim`; `ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app/src:/app MODELS_ROOT=/models`; `WORKDIR /app`; copy `requirements.txt constraints.txt`, `pip install -r requirements.txt -c constraints.txt`; then copy `pyproject.toml src/ api/ configs/ scripts/ examples/`; `ARG GIT_SHA=local`, `ENV GIT_SHA=${GIT_SHA}`; `useradd -u 1000 -m app`; `mkdir -p /models /mlflow /app/data /app/reports /app/splits` and `chown -R app` on them and `/app`; `USER app`; `EXPOSE 8000`; exec-form `CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]`. No apt layer.
- `configs/train.yaml`: `seed: 42`; `data: {csv: data/raw/telco.csv}`; `split: {path: splits/split_v1.json, id: split_v1}`; `selection: {tie_margin: 0.01, order: [lr, xgb, mlp]}`; `threshold: {min_recall: 0.70, min_precision: 0.50}`; `gate: {min_val_ap: 0.55}`; `bootstrap: {n_boot: 1000, seed: 42}`; `background: {n: 100, seed: 42}`; `lr: {C: 1.0, class_weight: balanced, max_iter: 1000}`; `xgb: {n_estimators: 400, learning_rate: 0.05, max_depth: 4, subsample: 0.8, colsample_bytree: 0.8, early_stopping_rounds: 50, eval_metric: aucpr, tree_method: hist, n_jobs: 1}`; `mlp: {hidden: [64, 32], dropout: 0.2, lr: 1.0e-3, weight_decay: 1.0e-4, batch_size: 64, max_epochs: 100, patience: 10, seeds: [42, 123, 2026], export_seed: 42}`. `scale_pos_weight` and `pos_weight` are computed as `n_neg / n_pos` from `y_train`, not configured.
- `configs/fixture.yaml`: same keys with `gate.min_val_ap: 0.0`, `xgb.n_estimators: 30`, `xgb.early_stopping_rounds: 5`, `mlp.max_epochs: 5`, `mlp.seeds: [42]`, `bootstrap.n_boot: 50`.

### 3.4 `docker-compose.yml`

Top level: `name: churn`; anchor `x-app: &app` = `{image: "${IMAGE_REPO:-churn-api}:${IMAGE_TAG:-local}", build: {context: ., args: {GIT_SHA: "${GIT_SHA:-local}"}}}`; named volumes `mlflow-data`, `prom-data`, `grafana-data`.

| Service | Image | Command | Environment | Volumes | Ports | Other |
| --- | --- | --- | --- | --- | --- | --- |
| `api` | `*app` | `uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1` | `MODEL_VERSION: ${MODEL_VERSION:?set MODEL_VERSION in .env}`, `MODELS_ROOT: /models` | `./models:/models:ro` | `8000:8000` | `restart: unless-stopped`; healthcheck on `/ready`: interval 10s, timeout 3s, retries 3, start_period 30s |
| `mlflow` | `*app` | `mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:////mlflow/mlflow.db --artifacts-destination /mlflow/artifacts --serve-artifacts --allowed-hosts "mlflow:*,localhost:*,127.0.0.1:*"` | none | `mlflow-data:/mlflow` | `5001:5000` | healthcheck on `:5000/health`: interval 10s, retries 5, start_period 20s |
| `prometheus` | `prom/prometheus:v3.16.0` | image default (do not override) | none | `./monitoring/prometheus:/etc/prometheus:ro`, `prom-data:/prometheus` | `9090:9090` | |
| `grafana` | `grafana/grafana:12.4.16` | image default | `GF_SECURITY_ADMIN_PASSWORD: ${GF_SECURITY_ADMIN_PASSWORD:-admin}` | `./monitoring/grafana/provisioning:/etc/grafana/provisioning:ro`, `./monitoring/grafana/dashboards:/etc/grafana/dashboards:ro`, `grafana-data:/var/lib/grafana` | `3000:3000` | `depends_on: [prometheus]` |
| `trainer` | `*app` | `python -m churn.train --config configs/train.yaml --version v1` | `MLFLOW_TRACKING_URI: http://mlflow:5000`, `MODELS_ROOT: /models` | `./models:/models`, `./data:/app/data`, `./reports:/app/reports`, `./splits:/app/splits` | none | `profiles: ["train"]`; `depends_on: {mlflow: {condition: service_healthy}}` |

- Commands are written in exec (list) form. Healthcheck test: `["CMD", "python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/ready', timeout=2)"]` (port 5000 and `/health` for mlflow); `urlopen` raises on 503.
- No service depends on `api`. `docker compose down -v` deletes MLflow history. Never run two trainers at once (SQLite). On Linux hosts whose uid is not 1000: `chown -R 1000 models data reports splits` once.

### 3.5 Makefile targets

| Target | Command (summary) | Tag |
| --- | --- | --- |
| `setup` | `PYTHON ?= python3.11`; create `.venv` (all other targets call tools from `.venv/bin`); `pip install -r requirements-dev.txt`; `pip install -e . --no-deps`. The Makefile exports `GIT_SHA` from `git rev-parse HEAD`, falling back to `local`. | NET |
| `data` | `python scripts/download_data.py` | NET |
| `lint`, `test`, `test-real` | `ruff check . && ruff format --check .`; `pytest --cov --cov-fail-under=75`; `pytest -m real` (needs `make data`) | OFFLINE |
| `fixture` | `python scripts/make_fixture_bundle.py --out models` | OFFLINE |
| `train-local VERSION=dev1 MODEL=auto` | `python -m churn.train --config configs/train.yaml --version $(VERSION) --model $(MODEL) --no-mlflow`; development check only, never for `v1`/`v2` | OFFLINE after `make data` |
| `train VERSION=v1 MODEL=auto` | `docker compose up -d --wait mlflow`, then `docker compose --profile train run --rm trainer python -m churn.train --config configs/train.yaml --version $(VERSION) --model $(MODEL)` | DOCKER |
| `evaluate-test VERSION=v1` | trainer container: `python -m churn.evaluate --version $(VERSION)` | DOCKER |
| `build`, `up`, `down` | `docker compose build`; `docker compose up -d --build --wait api mlflow prometheus grafana`; `docker compose down` | DOCKER |
| `smoke`, `load`, `demo-warmup` | `bash scripts/smoke.sh`; `python scripts/load_test.py`; `DURATION=600 bash scripts/demo_traffic.sh` | DOCKER |
| `switch VERSION=` | `bash scripts/switch_model.sh $(VERSION)` | DOCKER |
| `promcheck` | `docker compose --env-file .env.example config -q`; `docker run --rm -v "$(PWD)/monitoring/prometheus:/etc/prometheus:ro" --entrypoint promtool prom/prometheus:v3.16.0 check config /etc/prometheus/prometheus.yml`; `python -m json.tool` on the dashboard | DOCKER |
| `freeze` | `docker compose run --rm --no-deps api pip freeze > constraints.txt` | DOCKER |

## 4. Module specs

### 4.1 Small modules: `config.py`, `synthetic.py`, `rules.py`

- `config.py` (locate and load config, no business logic): `REPO_ROOT = Path(__file__).resolve().parents[2]` (works in the venv and in `/app`); `load_schema(path: Path | None = None) -> dict` (default `REPO_ROOT / "configs/schema.yaml"`, env `CHURN_SCHEMA_PATH` overrides); `load_config(path: Path) -> dict`; `git_sha() -> str` (env `GIT_SHA`, else `git rev-parse HEAD`, else `"local"`); `lib_versions() -> dict[str, str]`.
- `synthetic.py`: `make_synthetic(schema: dict, n: int = 300, seed: int = 0) -> pd.DataFrame` returns the 21 raw columns as `str` and passes `validate(strict=False)`: ids `SYN-00001...`; categoricals uniform over schema values; `tenure` uniform int 0..72; `MonthlyCharges` uniform 18..120; `TotalCharges = tenure * MonthlyCharges * U(0.9, 1.1)`, written as `" "` when `tenure == 0`; label = top 27% of a noisy score raised by month-to-month contract, short tenure and fibre (churn rate exactly 0.27, learnable). `build_fixture_bundles(models_root: Path, types=("lr", "xgb", "mlp")) -> list[Path]` writes `test-fixture-<type>` through `train.build_bundle` with `configs/fixture.yaml`; each builds in under 5 s.
- `rules.py`: `suggest_action(row: dict, level: str, rule_params: dict) -> str`, first match of the table in §2.2; never reads `gender` or `SeniorCitizen`.

### 4.2 `src/churn/data.py`

```python
class DataValidationError(Exception): ...           # .failures: list[str], one per failed check, each prefixed "check<N>:"
def load_raw(path: Path) -> pd.DataFrame             # read_csv(dtype=str, keep_default_na=False); strip whitespace
def validate(df, schema: dict, strict: bool = False) -> dict   # raises DataValidationError; returns a report dict
def clean(df) -> pd.DataFrame                        # numerics cast, blank TotalCharges -> 0.0, adds y (int8); keeps audit columns
def write_manifest(csv_path: Path, df, out: Path, url: str) -> dict
def make_split(df, seed: int = 42, out: Path | None = None) -> dict[str, list[str]]
def load_split(df, path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
```

- Checks (all evaluated, all failures reported): (1) exactly the 21 `raw_columns`; `tenure` and `MonthlyCharges` parse as numbers; `TotalCharges` parses or is blank; (2) `customerID` unique and non-empty; (3) `Churn` in {Yes, No} and churn rate inside `churn_rate_range`; (4) every categorical and audit column contains only schema values; (5) `tenure` integer in [0, 72], `MonthlyCharges` in (0, 150], `TotalCharges` >= 0; (6) blank `TotalCharges` only where `tenure == 0`; (7) `strict=True` only: row, churn and blank counts equal `data.expected`.
- Split: sort by `customerID`; `n_test = ceil(0.15 n)`, `n_val = floor(0.15 n)`; `train_test_split(test_size=n_test, stratify=y, random_state=seed)`, then `test_size=n_val` on the remainder with the same seed (7,043 rows give 4930 / 1056 / 1057). File: `{"split_id", "seed", "n", "train", "val", "test"}` with sorted ids and `sort_keys=True`, so two runs are byte-identical. `load_split` fails if an id is missing from the frame.
- Manifest keys: `url, sha256, n_bytes, n_rows, n_churn, churn_rate, n_blank_total_charges, n_dup_features, recorded_at`.

### 4.3 `src/churn/features.py`

```python
FEATURE_VERSION = 1
NUMERIC_RAW, ENGINEERED, CATEGORICAL, RAW_COLUMNS, MODEL_COLUMNS, SERVICE_COLS, SUPPORT_COLS: list[str]
def add_features(df) -> pd.DataFrame                 # pure, stateless; returns a copy with the 3 engineered columns
def to_model_frame(df) -> pd.DataFrame               # add_features, select MODEL_COLUMNS, numerics float64, categoricals object
def build_preprocessor(schema: dict, engineered: bool = True) -> ColumnTransformer   # False -> 42 dims (ablation only)
def feature_groups(pre: ColumnTransformer) -> list[str]   # len == input_dim; original feature per output column; 20 unique
```

`charge_ratio` per A06 (`MonthlyCharges / (TotalCharges / max(tenure, 1))`, never NaN/inf). Preprocessor: `ColumnTransformer([("num", Pipeline(SimpleImputer("median"), StandardScaler()), NUM), ("cat", Pipeline(SimpleImputer("most_frequent"), OneHotEncoder(categories=<schema lists>, handle_unknown="ignore", sparse_output=False, dtype=np.float32)), CAT)])`, fitted on train only, output cast to float32. `feature_groups` is built from the transformer's column lists and `OneHotEncoder.categories_`. Any behavioural change to `add_features` requires bumping `FEATURE_VERSION`.

### 4.4 `src/churn/train.py`

```python
@dataclass
class ExperimentResult: ...   # exp_id, model_type, models, seeds, val_logits, val_ap, val_ap_std, metrics_val, calibration, threshold, history
def train_dummy(X, y) -> DummyClassifier                                  # strategy="prior"
def train_lr(X, y, cfg: dict) -> LogisticRegression
def train_xgb(X, y, X_val, y_val, cfg: dict) -> XGBClassifier             # early stop, then refit at best_iteration + 1
def train_mlp(X, y, X_val, y_val, cfg: dict, seed: int, pos_weight: float | None) -> tuple[torch.nn.Module, dict]
def build_mlp(input_dim: int, arch: dict) -> torch.nn.Module              # also used by bundle.load_bundle
def predict_logit(model, X: np.ndarray) -> np.ndarray                     # shape (n,), float64; one code path for all types
def run_experiments(train_df, val_df, cfg, schema, exp_ids: list[str]) -> tuple[ColumnTransformer, dict[str, ExperimentResult]]
def select_champion(results: dict, model: str = "auto", tie_margin: float = 0.01) -> str   # returns an exp_id
def feature_ablation(train_df, val_df, cfg, schema) -> dict               # LR and XGB, engineered vs raw, paired bootstrap ΔAP
def build_bundle(train_df, val_df, cfg, schema, version: str, models_root: Path, model: str = "auto",
                 force: bool = False, mlflow_run_id: str | None = None, keep_candidates: bool = False) -> Path
def main(argv: list[str] | None = None) -> int   # --config --version [--model auto|lr|xgb|mlp] [--force] [--no-mlflow]
```

- Experiments: E00 dummy; E01 LR; E02 XGBoost (`scale_pos_weight = n_neg / n_pos`); E03 MLP unweighted; E04 MLP with `pos_weight = n_neg / n_pos`. `--model auto` runs all five; `--model lr|xgb` runs E00 + that one; `--model mlp` runs E00, E03, E04.
- `predict_logit`: LR `decision_function`; XGBoost `predict(output_margin=True)`; MLP forward in `eval()` under `inference_mode`; Dummy `logit(prior)`.
- XGBoost: `early_stopping_rounds` and `eval_metric` in the constructor; then refit with `n_estimators = best_iteration + 1`, same seed, no eval set; assert validation logits match the early-stopped model to 1e-6; export the refit.
- MLP: `d -> 64 -> ReLU -> Dropout(0.2) -> 32 -> ReLU -> Dropout(0.2) -> 1`; AdamW; `BCEWithLogitsLoss`; `torch.manual_seed(seed)`, seeded `DataLoader` generator, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`; early stopping on validation AP (patience 10); restore the best weights; `history` holds per-epoch train loss and validation AP.
- Per experiment: metrics on raw logits, then its own Platt fit and threshold on validation (fills every row of the results table). E00 threshold metrics are `null`.
- `select_champion`: candidates E01–E04; MLP score = mean validation AP over seeds; take the best AP, then return the simplest candidate within `tie_margin` of it (LR < XGB < MLP; E03 before E04). `--model mlp` picks between E03 and E04 by the same rule; `--model lr|xgb` returns that experiment.
- `build_bundle`: refuse an existing `models_root/version` without `force`; run experiments; `check_gate` on the champion (on failure raise and write nothing); compute `threshold_high`, `rule_params.monthly_charges_p75` (train), `background`, golden rows; `save_bundle`. With `keep_candidates=True` also write `candidates/<EXP>[_seed<N>]/{model.joblib|model.pt, candidate.json}`, where `candidate.json` = `{experiment_id, model_type ("dummy"|"lr"|"xgb"|"mlp"), seed, arch, calibration, threshold, threshold_high}`.
- `main` (real data): `load_raw`, `validate(strict=True)`, `clean`; create `splits/split_v1.json` if absent, else `load_split`; `build_bundle(..., keep_candidates=(model == "auto"))`. MLflow only when `MLFLOW_TRACKING_URI` is set and `--no-mlflow` is absent: experiment `churn`, one run per experiment and per MLP seed plus a summary run with mean ± std; log params, metrics, seed, split id, git SHA; the champion run logs the bundle directory as artifacts. Full runs (`auto`) also write `reports/metrics_val.json`, `reports/experiments.csv`, `reports/feature_ablation.md`, `reports/fairness_val.md`, `reports/figures/mlp_learning_curve.png`, `reports/figures/shap_global.png`; partial runs write no reports. Exit codes: 0 ok, 2 validation failed, 3 gate failed, 4 version exists.

### 4.5 `src/churn/evaluate.py`

```python
def fit_platt(logit, y) -> tuple[float, float]             # LogisticRegression(C=1e6) on logit.reshape(-1, 1); assert a > 0
def apply_platt(logit, a: float, b: float) -> np.ndarray   # sigmoid(a * logit + b)
def ranking_metrics(y, score) -> dict                      # ap, roc_auc, recall_at_10, lift_at_10
def brier_metrics(y, p) -> dict                            # brier, brier_skill (vs constant prevalence)
def threshold_metrics(y, p, t: float) -> dict              # precision, recall, f1, tn, fp, fn, tp; positive iff p >= t
def select_threshold(y, p, min_recall=0.70, min_precision=0.50) -> dict  # threshold, rule, t_lo, t_hi, precision, recall, f1
def threshold_high(p_val, threshold: float) -> float       # max(threshold, np.quantile(p_val, 0.90))
def check_gate(metrics: dict, cfg: dict) -> None           # raises GateError when ap < cfg["gate"]["min_val_ap"]
def bootstrap_ci(y, p, metric_fn, n_boot=1000, seed=42) -> tuple[float, float, float]       # point, lo, hi (percentile 2.5/97.5)
def paired_bootstrap_delta(y, p_a, p_b, metric_fn, n_boot=1000, seed=42) -> tuple[float, float, float]
def fairness_gaps(y, p, group: pd.Series, t: float, n_boot=1000, seed=42) -> pd.DataFrame
def evaluate_test(bundle_dir: Path, df_val, df_test, out: Path) -> dict   # raises FileExistsError if out exists
def main(argv=None) -> int                                 # --version [--out reports/test_metrics.json]
```

- `select_threshold`: candidates from `precision_recall_curve`; feasible set = recall >= 0.70 and precision >= 0.50; pick max F1 in the set (tie: higher threshold), `rule = "constrained_f1"`, `t_lo`/`t_hi` = feasible range; if the set is empty use the global max F1, `rule = "max_f1"`, `t_lo = t_hi = None`. Store the unrounded float.
- `lift_at_10`: `k = ceil(0.10 n)`, stable sort descending, `precision@k / prevalence`; `recall_at_10 = TP@k / n_pos`.
- `fairness_gaps`: groups `gender` (Female vs Male) and `SeniorCitizen` (1 vs 0); gap = rate(first) − rate(second) for TPR and FPR at the global threshold; columns: attribute, metric, gap, lo, hi, n and n_pos per group, verdict. Verdict: `inconclusive` if the CI contains 0; `flag` if it excludes 0 and |gap| > 0.10; otherwise `no gap`. Selection rate is reported, never a verdict.
- `evaluate_test`: requires `candidates/`; for every experiment (MLP: every seed, reported as mean ± std, CI on seed 42) compute point + 95% CI for AP, ROC-AUC, Brier, precision, recall, F1, lift@10% on test with each candidate's frozen calibration and threshold; add the champion's target table (A14) and the pooled validation + test fairness table; write `reports/test_metrics.json` (with git SHA) and `reports/fairness_test.md`. A second call raises and changes nothing.

### 4.6 `src/churn/bundle.py`

```python
REQUIRED_KEYS: frozenset[str]                               # the metadata keys of §2.3
class BundleError(Exception): ...
@dataclass
class Bundle: preprocessor: ColumnTransformer; model: object; model_type: str; metadata: dict; background: np.ndarray; version: str
def save_bundle(out_dir: Path, preprocessor, model, model_type: str, metadata: dict, background: np.ndarray) -> Path
def load_bundle(model_dir: Path, schema: dict | None = None) -> Bundle
def predict_proba(bundle: Bundle, df) -> np.ndarray         # 17 raw columns -> calibrated probability, shape (n,)
def risk_level(p: float, metadata: dict) -> str             # A12
```

`save_bundle` validates the keys, writes to a temp directory and renames (no half-written bundle). `load_bundle` raises `BundleError` with a readable message for every case of A20; the MLP is rebuilt with `train.build_mlp(input_dim, arch)` and loaded with `weights_only=True`, `.eval()`. `predict_proba` = `to_model_frame`, `preprocessor.transform`, float32, `predict_logit`, `apply_platt`.

### 4.7 `src/churn/explain.py`

```python
MLP_EXPLAINER = "gradient"
def build_explainer(model_type: str, model, background: np.ndarray)
def shap_logit(explainer, model_type: str, X: np.ndarray) -> tuple[np.ndarray, float]   # (n, input_dim) raw-logit SHAP, base
def aggregate(phi: np.ndarray, groups: list[str]) -> pd.DataFrame                        # (n, 20), sum within group
def explain_one(bundle: Bundle, row: dict, explainer=None, top_k: int = 5) -> dict       # the /explain payload minus model_version
def global_importance(bundle: Bundle, df_val, n: int = 500, seed: int = 42) -> pd.Series # mean |aggregated SHAP|
```

Explainers: `lr` `shap.LinearExplainer(model, background)`; `xgb` `shap.TreeExplainer(model)` (raw margin, background unused); `mlp` `shap.GradientExplainer(model, torch.from_numpy(background))` with `model.eval()`, `shap_values(x, nsamples=200, rseed=42)`, trailing dimension squeezed, base = mean background logit. `explain_one` applies X4, sets `residual = base + sum(phi) − logit(churn_score)`, and reports `value` as the raw input (engineered features show the computed value).

### 4.8 `api/`

- `settings.py`: `@dataclass(frozen=True) Settings(models_root: Path, model_version: str | None, log_level: str, git_sha: str)`; `Settings.from_env()` is called inside `create_app`, never at import time.
- `schemas.py`: `CustomerFeatures` (17 fields per §2.2, `ConfigDict(extra="forbid", json_schema_extra={"example": ...})`), `PredictResponse`, `Contribution`, `ExplainResponse`, `ReadyResponse`.
- `metrics.py`: the five metric objects of §2.5; `init_series()`; `install(app)` registers the middleware and the route `@app.get("/metrics", include_in_schema=False)` returning `Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)`. Middleware (`@app.middleware("http")`): return `await call_next(request)` untouched when the path is `/metrics`; otherwise set `status = 500`, in `try` call `call_next` and copy `response.status_code`, and in `finally` compute `route = getattr(request.scope.get("route"), "path", "unmatched")`, increment `http_requests_total{route, method, status}` and observe the duration. The `finally` block is what counts unhandled exceptions; the route must be read after `call_next`.
- `main.py`: `create_app(settings: Settings | None = None) -> FastAPI`; `app = create_app()`. Lifespan: validate `MODEL_VERSION`, then `load_bundle` and `build_explainer` inside `try/except`; on success store `app.state.bundle` and `app.state.explainer` and set `model_info`; on failure store `app.state.load_error` and log it. A `require_bundle` dependency raises `HTTPException(503, "model bundle not loaded")`. Handlers are plain `def` (thread pool) so SHAP cannot block `/metrics`; `torch.set_num_threads(1)`. `/predict` observes `churn_score` and increments `churn_predictions_total`. No customer data in logs or labels.

### 4.9 `scripts/`

- `download_data.py [--local PATH] [--accept-new-hash]`: download `data.url` with `urllib.request` to a temp file (or copy `--local`) and compute its SHA-256. If `data/manifest.json` does not exist this is the first download: move the file to `data/raw/telco.csv`, run `load_raw` + `validate(strict=True)`, write the manifest. If it exists the hashes must match, else exit 2 and replace nothing (unless `--accept-new-hash`). Validation failure exits 3 and prints every failed check. The file size at the pinned commit was 970,457 bytes on 2026-11-30 (HTTP header only).
- `make_fixture_bundle.py --out DIR`: thin CLI over `synthetic.build_fixture_bundles`.
- `smoke.sh`: `curl -fsS` on `/health`, `/ready` (must contain the `MODEL_VERSION` of `.env`), `POST /predict` and `POST /explain` with `examples/customer.json`, `/metrics | grep -q http_requests_total`.
- `switch_model.sh VERSION [--allow-missing]`: refuse if `models/VERSION/metadata.json` is missing (skipped with `--allow-missing`, used only for the `v9` demo); rewrite `MODEL_VERSION=` in `.env`; `env -u MODEL_VERSION docker compose up -d --wait api` (no `--wait` with `--allow-missing`); assert `/ready` reports the version; append a row to `docs/RELEASES.md` (columns: date, `IMAGE_TAG`, `MODEL_VERSION`, model type, AP val, operator, reason).
- `demo_traffic.sh`: one `POST /predict` every 0.5 s cycling over `examples/*.json` until Ctrl-C or `DURATION` seconds; prints one status code per request; never exits on a non-200.
- `load_test.py`: 10 threads, each with its own `httpx.Client`, closed loop, 10 s warm-up discarded, 60 s measured, `/predict` only; prints and writes `reports/load_test.md` (RPS, p50/p95/p99 from raw latencies, status counts, CPU count, platform); exit 1 if p95 >= 0.100 s or any 5xx.

### 4.10 Workflows

- `ci.yml`: `on: [pull_request, workflow_call, workflow_dispatch]`; `permissions: {contents: read}`; one job on `ubuntu-24.04`, `timeout-minutes: 15`. Steps: checkout; `setup-python` 3.11 with `cache: pip`; `pip install -r requirements-dev.txt -c constraints.txt && pip install -e . --no-deps`; `ruff check . && ruff format --check .`; `pytest --cov --cov-fail-under=75`; `python scripts/make_fixture_bundle.py --out models`; `docker compose --env-file .env.example config -q`; the promtool command of `make promcheck`; `docker/build-push-action` (`load: true`, tag `churn-api:ci`, `cache-from/to: type=gha`); container smoke: `docker run -d --name api -p 8000:8000 -v "$PWD/models:/models:ro" -e MODEL_VERSION=test-fixture-mlp churn-api:ci`, then `curl -fsS --retry 15 --retry-delay 2 --retry-all-errors localhost:8000/ready`, `POST /predict` with the example, `/metrics | grep -q http_requests_total`; finally `docker run --rm churn-api:ci pip list | grep -ci nvidia` must print 0.
- `release.yml`: `on: push: branches: [main]`; job `ci: uses: ./.github/workflows/ci.yml`; job `publish` with `needs: ci`, `permissions: {contents: read, packages: write}`, GHCR login with `GITHUB_TOKEN`, lower-cased owner, `linux/amd64`, tags `:<full sha>` and `:latest`, `build-args: GIT_SHA=${{ github.sha }}`.
- `deploy.yml` (rehearsal): `workflow_dispatch` inputs `image_tag` (required) and `model_version` (default `test-fixture-mlp`); `ubuntu-24.04`; `permissions: {contents: read, packages: read}`. Steps: checkout; Python + install; build fixtures into `models/`; `test -f models/$MODEL_VERSION/metadata.json`; write `.env` (`IMAGE_REPO=ghcr.io/<owner-lowercase>/churn-api`, `IMAGE_TAG`, `MODEL_VERSION`); GHCR login; `docker compose pull api`; `docker compose up -d --no-build --wait api`; `curl -fsS localhost:8000/ready | grep -q "\"$MODEL_VERSION\""`; `bash scripts/smoke.sh`; `docker compose down`.

## 5. Phased build order

A phase is done only when every DoD command exits 0. `make lint` and `make test` are fully offline in every phase: tests build their own fixture bundles from synthetic data in a temp directory and never touch MLflow, Docker, the network or `data/raw`. Commit or push only when the user asks; **[GH]** steps wait for that.

### Phase 0 — Scaffold and contracts

- Files: `.gitignore`, `.dockerignore`, `.env.example`, `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `constraints.txt`, `Makefile`, `configs/*.yaml`, `examples/*.json`, the three `.gitkeep` files, `src/churn/{__init__,config,data,features}.py`, `src/churn/synthetic.py` (`make_synthetic` only), `src/churn/bundle.py` (`REQUIRED_KEYS` and signatures), `scripts/download_data.py`, `.github/workflows/ci.yml` (ruff + pytest only), `README.md` and `CONTRIBUTING.md` skeletons.
- Tests: `tests/conftest.py` (`schema`, `synthetic_df`), `unit/test_features.py`, `unit/test_split.py`, `data/test_validation.py`, `data/test_download.py`.

```bash
make setup                                # [NET]
make lint && make test                    # [OFFLINE]
make data                                 # [NET] first run records the SHA-256 in data/manifest.json
make data && make test-real               # [NET] then [OFFLINE]: hash verified; 7,043 rows / 1,869 churn / 11 blanks
git status --short                        # [OFFLINE] shows no data/raw/*.csv, no models/*, no .env
```

### Phase 1 — Walking skeleton

- Files: `train.py` (E00, E01, E02, `predict_logit`, `select_champion`, `build_bundle`, `main`, MLflow logging), `evaluate.py` (`fit_platt`, `apply_platt`, `ranking_metrics`, `brier_metrics`, `threshold_metrics`, `select_threshold`, `threshold_high`, `check_gate`), `bundle.py` (real), `synthetic.py` (`build_fixture_bundles` for `lr`, `xgb`), `scripts/make_fixture_bundle.py`, `scripts/smoke.sh`, `scripts/switch_model.sh`, `api/*` (`/explain` returns 501; `suggested_action` is the rule-6 constant), `Dockerfile`, `docker-compose.yml`, `monitoring/prometheus/*` (both files, final), Grafana provisioning + dashboard with panel 1 only.
- Tests: `unit/test_threshold.py`, `unit/test_evaluate.py` (Platt, ranking), `model/test_bundle.py`, `model/test_gate.py`, `model/test_train.py` (LR, XGB), `integration/test_api.py`, `integration/test_metrics.py`, `integration/test_parity.py`, `integration/test_configs.py`.

```bash
make lint && make test                                        # [OFFLINE] lr + xgb fixtures
make fixture && ls models/test-fixture-lr                     # [OFFLINE] 4 files
make train-local VERSION=dev1 MODEL=xgb                       # [OFFLINE after make data] gate passes; splits/split_v1.json written
make promcheck                                                # [DOCKER][NET] pulls the Prometheus image
cp .env.example .env && make build                            # [DOCKER][NET]
make switch VERSION=test-fixture-lr && make up                # [DOCKER] all four services healthy
bash scripts/smoke.sh                                         # [DOCKER] the /explain call is added to smoke.sh in Phase 2
curl -s localhost:9090/api/v1/targets | grep -q '"health":"up"' && curl -sf localhost:3000/api/health   # [DOCKER]
make train VERSION=v0                                         # [DOCKER] MLflow UI on :5001 shows >= 3 runs
docker compose run --rm --no-deps api pip list | grep -ci nvidia   # [DOCKER] must print 0
make freeze                                                   # [DOCKER] constraints.txt filled
```

### Phase 2 — Real model

- Files: `train.py` (+ E03/E04 with 3 seeds, `feature_ablation`, candidates, reports, figures), `evaluate.py` (+ `bootstrap_ci`, `paired_bootstrap_delta`, `fairness_gaps`, `evaluate_test`, `main`), `explain.py`, `rules.py`, `api/main.py` (real `/explain`, rules wired), `synthetic.py` (+ `mlp` fixture), `docs/MODEL_CARD.md` (draft; numbers marked TBD), `reports/` outputs.
- Tests: `unit/test_rules.py`; extend `unit/test_evaluate.py` (bootstrap, fairness); `model/test_explain.py`, `model/test_evaluate_test.py`; `model/test_train.py` (+ MLP determinism); `test_bundle.py`, `test_api.py`, `test_parity.py` parametrized over three fixtures; replace the 501 assertion.
- After the DoD below: delete `models/dev*` and `models/v0`; a human reviews `reports/metrics_val.json` and tags `model-v1` **[HUMAN]**; the threshold is then locked.

```bash
make lint && make test                                        # [OFFLINE] three fixture types, coverage >= 75%
make train-local VERSION=dev2 MODEL=auto                      # [OFFLINE after make data] all five experiments, reports written
make train VERSION=v1                                         # [DOCKER] gate passes; models/v1 + candidates; reports rewritten
make switch VERSION=v1 && make smoke                          # [DOCKER] /ready shows v1; /explain returns contributions
```

### Phase 3 — Monitoring, CI/CD, rollback

- Files: dashboard with all panels of §2.7, `ci.yml` (full, §4.10), `release.yml`, `deploy.yml`, `scripts/{demo_traffic.sh,load_test.py}`, `docs/RELEASES.md`, `ARCHITECTURE.md` (Mermaid component + `/predict` sequence diagram, trade-off table, bundle contract, release model `IMAGE_TAG` vs `MODEL_VERSION`, limitations), README runbook + rollback section.
- Tests: extend `integration/test_configs.py` (dashboard has >= 7 panel objects, every datasource uid is `prometheus`, both alert names present, no `depends_on` pointing at `api`).
- Measured fire/resolve times go into `docs/DEMO_SCRIPT.md`; screenshots taken during this run are **[HUMAN]** (§7).

```bash
make lint && make test && make promcheck                      # [OFFLINE] + [DOCKER]
make train VERSION=v2 MODEL=mlp                               # [DOCKER] use MODEL=xgb if v1 is already the MLP
make switch VERSION=v2 && curl -s localhost:8000/ready | grep -q '"model_version":"v2"'   # [DOCKER]
make switch VERSION=v1 && curl -s localhost:8000/ready | grep -q '"model_version":"v1"'   # [DOCKER]
docker compose stop api && sleep 90 && curl -s localhost:9090/api/v1/alerts | grep -q '"alertname":"ApiDown"'   # [DOCKER]
docker compose start api
bash scripts/demo_traffic.sh &                                # [DOCKER] keep it running through the next two lines
bash scripts/switch_model.sh v9 --allow-missing; sleep 120; curl -s localhost:9090/api/v1/alerts | grep -q HighErrorRate
make switch VERSION=v1 && sleep 90 && ! curl -s localhost:9090/api/v1/alerts | grep -q HighErrorRate
# [GH] after a push: ci.yml green on a PR; release.yml publishes <sha>; deploy.yml rehearsal green with that tag
```

### Phase 4 — Evidence and docs

Files: `reports/test_metrics.json` and `reports/fairness_test.md` (written once), `reports/load_test.md`; final `README.md` (sections: problem, quickstart, architecture link, results table, tests and coverage, monitoring and alert evidence, rollback, limitations, dataset attribution, team contributions), final `ARCHITECTURE.md` and `docs/MODEL_CARD.md`; `docs/DEMO_SCRIPT.md` (commands, measured timings, backup screenshot per step; live order: predict, explain, promote v1 to v2, rollback, ApiDown).

```bash
make evaluate-test                                            # [DOCKER] once; a second run must exit non-zero
make up && (make demo-warmup &) && make load                  # [DOCKER] exit 0 means p95 < 100 ms and no 5xx
make lint && make test                                        # [OFFLINE]
git clone <repo> fresh && cd fresh && cp .env.example .env && make setup data train up smoke   # [NET][DOCKER] clean clone
```

README limitations must list: snapshot data, not a 30-day forecast; single validation split with in-sample calibration Brier; duplicate feature rows across splits (count from the manifest); 1m alert windows are demo values (5m in production); single container, a few seconds of downtime on a switch; no auth/TLS; no cross-field request validation; deploy is manual and `deploy.yml` is a rehearsal; bundles are reproducible only inside the trainer image; retention suggestions are unproven hypotheses.

## 6. Test plan

Coverage target: 75% of lines over `src/churn` + `api`, enforced by `make test` and CI. `tests/conftest.py` provides session-scoped fixtures: `schema`, `synthetic_df`, `models_root` (a temp directory holding `test-fixture-{lr,xgb,mlp}` from `build_fixture_bundles`), `bundle_type` (parametrized) and `make_client(version)`, which returns `TestClient(create_app(Settings(models_root, version, ...)))` to be used as a context manager so lifespan runs. Not pytest (run by DoD commands): `scripts/smoke.sh`, `scripts/load_test.py`, `make promcheck`, alert timing, the CI container smoke step.

| File | Asserts |
| --- | --- |
| `unit/test_features.py` | Phone-only customer has `total_services == 1`; fibre + all add-ons + multiple lines gives 9 and `support_services == 4`; `charge_ratio` is 1.0 for `tenure=0` and for `TotalCharges=0, tenure=5`, clipped to [0.5, 2.0], never NaN/inf; preprocessor output `(n, 45)` float32, `engineered=False` gives 42; `feature_groups` has 45 entries and 20 unique values; `CATEGORICAL == list(schema["categorical"])` |
| `unit/test_split.py` | Sets disjoint and exhaustive; sizes follow the ceil/floor rule; per-set churn rate within 0.02 of the overall rate; two runs write byte-identical JSON; `load_split` fails on a missing id |
| `unit/test_threshold.py` | A feasible synthetic case returns a point meeting both constraints with `rule == "constrained_f1"`; an infeasible case returns `max_f1`; `threshold_high >= threshold` |
| `unit/test_evaluate.py` | `fit_platt` gives `a > 0`; ranking metrics identical before and after calibration; `lift_at_10` on a hand-computed case; `bootstrap_ci` is deterministic with `lo <= point <= hi`; paired delta of identical scores is 0; `fairness_gaps` columns, group counts and the three verdicts |
| `unit/test_rules.py` | Each of the six rules returns its exact string; rule order; scores at `threshold` and `threshold_high` map to the right `risk_level` |
| `data/test_validation.py` | The synthetic frame passes; each of these raises `DataValidationError` naming the check: missing column, extra target value, duplicate `customerID`, `TotalCharges="abc"`, blank `TotalCharges` with `tenure=5`, unknown category, `tenure=73`, churn rate outside the range; two simultaneous defects yield two failures; `clean` sets blank `TotalCharges` to 0.0 |
| `data/test_download.py` | With `--local` on a temp CSV and temp manifest: the first run records the hash; the second verifies; a modified file exits 2 and leaves file and manifest untouched |
| `model/test_bundle.py` (×3 types) | Save/load round trip reproduces validation scores to 1e-6; the 4 files exist; `predict_proba` in [0, 1] and deterministic; load fails with a clear `BundleError` for: missing key, missing file, `input_dim` mismatch, `feature_version` mismatch, version != directory name, altered category list, golden row off by > 1e-5, pickled-module `model.pt`; an existing version without `force` is refused |
| `model/test_train.py` | Same seed twice gives identical validation logits (LR and XGB exact, MLP to 1e-6); the XGB refit matches the early-stopped model to 1e-6; E00 AP within 0.03 of prevalence on synthetic data and every other model beats it; `select_champion` tie-break prefers the simpler model; `main --no-mlflow` on a synthetic CSV exits 0 |
| `model/test_gate.py` | `check_gate` passes at the limit and raises below it; `build_bundle` with an unreachable gate writes no directory |
| `model/test_explain.py` (×3 types) | LR and XGB: `abs(base + sum(phi) − logit(churn_score)) < 1e-4` on 50 rows; MLP: two calls return identical values and the median residual is < 0.1 logit; aggregated output has exactly 20 features; top-k sorted by absolute value |
| `model/test_evaluate_test.py` | On a synthetic bundle with candidates: point + CI for all seven metrics for all five experiments, E00 threshold metrics `null`; a second call raises `FileExistsError` and the file is unchanged |
| `integration/test_api.py` (×3 types) | `/predict` 200 with exactly the five fields; missing field, unknown category, extra field, NaN, `tenure=73` return 422; `/explain` returns `top_k` contributions and honours `?top_k=3`; with a missing version the app starts, `/health` is 200 and `/ready`, `/predict`, `/explain` are 503 JSON; an invalid `MODEL_VERSION` string gives 503, not a crash |
| `integration/test_metrics.py` | After one `/predict`, one 404 and one 422: `route` label values are only templates or `unmatched`; `/metrics` itself is not counted; `model_info` absent when not loaded and present with the right label when loaded; `churn_score_bucket` and `churn_predictions_total` present; the pre-initialised 503 series exists at 0 |
| `integration/test_parity.py` | API score for `examples/customer.json` equals offline `predict_proba` to 1e-6; Pydantic field names and `Literal` values == `schema.yaml` == `metadata["categories"]` and `metadata["raw_columns"]` |
| `integration/test_configs.py` | `alerts.yml`, `prometheus.yml`, `docker-compose.yml`, provisioning YAML and dashboard JSON parse; alert names, `evaluation_interval: 15s`, datasource uid, panel count, mlflow host port 5001, no `depends_on` on `api`; `.env.example` has the four keys |
| `real/test_real_data.py` (`-m real`) | The real CSV passes `validate(strict=True)`; split sizes 4930 / 1056 / 1057 with churn rate within ±0.005 of 0.265 in each; preprocessor width 45 |

## 7. Open items for humans

1. Start Docker Desktop on the build machine; every **[DOCKER]** step is blocked until then. Install `gh` if the **[GH]** checks should be scripted.
2. GitHub: make the repo public or add the lecturer; branch protection (CI + 1 review); confirm Actions may write packages (GHCR) and whether the package is public; approve every push. No extra secrets are needed (`GITHUB_TOKEN` only). Check whether the rubric states a coverage threshold other than 75% and adjust `--cov-fail-under` if so.
3. Confirm the first-download SHA-256 in `data/manifest.json` against a second team member's download before it is committed.
4. Review the real validation numbers and tag `model-v1`; then run the test set once (`make evaluate-test`) and copy the real numbers with CIs into README and `docs/MODEL_CARD.md`. Missed targets are reported as missed, not tuned away.
5. Screenshots into `docs/evidence/`: CI green, GHCR tag, deploy rehearsal green, MLflow compare view, Swagger, dashboard with traffic, ApiDown firing and resolved, HighErrorRate firing and resolved, rollback v1 to v2 to v1. Record measured alert fire/resolve times and the load-test result with the machine spec on the actual demo machine.
6. Clean-clone rehearsal on a machine that has never built the project; attach `models/v1` and `models/v2` archives to the final Git tag.
7. Slides (15–20 min), two timed demo rehearsals following `docs/DEMO_SCRIPT.md`, Q&A preparation.
8. Team split and ownership (3-person: A data + tests + CI; B modeling + explain + fairness + rules + model card; C API + Docker + monitoring + release), README contributions table, meaningful commits from every member.
