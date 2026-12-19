# Architecture

## Components

```mermaid
flowchart LR
  subgraph host["Docker Compose (project: churn)"]
    trainer["trainer (profile train)<br/>python -m churn.train"]
    mlflow["mlflow :5000<br/>(host 5001)<br/>sqlite + artifacts"]
    api["api :8000<br/>FastAPI + uvicorn (1 worker)"]
    prom["prometheus :9090<br/>scrape 15s, alerts.yml"]
    graf["grafana :3000<br/>dashboard churn-api"]
    retrainer["retrainer (profile ops)<br/>weekly, gated"]
    opsx["ops-exporter :9101<br/>ops/status/*.json"]
    inbox["notifier :9094<br/>alert inbox (messages)"]
  end
  incoming[("data/incoming/*.csv")]
  agent(["deploy agent (host cron)<br/>scripts/deploy_agent.sh"])
  git[("deploy/production.env<br/>on origin/main")]
  data[("data/raw/telco.csv<br/>+ data/manifest.json")]
  models[("models/&lt;version&gt;/<br/>bundle (volume)")]
  reports[("reports/ + splits/")]
  client(["client / Swagger"])

  data --> trainer
  trainer -->|runs, params, metrics, bundle artifacts| mlflow
  trainer -->|writes bundle| models
  trainer --> reports
  models -->|read-only mount, MODEL_VERSION| api
  client -->|POST /predict, /explain| api
  prom -->|GET /metrics| api
  graf -->|PromQL, ALERTS| prom
  incoming --> retrainer
  retrainer -->|challenger alias| mlflow
  retrainer -->|writes bundle| models
  git --> agent
  agent -->|resolve champion, fetch + golden check| mlflow
  agent -->|.env, recreate api, smoke, rollback| api
  prom -->|GET /metrics| opsx
  prom -->|firing and resolved alerts| inbox
```

## `/predict` sequence

```mermaid
sequenceDiagram
  participant C as Client
  participant M as Metrics middleware
  participant A as FastAPI route
  participant B as Bundle (in memory)
  C->>M: POST /predict (17 fields)
  M->>A: call_next
  A->>A: require_bundle (503 if not loaded)
  A->>A: Pydantic validation (422 on bad body)
  A->>B: to_model_frame -> preprocessor -> predict_logit
  B-->>A: logit
  A->>A: sigmoid(a * logit + b) -> churn_score
  A->>A: risk_level (threshold, threshold_high) + suggest_action
  A->>M: 200 JSON, observe churn_score, churn_predictions_total
  M->>M: finally: http_requests_total{route,method,status}, duration
  M-->>C: response
```

## Trade-offs

| Decision | Chosen | Alternative | Why |
| --- | --- | --- | --- |
| Model store | Versioned directories `models/<version>` mounted read-only, registered in the MLflow registry (aliases `champion`, `challenger`) | Serving straight from the registry | One file contract, testable offline; the registry holds versions, aliases and audit tags; the API never needs MLflow up |
| Drift | Reference bins in the bundle, counters in the API, PSI as a Prometheus recording rule | Evidently / batch job | No new service; the alert and the dashboard use the same numbers; unit-tested with promtool |
| Retrain | Weekly job, no-op without new data, quality gate, human promotion | Auto-promote | A model that changes who the care team calls needs a person to sign off |
| Deploy | Pull agent on the host reads desired state from git | Self-hosted runner, push over SSH | No inbound access; a public repo cannot run code on the host |
| Serving | One container, one uvicorn worker, plain `def` handlers | Gunicorn multi-worker | Prometheus client without multiprocess mode; SHAP does not block `/metrics` |
| Calibration | Platt on validation logits, mandatory | Isotonic, `CalibratedClassifierCV` | Two parameters, monotone, works for every model type |
| Explanations | SHAP on the raw logit, scaled by Platt `a` | Probability-scale SHAP | Contributions add up to `logit(churn_score)` |
| Alerts | Prometheus rules, Grafana only displays `ALERTS` | Alertmanager | Scope; no notification channel is needed for the demo |
| Release | Image tag (code) and model version (bundle) move independently | Model baked into the image | Rollback of a model is an `.env` change and an api restart |
| Validation | Static `Literal` types + parity test with `schema.yaml` | Enums generated at import | Readable Swagger, no file I/O at import |

## Bundle contract

`models/<version>/` holds `preprocessor.joblib`, `model.joblib` (lr, xgb) or `model.pt`
(mlp `state_dict`, loaded with `weights_only=True`), `background.npy` (100 preprocessed train rows)
and `metadata.json` (required keys: `REQUIRED_KEYS` in `src/churn/bundle.py`). Full training runs also write
`candidates/`, read only by the one-time test evaluation.

The loader refuses a bundle (the API answers 503 on `/ready`, `/predict`, `/explain`, while
`/health` and `/metrics` stay 200) when a file or key is missing, `version` differs from the
directory name, `input_dim` or `feature_version` differ from the code, the categories differ from
`configs/schema.yaml`, or one of the 5 golden rows deviates by more than 1e-5. A library version
mismatch only logs a warning.

## Release model

- `IMAGE_TAG`: the code. `release.yml` publishes `ghcr.io/<owner>/churn-api:<git sha>` and
  `:latest` after CI passes on `main`.
- `MODEL_VERSION`: the bundle. Promotion and rollback are `make switch VERSION=<v>`: it checks
  `models/<v>/metadata.json`, rewrites `.env`, recreates `api` with `--wait`, asserts `/ready`
  reports `<v>` and appends a row to `docs/RELEASES.md`.
- `.env` is the release manifest (untracked); `.env.example` is the template.
- Desired production state is `deploy/production.env` (`IMAGE_REPO`, `IMAGE_TAG`, `MODEL_ALIAS`)
  in git. `scripts/deploy_agent.sh` on the host applies `origin/main` (cron, every 5 min): resolves
  the alias in the registry, fetches and verifies the bundle, rewrites `.env`, recreates `api`,
  checks `/ready` and the smoke test, restores the previous `.env` on any failure, and logs to
  `docs/RELEASES.md`. `make switch` stays available for manual switches.
- `deploy.yml` is a rehearsal on a hosted runner (environment `production`).

## Limitations

- Snapshot data, not a 30-day forecast; one validation split with in-sample calibration Brier.
- 71 duplicate feature rows in the raw data may fall into different splits (`n_dup_features` in
  `data/manifest.json`).
- 1m alert windows are demo values (5m in production).
- One container: a model switch has a few seconds of downtime.
- No auth/TLS, no cross-field request validation.
- Automatic deploy covers one host; drift covers inputs and scores, not accuracy.
- Bundles are reproducible only inside the trainer image.
- Retention suggestions are unproven hypotheses.
