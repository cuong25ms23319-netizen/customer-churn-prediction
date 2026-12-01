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
  end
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
| Model store | Versioned directories `models/<version>` mounted read-only | MLflow model registry | One file contract, testable offline; MLflow keeps lineage only |
| Serving | One container, one uvicorn worker, plain `def` handlers | Gunicorn multi-worker | Prometheus client without multiprocess mode; SHAP does not block `/metrics` |
| Calibration | Platt on validation logits, mandatory | Isotonic, `CalibratedClassifierCV` | Two parameters, monotone, works for every model type |
| Explanations | SHAP on the raw logit, scaled by Platt `a` | Probability-scale SHAP | Contributions add up to `logit(churn_score)` |
| Alerts | Prometheus rules, Grafana only displays `ALERTS` | Alertmanager | Scope; no notification channel is needed for the demo |
| Release | Image tag (code) and model version (bundle) move independently | Model baked into the image | Rollback of a model is an `.env` change and an api restart |
| Validation | Static `Literal` types + parity test with `schema.yaml` | Enums generated at import | Readable Swagger, no file I/O at import |

## Bundle contract

`models/<version>/` holds `preprocessor.joblib`, `model.joblib` (lr, xgb) or `model.pt`
(mlp `state_dict`, loaded with `weights_only=True`), `background.npy` (100 preprocessed train rows)
and `metadata.json` (keys in `docs/IMPLEMENTATION_PLAN.md` §2.3). Full training runs also write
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
- `deploy.yml` is a rehearsal on a hosted runner. Production deploy is manual.

## Limitations

- Snapshot data, not a 30-day forecast; one validation split with in-sample calibration Brier.
- 71 duplicate feature rows in the raw data may fall into different splits (`n_dup_features` in
  `data/manifest.json`).
- 1m alert windows are demo values (5m in production).
- One container: a model switch has a few seconds of downtime.
- No auth/TLS, no cross-field request validation.
- Deploy is manual; `deploy.yml` is a rehearsal.
- Bundles are reproducible only inside the trainer image.
- Retention suggestions are unproven hypotheses.
