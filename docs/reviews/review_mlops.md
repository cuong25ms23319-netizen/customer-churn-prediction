# MLOps review: serving + platform

Scope: `SOLUTION_PROPOSAL.md`, serving and platform only. Simple scope kept (no k8s, Postgres, Alertmanager).

How this was checked: versions come from PyPI / Docker Hub on 2026-11-29 and the pin set in 2.1 was dry-run resolved with pip for Python 3.11 / manylinux x86_64 (110 packages, zero `nvidia-*`/`cuda-*`). Middleware, 503 and `torch.load` behaviour were run locally on fastapi 0.137.2 / starlette 1.3.1 / torch 2.9.1, not on the pinned versions. Alert timings come from a small model of `rate()` (15 s scrape and eval), not a live Prometheus. No YAML below was run through `promtool` or `docker compose config` (Docker daemon was not running). MLflow host check read from source on `master`.

## 1. Findings

| ID | Sev | Issue | Fix |
| --- | --- | --- | --- |
| F1 | blocker | HighErrorRate demo does not fire as written. 50 curl requests finish in about 1 s, inside one 15 s scrape, so the 503 series is born at 50 and stays flat: `rate()` = 0, never pending. If the burst happens to straddle a scrape it fires at about 2m40 and resolves by itself about 2m45 later with the API still broken. | Send continuous traffic (`scripts/demo_traffic.sh`, 2 req/s) from before the switch until resolved. Never rely on a one-off burst. |
| F2 | blocker | Alert window too slow for the demo. With `[5m]` / `for: 2m` and continuous traffic: firing after about 2m25, resolved about 4m40 after the fix. That is over 7 min; the live demo slot is 6 min for predict, explain, alert and rollback. Default `evaluation_interval` is 1m, which adds more. | `rate(...[1m])`, `for: 1m`, `evaluation_interval: 15s`: firing at about 1m25, resolved about 40-60 s after the fix. Note 5m as the production value in limitations. |
| F3 | blocker | Bundle (3 files) cannot serve what the API promises. Missing: Platt coefficients (`churn_score` is "calibrated" but `model.pt` cannot hold a calibrator), SHAP background rows (`GradientExplainer`/`LinearExplainer` need them at serve time), MLP architecture. | Add `calibration: {method, a, b}` and `arch: {hidden, dropout}` to `metadata.json`; add `background.npy` (100 preprocessed train rows). See 2.3. |
| F4 | major | `/ready` healthcheck returns 503 while the bundle is missing. If the middleware counts it, HighErrorRate fires after about 2m40 with zero user requests; if it does not, F1 applies. The proposal does not say which. | Alert only on `route=~"/predict\|/explain"`; skip `/metrics` in the middleware. |
| F5 | major | Bundle-load failure behaviour is only implied. A crash gives ApiDown instead of HighErrorRate and a restart loop. `depends_on: service_healthy` on `api` would block `docker compose up` during the v9 demo. | Process always starts. Load in lifespan inside try/except; `/ready`, `/predict`, `/explain` return 503 JSON; `/health` and `/metrics` stay 200. No service depends on `api` being healthy. |
| F6 | major | `model.pt` format undefined. A pickled `nn.Module` fails under the default `torch.load(weights_only=True)` with `UnpicklingError` (reproduced). | Save `state_dict` only; rebuild from `metadata.arch`; `torch.load(path, map_location="cpu", weights_only=True)`, `.eval()`, `torch.inference_mode()`. |
| F7 | major | Default Linux wheels pull GPU stacks: `torch==2.15.0` on PyPI requires `cuda-toolkit`, `nvidia-cudnn-cu13`, `triton` on any Linux; `xgboost` requires `nvidia-nccl-cu12`. Multi-GB image, CI far over 5 min. | CPU index + `torch==2.15.0+cpu` and `xgboost-cpu` on Linux, with markers (2.1). `xgboost-cpu` has no macOS wheel, hence the markers. |
| F8 | major | MLflow 3.5+ validates the `Host` header. Defaults allow only localhost and private IPs, exact match including port, so the trainer's `http://mlflow:5000` is rejected ("Invalid Host header"). Status code not confirmed. | `--allowed-hosts "mlflow:*,localhost:*,127.0.0.1:*"` on `mlflow server`. |
| F9 | major | `python:3.11-slim` has no `curl`/`wget`; a curl healthcheck leaves `api` permanently unhealthy. | Healthcheck with `python -c "urllib.request.urlopen(...)"` (raises on 503). |
| F10 | major | `MODEL_DIR=/models/${MODEL_VERSION}` does not exist on a CI runner, and settings read at import time make the "503 when version is wrong" test impossible. | Two env vars `MODELS_ROOT` + `MODEL_VERSION`; `create_app(settings)` factory; tests use `with TestClient(app)` so lifespan runs. |
| F11 | major | Route label. `scope["route"]` exists only after `call_next`; unmatched paths have none, so raw paths (scanners, `/favicon.ico`) become unbounded label values. `app.mount("/metrics", ...)` answers 307 and has no route. Unhandled exceptions skip the counter unless recorded in `finally`. | Middleware in 2.2: label `unmatched`, status default 500 in `finally`, `/metrics` as a plain GET route. |
| F12 | major | `src/churn` is not importable: only `requirements.txt`, no packaging. `python -m churn.train` and `api` importing `churn.features` fail. The API must also run the same feature function before the preprocessor (17 raw fields to 20 columns). | `ENV PYTHONPATH=/app/src:/app`; `pyproject.toml` with `[tool.pytest.ini_options] pythonpath = ["src", "."]`; one `churn.features.add_features` used by train and API. |
| F13 | major | `release.yml` and `ci.yml` both trigger on push to main and run in parallel: `latest` is pushed even when tests fail. The built image is never started in CI. | `ci.yml` gets `workflow_call`; `release.yml` calls it and publishes with `needs: ci`. Add a container smoke step. |
| F14 | major | CI fixture covers one model type, so the `model.pt` loader (the v2 promote demo) is untested. | Fixture script writes `test-fixture-lr`, `-xgb`, `-mlp`; parametrize bundle and API tests over all three. |
| F15 | major | Exported dashboard JSON references the exporter's datasource uid or `${DS_PROMETHEUS}`; a fresh stack shows "datasource not found". | Provision datasource with `uid: prometheus`; dashboard JSON uses that uid, `"id": null`, `"uid": "churn-api"`; export with "share externally" off. |
| F16 | major | `curl -f /ready` straight after `up -d` races model load (torch + shap import). `deploy.yml` inputs passed only as env leave `.env` stale, so the next manual `up` reverts silently. No check that `models/<version>/` exists on the host. | `docker compose up -d --wait api`; deploy rewrites `.env`, checks `models/$MODEL_VERSION/metadata.json` first, then asserts `/ready` reports the requested version. |
| F17 | minor | Host port 5000 is taken by AirPlay Receiver on macOS. | Publish `5001:5000`; in-network URI stays `http://mlflow:5000`. |
| F18 | minor | Newest `xgboost` 3.4.1, `shap` 0.54.1, `numpy` 2.5.x need Python 3.12+; unpinned installs fail or diverge on 3.11. | Use the 3.11-compatible pins in 2.1. |
| F19 | minor | `metadata.git_sha` cannot be read inside the container (no `.git`). | `ARG GIT_SHA=local` then `ENV GIT_SHA`; release passes `--build-arg GIT_SHA=${{ github.sha }}`. |
| F20 | minor | Alert snippet lacks `groups:`/`rules:`; architecture text says Grafana evaluates the alerts, MLOps section says Prometheus. | Use 2.5 text; Prometheus evaluates, Grafana only shows `ALERTS`. |
| F21 | minor | Panel 4 plots cumulative `le` buckets, which is not a distribution. Panel 6 stat needs the label, not the value 1. | Panel 4: instant query, Format = Heatmap, legend `{{le}}`. Panel 6: legend `{{model_version}}`, text mode Name. |
| F22 | minor | Category lists live in three places (`schema.yaml`, `metadata.json`, Pydantic). With no bundle, an invalid body returns 503, not 422 (reproduced). | Static `Literal` types in `api/schemas.py`; a unit test asserts they equal `schema.yaml`; loader rejects a bundle whose categories differ. 422 tests run with a loaded bundle. |
| F23 | minor | Rollback assumes immutable bundles, but `--version v1` can overwrite v1. A shell-exported `MODEL_VERSION` overrides `.env`. An older `IMAGE_TAG` may not unpickle a newer bundle. | Trainer refuses to overwrite an existing version without `--force`; loader asserts `metadata.version` equals the directory name; record `lib_versions` in metadata and warn on mismatch. |
| F24 | minor | Load test tool and method unspecified. `tests/model/test_gate.py` "runs in the trainer step" is not a pytest target. | 2.8 for load test. Gate is a function in `churn.train` that exits non-zero; the test unit-tests that function. |

## 2. Implementation decisions

### 2.1 Base image and pins

`python:3.11-slim`, `prom/prometheus:v3.16.0`, `grafana/grafana:12.4.16` (13.x dashboard export format was not evaluated). MLflow server runs from the project image, so client and server versions match.

```text
--extra-index-url https://download.pytorch.org/whl/cpu
fastapi==0.165.0
uvicorn==0.54.0
pydantic==2.14.4
prometheus-client==0.26.0
mlflow==3.18.0
torch==2.15.0+cpu ; sys_platform == "linux"
torch==2.15.0 ; sys_platform != "linux"
xgboost-cpu==3.2.0 ; sys_platform == "linux"
xgboost==3.2.0 ; sys_platform != "linux"
shap==0.51.0
scikit-learn==1.9.1
pandas==3.1.1
numpy==2.4.6
joblib==1.6.0
pyyaml==6.0.4
httpx==0.29.0
pytest==9.2.0
pytest-cov
ruff==0.17.6
```

Resolved transitively: starlette 1.10.0, numba 0.68.1, scipy 1.17.1. Freeze the full set from inside the image into `constraints.txt` once week 1 is green.

### 2.2 API layout, env vars, behaviour

```text
api/settings.py   # MODELS_ROOT, MODEL_VERSION, LOG_LEVEL, GIT_SHA (read when create_app runs)
api/schemas.py    # 17-field request (dataset column names, Literal categories), responses
api/metrics.py    # metric objects + middleware
api/main.py       # create_app(settings), lifespan load, 6 routes; app = create_app()
src/churn/bundle.py  # save_bundle / load_bundle, shared by trainer, API, tests
```

| Env var | Used by | Default |
| --- | --- | --- |
| `MODEL_VERSION` | api | required; must match `^[A-Za-z0-9._-]+$` |
| `MODELS_ROOT` | api, trainer | `/models` (CI: `models`) |
| `GIT_SHA` | image | `local` |
| `MLFLOW_TRACKING_URI` | trainer only | `http://mlflow:5000` |
| `IMAGE_TAG`, `GF_SECURITY_ADMIN_PASSWORD` | compose | `local`, `admin` |

- Request model: `extra="forbid"`; `tenure: int` 0..72; `MonthlyCharges` (0, 150]; `TotalCharges` >= 0; floats `allow_inf_nan=False`.
- `/health` always 200. `/ready` 200 `{"status":"ready","model_version":"v1"}` or 503 `{"status":"not_ready","model_version":"v9","error":"..."}`.
- `/predict`, `/explain` without a bundle: 503 `{"detail":"model bundle not loaded"}` via a dependency. Explainer failure makes only `/explain` 503.
- Handlers are plain `def` (threadpool) so SHAP does not block `/metrics`; `torch.set_num_threads(1)`.
- `model_info{model_version}` set to 1 only after a successful load; `churn_score` observed after calibration.

```python
@app.middleware("http")
async def prom_mw(request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")
        HTTP_REQUESTS.labels(route, request.method, str(status)).inc()
        HTTP_DURATION.labels(route).observe(time.perf_counter() - start)
```

`/metrics`: `@app.get("/metrics", include_in_schema=False)` returning `Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)`.

### 2.3 Bundle contract `models/<version>/`

- `preprocessor.joblib`: fitted ColumnTransformer (input: 17 raw + 3 engineered columns, order from metadata).
- `model.joblib` (LR / XGBoost sklearn wrapper) or `model.pt` (MLP `state_dict`).
- `background.npy`: 100 preprocessed train rows, float32, for all three explainers.
- `metadata.json`: `model_type` (`lr`/`xgb`/`mlp`), `version`, `input_dim`, `arch`, `threshold`, `risk_bands`, `calibration {method:"platt", a, b}`, `feature_columns`, `categories`, `metrics_val`, `lib_versions`, `git_sha`, `mlflow_run_id`, `created_at`.
- Score: `sigmoid(a * logit + b)`; SHAP stays on the raw logit.
- Loader fails (so 503) when a file is missing, `version` differs from the directory name, or `input_dim` differs from the preprocessor output.

### 2.4 Dockerfile and Compose

Dockerfile: `ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app/src:/app`; copy `requirements.txt` and install before copying `src/ api/ configs/ scripts/`; `ARG GIT_SHA=local`; `useradd -u 1000 app`, `mkdir -p /models /mlflow && chown app`, `USER app`; exec-form `CMD`. `.dockerignore`: `.git`, `data/`, `models/`, `tests/`, `.venv`. On Linux hosts whose uid is not 1000, `chown -R 1000 models data` once.

```yaml
name: churn
x-app: &app
  image: ghcr.io/<org>/churn-api:${IMAGE_TAG:-local}
  build: .
services:
  api:
    <<: *app
    command: ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
    environment:
      MODEL_VERSION: ${MODEL_VERSION:?set MODEL_VERSION in .env}
      MODELS_ROOT: /models
    volumes: ["./models:/models:ro"]
    ports: ["8000:8000"]
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/ready', timeout=2)"]
      interval: 10s
      timeout: 3s
      retries: 3
      start_period: 30s
  mlflow:
    <<: *app
    command: ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000",
              "--backend-store-uri", "sqlite:////mlflow/mlflow.db",
              "--artifacts-destination", "/mlflow/artifacts", "--serve-artifacts",
              "--allowed-hosts", "mlflow:*,localhost:*,127.0.0.1:*"]
    volumes: ["mlflow-data:/mlflow"]
    ports: ["5001:5000"]
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:5000/health', timeout=2)"]
      interval: 10s
      retries: 5
      start_period: 20s
  prometheus:
    image: prom/prometheus:v3.16.0
    volumes: ["./monitoring/prometheus:/etc/prometheus:ro", "prom-data:/prometheus"]
    ports: ["9090:9090"]
  grafana:
    image: grafana/grafana:12.4.16
    environment:
      GF_SECURITY_ADMIN_PASSWORD: ${GF_SECURITY_ADMIN_PASSWORD:-admin}
    volumes:
      - ./monitoring/grafana/provisioning:/etc/grafana/provisioning:ro
      - ./monitoring/grafana/dashboards:/etc/grafana/dashboards:ro
      - grafana-data:/var/lib/grafana
    ports: ["3000:3000"]
    depends_on: [prometheus]
  trainer:
    <<: *app
    profiles: ["train"]
    command: ["python", "-m", "churn.train", "--config", "configs/train.yaml", "--version", "v1"]
    environment:
      MLFLOW_TRACKING_URI: http://mlflow:5000
      MODELS_ROOT: /models
    volumes: ["./models:/models", "./data:/app/data"]
    depends_on:
      mlflow: {condition: service_healthy}
volumes: {mlflow-data: {}, prom-data: {}, grafana-data: {}}
```

No override of the Prometheus `command` (default already uses `/etc/prometheus/prometheus.yml` and `/prometheus`). `docker compose down -v` deletes MLflow history. Do not run two trainers at once (SQLite).

### 2.5 Prometheus

`monitoring/prometheus/prometheus.yml`

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s
rule_files:
  - /etc/prometheus/alerts.yml
scrape_configs:
  - job_name: churn-api
    metrics_path: /metrics
    static_configs:
      - targets: ["api:8000"]
```

`monitoring/prometheus/alerts.yml`

```yaml
groups:
  - name: churn-api
    rules:
      - alert: ApiDown
        expr: up{job="churn-api"} == 0
        for: 1m
        labels: {severity: critical}
        annotations:
          summary: churn-api target is down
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
        annotations:
          summary: 5xx ratio on /predict and /explain above 1% over 1m
```

The original PromQL is syntactically correct; only the window, the route filter and the wrapper change. Demo order: start `demo_traffic.sh`, set `MODEL_VERSION=v9`, `docker compose up -d api`, wait about 1m30 for firing, run the rollback runbook to v1, resolved within about 1 min.

### 2.6 Grafana provisioning

- `provisioning/datasources/prometheus.yml`: `apiVersion: 1`; one datasource `name: Prometheus`, `uid: prometheus`, `type: prometheus`, `access: proxy`, `url: http://prometheus:9090`, `isDefault: true`.
- `provisioning/dashboards/dashboards.yml`: `apiVersion: 1`; provider `type: file`, `options.path: /etc/grafana/dashboards`, `allowUiUpdates: false`.
- Use the `[1m]` error-rate expression from 2.5 in panel 2.

### 2.7 GitHub Actions

`ci.yml` (one job, `ubuntu-24.04`, `timeout-minutes: 15`; the 5-minute target needs both caches warm):

```yaml
name: ci
on:
  pull_request:
  workflow_call:
permissions: {contents: read}
jobs:
  ci:
    steps:
      - actions/checkout
      - actions/setup-python  # python-version "3.11", cache: pip
      - run: pip install -r requirements.txt
      - run: ruff check . && ruff format --check .
      - run: pytest -q tests/unit tests/data
      - run: python scripts/make_fixture_bundle.py --out models   # lr, xgb, mlp
      - run: pytest -q tests/model tests/integration --cov=src --cov=api   # MODELS_ROOT=models
      - run: cp .env.example .env && docker compose config -q
      - run: docker run --rm -v "$PWD/monitoring/prometheus:/etc/prometheus:ro" --entrypoint promtool prom/prometheus:v3.16.0 check config /etc/prometheus/prometheus.yml
      - docker/build-push-action  # load: true, tags churn-api:ci, cache-from/to type=gha
      - run: |   # container smoke
          docker run -d --name api -p 8000:8000 -v "$PWD/models:/models:ro" -e MODEL_VERSION=test-fixture-mlp churn-api:ci
          curl -fsS --retry 15 --retry-delay 2 --retry-all-errors localhost:8000/ready
          curl -fsS -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/customer.json
          curl -fsS localhost:8000/metrics | grep -q http_requests_total
```

- `release.yml`: `on: push: branches: [main]`; job `ci: uses: ./.github/workflows/ci.yml`; job `publish` with `needs: ci`, `permissions: packages: write`, GHCR login with `GITHUB_TOKEN`, lowercase owner, tags `:${{ github.sha }}` (full SHA) and `:latest`, `build-args: GIT_SHA=${{ github.sha }}`, `linux/amd64`. Apple Silicon members use `IMAGE_TAG=local`.
- `deploy.yml`: `workflow_dispatch` (image_tag, model_version), self-hosted runner: check `models/$MODEL_VERSION/metadata.json`; rewrite both values in `.env`; `docker compose pull api`; `docker compose up -d --no-build --wait api`; `curl -fsS localhost:8000/ready | grep -q "\"$MODEL_VERSION\""`. A private GHCR package needs `docker login` on the host.

### 2.8 Rollback and load test

- Rollback: edit `MODEL_VERSION` in `.env`; `docker compose up -d --wait api`; `/ready` shows the version and one `/predict` returns 200; Grafana stat shows the version. Expect a few seconds of downtime (single container); state it in the README.
- Load test: `scripts/load_test.py` with `httpx`, 10 threads each with its own `Client`, closed loop, 10 s warm-up discarded, 60 s measured, `/predict` only. Print RPS, p50/p95/p99 from raw latencies, status counts, CPU count. Exit 1 if p95 >= 100 ms or any 5xx. No Locust needed.
- `scripts/demo_traffic.sh`: loop of one `/predict` every 0.5 s until Ctrl-C.

## 3. Acceptance criteria

| Component | Done when |
| --- | --- |
| API | Valid request returns 200 with the 5 response fields; missing field, unknown category, extra field or NaN returns 422; with `MODEL_VERSION=v9` the process stays up, `/health` 200, `/ready` `/predict` `/explain` 503 JSON. |
| Bundle | All three fixture types load and give the same output twice; a pickled-module `model.pt`, a missing file, or a version/dir mismatch gives 503 with a readable `error`; score uses the stored Platt coefficients. |
| Metrics | After one `/predict`, one 404 and one 422: `route` label values are only templates or `unmatched`; `/metrics` is not counted; `model_info` is absent when not loaded. |
| Alerts | `promtool check config` passes; ApiDown fires within 1m30 of `stop api` and resolves after `start`; HighErrorRate fires within 2 min of the v9 switch under `demo_traffic.sh` and resolves within 90 s of the fix. Screenshots of both states. |
| Grafana | Fresh `docker compose up` on a clean machine shows all 6 panels with data and no datasource error, with no clicks. |
| Compose / image | `docker compose up -d --wait` goes healthy on macOS (arm64) and Linux; `pip list` in the image shows no `nvidia-*`; image size recorded in README (expect under 2 GB). |
| MLflow | Trainer in Compose logs a run and artifacts through `http://mlflow:5000`; UI reachable on host port 5001; data survives `docker compose restart`. |
| CI/CD | A PR with a failing test blocks; a failing test on main publishes no image; the smoke step fails if the image cannot serve `/predict`; deploy fails when the bundle directory is missing. |
| Rollback | v1 to v2 to v1 rehearsed with the 4 steps in under 1 min each way; retraining `--version v1` without `--force` is refused. |
| Load test | Script output (p95, 5xx count, RPS, machine) pasted in README; exit code 0 on the demo machine. |
