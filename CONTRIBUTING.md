# Contributing

## Team roles and responsibilities (Group 4)

| Member | Student ID | Role | Responsibilities | Main files |
| --- | --- | --- | --- | --- |
| Nguyễn Huy Cường | 25MS23319 | Team lead, modeling and deep learning | Model design and training (XGBoost baseline, MLP-PLR, TabICL teacher, distilled v5 student), experiments and evaluation, calibration and thresholds, MLflow registry, continuous training (retrain), final integration and review | `src/churn/train.py`, `src/churn/teacher.py`, `src/churn/retrain.py`, `scripts/distill_*.py`, `reports/distillation.md`, `reports/dl_research.md` |
| Lê Lâm Vĩnh | 25MS23328 | Business value and responsible AI | Problem framing and success metrics, EDA, cost and profit analysis (profit curve, budget simulation), explanations (SHAP), fairness checks, model card, care-team page requirements, slides and presentation script | `notebooks/`, `reports/profit_curve.md`, `reports/fairness_*.md`, `reports/shap_report.md`, `docs/MODEL_CARD.md`, `docs/presentation/` |
| Nguyễn Đức Minh Khoa | 25MS23333 | MLOps platform | Data pipeline and validation, tests, Docker and docker-compose, CI/CD workflows, FastAPI service, monitoring (Prometheus, Grafana, drift/PSI), Telegram alerting, deploy and rollback | `src/churn/data.py`, `tests/`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/`, `api/`, `monitoring/`, `deploy/`, `docs/ALERT_RUNBOOK.md` |

Shared: everyone reviews pull requests in another member's area and presents their own part.

## Branching and commits

- `main` is always releasable; nobody pushes to it directly.
- Work on a branch named `<area>/<short-topic>`, for example `model/kd-student`,
  `business/profit-curve`, `mlops/telegram-alerts`.
- Open a pull request to `main`; it needs green CI and one review from another member.
- Commit messages: imperative mood, one topic each (for example "Add PSI panel to Grafana").

## Setup

```bash
make setup            # python3.11 venv in .venv + dev requirements + editable install
make lint && make test
```

Use `python3.11` only (`PYTHON ?= python3.11` in the Makefile). On macOS, `xgboost` needs
`brew install libomp`; torch 2.15.0 has no macOS x86_64 wheel, so Intel Macs work inside the container.

## Rules

- Contracts live in the code and are pinned by tests: API JSON in `api/schemas.py`, bundle
  metadata in `REQUIRED_KEYS` (`src/churn/bundle.py`), env vars in `.env.example`, metrics in
  `api/metrics.py`, alerts in `monitoring/`. Change the test together with the contract.
- Tests land with the code they test. `make test` must stay offline (synthetic fixtures only) and
  keep coverage >= 75% over `src/churn` + `api`.
- `ruff check . && ruff format --check .` must pass (`make lint`).
- Never commit `data/raw/*`, `models/*` or `.env`. `data/manifest.json`, `splits/split_v1.json`,
  `reports/**`, `.env.example` and `constraints.txt` are tracked on purpose.
- `v1` / `v2` bundles are produced only by `make train` (trainer container). `make train-local` is a
  development check with `dev*` versions.
- The test split is evaluated exactly once (`make evaluate-test`), after a human has reviewed the
  validation numbers. The champion and threshold never change after that run.
- Any behavioural change to `features.add_features` requires bumping `FEATURE_VERSION`.
- Pull requests need green CI and one review (see Branching and commits).
