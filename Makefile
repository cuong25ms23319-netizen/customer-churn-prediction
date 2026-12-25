# Single entry point for README, CI and the demo. GNU Make 3.81 compatible.
PYTHON ?= python3.11
VENV := .venv
BIN := $(VENV)/bin
MODEL ?= auto
PROM_IMAGE := prom/prometheus:v3.16.0

GIT_SHA ?= $(shell git rev-parse HEAD 2>/dev/null || echo local)
export GIT_SHA

.PHONY: demo-console update-model model-pack model-install alert-test telegram-chat-id error-analysis setup dl-research data lint test test-real fixture train-local train evaluate-test build up down \
	smoke load demo-warmup switch promcheck promtest freeze registry register promote fetch-model mlflow-artifacts \
	drift-backfill drift-demo retrain retrainer deploy-once profit shap anomaly oneclass-cl distill imbalance supcon-kd finetune-report survival

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements-dev.txt
	$(BIN)/pip install -e . --no-deps

data:
	$(BIN)/python scripts/download_data.py

lint:
	$(BIN)/ruff check . && $(BIN)/ruff format --check .

test:
	$(BIN)/pytest --cov --cov-fail-under=75

test-real:
	$(BIN)/pytest -m real

fixture:
	$(BIN)/python scripts/make_fixture_bundle.py --out models

train-local: VERSION ?= dev1
train-local:
	$(BIN)/python -m churn.train --config configs/train.yaml --version $(VERSION) --model $(MODEL) --no-mlflow

# v5 = E07 (production). The XGBoost rollback bundle: make train VERSION=v1 MODEL=xgb
train: VERSION ?= v5
train:
	docker compose up -d --wait mlflow
	docker compose --profile train run --rm trainer python -m churn.train --config configs/train.yaml --version $(VERSION) --model $(MODEL)

evaluate-test: VERSION ?= v1
evaluate-test:
	docker compose --profile train run --rm trainer python -m churn.evaluate --version $(VERSION)

build:
	docker compose build api

up: build ops-dirs
	docker compose up -d --wait api mlflow prometheus grafana ops-exporter alertmanager

ops-dirs:
	mkdir -p ops/status data/incoming

down:
	docker compose down

smoke:
	bash scripts/smoke.sh

load:
	$(BIN)/python scripts/load_test.py

profit:
	$(BIN)/python scripts/profit_curve.py

shap:
	$(BIN)/python scripts/shap_report.py

anomaly:
	$(BIN)/python scripts/try_anomaly.py

oneclass-cl:
	OMP_NUM_THREADS=1 $(BIN)/python scripts/oneclass_contrastive.py

# Students and report from the cached TabICL scores (the teacher step is in the script docstring)
distill:
	$(BIN)/python scripts/distill_benchmark.py

# SupCon + KD study on the CV folds (needs reports/distillation_teacher_cv.npz).
supcon-kd:
	$(BIN)/python scripts/supcon_kd.py screen
	$(BIN)/python scripts/supcon_kd.py run
	MLFLOW_TRACKING_URI=$(or $(MLFLOW_TRACKING_URI),http://localhost:5001) $(BIN)/python scripts/supcon_kd.py report

# Class imbalance study on the CV folds (needs reports/distillation_teacher_cv.npz).
imbalance:
	$(BIN)/python scripts/imbalance_study.py

# Alerts to Telegram: see docs/ALERT_RUNBOOK.md for the one-time setup.
alert-test:
	bash scripts/alert_test.sh

telegram-chat-id:
	bash scripts/telegram_chat_id.sh

# Why every model stops near AP 0.67: error overlap, segments, learning curves, call budgets.
error-analysis:
	$(BIN)/python scripts/error_analysis.py predict
	$(BIN)/python scripts/error_analysis.py curves
	$(BIN)/python scripts/error_analysis.py report

# Optional: fine-tuned TabICL as the teacher. The slow teacher stage is in the script docstring.
finetune-report:
	$(BIN)/python scripts/finetune_tabicl.py report

dl-research:
	$(BIN)/python scripts/dl_benchmark.py 2

survival:
	$(BIN)/python scripts/survival_curve.py

demo-warmup:
	DURATION=600 bash scripts/demo_traffic.sh

# Share bundles through a GitHub Release (models/ is not in git): scripts/model_release.sh
model-pack:
	VERSIONS="$(or $(VERSIONS),v5 v1)" bash scripts/model_release.sh pack

model-install:
	bash scripts/model_release.sh install

switch:
	bash scripts/switch_model.sh $(VERSION)

promcheck:
	docker compose --env-file .env.example config -q
	docker run --rm -v "$(PWD)/monitoring/prometheus:/etc/prometheus:ro" --entrypoint promtool $(PROM_IMAGE) check config /etc/prometheus/prometheus.yml
	$(BIN)/python -m json.tool monitoring/grafana/dashboards/churn-api.json > /dev/null
	$(MAKE) promtest

promtest:
	docker run --rm -v "$(PWD)/monitoring/prometheus:/etc/prometheus:ro" --entrypoint promtool $(PROM_IMAGE) test rules /etc/prometheus/tests/drift_test.yml

freeze:
	docker compose run --rm --no-deps api pip freeze > constraints.txt

# Model registry (MLflow)
TRAINER := docker compose --profile train run --rm trainer

registry:
	$(TRAINER) python -m churn.registry list

register: VERSION ?= v1
register:
	$(TRAINER) python -m churn.registry register --version $(VERSION) $(if $(ALIAS),--alias $(ALIAS))

# make promote MV=2 REASON="beats v1 on AP"   (MV = registry version number)
promote:
	$(TRAINER) python -m churn.registry promote --model-version $(MV) --alias $(or $(ALIAS),champion) --reason "$(REASON)"

fetch-model:
	$(TRAINER) python -m churn.registry fetch --alias $(or $(ALIAS),champion)

# Attach model card, plots and reports to the run a registered bundle points to (no retraining).
# Runs from the host venv against the MLflow container; make mlflow-artifacts VERSION=v1
mlflow-artifacts: VERSION ?= v1
mlflow-artifacts:
	MLFLOW_TRACKING_URI=$(or $(MLFLOW_TRACKING_URI),http://localhost:5001) \
		$(BIN)/python -m churn.artifacts log --version $(VERSION)

# Drift
drift-backfill: VERSION ?= v1
drift-backfill:
	$(TRAINER) python -m churn.drift backfill --version $(VERSION)

drift-demo:
	$(BIN)/python scripts/drift_traffic.py --mode $(or $(MODE),drift) --n $(or $(N),600)

# Retrain and deploy automation
retrain: ops-dirs
	$(TRAINER) python -m churn.retrain run $(if $(FORCE),--force)

retrainer: ops-dirs
	docker compose --profile ops up -d retrainer

deploy-once: ops-dirs
	bash scripts/deploy_agent.sh

# Serve the model behind the registry alias (default champion), no git needed:
#   make update-model            make update-model ALIAS=challenger
update-model: ops-dirs
	bash scripts/update_model.sh $(or $(ALIAS),champion)

# Web page with one button per demo step: http://127.0.0.1:8090 (Ctrl+C to stop)
demo-console: ops-dirs
	$(BIN)/python scripts/demo_console.py
