# Single entry point for README, CI and the demo. GNU Make 3.81 compatible.
PYTHON ?= python3.11
VENV := .venv
BIN := $(VENV)/bin
MODEL ?= auto
PROM_IMAGE := prom/prometheus:v3.16.0

GIT_SHA ?= $(shell git rev-parse HEAD 2>/dev/null || echo local)
export GIT_SHA

.PHONY: setup data lint test test-real fixture train-local train evaluate-test build up down \
	smoke load demo-warmup switch promcheck freeze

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

train: VERSION ?= v1
train:
	docker compose up -d --wait mlflow
	docker compose --profile train run --rm trainer python -m churn.train --config configs/train.yaml --version $(VERSION) --model $(MODEL)

evaluate-test: VERSION ?= v1
evaluate-test:
	docker compose --profile train run --rm trainer python -m churn.evaluate --version $(VERSION)

build:
	docker compose build api

up: build
	docker compose up -d --wait api mlflow prometheus grafana

down:
	docker compose down

smoke:
	bash scripts/smoke.sh

load:
	$(BIN)/python scripts/load_test.py

demo-warmup:
	DURATION=600 bash scripts/demo_traffic.sh

switch:
	bash scripts/switch_model.sh $(VERSION)

promcheck:
	docker compose --env-file .env.example config -q
	docker run --rm -v "$(PWD)/monitoring/prometheus:/etc/prometheus:ro" --entrypoint promtool $(PROM_IMAGE) check config /etc/prometheus/prometheus.yml
	$(BIN)/python -m json.tool monitoring/grafana/dashboards/churn-api.json > /dev/null

freeze:
	docker compose run --rm --no-deps api pip freeze > constraints.txt
