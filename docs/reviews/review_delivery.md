# Delivery & Grading-Risk Review — SOLUTION_PROPOSAL.md

Reviewer role: technical lead / QA. Scope: delivery, testing, docs, plan, team split, demo, repo hygiene.
Reviewed: `SOLUTION_PROPOSAL.md` (Nov 29, 2026). Repo state at review: no commits, only the proposal file.

Verdict: the scope is right-sized and should not grow. The gaps below are about **reproducibility from a fresh clone**, **what the "stub" is**, **CI evidence that actually exercises the risky paths**, and **a live demo that works inside 6 minutes**. No new services or tools are proposed; additions are small files (`Makefile`, `pyproject.toml`, `.gitignore`, one download script, one model card).

Severity: **blocker** = fix before coding starts or a rubric item cannot be verified by a grader; **major** = likely to cost marks or break the demo; **minor** = cheap polish.

## 1. Findings

| ID | Sev | Issue (proposal reference) | Concrete fix |
| --- | --- | --- | --- |
| D01 | blocker | Dataset acquisition is a manual comment (`# copy Telco CSV vào data/raw/`). Kaggle needs a login; `data/manifest.json` records a SHA-256 but nothing compares it to an expected value, so two members can train on different files. | Add `scripts/download_data.py`: fetch `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/<commit-sha>/data/Telco-Customer-Churn.csv` (URL confirmed reachable on `master`; pin a commit SHA, not `master`) to `data/raw/telco.csv`, verify against `data.sha256` in `configs/schema.yaml`, exit non-zero on mismatch. Record the SHA on first download. Expose as `make data`. Manual Kaggle copy stays as a documented fallback behind `--skip-download` (still validated by the 7 checks: 7,043 rows, 1,869 churn, 11 blank `TotalCharges`). |
| D02 | blocker | No `.gitignore` / `.dockerignore` anywhere; the tree lists `models/` and `data/raw/` without saying what is tracked. `splits/split_v1.json` is not in the tree at all, and `data/manifest.json` sits in a directory that will be ignored wholesale. | `.gitignore`: `data/raw/*` (keep `.gitkeep`), `models/*` (keep `.gitkeep`), `mlruns/`, `mlflow.db`, `.env`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.coverage`, `htmlcov/`, `.venv/`. **Tracked on purpose:** `data/manifest.json`, `splits/split_v1.json`, `reports/*.json|md`, `.env.example`. `.dockerignore`: `.git`, `.venv`, `data/`, `models/`, `mlruns/`, `docs/` (data and models reach containers only as volumes). |
| D03 | blocker | Fresh-clone path is broken: `.env.example` says `MODEL_VERSION=v1` but `models/v1` is untracked, so a grader's `docker compose up` gives `/ready` 503. No single documented chain from clone to a working `/predict`. | README quickstart = `make setup data train up smoke` (v1 is retrained deterministically: seed 42 + committed split). Also attach `models/v1` and `models/v2` as assets on the final Git tag so the grader can skip training. Rehearse on a clean clone in week 4 (Phase 4 DoD). |
| D04 | blocker | "API stub đọc fixture bundle" is undefined. If it reads a bundle, it already needs schema, features, preprocessor and bundle format — i.e. M3 is blocked on M1 and M2 from day 1, and week 1 is not parallelisable. | Freeze the **contract on day 2** in one PR: `configs/schema.yaml` (17 fields + categories), `examples/customer.json`, `metadata.json` keys, and `churn.bundle.save_bundle()/load_bundle()` with one method `predict_proba(df) -> float`. Define the stub precisely: real FastAPI app with final request/response schemas, `/health`, `/ready`, `/metrics`, real `load_bundle()` on a fixture (LR on 300 synthetic rows); `/explain` returns 501 and `suggested_action` is a constant until week 2. |
| D05 | major | `scripts/make_fixture_bundle.py` could become a second implementation of bundle writing. Then CI passes while the real bundle fails to load. The fixture model type is also unspecified: if it is LR only, `model.pt` loading, XGBoost loading and `GradientExplainer` (the item the proposal itself flags as riskiest) are never run in CI. | Fixture script must call the same `churn.train` + `save_bundle()` with a tiny config (gate = 0). Build three fixtures (`lr`, `xgb`, `mlp`; each < 3 s on 300 rows) and parametrize `tests/model/test_bundle.py` and the `/predict` + `/explain` integration tests over them. |
| D06 | major | No train/serve parity test. Valid values live in three places (`schema.yaml`, Pydantic schemas, `metadata.json`) with nothing asserting they agree — the classic silent-skew bug. | `tests/integration/test_parity.py`: (a) score from API for `examples/customer.json` equals offline `bundle.predict_proba` on the same row (1e-6); (b) Pydantic field names/enums == `schema.yaml` == `metadata.json["features"]`. Generate Pydantic enums from `schema.yaml` if cheap. |
| D07 | major | `HighErrorRate` demo as written ("gửi 50 request") will probably **not fire**: after the container is recreated the `status="503"` series is new, a burst of 50 lands inside one 15 s scrape, and `rate()` sees a flat counter (increase 0). Resolution is also slow: `rate(...[5m])` keeps old error samples for up to 5 min. | Send errors continuously (`scripts/demo_errors.sh`: ~2 req/s for 3 min) and pre-initialise the series at startup (`.labels("/predict","POST","503").inc(0)`). Use `rate(...[1m])` + `for: 1m` for this rule. Verify the timing in week 3 and write measured fire/resolve times into the demo script. |
| D08 | major | `evaluation_interval` is never set; Prometheus default is 1 m, so `ApiDown` (`for: 1m`) can take over 2 min. Live demo budget is 6 min for predict + explain + alert + rollback; two alerts cannot both fire and resolve live. | `prometheus.yml`: `global: {scrape_interval: 15s, evaluation_interval: 15s}`. Live order: predict → explain → promote v1→v2 → rollback → `docker compose stop api` and narrate Grafana while `ApiDown` goes pending → firing (~75 s) → start. Show `HighErrorRate` as recorded screenshots; keep it live only for Q&A. |
| D09 | major | Dashboards will be empty at demo time: panels use `[5m]`, `[15m]`, `increase(...[1h])` on a freshly started stack. Rollback step 1 is "edit `.env` by hand" in front of an audience. | `make demo-warmup` (runs `load_test.py --rps 2 --duration 600` over a few varied `examples/*.json`) started 10 min before. `make switch VERSION=v1` wraps `scripts/switch_model.sh`: rewrites `MODEL_VERSION` in `.env`, `docker compose up -d api`, waits on `/ready`, prints the version, appends a line to `docs/RELEASES.md`. |
| D10 | major | Nothing in CI ever starts the built image ("không dựng Compose"), so `CMD`, healthcheck, `/models` mount and `MODEL_DIR` are only checked by hand. `deploy.yml` without a self-hosted runner never runs at all, so there is zero executed CD evidence. | Keep `ci.yml` as is. Make `deploy.yml` (`workflow_dispatch`) runnable on `ubuntu-latest` as a deploy rehearsal: pull `ghcr.io/...:<image_tag>` → `make fixture` → `MODEL_VERSION=test-fixture-lr docker compose up -d api` → `bash scripts/smoke.sh` → `down`. One green run = CD screenshot. README still says production deploy is manual. |
| D11 | major | One image for train + serve includes torch, xgboost, shap, mlflow. Default Linux `pip install torch` pulls CUDA wheels (multi-GB): breaks "CI under 5 minutes", slows GHCR push and every teammate's first build. | Dockerfile installs torch from `--index-url https://download.pytorch.org/whl/cpu` (works on amd64 and arm64 Macs), pinned version, `python:3.11-slim`, requirements layer before source copy. CI: `actions/setup-python` with `cache: pip`; buildx with `cache-from/to: type=gha`. Teammates build locally (`IMAGE_TAG=local`), never pull the amd64 image on Apple Silicon. |
| D12 | major | Coverage is listed as evidence but has no target, no config and no tool in the tree. `src/churn/` layout has no packaging: `python -m churn.train` and test imports fail without `pip install -e .`. No home for ruff/pytest/coverage config. | Add `pyproject.toml` (package `churn` from `src/`, ruff, pytest `testpaths`, coverage `source = ["src/churn","api"]`). CI runs `pytest --cov --cov-fail-under=75` (use the course threshold if the rubric states one). Split `requirements.txt` (pinned runtime) / `requirements-dev.txt` (pytest, pytest-cov, ruff, httpx). |
| D13 | major | No `Makefile`; the runbook is nine raw commands that will drift between README, CI and the demo. Bundles trained in a host venv/notebook can differ from the serving image's sklearn/torch versions. | Add `Makefile` (targets in §2, Phase 0). CI and README call the same targets. Rule in CONTRIBUTING: `v1`/`v2` bundles are produced only by `make train` (trainer container). |
| D14 | major | System Design (15%) has no architecture diagram — only prose and a tech table. Model card is promised in Responsible AI and the team table but is missing from the repo tree and from every week of the plan. | `ARCHITECTURE.md`: one Mermaid component diagram (train path vs serve path vs monitoring), one `/predict` sequence diagram, the existing trade-off table. Add `docs/MODEL_CARD.md` (intended use, data, metrics with CI, fairness table, limitations, SHAP wording) — draft in week 2, final in week 4, owner M2. |
| D15 | major | Tests arrive late: data/model tests are scheduled for week 3 and "4 test groups in CI" is a week-3 exit criterion, on top of M4's heaviest week (6 panels, 2 alerts, release, deploy, v2, rollback, runbook). M1 is nearly idle in weeks 3–4. | Tests land in the same PR as the code (branch protection: CI + 1 review). Week 1 exit: `test_features`, `test_validation`, `test_bundle`, minimal `test_api` green. Move `ci.yml`, `deploy.yml` rehearsal and promtool checks to M1; M4 keeps monitoring, release, rollback. |
| D16 | major | 3-person variant merges M3 + M4: one person owns API, rules, integration tests, smoke, load test, Dockerfile, Compose, monitoring, CI/CD, rollback and runbook. | 3-person split: **A** data + features + all tests + CI + fixture; **B** modeling + explain + fairness + rules + model card; **C** API + Docker/Compose + monitoring + release/rollback. Docs: README (C), ARCHITECTURE (A), slides (B). |
| D17 | major | Documentation (10%) has reviewers but no primary owners, no required section list, and no place for evidence files. | Owners per D16 / 4-person: README M3, ARCHITECTURE M4, MODEL_CARD M2, CONTRIBUTING + RELEASES M1. Evidence under `docs/evidence/` (named `NN-what.png`), numeric results under `reports/`. README sections: problem, quickstart, architecture link, results table, test/coverage, monitoring + alert evidence, rollback, limitations, team contributions. |
| D18 | minor | `tests/model/test_gate.py` "runs at trainer step" — a pytest file that is not run by CI is untested logic. | Gate is a function `evaluate.check_gate(metrics, cfg)` called by `train` (non-zero exit, no export). `test_gate.py` unit-tests it in CI with synthetic metrics (pass and fail). |
| D19 | minor | Untested but cheap: split is disjoint/stratified/reproducible; threshold picker (constraint met vs max-F1 fallback); `/predict` returns 503 (not a crash) when the bundle is missing; unknown path does not create a new `route` label; `alerts.yml`/`prometheus.yml`/dashboard JSON are syntactically valid. | Add `tests/unit/test_split.py`, `tests/unit/test_threshold.py`, two cases in `test_api.py`, and `make promcheck` (`docker run --rm --entrypoint promtool prom/prometheus check config/rules`, `python -m json.tool` on the dashboard) as a CI step. |
| D20 | minor | `release.yml` and `ci.yml` both trigger on push to `main` independently, so an image can be pushed for a commit whose tests fail. GHCR needs `permissions: packages: write` and a lower-case image name. | Make release a job in the same workflow with `needs: [test]` and `if: github.ref == 'refs/heads/main'`, or trigger via `workflow_run` on CI success. |
| D21 | minor | MLflow evidence is ephemeral (SQLite in a named volume, `mlruns` ignored); `docker compose down -v` deletes the experiment history. "Test set run once" has no enforcement. | Trainer also writes `reports/experiments.csv` and `reports/metrics_val.json` (committed). `make evaluate-test` writes `reports/test_metrics.json` with git SHA and refuses to run if the file exists. Screenshot the MLflow compare view into `docs/evidence/`. |
| D22 | minor | Wording inconsistency: architecture section says Grafana "đánh giá 2 alert"; the alert section says Prometheus evaluates them. Load-test tool is unnamed. | State once: Prometheus evaluates, Grafana displays `ALERTS`. Fix `load_test.py` to stdlib threads + `httpx` (no Locust), output a markdown table to `reports/load_test.md`. |
| D23 | minor | `docs/RELEASES.md` has no format; public repo has no dataset attribution. | One table: date, `IMAGE_TAG`, `MODEL_VERSION`, model type, AP val, operator, reason (appended by `make switch`). README: dataset source + licence note. |

Not flagged (deliberately): no Alertmanager, no Streamlit, no Postgres, no registry, single validation split, manual load test — all consistent with the simple scope and already listed as limitations.

## 2. Phased implementation order

Each phase is a set of small PRs; a phase is done only when every command in its DoD exits 0.

### Phase 0 — Scaffold (days 1–2, all members, contract PR)

Files:
- `.gitignore`, `.dockerignore`, `.env.example`, `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`
- `Makefile` with targets: `setup` (venv + `pip install -e . -r requirements-dev.txt`), `data`, `fixture`, `lint`, `test`, `train VERSION= MODEL=`, `up`, `down`, `smoke`, `load`, `switch VERSION=`, `demo-warmup`, `promcheck`, `evaluate-test`
- `configs/schema.yaml` (17 request fields, categories, ranges, `data.url`, `data.sha256`)
- `scripts/download_data.py`, `data/raw/.gitkeep`, `models/.gitkeep`, `examples/customer.json`
- `src/churn/__init__.py`, `src/churn/bundle.py` (interface + `metadata.json` keys only), `tests/unit/test_placeholder.py`
- `.github/workflows/ci.yml` (ruff + pytest), `README.md` (quickstart skeleton), `CONTRIBUTING.md` (branch → PR → CI + 1 review; bundles only via `make train`)

DoD:
```bash
make setup && make lint && make test
make data                      # downloads, SHA-256 matches, writes data/manifest.json
git status --short             # no data/raw/*.csv, no models/*, no .env
gh run list --workflow ci.yml --limit 1   # conclusion: success
```

### Phase 1 — Walking skeleton (rest of week 1)

Files:
- `src/churn/data.py` (load + the 7 validation checks + split writer), `src/churn/features.py`, `src/churn/train.py` (E00 dummy, E01 LR, E02 XGBoost; MLflow logging), `src/churn/bundle.py` (real save/load)
- `splits/split_v1.json`, `data/manifest.json` (committed outputs)
- `scripts/make_fixture_bundle.py` (calls `churn.train` on 300 synthetic rows generated from `schema.yaml`)
- `api/main.py` (`/health`, `/ready`, `/predict`, `/metrics`; `/explain` → 501), `api/schemas.py`, `api/metrics.py`
- `Dockerfile` (CPU torch index), `docker-compose.yml` (api, mlflow, prometheus, grafana, trainer profile)
- `monitoring/prometheus/prometheus.yml` (job `churn-api`, 15 s scrape + evaluation), `monitoring/grafana/provisioning/{datasources,dashboards}/*.yml`, `monitoring/grafana/dashboards/churn-api.json` (1 panel)
- `tests/unit/test_features.py`, `tests/unit/test_split.py`, `tests/data/test_validation.py`, `tests/model/test_bundle.py`, `tests/integration/test_api.py` (ready / predict 200 / 422 / 503 on bad version / metrics), `scripts/smoke.sh`

DoD (run by **every** member on their own machine):
```bash
make fixture                                     # models/test-fixture-lr/{preprocessor.joblib,model.joblib,metadata.json}
make test                                        # unit + data + model + integration on fixture
MODEL_VERSION=test-fixture-lr docker compose up -d --build api mlflow prometheus grafana
curl -f localhost:8000/ready
curl -f -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/customer.json
curl -s localhost:9090/api/v1/targets | grep -q '"health":"up"'
curl -sf localhost:3000/api/health
make train VERSION=v0                            # MLflow UI :5000 shows >= 2 runs (E01, E02)
```

### Phase 2 — Real model (week 2)

Files:
- `src/churn/train.py` (+ E03/E04 MLP, 3 seeds), `src/churn/evaluate.py` (metrics, threshold picker, Platt calibration, `check_gate`, bootstrap CI), `src/churn/explain.py`, `src/churn/rules.py`, `src/churn/fairness.py`, `configs/train.yaml`
- `api/main.py` (`/explain` real, rules wired into `/predict`)
- `scripts/make_fixture_bundle.py` (now emits `lr`, `xgb`, `mlp` fixtures)
- `tests/unit/test_rules.py`, `tests/unit/test_threshold.py`, `tests/model/test_gate.py`, `tests/integration/test_parity.py`; `test_bundle.py` and `test_api.py` parametrized over the three fixtures
- `reports/metrics_val.json`, `reports/experiments.csv`, `reports/feature_ablation.md`, `reports/fairness.md`, `docs/MODEL_CARD.md` (draft)

DoD:
```bash
make test                                         # includes --cov-fail-under; all three fixture types
make train VERSION=v1                             # gate passes, writes models/v1/, updates reports/
make up && curl -sf localhost:8000/ready | grep -q '"model_version":"v1"'
curl -f -X POST localhost:8000/explain -H 'content-type: application/json' -d @examples/customer.json
MODEL_VERSION=v1 pytest tests/model tests/integration/test_parity.py -q   # real bundle, manual
git tag model-v1                                  # v1 frozen; threshold locked in metadata.json
```

### Phase 3 — Monitoring, CI/CD, rollback (week 3)

Files:
- `monitoring/prometheus/alerts.yml` (ApiDown, HighErrorRate with `[1m]`), `monitoring/grafana/dashboards/churn-api.json` (6 panels)
- `.github/workflows/ci.yml` (+ fixture ×3, docker build with gha cache, `docker compose config`, `make promcheck`, release job `needs: test`), `.github/workflows/deploy.yml` (rehearsal on hosted runner)
- `scripts/switch_model.sh`, `scripts/demo_errors.sh`, `scripts/load_test.py`
- `docs/RELEASES.md`, `ARCHITECTURE.md` (draft with Mermaid diagrams), `README.md` (runbook + rollback section)

DoD:
```bash
make promcheck
make train VERSION=v2 MODEL=mlp
make switch VERSION=v2 && curl -s localhost:8000/ready | grep -q '"model_version":"v2"'
make switch VERSION=v1 && curl -s localhost:8000/ready | grep -q '"model_version":"v1"'
docker compose stop api && sleep 90 && curl -s localhost:9090/api/v1/alerts | grep -q '"alertname":"ApiDown".*"state":"firing"'
docker compose start api
MODEL_VERSION=v9 docker compose up -d api && bash scripts/demo_errors.sh && curl -s localhost:9090/api/v1/alerts | grep -q HighErrorRate
make switch VERSION=v1
gh workflow run deploy.yml -f image_tag=<sha> -f model_version=test-fixture-lr && gh run watch
```
Capture while doing the above: `docs/evidence/01-ci-green.png` … `06-rollback-v1.png` (list in §3).

### Phase 4 — Evidence and docs (week 4)

Files:
- `reports/test_metrics.json` (written once), `reports/load_test.md`, `docs/evidence/*.png`
- `README.md`, `ARCHITECTURE.md`, `docs/MODEL_CARD.md`, `docs/RELEASES.md` (final); slides; `docs/DEMO_SCRIPT.md` (commands, measured timings, which screenshot backs up each step)

DoD:
```bash
make evaluate-test                                # refuses to run a second time
make demo-warmup & make load                      # p95 and 5xx rate + machine spec → reports/load_test.md
# clean-clone rehearsal on a machine that has never built the project:
git clone <repo> fresh && cd fresh && cp .env.example .env && make setup data train up smoke
make test && gh run list --limit 3                # all green on the commit to be tagged
git tag v1.0 && gh release create v1.0 models-v1.tar.gz models-v2.tar.gz
```
Plus two timed demo rehearsals following `docs/DEMO_SCRIPT.md`; every rubric row in §3 has a link in the README.

## 3. Rubric → evidence mapping

| Rubric item | Concrete evidence (file / command / screenshot) | Owner | Status in proposal |
| --- | --- | --- | --- |
| A. Problem Definition (10%) | README §Problem: users table, scope/non-goals, success metrics at business/model/system level with **measured** values filled in from `reports/test_metrics.json` (lift@10%, AP + CI) and `reports/load_test.md` (p95) | M2 + M3 | Targets defined; measured values TBD; needs to move from proposal into README |
| B. System Design (15%) | `ARCHITECTURE.md`: Mermaid component + sequence diagram, tech/trade-off table, bundle contract (`metadata.json` keys), release model (`IMAGE_TAG` vs `MODEL_VERSION`), limitations | M4 | Trade-off table exists; **diagram missing (D14)** |
| C. Implementation (40%) — data | `src/churn/data.py`, `data/manifest.json`, `splits/split_v1.json`, `make data` output | M1 | Designed; acquisition gap (D01) |
| C. — modeling | `reports/metrics_val.json`, `reports/experiments.csv`, 4-experiment table with ± std, `reports/feature_ablation.md`, MLP learning curve, MLflow compare screenshot | M2 | Designed; evidence persistence gap (D21) |
| C. — serving | `api/`, Swagger screenshot, `curl` transcripts for `/predict`, `/explain`, 422, 503 | M3 | Designed; stub undefined (D04) |
| C. — containerisation | `Dockerfile`, `docker-compose.yml`, `docker compose ps` all healthy, clean-clone rehearsal log | M4 | Designed; fresh-clone gap (D03), image size (D11) |
| C. — monitoring | `churn-api.json` (6 panels) screenshot with traffic, `alerts.yml`, screenshots of ApiDown and HighErrorRate firing + resolved | M4 | Designed; demo will not fire as scripted (D07, D08) |
| D. Testing (part of 15%) | `tests/{unit,data,model,integration}`, CI log with coverage %, `reports/load_test.md` | M1 | 4 groups defined; no coverage target (D12), fixture/parity gaps (D05, D06) |
| D. CI/CD (part of 15%) | Green `ci.yml` run, GHCR package page with `<sha>` tag, green `deploy.yml` rehearsal run, `docs/RELEASES.md`, rollback screenshots v1→v2→v1 | M4 (+M1) | CI designed; no executed CD evidence (D10) |
| E. Responsible AI (10%) | `reports/fairness.md` (TPR/FPR gaps with 95% CI and group counts), `docs/MODEL_CARD.md`, SHAP global plot + one local example with log-odds wording, README §Limitations and human oversight | M2 | Method defined; **model card not in tree or plan (D14)** |
| F. Documentation (10%) | `README.md` (quickstart that works from clean clone), `ARCHITECTURE.md`, `CONTRIBUTING.md`, `docs/MODEL_CARD.md`, `docs/RELEASES.md`, `docs/DEMO_SCRIPT.md`, `docs/evidence/` | all (D17) | Files listed; no owners or required sections |
| Team contribution | PR history with CI + 1 review per PR, `git shortlog -sn`, README contributions table | all | Stated as a goal; enforced by branch protection (D15) |
| Presentation / demo | Slides, `docs/DEMO_SCRIPT.md` with measured timings, backup screenshots mapped per step | all | 19-min outline exists; live alert timing infeasible as written (D08) |

## 4. Week-1 realism (short answer)

Realistic only if (a) the contract PR (Phase 0) merges by day 2, (b) the stub is the real API on a fixture bundle as defined in D04, and (c) week 1 carries LR + XGBoost only as thin baselines — no calibration, threshold tuning, SHAP or rules. The riskiest week-1 item is not code but "runs on every member's machine": do the Docker build with CPU-only torch (D11) on day 3, not day 7.
