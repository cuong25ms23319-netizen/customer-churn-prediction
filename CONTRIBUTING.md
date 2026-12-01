# Contributing

## Setup

```bash
make setup            # python3.11 venv in .venv + dev requirements + editable install
make lint && make test
```

Use `python3.11` only (`PYTHON ?= python3.11` in the Makefile). On macOS, `xgboost` needs
`brew install libomp`; torch 2.15.0 has no macOS x86_64 wheel, so Intel Macs work inside the container.

## Rules

- `docs/IMPLEMENTATION_PLAN.md` is the source of truth for contracts (schema, API JSON, bundle
  metadata, env vars, metrics, alerts). Change a contract there first.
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
- Pull requests need green CI and one review. Commit messages: imperative mood, one topic each.
