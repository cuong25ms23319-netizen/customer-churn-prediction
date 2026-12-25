# Continuous training from GitHub Actions

`.github/workflows/retrain.yml` runs the retrain job from GitHub on a **self-hosted runner**: a
small agent installed on the machine that already runs the Compose stack. GitHub's own runners
cannot reach MLflow on that machine, so they could train but not register a model.

```
GitHub (Run workflow / Monday 02:00 UTC)
        │
        ▼
self-hosted runner on the host ──► scripts/ci_retrain.sh
        │  check    stack is up, data is there
        │  sample   (demo) simulated new customers into data/incoming/
        │  run      make retrain: validate, train, quality gate, register `challenger`
        ▼  summary  gate numbers on the run page, retrain.json as an artifact
MLflow registry: new version with alias `challenger`. The API keeps the champion.
```

A person promotes the challenger (`make promote MV=<n> REASON=...`); the deploy agent then rolls
it out (`make deploy-once`).

## One-time setup (about 5 minutes, done by the repository owner)

1. GitHub: repository **Settings → Actions → Runners → New self-hosted runner**. Pick the host's
   OS and run the commands GitHub shows, on the host. They contain a registration token; do not
   commit or share it.
2. When `config.sh` asks for labels, add `churn-host`.
3. Start the runner: `./run.sh` in the runner folder (keep the terminal open during the demo).
4. GitHub: **Settings → Secrets and variables → Actions → Variables → New repository variable**:
   `CHURN_HOME` = absolute path of this checkout on the host.
5. On the host: `make up` and `make data` have been run, and `.venv` exists (`make setup`).

## Run it

GitHub: **Actions → retrain → Run workflow**.

| Input | Meaning |
| --- | --- |
| `sample_rows` | Demo only: write this many simulated new customers first (default 500). `0` uses `data/incoming/` as it is. |
| `seed` | Demo only: seed for the simulated customers (default 12). Measured on 2026-12-25 (E07 only, teacher scores the new customers, about 50 s per run): seed 12 passes the gate (AP 0.668 vs champion 0.668); seed 11 is rejected on the senior FPR gap (0.248 > 0.193 + 0.05). Empty uses the run number. |
| `force` | Train even when `data/incoming/` has not changed since the last run. |

The run page shows the result table (new AP against the champion's, senior FPR gap, rows added).
The job is red when the gate rejects the model or the run fails, green when a challenger was
registered or there was nothing to do.

The same steps run without GitHub: `CHURN_HOME=$PWD bash scripts/ci_retrain.sh check` (then
`sample`, `run`, `summary`).

## Safety

- The workflow starts only by hand or on the schedule, never on a pull request: a self-hosted
  runner must not run code from forks. The other workflows stay on GitHub's runners.
- The job runs the code of the host checkout, inside the image built there. It warns when the
  checkout is not at the commit the workflow was started for; rebuild with `make build` after
  pulling.
- It never promotes and never touches the test split.

## Limits

- The schedule only fires while the host and the runner are on; the `retrainer` container
  (`make retrainer`) covers the same schedule without GitHub.
- The demo's new customers are copies of training rows under new IDs, so the gate's AP on the
  merged validation set is optimistic. Real new data would not have this problem.
- The job trains E07 only. The TabICL teacher scores just the new training customers, with the
  customers it already scored as context (about 30 s for 500 to 600 customers, 2.4 GB of memory;
  the checkpoint comes from the host's `~/.cache/huggingface`, mounted into the container).

## Serve a model from GitHub

`.github/workflows/serve-model.yml` (**Actions → serve-model → Run workflow**, alias `champion` or
`challenger`) runs `scripts/update_model.sh` on the same runner, the same as `make update-model`:
resolve the alias in MLflow, fetch and check the bundle, recreate api, check `/ready` and the smoke
test, roll back on failure. The run page shows the model served before and after. Promoting stays
a human step (`make promote MV=<n> REASON=...`).
