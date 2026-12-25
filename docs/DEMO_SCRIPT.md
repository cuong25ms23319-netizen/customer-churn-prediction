# Demo script (6-minute live slot)

Live order: predict, explain, roll back v5 (E07, deep learning) to v1 (XGBoost), return to v5,
ApiDown. HighErrorRate is rehearsed and
recorded in Phase 3 and shown live only in Q&A. Every step has a backup screenshot in
`docs/evidence/` **[HUMAN]**.

## Demo console (buttons instead of a terminal)

`make demo-console`, then open http://127.0.0.1:8090. One button per step: retrain (seed 12
passes, seed 11 is rejected), registry, promote the challenger, serve the champion, promote v5,
smoke test, stop and start the API, test alert, drifted and normal traffic. Each button runs a
fixed command from `scripts/demo_console.py` and streams its output; the header shows the API,
the model it serves, and the last retrain and deploy. "Promote challenger" reads the registry
version from MLflow (registry numbers and bundle names no longer match, for example bundle v12 =
registry version 14). Measured on 2026-12-25: retrain button 52 s, registry 2 s.

## Before the slot

```bash
cp .env.example .env            # MODEL_VERSION=v5 (E07)
make up                         # api, mlflow, prometheus, grafana healthy
make smoke
make demo-warmup &              # 10 minutes of traffic so the panels are filled
```

Open: Swagger `localhost:8000/docs`, Grafana `localhost:3000` (dashboard "Churn API"),
Prometheus `localhost:9090/alerts`, MLflow `localhost:5001`.

## Steps

| # | Action | Command | Expect | Backup |
| --- | --- | --- | --- | --- |
| 1 | Predict | Swagger `POST /predict` with the example | `risk_level`, `suggested_action` | `evidence/NN-predict.png` |
| 2 | Explain | Open http://localhost:8000/ui, click the "Rủi ro cao" card, click the top customer, open "Thử thay đổi", set Contract to One year, "Chấm lại" | list of 7,043 customers; score, action, SHAP waterfall; what-if shows the risk drop (7216-EWTRS with v5: 91% → 84%; with XGBoost v1: 87% → 66%). `main_reason` is filled only by tree bundles | Swagger `POST /explain?top_k=5` |
| 3 | Rollback | `make switch VERSION=v1` | `/ready` shows v1 (XGBoost); dashboard panel 6 shows v1; `/predict` now returns `main_reason` | `evidence/NN-switch-v2.png` |
| 4 | Return | `make switch VERSION=v5` | `/ready` shows v5 (E07); row in `docs/RELEASES.md` | `evidence/NN-rollback.png` |
| 5 | ApiDown | Open the Telegram group (web.telegram.org), then `docker compose stop api`, wait, `docker compose start api` | after about 25 s a Telegram message "ĐANG KÊU · API không phản hồi" with what to do; 15-20 s after the restart a "ĐÃ HẾT" message. `make alert-test` sends a test message within seconds. Without Telegram set up, show http://localhost:9093 | screenshot of the Telegram group |
| 6 | Drift | `make drift-demo MODE=drift` | FeatureDrift + ScoreDrift pending, then firing; "Drift & automation" row shows the moved fields | `evidence/grafana_drift_detected.jpg` |
| 7 | Retrain (CT) | GitHub: Actions → retrain → Run workflow (self-hosted runner, `docs/CT_GITHUB_ACTIONS.md`). Without GitHub: `.venv/bin/python scripts/make_incoming_sample.py --n 500 --seed 12 && make retrain FORCE=1` | run page shows the gate table; new version registered as `challenger` in MLflow; `/ready` still shows v5. With seed 11 the gate rejects the new model (senior FPR gap), which shows the gate at work and fires `RetrainFailed` | `ops/status/retrain.json` |
| 8 | Auto-deploy | `make promote MV=<n> REASON=...` then `DESIRED_FILE=deploy/production.env make deploy-once` | `/ready` shows the new champion; RELEASES row by deploy-agent | `evidence/grafana_auto_rollback.jpg` |

Q&A only: `bash scripts/demo_traffic.sh &` then `bash scripts/switch_model.sh v9 --allow-missing`
(HighErrorRate), fixed with `make switch VERSION=v5`.

## Measured timings

Measured on 2026-12-01 on the demo stack (Apple M4 Pro, 14 CPUs, Docker Desktop 29.0.1), using
Prometheus `/api/v1/alerts` polled every 5 s. Re-measure on the presentation machine if it differs.

| Event | Modelled | Measured |
| --- | --- | --- |
| ApiDown fires after `stop api` | ~25 s | 19 s at Alertmanager (+5 s group wait) |
| ApiDown resolves after `start api` | – | 7 s at Alertmanager (message within 10 s more) |
| HighErrorRate fires after switch to v9 (continuous traffic) | ~1m25 | 101 s |
| HighErrorRate resolves after switch back | 40–60 s | 55 s |
| Model switch v1 → v2 → v1 (`make switch`, incl. `/ready` check) | a few seconds | 7 s each |
| Load test p95 (`make load`) | < 100 ms | v5 (E07): 91.6 ms on 2026-12-19; XGBoost v1 with SHAP-based actions: 83.2 ms (10 clients, 60 s, 0 errors) |
| FeatureDrift + ScoreDrift fire after 600 drifted requests (2026-12-05) | 15m window, for 2m | 125 s |
| Normal traffic, 600 real rows: highest PSI | < 0.1 | 0.029 (score) |
| `make retrain` on 700 new rows (train, gate, register) | – | 36 s; 45 s on 2026-12-19 through `scripts/ci_retrain.sh` (v6 = E02, AP 0.683 vs champion 0.676, challenger) |
| `make retrain` on 500 new rows, E07 only, teacher scores the new customers | – | about 50 s on 2026-12-25, of which the teacher about 30 s: seed 12 passed (AP 0.668 vs champion 0.668, challenger); seed 11 rejected by the gate (senior FPR gap 0.248 > 0.193 + 0.05). 700 rows: 53 s, teacher 32 s for 595 customers |
| Deploy agent: alias change v1 → v4 (resolve, recreate, smoke) | – | 10 s |
| Deploy agent: broken image tag → automatic rollback | – | 6 s, no downtime (pull failed first) |
