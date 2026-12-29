# Releases

One row per model switch, appended by `make switch VERSION=...` (`scripts/switch_model.sh`).
`IMAGE_TAG` is the code version (container image), `MODEL_VERSION` the model bundle in `models/`.

| date | IMAGE_TAG | MODEL_VERSION | model type | AP val | operator | reason |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-01T00:55Z | local | v2 | mlp | 0.6608 | cuong | promote-mlp-v2 |
| 2026-12-01T00:56Z | local | v1 | xgb | 0.6683 | cuong | rollback-to-v1 |
| 2026-12-01T01:01Z | local | v1 | xgb | 0.6683 | cuong | alert-drill-recovery |
| 2026-12-05T11:45Z | local | v4 | xgb | 0.6783 | deploy-agent | auto-deploy champion |
| 2026-12-05T11:46Z | local | v4 | xgb | 0.6783 | deploy-agent | auto-rollback after failed deploy of does-not-exist / v4 |
| 2026-12-05T11:48Z | local | v1 | xgb | 0.6683 | deploy-agent | auto-deploy champion |
| 2026-12-07T14:55Z | local | v2 | mlp | 0.6608 | cuong | demo: promote v2 |
| 2026-12-07T14:56Z | local | v1 | xgb | 0.6683 | cuong | demo: rollback to v1 |
| 2026-12-19T05:22Z | local | v5 | mlp | 0.6693 | deploy-agent | auto-deploy champion |
| 2026-12-25T16:10Z | local | v11 | mlp | 0.668 | deploy-agent | auto-deploy champion |
| 2026-12-25T16:16Z | local | v5 | mlp | 0.6693 | deploy-agent | auto-deploy champion |
| 2026-12-25T16:22Z | local | v12 | mlp | 0.668 | deploy-agent | auto-deploy champion |
| 2026-12-25T16:26Z | local | v5 | mlp | 0.6693 | deploy-agent | auto-deploy champion |
| 2026-12-25T16:28Z | local | v13 | mlp | 0.6713 | deploy-agent | auto-deploy champion |
| 2026-12-25T16:39Z | local | v14 | mlp | 0.6628 | deploy-agent | auto-deploy champion |
| 2026-12-25T16:40Z | local | v5 | mlp | 0.6693 | deploy-agent | auto-deploy champion |
| 2026-12-26T06:50Z | local | v14 | mlp | 0.6628 | deploy-agent | auto-deploy champion |
