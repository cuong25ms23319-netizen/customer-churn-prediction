# Releases

One row per model switch, appended by `make switch VERSION=...` (`scripts/switch_model.sh`).
`IMAGE_TAG` is the code version (container image), `MODEL_VERSION` the model bundle in `models/`.

| date | IMAGE_TAG | MODEL_VERSION | model type | AP val | operator | reason |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-01T00:55Z | local | v2 | mlp | 0.6608 | cuong | promote-mlp-v2 |
| 2026-12-01T00:56Z | local | v1 | xgb | 0.6683 | cuong | rollback-to-v1 |
| 2026-12-01T01:01Z | local | v1 | xgb | 0.6683 | cuong | alert-drill-recovery |
