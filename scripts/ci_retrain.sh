#!/usr/bin/env bash
# Steps of .github/workflows/retrain.yml, runnable by hand on the host as well:
#   CHURN_HOME=$PWD bash scripts/ci_retrain.sh check|sample|run|summary
set -euo pipefail
export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"

: "${CHURN_HOME:?set the CHURN_HOME repository variable to the checkout that runs the stack}"
cd "$CHURN_HOME"
STATUS=ops/status/retrain.json

case "${1:-}" in
check)
  have=$(git rev-parse HEAD)
  if [ -n "${EXPECTED_SHA:-}" ] && [ "$have" != "$EXPECTED_SHA" ]; then
    echo "::warning::host checkout is at ${have:0:7}, the workflow was started for ${EXPECTED_SHA:0:7}"
  fi
  docker compose ps --status running --services | grep -qx mlflow ||
    { echo "::error::MLflow is not running; start the stack with: make up"; exit 1; }
  test -f data/raw/telco.csv || { echo "::error::data/raw/telco.csv is missing; run: make data"; exit 1; }
  echo "host ready: $(git rev-parse --short HEAD), MLflow running"
  ;;
sample)
  .venv/bin/python scripts/make_incoming_sample.py --n "${SAMPLE_ROWS:-500}" --seed "${SEED:-${RUN_NUMBER:-7}}"
  ;;
run)
  code=0
  make retrain FORCE="${FORCE:-}" || code=$?
  [ "$code" -eq 0 ] || echo "::error::retrain did not produce a challenger (see the result below)"
  exit "$code"
  ;;
summary)
  .venv/bin/python - "$STATUS" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    print("No retrain status was written.")
    sys.exit(0)
s = json.loads(path.read_text())
outcome = {1: "challenger registered", 0: "nothing to do", -1: "failed or rejected by the gate"}
print(f"## Retrain: {outcome.get(s.get('status'), s.get('status'))}\n")
print(f"{s.get('detail', '')}\n")
rows = [
    ("New bundle", s.get("version")),
    ("MLflow registry version", s.get("registry_version")),
    ("AP on validation, new model", s.get("ap_new")),
    ("AP on validation, champion", s.get("ap_champion")),
    ("Senior FPR gap, new model", s.get("fpr_gap_new")),
    ("Senior FPR gap, champion", s.get("fpr_gap_champion")),
    ("Teacher (TabICL): new customers scored", s.get("teacher_scored")),
    ("Teacher time, seconds", s.get("teacher_seconds")),
    ("Data", s.get("data")),
]
rows = [(k, v) for k, v in rows if v is not None]
if rows:
    print("| | |\n| --- | --- |")
    for k, v in rows:
        print(f"| {k} | {v} |")
    print("\nThe API keeps serving the current champion. Promote with `make promote MV=<n>`.")
PY
  ;;
*)
  echo "usage: ci_retrain.sh check|sample|run|summary" >&2
  exit 2
  ;;
esac
