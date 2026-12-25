#!/usr/bin/env bash
# Serve the model the MLflow registry calls `champion` (or the alias given): one command.
#
#   bash scripts/update_model.sh             # or: make update-model
#   bash scripts/update_model.sh challenger  # try the newest gated model instead
#
# It runs the deploy agent against the local deploy/production.env (no git fetch): resolve the
# alias, fetch and golden-check the bundle, recreate api, check /ready and the smoke test, roll back
# on failure, add a row to docs/RELEASES.md. Already serving that model: nothing changes.
set -euo pipefail
cd "$(dirname "$0")/.."

ALIAS="${1:-champion}"
BASE="${BASE_URL:-http://localhost:8000}"

docker compose ps --status running --services | grep -qx mlflow ||
  { echo "MLflow is not running; start the stack with: make up" >&2; exit 1; }

desired="$(mktemp)"
trap 'rm -f "$desired"' EXIT
sed "s/^MODEL_ALIAS=.*/MODEL_ALIAS=$ALIAS/" deploy/production.env > "$desired"

DESIRED_FILE="$desired" bash scripts/deploy_agent.sh
echo "API now serves: $(curl -fsS --max-time 3 "$BASE/ready")"
