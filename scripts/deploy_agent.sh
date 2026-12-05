#!/usr/bin/env bash
# Pull-based deploy agent: make the running stack match deploy/production.env on origin/main.
#
#   1. Read the desired state (IMAGE_REPO, IMAGE_TAG, MODEL_ALIAS) from origin/main.
#   2. Resolve MODEL_ALIAS in the MLflow registry; fetch that bundle into models/ (golden-checked).
#   3. Same as what is served: no-op. Otherwise write .env, pull the image, recreate api, assert
#      /ready reports the model, run the smoke test.
#   4. Any failure in 3: restore the previous .env and recreate api (automatic rollback).
# Every run writes ops/status/deploy.json (Grafana "Last auto-deploy", alert DeployFailed) and every
# change appends to docs/RELEASES.md. Nothing listens for inbound connections: the host pulls.
#
# Run once: make deploy-once. Every 5 minutes (crontab -e):
#   */5 * * * * cd /path/to/customer-churn-prediction && bash scripts/deploy_agent.sh >> ops/deploy.log 2>&1
# Overrides (demo and tests): DESIRED_FILE=<path> reads a local file instead of origin/main.
set -euo pipefail
cd "$(dirname "$0")/.."

BASE="${BASE_URL:-http://localhost:8000}"
DESIRED_REF="${DEPLOY_REF:-origin/main}"
PY="${PYTHON:-.venv/bin/python}"
SMOKE_CMD="${SMOKE_CMD:-bash scripts/smoke.sh}"
COMPOSE=(env -u MODEL_VERSION -u IMAGE_TAG -u IMAGE_REPO docker compose)
export OPS_STATUS_DIR="${OPS_STATUS_DIR:-ops/status}"

LOCK=.deploy.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "another deploy is running ($LOCK exists)"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) deploy: $*"; }
status() { "$PY" -m churn.ops_status write --task deploy --status "$1" --detail "$2" > /dev/null; }
env_get() { sed -n "s/^$1=//p" "${2:-.env}" | tail -1; }
env_set() {
  if grep -qE "^$1=" .env; then
    sed -i.bak "s|^$1=.*|$1=$2|" .env && rm -f .env.bak
  else
    echo "$1=$2" >> .env
  fi
}
served_version() {
  curl -fsS --max-time 3 "$BASE/ready" 2>/dev/null \
    | sed -n 's/.*"model_version":"\([^"]*\)".*/\1/p' || true
}
release_row() {  # $1 reason
  local model tag type ap
  model="$(env_get MODEL_VERSION)"
  tag="$(env_get IMAGE_TAG)"
  read -r type ap < <("$PY" -c "
import json
m = json.load(open('models/$model/metadata.json'))
print(m['model_type'], round(m['metrics_val']['ap'], 4))
" 2>/dev/null || echo "? ?")
  echo "| $(date -u +%Y-%m-%dT%H:%MZ) | ${tag:-local} | $model | $type | $ap | deploy-agent | $1 |" \
    >> docs/RELEASES.md
}

# 1. desired state
desired="$(mktemp)"
trap 'rm -f "$desired"; rmdir "$LOCK" 2>/dev/null || true' EXIT
if [[ -n "${DESIRED_FILE:-}" ]]; then
  cp "$DESIRED_FILE" "$desired"
else
  git fetch --quiet origin
  git show "$DESIRED_REF:deploy/production.env" > "$desired"
fi
want_repo="$(env_get IMAGE_REPO "$desired")"
want_tag="$(env_get IMAGE_TAG "$desired")"
want_alias="$(env_get MODEL_ALIAS "$desired")"
want_repo="${want_repo:-churn-api}"
want_tag="${want_tag:-local}"
want_alias="${want_alias:-champion}"

# 2. resolve the model alias (fetches and verifies the bundle; touches nothing that is serving)
[[ -f .env ]] || cp .env.example .env
if ! want_model="$("${COMPOSE[@]}" --profile train run --rm trainer \
    python -m churn.registry fetch --alias "$want_alias" --print-version | tail -1)" \
    || [[ -z "$want_model" ]]; then
  log "cannot resolve $want_alias in the registry; nothing changed"
  status -1 "registry: cannot resolve alias $want_alias"
  exit 1
fi

cur_repo="$(env_get IMAGE_REPO)"
cur_tag="$(env_get IMAGE_TAG)"
cur_model="$(env_get MODEL_VERSION)"
if [[ "$cur_repo" == "$want_repo" && "$cur_tag" == "$want_tag" && "$cur_model" == "$want_model" \
      && "$(served_version)" == "$want_model" ]]; then
  log "up to date: $want_repo:$want_tag serving $want_model ($want_alias)"
  status 0 "up to date: $want_tag / $want_model"
  exit 0
fi

# 3. apply
log "deploying $want_repo:$want_tag with $want_model ($want_alias); was ${cur_repo}:${cur_tag} / $cur_model"
cp .env .env.prev
env_set IMAGE_REPO "$want_repo"
env_set IMAGE_TAG "$want_tag"
env_set MODEL_VERSION "$want_model"

apply() {
  if [[ "$want_tag" != "local" ]]; then
    "${COMPOSE[@]}" pull api || return 1
  fi
  "${COMPOSE[@]}" up -d --no-build --wait api || return 1
  [[ "$(served_version)" == "$want_model" ]] || { log "/ready does not report $want_model"; return 1; }
  $SMOKE_CMD > /dev/null || { log "smoke test failed"; return 1; }
}

if apply; then
  release_row "auto-deploy $want_alias"
  log "deployed: $want_tag / $want_model"
  status 1 "deployed $want_tag / $want_model ($want_alias)"
  rm -f .env.prev
  exit 0
fi

# 4. automatic rollback
log "deploy failed; rolling back to ${cur_tag} / ${cur_model}"
mv .env.prev .env
if "${COMPOSE[@]}" up -d --no-build --wait api && [[ "$(served_version)" == "$cur_model" ]]; then
  release_row "auto-rollback after failed deploy of $want_tag / $want_model"
  status -1 "deploy of $want_tag / $want_model failed; rolled back to $cur_tag / $cur_model"
else
  status -1 "deploy of $want_tag / $want_model failed and rollback did not become ready"
fi
exit 1
