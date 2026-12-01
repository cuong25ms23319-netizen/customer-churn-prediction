#!/usr/bin/env bash
# Switch the served model version: rewrite .env, recreate api, assert /ready, log the release.
# Usage: scripts/switch_model.sh VERSION [--allow-missing]   (--allow-missing: v9 demo only)
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="${1:?usage: switch_model.sh VERSION [--allow-missing]}"
ALLOW_MISSING="${2:-}"
BASE="${BASE_URL:-http://localhost:8000}"

if [[ "$ALLOW_MISSING" != "--allow-missing" && ! -f "models/$VERSION/metadata.json" ]]; then
  echo "models/$VERSION/metadata.json not found; refusing to switch" >&2
  exit 1
fi
[[ -f .env ]] || cp .env.example .env
if grep -qE '^MODEL_VERSION=' .env; then
  sed -i.bak "s/^MODEL_VERSION=.*/MODEL_VERSION=$VERSION/" .env && rm -f .env.bak
else
  echo "MODEL_VERSION=$VERSION" >> .env
fi

if [[ "$ALLOW_MISSING" == "--allow-missing" ]]; then
  env -u MODEL_VERSION docker compose up -d api
  echo "switched to $VERSION without readiness check (--allow-missing)"
  exit 0
fi
env -u MODEL_VERSION docker compose up -d --wait api
curl -fsS "$BASE/ready" | grep -q "\"model_version\":\"$VERSION\"" \
  || { echo "/ready does not report $VERSION" >&2; exit 1; }

IMAGE_TAG="$(grep -E '^IMAGE_TAG=' .env | cut -d= -f2- || true)"
read -r MODEL_TYPE AP_VAL < <(python3 -c "
import json, sys
m = json.load(open('models/$VERSION/metadata.json'))
print(m['model_type'], round(m['metrics_val']['ap'], 4))
")
echo "| $(date -u +%Y-%m-%dT%H:%MZ) | ${IMAGE_TAG:-local} | $VERSION | $MODEL_TYPE | $AP_VAL" \
  "| ${USER:-unknown} | ${REASON:-switch} |" >> docs/RELEASES.md
echo "serving $VERSION"
