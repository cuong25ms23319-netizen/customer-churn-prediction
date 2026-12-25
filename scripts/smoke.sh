#!/usr/bin/env bash
# Smoke test against a running API (default http://localhost:8000).
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${BASE_URL:-http://localhost:8000}"
VERSION="${MODEL_VERSION:-$(grep -E '^MODEL_VERSION=' .env | cut -d= -f2-)}"

curl -fsS "$BASE/health" > /dev/null && echo "health ok"
curl -fsS "$BASE/ready" | grep -q "\"$VERSION\"" && echo "ready ok ($VERSION)"
curl -fsS -X POST "$BASE/predict" -H 'Content-Type: application/json' \
  --data @examples/customer.json && echo
curl -fsS -X POST "$BASE/explain?top_k=3" -H 'Content-Type: application/json' \
  --data @examples/customer.json | grep -q '"contributions"' && echo "explain ok"
# read the whole page first: grep -q stops early and curl would report a write error
metrics="$(curl -fsS "$BASE/metrics")"
grep -q http_requests_total <<< "$metrics" && echo "metrics ok"
echo "smoke passed"
