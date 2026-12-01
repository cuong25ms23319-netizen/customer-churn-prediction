#!/usr/bin/env bash
# Continuous demo traffic: one POST /predict every 0.5 s over examples/*.json.
# Runs until Ctrl-C, or for DURATION seconds. Prints one status code per request; never exits on errors.
set -uo pipefail
cd "$(dirname "$0")/.."
BASE="${BASE_URL:-http://localhost:8000}"
DURATION="${DURATION:-0}"
FILES=(examples/*.json)
start=$(date +%s)
i=0
while :; do
  if (( DURATION > 0 && $(date +%s) - start >= DURATION )); then
    break
  fi
  file="${FILES[$((i % ${#FILES[@]}))]}"
  code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/predict" \
    -H 'Content-Type: application/json' --data @"$file" || true)
  echo "$code"
  i=$((i + 1))
  sleep 0.5
done
