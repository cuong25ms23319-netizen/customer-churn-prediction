#!/usr/bin/env bash
# Send a test alert to Alertmanager; it fires now and resolves itself after about 90 seconds.
#   make alert-test            (ALERT=ApiDown by default)
set -euo pipefail
name=${ALERT:-ApiDown}
url=${ALERTMANAGER_URL:-http://localhost:9093}
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
end=$(python3 -c "from datetime import datetime, timedelta, UTC; print((datetime.now(UTC) + timedelta(seconds=90)).strftime('%Y-%m-%dT%H:%M:%SZ'))")
curl -fsS -X POST "$url/api/v2/alerts" -H 'Content-Type: application/json' -d "[{
  \"labels\": {\"alertname\": \"$name\", \"severity\": \"critical\", \"test\": \"yes\"},
  \"annotations\": {\"summary\": \"Test alert sent by make alert-test. There is no incident.\"},
  \"startsAt\": \"$start\", \"endsAt\": \"$end\"}]"
echo "sent test alert $name to $url (resolves in about 90 s)"
