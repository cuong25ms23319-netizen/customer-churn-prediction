# Load test

- Date: 2026-12-07 15:26 UTC
- Target: `POST http://localhost:8000/predict`, 10 closed-loop clients, 10 s warm-up discarded, 60 s measured
- Machine: macOS-15.4.1-arm64-arm-64bit, 14 CPUs

| requests | RPS | p50 (ms) | p95 (ms) | p99 (ms) | status counts | result |
| --- | --- | --- | --- | --- | --- | --- |
| 7943 | 132.4 | 73.3 | 83.2 | 130.7 | {200: 7943} | PASS |

Pass criteria: p95 < 100 ms and no 5xx (status 0 = connection error).
