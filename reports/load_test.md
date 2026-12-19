# Load test

- Date: 2026-12-19 05:23 UTC
- Target: `POST http://localhost:8000/predict`, 10 closed-loop clients, 10 s warm-up discarded, 60 s measured
- Machine: macOS-15.4.1-arm64-arm-64bit, 14 CPUs

| requests | RPS | p50 (ms) | p95 (ms) | p99 (ms) | status counts | result |
| --- | --- | --- | --- | --- | --- | --- |
| 7535 | 125.6 | 76.1 | 91.6 | 148.7 | {200: 7535} | PASS |

Pass criteria: p95 < 100 ms and no 5xx (status 0 = connection error).
