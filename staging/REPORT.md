# Phase 6 local staging report

## Scope

The rehearsal ran on loopback with two HTTPS origins, a temporary localhost certificate and an isolated ChromaDB copy. FastAPI ran in production mode with one worker, four concurrent chat slots, website sync disabled, and the admin token empty. The local proxy exercised the widget and upstream admission path. The supplied Nginx template requires validation on the intended host.

## Browser and HTTPS

Chromium opened the embedded launcher and displayed six quick actions, then completed eight real conversations. Catalog, Payroll follow-up, services, membership, contact, privacy and family benefits each had a citation. The unsupported invoice-export question displayed the missing-evidence message with no citations. First visible text samples were 0.716 s for the catalog, 0.366 s for the Payroll follow-up and 6.243 s for missing evidence. Escape closed the panel and the launcher reopened it within a 390 px mobile viewport.

The HTTP client validated the temporary certificate against its local trust root. Chromium allowed the local test certificate. The proxy returned 308 for HTTP, rejected a mismatched Host, blocked the admin route, rejected an oversized body and denied a disallowed CORS origin. SSE returned meta, answer and terminal events without compression. The verified terminal response contract, stream cancellation UI, session reset, unsafe citation filtering and manual capacity retry passed Chromium regression checks.

In a separate timed SSE check, the proxy delivered meta and progress at 2.090 s and 2.092 s. The first verified text and terminal event arrived at 7.941 s. A separate low-limit run returned 200, 200, 429 and 429 across four additional requests carrying different client-supplied forwarding values. The proxy retained one client rate bucket, successful turns received distinct server-issued session IDs, and 429 responses included Retry-After.

## Load

Each tier issued traffic over a 20-second window and allowed the outstanding requests to drain. Rates use elapsed wall time including the drain. Percentiles are calculated on completed SSE responses. Small samples make these percentiles descriptive of this run only.

| Users | Requests | Requests/s | First text p50 / p95 | Total p50 / p95 | HTTP 503 | HTTP 429 | Errors / timeouts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.24 | 2.491 / 8.703 s | 2.495 / 8.706 s | 0 | 0 | 0 / 0 |
| 5 | 19 | 0.69 | 3.991 / 15.573 s | 4.057 / 15.574 s | 4 (21.1%) | 0 | 0 / 0 |
| 10 | 45 | 1.26 | 3.068 / 15.623 s | 3.172 / 15.625 s | 28 (62.2%) | 0 | 0 / 0 |

Sampled host CPU peaks were 40.0%, 28.7% and 38.5%. Peak app process-tree RSS was 127, 136 and 141 MiB. Peak host memory used was approximately 15,306, 14,854 and 14,629 MiB. Ollama reported 2,329 MiB for the answer model and 320 MiB for the embedding model. Host-wide usage includes other processes. The 20-user tier was skipped after substantial admission rejection at 10 users. A multi-minute target-host soak remains required.

## Regression and operational checks

209 Python, 9 Chromium and 5 frontend streaming tests passed. The local staging API emitted request latency, terminal modes and capacity rejections to the configured local log. The runbook provides probe frequency, alert thresholds and rollback steps. The production-site copy, actual Nginx instance, public certificate chain, Firefox and WebKit, staging monitoring collector and broader prompt-injection review remain pending. No production deployment, hosting purchase, index rebuild, commit or push took place.
