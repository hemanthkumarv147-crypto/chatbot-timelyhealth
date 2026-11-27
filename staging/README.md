# Timely Health staging runbook

## Provisioning and secrets

Use a private staging host with Python 3.10, existing Ollama models, Nginx and a certificate for the approved staging hostname. Size it from the rehearsal report and repeat the sustained load test on the chosen host. Use a single Uvicorn worker. Sessions, admission, rate limits and RAG caches are process-local; add shared rate controls and a session strategy before scaling beyond one worker.

Copy `staging.env.example` into a private service environment file and replace the example hostname, API origin, index path and TLS paths. Restrict the environment file and certificate key to their service accounts. Leave the admin token empty and both sync flags disabled. Mount Ollama and FastAPI on loopback. Never copy the live SQLite files while writers are active: take a consistent filesystem snapshot or pause the writer during copy, record checksums, and mount only the copy in staging. Do not run ingestion commands against that copy.

Start FastAPI with these environment variables already exported and run `python -m app`. Include the Nginx template from the Nginx HTTP configuration after substituting real hostnames and verifying it with `nginx -t`. Validate `/ready` before placing the widget script on the staging website. Use the script tag in `embed.html` with an absolute HTTPS script URL and matching `data-api-base` for a separate site origin. Add that exact site origin to CORS. The proxy keeps admin, sync, health internals, and direct API routes private.

## Monitoring and acceptance

Check HTTPS readiness every 30 seconds and alert after three consecutive failures. Investigate the Chroma count and installed Ollama models privately. Collect `chat_request`, `chat_terminal`, `chat_failed`, `chat_rejected`, and latency stage logs. Group by route, outcome and duration. Alert on sustained capacity rejection above 5%, unexpected errors above 1%, or verified answer p95 above 15 seconds for 5 minutes. Track host CPU, RSS and available memory as well as Ollama model residency. Alert when memory pressure or CPU saturation coincides with rejected requests or timeouts. Keep raw questions, session tokens and secrets out of monitoring.

Run the included HTTPS rehearsal with the project interpreter, OpenSSL available on PATH or through `STAGING_OPENSSL`, and `CHROMA_DB_PATH` pointing to a disposable index outside the project data directory. Set `STAGING_LOG` to a private log path. Run `python staging/validate.py`. Use `STAGING_LOAD_SECONDS` to increase each test window on a dedicated host. Set `STAGING_LOAD_20=1` only after the earlier tiers pass. For a short security and stream check, set `STAGING_LOAD_SECONDS=0`, `STAGING_BROWSER=0`, `STAGING_CHECK_TIMING=1`, `STAGING_CHECK_RATE=1`, and `STAGING_RATE_LIMIT=4`. The local proxy is a test fixture. Validate the actual Nginx config, trusted TLS, browser integration, and traffic limits on the staging host before production approval.

## Release and rollback

Before rollout, record the API revision, widget asset version, proxy config version, model names and versions, and index snapshot checksum. Confirm readiness, supported and unsupported answers, verified citations, capacity retry, mobile layout, logs and sustained load. Keep the previous API, widget and Nginx config deployable. Roll back by restoring and reloading the previous Nginx config and switching back the previous widget asset and API process. Point it to its corresponding verified index snapshot. Validate readiness, an SSE chat and a citation before restoring traffic. Expect process-local sessions to reset on restart. Keep production deployment subject to explicit approval.
