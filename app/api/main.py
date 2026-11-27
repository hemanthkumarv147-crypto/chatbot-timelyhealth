from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import traceback
from collections import defaultdict, deque
from typing import Dict
from contextlib import asynccontextmanager
from secrets import compare_digest, token_urlsafe

from anyio import CancelScope, fail_after
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from config import PROJECT_ROOT, settings
from app.rag.engine import NUM_CTX, ChatSession, get_collection
from app.rag.widget_chat import iter_respond

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("timelyhealth.api")

docs_url = "/docs" if settings.debug and settings.environment == "local" else None


def _sync_loop():
    from app.sync.website import LAST_SYNC, sync_all

    while True:
        try:
            sync_all()
        except Exception as exc:
            LAST_SYNC["running"] = False
            LAST_SYNC["last_error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        time.sleep(max(1, settings.website_sync_minutes) * 60)


def _ollama_client(timeout):
    import ollama

    return ollama.Client(host=settings.ollama_host, timeout=timeout)


def _prewarm_model():
    _ollama_client(settings.rag_response_seconds).chat(
        model=settings.llm_model, messages=[], keep_alive=settings.ollama_keep_alive,
        options={"num_ctx": NUM_CTX},
    )


async def _sample_event_loop():
    peak_ms = 0.0
    for_count = 0
    while True:
        started = time.perf_counter()
        await asyncio.sleep(0.1)
        peak_ms = max(peak_ms, (time.perf_counter() - started - 0.1) * 1000)
        for_count += 1
        if for_count == 50:
            LOGGER.info("chat_event_loop peak_lag_ms=%.1f", peak_ms)
            peak_ms, for_count = 0.0, 0

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _sync_thread_started
    try:
        await run_in_threadpool(get_collection)
    except Exception as exc:
        LOGGER.warning("ChromaDB not available at startup: %s", exc)
    if settings.ollama_prewarm:
        try:
            await run_in_threadpool(_prewarm_model)
        except Exception:
            LOGGER.warning("Ollama prewarm failed", exc_info=True)
    if settings.website_sync_enabled and not _sync_thread_started:
        thread = threading.Thread(target=_sync_loop, name="website-sync", daemon=True)
        thread.start()
        _sync_thread_started = True
    sampler = asyncio.create_task(_sample_event_loop()) if settings.rag_timings else None
    try:
        yield
    finally:
        if sampler:
            sampler.cancel()
            try:
                await sampler
            except asyncio.CancelledError:
                pass


app = FastAPI(
    title="Timely Health Chatbot API",
    version="1.0.0",
    description="FastAPI interface for the Timely Health / Iryax RAG chatbot.",
    docs_url=docs_url,
    redoc_url=docs_url,
    openapi_url="/openapi.json" if docs_url else None,
    lifespan=lifespan,
)

STATIC_DIR = PROJECT_ROOT / "frontend"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

MAX_BODY_BYTES = 2048
SESSION_TTL_SECONDS = 30 * 60

_sessions: Dict[str, ChatSession] = {}
_session_locks: Dict[str, threading.Lock] = {}
_session_seen: Dict[str, float] = {}
_sessions_lock = threading.Lock()
_rate_hits: dict[str, deque] = defaultdict(deque)
_sync_thread_started = False


async def _read_payload(request: Request) -> dict:
    raw = bytearray()
    try:
        with fail_after(5):
            async for chunk in request.stream():
                if len(raw) + len(chunk) > MAX_BODY_BYTES:
                    raise HTTPException(status_code=413, detail="Request body too large.")
                raw.extend(chunk)
    except TimeoutError as exc:
        raise HTTPException(status_code=408, detail="Request body timed out.") from exc
    try:
        payload = json.loads(raw.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise HTTPException(status_code=422, detail="Invalid JSON.")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Expected a JSON object.")
    return payload


def _session_id(payload: dict) -> str | None:
    value = payload.get("session_id")
    if value is None:
        return None
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        raise HTTPException(status_code=422, detail="Invalid session_id.")
    return value


def _parse_chat_payload(payload: dict) -> tuple[str, str | None]:
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Invalid JSON.")
    question = payload.get("question", payload.get("message"))
    if not isinstance(question, str) or not question.strip():
        raise HTTPException(status_code=422, detail="Question must be a nonempty string.")
    question = question.strip()
    if len(question) > settings.max_request_chars:
        raise HTTPException(status_code=422, detail="Question is too long.")
    session_id = _session_id(payload)
    return question, session_id


def _session_busy():
    LOGGER.info("chat_rejected reason=session_busy waiting=0")
    return HTTPException(
        status_code=503, detail="A chat request is already running for this conversation.",
        headers={"Retry-After": "2"},
    )

def _collect_result(session, session_lock, question):
    """Consume iter_respond events into one result dict for the JSON routes."""
    if not session_lock.acquire(blocking=False):
        raise _session_busy()
    try:
        pieces = []
        result = None
        for event in iter_respond(session, question):
            event_type = event.get("type")
            if event_type == "token":
                pieces.append(event.get("text") or "")
            elif event_type == "replace":
                pieces = [event.get("text") or ""]
            elif event_type == "done":
                result = event
            elif event_type == "error":
                raise RuntimeError(event.get("message") or "Chat failed.")
        if result is None:
            raise RuntimeError("Chat ended before the final response.")
        LOGGER.info("chat_terminal transport=json mode=%s", result.get("mode", "UNKNOWN"))
        if not result.get("answer"):
            result["answer"] = "".join(pieces)
        return result
    finally:
        session_lock.release()


def _chat_payload(session_id: str, result: dict) -> dict:
    return {
        "session_id": session_id,
        "answer": str(result.get("answer", "")),
        "sources": list(result.get("sources", []) or []),
        "mode": str(result.get("mode", "UNKNOWN")),
    }


def _client_ip(request: Request) -> str:
    if request.client:
        return request.client.host
    return "unknown"


def _purge_rate_buckets(now: float) -> None:
    for ip, bucket in list(_rate_hits.items()):
        if all(now - ts > 60 for ts in bucket):
            del _rate_hits[ip]


def _prune_sessions() -> None:
    now = time.monotonic()
    expired = [
        sid for sid, seen in _session_seen.items()
        if now - seen > SESSION_TTL_SECONDS
        and not (_session_locks.get(sid) and _session_locks[sid].locked())
    ]
    for sid in expired:
        _sessions.pop(sid, None)
        _session_locks.pop(sid, None)
        _session_seen.pop(sid, None)


@app.middleware("http")
async def protect_requests(request: Request, call_next):
    if request.method != "POST":
        return await call_next(request)

    content_length = request.headers.get("content-length")
    if request.method == "POST" and content_length:
        try:
            body_size = int(content_length)
            if body_size < 0:
                raise ValueError("negative content length")
            if body_size > MAX_BODY_BYTES:
                return JSONResponse({"detail": "Request body too large."}, status_code=413)
        except ValueError:
            return JSONResponse({"detail": "Invalid content length."}, status_code=400)

    now = time.monotonic()
    ip = _client_ip(request)
    if len(_rate_hits) >= 10000:
        _purge_rate_buckets(now)
    if ip not in _rate_hits and len(_rate_hits) >= 10000:
        return JSONResponse({"detail": "Too many active clients."}, status_code=429, headers={"Retry-After": "60"})
    bucket = _rate_hits[ip]
    while bucket and now - bucket[0] > 60:
        bucket.popleft()
    if len(bucket) >= settings.rate_limit_per_minute:
        return JSONResponse({"detail": "Rate limit exceeded. Try again shortly."}, status_code=429, headers={"Retry-After": "60"})
    bucket.append(now)
    return await call_next(request)


class ChatAdmissionMiddleware:
    """Bound active turns until the full JSON response or SSE stream has closed."""

    def __init__(self, app, limit):
        self.app = app
        self.slots = threading.BoundedSemaphore(max(1, limit))
        self.active = 0
        self.metrics_lock = threading.Lock()

    async def __call__(self, scope, receive, send):
        path = scope.get("path")
        if scope["type"] != "http" or scope["method"] != "POST" or path not in {"/chat", "/api/chat"}:
            await self.app(scope, receive, send)
            return

        if not self.slots.acquire(blocking=False):
            LOGGER.warning("chat_rejected path=%s reason=capacity active=%d waiting=0", path, self.active)
            response = JSONResponse(
                {"detail": "The chatbot is busy. Try again shortly."},
                status_code=503, headers={"Retry-After": "2", "Cache-Control": "no-store"},
            )
            await response(scope, receive, send)
            return

        with self.metrics_lock:
            self.active += 1
            active = self.active
        started = time.perf_counter()
        status = 0

        async def send_response(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = [(key, value) for key, value in message.get("headers", []) if key != b"cache-control"]
                message = {**message, "headers": [*headers, (b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff")]}
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        finally:
            with self.metrics_lock:
                self.active -= 1
            self.slots.release()
            LOGGER.info("chat_request path=%s status=%d elapsed_ms=%.1f active_at_admission=%d waiting=0",
                        path, status, (time.perf_counter() - started) * 1000, active)


app.add_middleware(ChatAdmissionMiddleware, limit=settings.max_concurrent_chats)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    expose_headers=["Retry-After"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Admin-Token"],
)





def _get_session(session_id: str | None) -> tuple[str, ChatSession, threading.Lock]:
    with _sessions_lock:
        _prune_sessions()
        sid = session_id
        if sid not in _sessions:
            if len(_sessions) >= max(1, settings.max_chat_sessions):
                raise HTTPException(status_code=503, detail="Chat session capacity reached.", headers={"Retry-After": "30"})
            sid = token_urlsafe(32)
            _sessions[sid] = ChatSession()
            _session_locks[sid] = threading.Lock()
        _session_seen[sid] = time.monotonic()
        return sid, _sessions[sid], _session_locks[sid]


@app.get("/")
def root():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    try:
        count = get_collection().count()
        status = "ok"
        error = None
    except Exception as exc:
        count = 0
        status = "degraded"
        LOGGER.warning("Health check failed: %s", exc)
        error = "Index unavailable."
    payload = {
        "status": status,
        "service": "Timely Health Chatbot API",
        "environment": settings.environment,
        "chroma_chunk_count": count,
    }
    if error:
        payload["error"] = error
    return payload


@app.get("/ready")
def ready():
    checks = {"chroma": False, "ollama": False}
    errors = {}
    try:
        checks["chroma"] = get_collection().count() > 0
    except Exception as exc:
        LOGGER.warning("Index readiness check failed: %s", exc)
        errors["chroma"] = "Index unavailable."
    try:
        models = {item.model for item in _ollama_client(settings.ollama_ready_timeout).list().models}
        required = {settings.llm_model, settings.embedding_model}
        checks["ollama"] = all(
            (name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest") in models
            for name in required
        )
        if not checks["ollama"]:
            errors["ollama"] = "Ollama is reachable but required models were not listed."
    except Exception as exc:
        LOGGER.warning("Model readiness check failed: %s", exc)
        errors["ollama"] = "Model service unavailable."
    ready_ok = all(checks.values())
    return JSONResponse({
        "status": "ok" if ready_ok else "not_ready",
        "checks": checks,
        "errors": errors,
    }, status_code=200 if ready_ok else 503)


@app.get("/sync-status")
def sync_status():
    from app.sync.website import LAST_SYNC
    return {
        "enabled": settings.website_sync_enabled,
        "interval_minutes": settings.website_sync_minutes,
        "running": LAST_SYNC["running"],
        "last_finished": LAST_SYNC["last_finished"],
        "failed_pages": len(LAST_SYNC["last_failures"]),
    }


@app.post("/api/sync")
def trigger_sync(
    force: bool = False,
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
):
    if not settings.admin_token:
        raise HTTPException(status_code=404, detail="Admin sync is not enabled.")
    if not compare_digest((x_admin_token or "").encode(), settings.admin_token.encode()):
        raise HTTPException(status_code=401, detail="Invalid admin token.")
    from app.sync.website import print_report, sync_all
    try:
        report, failures = sync_all(force=force)
        print_report(report, failures)
    except Exception as exc:
        LOGGER.exception("Website sync failed")
        raise HTTPException(status_code=503, detail="Website sync failed.") from exc
    return JSONResponse(
        {"status": "partial_failure" if failures else "ok", "failures": failures, "report": report},
        status_code=503 if failures else 200,
    )


class _SessionStream(StreamingResponse):
    def __init__(self, content, session_lock, **kwargs):
        super().__init__(content, **kwargs)
        self.session_lock = session_lock

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                with CancelScope(shield=True):
                    await self.body_iterator.aclose()
            finally:
                self.session_lock.release()

@app.post("/chat")
async def chat_stream(request: Request):
    payload = await _read_payload(request)
    question, asked_session = _parse_chat_payload(payload)
    session_id, session, session_lock = _get_session(asked_session)
    accept = (request.headers.get("accept") or "").lower()
    wants_json = "application/json" in accept and "text/event-stream" not in accept
    if wants_json:
        try:
            result = await run_in_threadpool(
                _collect_result, session, session_lock, question
            )
        except HTTPException:
            raise
        except Exception as exc:
            LOGGER.warning("chat_failed transport=json error=%s", type(exc).__name__)
            raise HTTPException(status_code=503, detail="The chatbot could not process this request.") from exc
        return JSONResponse(_chat_payload(session_id, result))

    if not session_lock.acquire(blocking=False):
        raise _session_busy()

    def event_stream():
        yield f"data: {json.dumps({'type': 'meta', 'session_id': session_id})}\n\n"
        try:
            completed = False
            events = (
                iter_respond(session, question, progress=True)
                if "text/event-stream; progress=1" in accept
                else iter_respond(session, question)
            )
            for event in events:
                event["session_id"] = session_id
                if event.get("type") in {"done", "error"}:
                    completed = True
                    LOGGER.info("chat_terminal transport=sse event=%s mode=%s",
                                event["type"], event.get("mode", "UNKNOWN"))
                yield f"data: {json.dumps(event)}\n\n"
            if not completed:
                raise RuntimeError("Chat ended before the final response.")
        except Exception as exc:
            LOGGER.warning("chat_failed transport=sse error=%s", type(exc).__name__)
            yield f"data: {json.dumps({'type': 'error', 'message': 'The chatbot could not process this request.'})}\n\n"

    async def managed_stream():
        events = event_stream()
        try:
            async for event in iterate_in_threadpool(events):
                yield event
        finally:
            with CancelScope(shield=True):
                await run_in_threadpool(events.close)

    return _SessionStream(
        managed_stream(), session_lock,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/chat")
async def chat_json(request: Request):
    payload = await _read_payload(request)
    question, asked_session = _parse_chat_payload(payload)
    session_id, session, session_lock = _get_session(asked_session)

    try:
        result = await run_in_threadpool(
            _collect_result, session, session_lock, question
        )
    except HTTPException:
        raise
    except Exception as exc:
        LOGGER.warning("chat_failed transport=json error=%s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="The chatbot could not process this request.",
        ) from exc

    return _chat_payload(session_id, result)


@app.post("/reset")
@app.post("/api/reset")
async def reset_chat(request: Request):
    session_id = _session_id(await _read_payload(request))
    if not session_id:
        raise HTTPException(status_code=422, detail="session_id is required.")
    with _sessions_lock:
        _prune_sessions()
        session = _sessions.pop(session_id, None)
        lock = _session_locks.pop(session_id, None)
        _session_seen.pop(session_id, None)

    if session is None or lock is None:
        return {"status": "ok", "message": "No active session found."}

    def _reset():
        with lock:
            session.reset()

    await run_in_threadpool(_reset)
    return {"status": "ok", "message": "Conversation memory cleared."}
