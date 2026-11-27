# Timely Health / Iryax RAG Chatbot: Architecture and Function Reference

## Scope and evidence

This document describes the implementation in the checked workspace, not an
idealized RAG design. The primary web request path is
`frontend/chat-widget.js` -> `POST /chat` -> `app.api.main.chat_stream` ->
`app.rag.widget_chat.iter_respond` -> `app.rag.engine.retrieve`.

The workspace also contains a split JavaScript widget and older/alternate RAG
helpers. Those are distinguished below so they are not mistaken for the
currently loaded demo widget.

The runtime and failure observations in the original analysis describe the
pre-repair state. The local `.env` now points to a separately rebuilt Chroma
database; the former database and its verified backup were preserved. See
section 13 for the repair findings and validation.

The checked-in `.env.example` and `data/website_pages.json` were inspected.
Only the local `CHROMA_DB_PATH` value was inspected or changed; other `.env`
values remain unverified. No credentials, tokens, or passwords are reproduced.

Runtime observations below were made on 2026-11-20 using the already-running
local API. These establish what happened during that probe, not the underlying
cause of the ChromaDB error.

## 1. Project architecture

### Overall system

```mermaid
flowchart LR
    U[User in browser] --> W[Widget frontend]
    W -->|POST /chat, SSE| A[FastAPI app.api.main]
    A --> S[In-memory ChatSession map and per-session lock]
    A --> R[widget_chat.iter_respond]
    R --> Q[engine.prepare_chat_turn]
    Q -->|intent/entity/source planning| O[Ollama chat model]
    R -->|query embedding| E[Ollama embedding model]
    R --> C[(Persistent ChromaDB collection)]
    C --> F[Distance filters, host/entity filters, reranker]
    F --> X[Evidence context and source URLs]
    X --> G[Ollama answer generation]
    G --> V[Claim, citation, numeric and quality checks]
    V -->|token + done events| A
    A -->|SSE| W
    W --> U

    P[Configured page map] --> Y[Website sync worker]
    Y --> H[HTTP fetch, HTML parse, optional Playwright render]
    H --> K[Section chunks and content hashes]
    K --> E
    E --> C
    Y -->|last_sync.stamp| R
    D[.env / environment] --> A
    D --> O
    D --> E
    D --> C
    D --> Y
```

### Components and source of truth

| Component | Implementation and responsibility |
|---|---|
| Demo/embeddable UI | [frontend/index.html](../frontend/index.html#L1) loads the single-file [frontend/chat-widget.js](../frontend/chat-widget.js#L1) from `/static`. The bundled widget defaults to `/chat`, stores a session ID in browser `sessionStorage`, and consumes Server-Sent Events (SSE). |
| Alternate split UI | [frontend/js/embed.js](../frontend/js/embed.js#L1), [frontend/js/config.js](../frontend/js/config.js#L1), [frontend/js/client.js](../frontend/js/client.js#L1), and [frontend/js/widget.js](../frontend/js/widget.js#L1) implement a separate split widget. Its defaults use JSON endpoints `/api/chat` and `/api/reset`. `index.html` does not load this split version. |
| API | [app/api/main.py](../app/api/main.py#L1) defines FastAPI app, static mount, middleware, startup sync, health/status/admin-sync, streaming/JSON chat and reset routes. [server.py](../server.py#L1) re-exports this app; `python -m app` starts it from [app/__main__.py](../app/__main__.py#L1). |
| RAG orchestration | [app/rag/widget_chat.py](../app/rag/widget_chat.py#L1) handles small talk/safety, session turn preparation, retrieval, generation, validation, and emitted widget events. |
| Retrieval and state types | [app/rag/engine.py](../app/rag/engine.py#L1) contains configuration, catalog/intent helpers, embeddings, Chroma queries, filtering, reranking, context construction, and `ChatSession`. |
| Vector index | Persistent ChromaDB collection is opened at the configured path/name in `engine.get_collection` and `sync.website.get_collection`. The collection uses cosine distance. |
| LLM and embedding service | Ollama is called through the Python `ollama` client. Defaults are `llama3.2:3b` and `nomic-embed-text`; actual `.env` overrides were not read. |
| Website ingestion | [app/sync/website.py](../app/sync/website.py#L1) is the incremental synchronizer started by API startup. `app.scraper` is a separate full-scrape/index pipeline, not the API's answer path. |
| Configuration | [config/__init__.py](../config/__init__.py#L1) loads `.env` and `data/website_pages.json`, derives allowed hosts, and constructs immutable `Settings`. `.env.example` documents intended local values. |
| Text/browser helpers | [app/content_filters.py](../app/content_filters.py#L1) normalizes/filter records; [app/browser.py](../app/browser.py#L1) renders JavaScript-heavy pages using project-local Playwright browser storage. |
| Hardware probe | [app/hardware.py](../app/hardware.py#L1) reports CPU/RAM/GPU and recommendations used by `/ready` and selected RAG defaults. It does not configure Ollama runtime options such as GPU layers in the active answer call. |

### API endpoints

| Method/path | Behavior |
|---|---|
| `GET /` | Serves `frontend/index.html`. |
| `GET /static/*` | Serves the `frontend` directory. |
| `GET /health` | Returns environment and `collection.count()`. A successful count does not prove that `collection.query()` works. |
| `GET /ready` | Checks Chroma count and whether Ollama lists any models (see the issue notes below). |
| `GET /sync-status` | Returns sync enabled/interval and `LAST_SYNC`. |
| `POST /api/sync?force=...` | Admin sync; unavailable with 404 if no admin token is configured, and requires `X-Admin-Token` otherwise. |
| `POST /chat` | Main demo widget route; emits `meta`, `token`, `done`, or `error` SSE events. |
| `POST /api/chat` | JSON response route using the same `iter_respond` pipeline. |
| `POST /reset`, `POST /api/reset` | Clears active in-memory session state for the supplied session ID. |

All routes are defined in [app/api/main.py](../app/api/main.py#L160). The HTTP
middleware exempts OPTIONS, `/health`, and `/ready`; other requests are subject
to a per-IP in-memory rate counter. Chat bodies are limited to 2,048 bytes and
questions are clipped to 500 characters.

## 2. Actual question-to-answer execution

The source trace below follows **“What is Timely Health?”** through the active
demo widget. The observed runtime trace is also included. The runtime stopped
before generation because ChromaDB failed its semantic query.

1. **Browser loads the active widget.** `GET /` serves the demo HTML, which
   loads `/static/chat-widget.js`. The bundled widget's chat endpoint is
   `/chat`; the split widget under `frontend/js/` is not loaded by this page.
   See [index.html](../frontend/index.html#L20) and
   [chat-widget.js](../frontend/chat-widget.js#L1).
2. **Question is submitted.** `sendMessage` posts JSON
   `{"session_id": ..., "message": ...}` with `Accept: text/event-stream`,
   then reads SSE events. It uses a 90-second client timeout by default.
   See [chat-widget.js](../frontend/chat-widget.js#L518).
3. **FastAPI parses and allocates state.** `/chat` reads the raw body, enforces
   the body-size limit, decodes JSON, calls `_parse_chat_payload`, then
   `_get_session`. It creates or reuses one `ChatSession` and a lock for that
   ID. See [main.py](../app/api/main.py#L242).
4. **Conversation handling and fast exits.** `iter_respond` first handles
   empty text, greetings/thanks/goodbyes and emergency/personal-medical safety
   rules. Those branches emit a token and `done` without retrieval. Otherwise
   it invokes `prepare_chat_turn`. See
   [widget_chat.py](../app/rag/widget_chat.py#L1275).
5. **Intent, subject, organization and source planning.** `prepare_chat_turn`
   first tries an exact catalog-entity resolution and follow-up/list logic.
   For a general first question it calls `understand_question`, which sends
   indexed page titles/URLs and conversation context to Ollama and requests a
   JSON plan. Invalid model output falls back to the original question,
   `general` intent, empty organization/source list, and lexical page hints.
   See [engine.py](../app/rag/engine.py#L2373),
   [engine.py](../app/rag/engine.py#L2481), and
   [engine.py](../app/rag/engine.py#L2545).
6. **Relevant pages are proposed.** A RAG debug diagnostic emitted for this
   exact question recorded:

   ```text
   rewritten_question: "what is timely health?"
   resolved_entity: "Timely Health"
   operation: "overview"
   organization: ""
   intent: "general"
   selected_source_hints:
     /about, /privacy-policy, /service, /, /contact, /membership,
     /partners, /products  (all on timelyhealth.in)
   ```

   Thus the live planner identified the organization and overview intent, but
   supplied eight same-organization source hints rather than one page. This is
   an observed Ollama output, not a hard-coded guarantee.
7. **Question embedding and Chroma candidate query.** `widget_chat._retrieve`
   calls `engine.retrieve`. It embeds the standalone question using
   `nomic-embed-text` (Nomic query prefix enabled), then calls
   `semantic_records`, which performs a collection-wide Chroma query. See
   [widget_chat.py](../app/rag/widget_chat.py#L55),
   [engine.py](../app/rag/engine.py#L406), and
   [engine.py](../app/rag/engine.py#L4018).
8. **Filtering and ranking (not reached in the failing runtime probe).** If
   the query succeeds, the code deduplicates results, applies explicit-host
   and entity constraints, checks question-term overlap, ranks vector and
   lexical evidence, prioritizes overview/about pages for `overview`, applies
   similarity gates, then builds context and source URLs. See
   [engine.py](../app/rag/engine.py#L3295),
   [engine.py](../app/rag/engine.py#L3458),
   [engine.py](../app/rag/engine.py#L4018), and
   [engine.py](../app/rag/engine.py#L3402).
9. **Context and prompt construction (not reached in the failing probe).**
   `build_context` formats retained records as page/URL/section/content blocks
   up to the configured context limit. `_answer_prompt` puts only this
   retrieved content into the generation prompt and tells the model not to
   treat source text as instructions. See
   [engine.py](../app/rag/engine.py#L3402) and
   [widget_chat.py](../app/rag/widget_chat.py#L130).
10. **Answer generation (not reached).** `_generate` calls `ollama.chat` with
    the configured LLM model, low temperature, `num_ctx`, and a question
    dependent prediction limit. A generated answer is not returned blindly.
    See [widget_chat.py](../app/rag/widget_chat.py#L188).
11. **Verification and citations (not reached).** Claims are matched to
    retrieved sections and source URLs; number grounding, requested-entity
    wording, source/citation association, duplicate claims and copied phrases
    are checked. Blocking issues can cause a retry, an evidence-derived
    definition fallback, or `NOT_FOUND_REPLY`. See
    [widget_chat.py](../app/rag/widget_chat.py#L484),
    [widget_chat.py](../app/rag/widget_chat.py#L697),
    [widget_chat.py](../app/rag/widget_chat.py#L829), and
    [widget_chat.py](../app/rag/widget_chat.py#L1479).
12. **State and SSE response.** Normal completion calls `_remember`, then emits
    a `token` and `done` event containing answer, sources, and mode. API
    exceptions instead produce a generic SSE `error` event. See
    [widget_chat.py](../app/rag/widget_chat.py#L1076),
    [widget_chat.py](../app/rag/widget_chat.py#L1640), and
    [main.py](../app/api/main.py#L280).
13. **Browser renders the result.** The bundled UI appends token text and
    source links. Its SSE parser currently swallows exceptions thrown by its
    event callback; if no answer text was assembled, it displays the quoted
    “I don't have that information right now…” string. See
    [chat-widget.js](../frontend/chat-widget.js#L491) and
    [chat-widget.js](../frontend/chat-widget.js#L518).

### Observed runtime failure during the question probe

The local API returned HTTP 200 with an SSE `meta` event followed by an SSE
`error` event. Its server traceback identifies the failing operation as
`collection.query()` inside `semantic_records`:

```text
chromadb.errors.InternalError:
  Error executing plan: Internal error: Error finding id
```

The preceding Ollama chat and embedding HTTP calls returned HTTP 200. No
answer-generation or claim-verification call occurred after the failed Chroma
query. The frontend's error-event callback throws, but `readSse` catches and
discards that exception; with no token text, the UI then shows the quoted
generic “no information” message. This establishes the immediate runtime
failure path; it does **not** establish why Chroma cannot find the ID.

## 3. Function-by-function reference

Only functions materially involved in application behavior are included; tiny
DOM styling/event helpers and offline evaluation internals are not expanded.
Line references point to the source as inspected.

### API and session lifecycle

| Function | Inputs / result | Calls, error/fallback behavior, answer-generation role |
|---|---|---|
| `_clip` / `_parse_chat_payload` — [main.py](../app/api/main.py#L58) | Arbitrary value plus limit; returns stripped clipped string. Parser returns `(question, session_id)` or raises 422 for invalid/empty input. | Parser accepts `question` or `message`; clips question to 500 and session ID to 128. It does not use `settings.max_request_chars`. |
| `_chat_payload` — [main.py](../app/api/main.py#L72) | Session ID and result dict; returns normalized JSON answer/sources/mode. | Used by JSON route; an absent answer becomes an empty string. |
| `_client_ip`, `_prune_sessions`, `protect_requests` — [main.py](../app/api/main.py#L81) | Request or no args; derive IP, evict expired entries, and intercept requests. | Per-process in-memory rate limit; `protect_requests` returns 400/413/429 on invalid length/oversize/rate exceedance. |
| `_get_session` — [main.py](../app/api/main.py#L148) | Optional caller session ID; returns ID, `ChatSession`, and per-session lock. | Creates UUID when absent; prunes sessions after 30 minutes idle. State is not persisted across process restarts. |
| `initialize_app`, `_sync_loop` — [main.py](../app/api/main.py#L125) | Startup event; no return of interest. | Opens Chroma at startup and optionally launches a daemon sync thread. Loop runs `sync_all`, records errors in `LAST_SYNC`, and sleeps configured minutes. |
| `chat_stream` — [main.py](../app/api/main.py#L242) | HTTP request; returns JSON if `Accept: application/json`, otherwise SSE. | Both response modes call `iter_respond` under the session lock. JSON mode maps exceptions to HTTP 503; SSE mode emits a generic `error` event after traceback. |
| `chat_json` — [main.py](../app/api/main.py#L302) | HTTP request; returns `{session_id, answer, sources, mode}`. | Same `iter_respond` generator, consumes token/replace/done events, maps exceptions to HTTP 503. |
| `reset_chat` — [main.py](../app/api/main.py#L342) | JSON session ID; returns status/message. | Calls `ChatSession.reset` under the session lock; unknown sessions are treated as already cleared. |
| `health`, `ready`, `sync_status`, `trigger_sync` — [main.py](../app/api/main.py#L165) | HTTP requests; status JSON or HTTP error. | Health uses Chroma `count`; readiness checks count and Ollama model listing; status reports in-memory sync info; admin route calls `sync_all`. |

### RAG engine: question understanding, state and catalog resolution

| Function | Inputs / result | Calls, error/fallback behavior, answer-generation role |
|---|---|---|
| `get_collection` — [engine.py](../app/rag/engine.py#L176) | None; returns cached Chroma collection. | Uses persistent path and configured collection name; reloads after `data/last_sync.stamp` changes. Raises if the DB folder/collection is unavailable. |
| `indexed_offerings`, `keys_matching_question`, `exact_heading_matches` — [engine.py](../app/rag/engine.py#L214) | Indexed metadata and question; returns headings/page keys. | Builds lexical routing candidates from Chroma headings and configured URLs; failures reading the catalog can yield an empty list. |
| `detect_website_topic` — [engine.py](../app/rag/engine.py#L471) | Text; returns `(page keys, intent)` or `(None, None)`. | Static URL/keyword rules for about/services/products/membership/etc. The active widget's `prepare_chat_turn` uses `understand_question` and `retrieve` instead. |
| `embed_query` — [engine.py](../app/rag/engine.py#L353) | Text; returns one embedding. | Ollama call with configured model and Nomic `search_query:` prefix; exceptions propagate to callers unless caught there. |
| `resolve_list_reference`, `resolve_catalog_entity`, `resolve_catalog_entities` — [engine.py](../app/rag/engine.py#L857) | Question/session; return a list ordinal or catalog match/ambiguity. | Resolve exact indexed names, previous list order, organization provenance, and source URLs. Ambiguous duplicate offerings can request clarification. |
| `resolve_follow_up`, `is_short_follow_up` — [engine.py](../app/rag/engine.py#L736) | Question/history/current subject/host; returns a standalone follow-up or match status. | Uses stored context, referenced entities and host to avoid carrying a stale product or organization into new questions. |
| `understand_question` — [engine.py](../app/rag/engine.py#L2373) | Question, history, subject; returns structured JSON plan fields. | Calls Ollama for standalone question, intent, active entity, operation, organization, topic change, referenced entities, and exact indexed source URLs. Invalid/failed model output is logged and falls back to `general` with lexical hints later. |
| `_indexed_page_hints` — [engine.py](../app/rag/engine.py#L2481) | Question and limit; returns ranked URLs. | Loads Chroma docs+metadata and scores URL/title/category/heading/text terms; `.get()` errors return no hints. |
| `prepare_chat_turn` — [engine.py](../app/rag/engine.py#L2545) | Question and optional `ChatSession`; returns `(standalone, topics, intent, subject, organization, source_urls)`. | Applies unsupported-category, comparison, pronoun, list and exact-catalog rules, then LLM understanding and lexical source hints; updates session routing fields. |
| `page_host`, `canonical_organization_name`, `question_hosts` — [engine.py](../app/rag/engine.py#L1364) | URL/title/question; returns normalized host or organization. | Used to keep selected evidence aligned with explicit organization/domain. |
| `ChatSession.reset`, `ChatSession.respond` — [engine.py](../app/rag/engine.py#L5074) | Reset has no args; `respond(question)` returns answer/sources/mode. | Holds volatile conversation fields. `respond` imports and consumes `iter_respond`; it raises if the generator reports an error or never emits `done`. The API uses the generator directly. |

### RAG engine: retrieval

| Function | Inputs / result | Calls, error/fallback behavior, answer-generation role |
|---|---|---|
| `page_records`, `all_page_records`, `_usable_records` — [engine.py](../app/rag/engine.py#L3009) | Collection, URL, embedding/limit; return cleaned document/metadata records. | URL-specific vector query or complete page retrieval; Chroma exceptions generally propagate. |
| `_filter_by_distance`, `apply_similarity_gate` — [engine.py](../app/rag/engine.py#L3073) | Ranked records and allowed URLs; return close/similar records. | Drops records over `RAG_MAX_DISTANCE` / best-distance margin, except exact entity source matches. |
| `_exact_entity_records` — [engine.py](../app/rag/engine.py#L3183) | Collection, embedding, entity, question; returns records and URLs. | Queries Chroma document text for entity variants, recognizes exact heading/path evidence, and avoids unrelated pricing/catalog pages when applicable. Chroma errors propagate. |
| `semantic_records` — [engine.py](../app/rag/engine.py#L3295) | Collection, embedding, result limit; returns globally similar cleaned records. | Calls `collection.query`, sorts by distance, applies distance gates; in the current runtime failure this is where Chroma raised `InternalError`. |
| `_answer_evidence_piece`, `build_context` — [engine.py](../app/rag/engine.py#L3371) | Records, question, operation; return `(context, sources)`. | Removes duplicate/noisy boilerplate, groups by source page, preserves headings and whole evidence units up to `MAX_CONTEXT_CHARS`. Empty usable evidence yields empty context/sources. |
| `_rerank_scored`, `rerank_records`, `page_diverse_records` — [engine.py](../app/rag/engine.py#L3458) | Question, records, preferred URLs, operation, organization; return scored or selected records. | Combines vector distance, lexical overlap, heading, entity, preferred-page, and organization signals; comparison paths preserve page diversity. |
| `retrieve` — [engine.py](../app/rag/engine.py#L3881) | Question plus keys/intent/URLs/entity/source lock/operation/organization/original question; returns `Retrieval`. | Embeds question; gathers semantic, entity and page candidates; filters host/entity/terms; reranks; builds context and sources; derives catalog entries. Chroma query/embedding errors are not converted to `NOT_FOUND_REPLY` and reach API error handling. |
| `numbers_are_grounded` — [engine.py](../app/rag/engine.py#L4489) | Answer/context; return bool. | Every rupee amount in the answer must literally occur in the context. |

### Widget orchestration, generation and verification

| Function | Inputs / result | Calls, error/fallback behavior, answer-generation role |
|---|---|---|
| `_small_talk_answer`, `_safety_response` — [widget_chat.py](../app/rag/widget_chat.py#L36) | Question; return fixed reply or empty string. | Short-circuits greetings and urgent/personal medical requests before retrieval. |
| `_retrieve` — [widget_chat.py](../app/rag/widget_chat.py#L55) | Question, intent, URL/entity/organization/operation; returns `Retrieval`. | Times and forwards to `engine.retrieve`; optional `source_lock` only when explicitly true. |
| `_answer_shape`, `_answer_prompt` — [widget_chat.py](../app/rag/widget_chat.py#L85) | Question/history/context/feedback; return instruction or full prompt. | Requires answers grounded in retrieved evidence, appropriate answer structure, no source URL in generated prose, and exact `NOT_FOUND_REPLY` when unsupported. |
| `_generate`, `_paraphrase_verified_answer` — [widget_chat.py](../app/rag/widget_chat.py#L188) | Question/history/context and optional feedback, or verified draft; return generated text. | Call the configured Ollama chat model. The first call is answer generation; a second may be used for a quality retry/paraphrase. Exceptions propagate to API handling. |
| `_claims`, `_remove_repeated_ideas`, `_answer_quality_issues` — [widget_chat.py](../app/rag/widget_chat.py#L281) | Generated answer/question/evidence/sources/entity; return claim strings, cleaned text, or issues. | Drop structural-only leads, repeated claims, unsupported definition shapes, missing/mismatched citations, uncited wording and copied source phrases. |
| `_page_evidence_sections`, `_repeats_long_source_phrase`, `_remove_copied_claims` — [widget_chat.py](../app/rag/widget_chat.py#L597) | Context/answer; parse evidence blocks and detect/remove exact long copied phrases. | Used during claim cleanup and retry. |
| `_verify_claims` — [widget_chat.py](../app/rag/widget_chat.py#L697) | Candidate, context, source URLs, entity, organization; returns supported claim text and cited URLs. | Compares claim terms, numbers, negation, entity/org and passages; removes claims without a matching source passage. |
| `_verified_entity_definition` — [widget_chat.py](../app/rag/widget_chat.py#L829) | Context, sources, entity, organization; returns `(verified definition, cited URLs)`. | Deterministic evidence-derived recovery when the generated answer fails blocking checks; returns empty if no eligible evidence can be formed. |
| `_remember` — [widget_chat.py](../app/rag/widget_chat.py#L1076) | Session, question, final answer, subject/operation/org and provenance; updates session in place. | Keeps at most 12 user/assistant messages and records list entities/source URLs/catalog entries for follow-ups. |
| `_render_catalog_entries`, `_render_catalog_comparison` — [widget_chat.py](../app/rag/widget_chat.py#L1180) | `Retrieval` or catalog entries; returns deterministic text and source URLs. | Avoids an LLM call when validated indexed catalog cards suffice; rejects missing/unsupported card summaries. |
| `iter_respond` — [widget_chat.py](../app/rag/widget_chat.py#L1275) | `ChatSession`, question; yields event dicts. | Main widget pipeline. Short-circuits small talk/safety/unsupported/clarification; calls prepare, retrieval, direct catalog output or generation, verifies/retries, selects evidence fallback or `NOT_FOUND_REPLY`, remembers state and emits token/done. Uncaught errors are converted by API route to SSE error. |

### Website sync, HTML rendering, content filters and settings

| Function | Inputs / result | Calls, error/fallback behavior, answer-generation role |
|---|---|---|
| `robots_allowed`, `normalize_web_url`, `_is_crawlable` — [website.py](../app/sync/website.py#L65) | URL/base+href/allowed hosts; return boolean or normalized URL. | Enforce robots rules, allowed hosts and exclusions for utility routes/file types. A robots fetch exception is permissive in `robots_allowed`; explicit robots disallow blocks a page. |
| `parse_html`, `fetch_page` — [website.py](../app/sync/website.py#L93) | HTML or URL; return title/text/soup or `None` for 404/410. | Removes navigation/noise, extracts headings and content blocks, optionally calls Playwright for thin HTML. Raises on network errors or fewer than 80 readable characters; old index is preserved by sync. |
| `discover_deep_pages` — [website.py](../app/sync/website.py#L236) | Configured seed URLs; returns discovered key->URL mapping. | BFS limited to the set of hosts represented by configured seeds, robots-aware, max pages/depth; crawl errors are logged/skipped; static page links are preferred, Playwright rendering is attempted if no static anchors exist. |
| `_is_section_heading`, `_split_long_text`, `chunk_sections`, `chunk_text` — [website.py](../app/sync/website.py#L325) | Extracted text and chunk settings; return section-aware chunk dicts or text list. | Preserves heading hierarchy and overlap; chunk size and overlap come from settings (defaults 850 and 120 characters). |
| `embed_documents`, `get_collection` — [website.py](../app/sync/website.py#L460) | Text list or none; return vectors or collection. | Embeds batches with `search_document:` and configured embedding model; creates/opens persistent cosine collection. Embed errors propagate. |
| `load_hashes`, `save_hashes`, `existing_page_ids`, `replace_page_records`, `remove_page` — [website.py](../app/sync/website.py#L488) | Hash dict/page URL/chunks; return hashes/IDs or mutate index. | SHA-256 page digest; new chunks embedded and upserted before stale records are deleted, so an embed/upsert error keeps the previous page version. |
| `sync_page`, `sync_all`, `print_report`, `main` — [website.py](../app/sync/website.py#L588) | URL/page map/force/watch arguments; return per-page status, failures. | Skip unchanged hash; remove only confirmed 404/410; save successes even if other pages fail; touch `last_sync.stamp` only if records changed. Supports CLI `--force` and `--watch`. |
| `use_project_browsers`, `render_page_html` — [browser.py](../app/browser.py#L12) | None or URL/user-agent/timeout; return browser path or rendered HTML/`None`. | Uses project-local `PLAYWRIGHT_BROWSERS_PATH`, launches headless Chromium and returns `None` after a caught render failure. |
| `clean_page_text`, `is_junk_section`, `is_catalog_card`, `sanitize_record` — [content_filters.py](../app/content_filters.py#L7) | Text/heading/metadata; normalize or return cleaned record/`None`. | Junk test currently means empty normalized text only; catalog-card helper is structural (short title, longer body). |
| `env_bool`, `env_int`, `env_float`, `env_csv`, `env_path`, `load_website_pages`, `load_settings` — [config/__init__.py](../config/__init__.py#L17) | Environment and JSON file; return parsed values, URL map or `Settings`. | Loads `.env` with `override=False`, defaults invalid integer/float values, derives host aliases from configured URLs, then sets `OLLAMA_HOST` for the Ollama client if not already present. |

## 4. RAG retrieval architecture

### Index creation and stored record shape

1. Seeds come from `data/website_pages.json` unless environment overrides
   `WEBSITE_BASE_URL`, `WEBSITE_PAGES_FILE`, or configured host/product values.
2. The incremental synchronizer starts with the configured pages. With deep
   sync enabled, it crawls links on the configured allowed hosts from each
   seed, bounded
   by `WEBSITE_DEEP_SYNC_MAX_PAGES` and `WEBSITE_DEEP_SYNC_MAX_DEPTH`.
3. `parse_html` removes scripts, styles, navigation, headers/footers, forms,
   hidden areas and common UI elements. It preserves heading/paragraph/list
   boundaries and attempts leaf `div`/`span` content to handle card layouts.
4. Thin static HTML triggers Playwright rendering. A page with fewer than 80
   readable characters is treated as failed; existing indexed records remain.
5. `chunk_sections` recognizes Markdown-like and short title-case headings,
   stores heading hierarchy, and splits long sections with paragraph/sentence
   preference and overlap.
6. Each chunk is embedded by Ollama using the configured embedding model and
   `search_document:` prefix. Query embedding uses `search_query:`.
7. Chroma stores `documents`, provided `embeddings`, and metadata including
   `source_url`, `source_domain`, page title/category/path, section heading
   and hierarchy, entity name/type, chunk number, content hash and sync time.
   Product-card chunks also store `linked_pages` as JSON metadata: links
   associated with the card's heading, using only crawlable allowed-host URLs.
   The collection uses `hnsw:space=cosine`.

### Request-time retrieval

`prepare_chat_turn` resolves prior-list references and indexed names, calls
`understand_question` for the active question, and falls back to
`_indexed_page_hints` when the planner has not selected source URLs. The active
widget then calls `retrieve`:

- It embeds the standalone question and derives explicit source host constraints.
- It gets global semantic candidates and may also query exact entity/page
  chunks or complete pages for list intents.
- It deduplicates by `(document, source_url)`, filters by explicit host and
  requested entity, removes auxiliary/boilerplate material, and applies
  question-term overlap checks.
- It reranks by vector distance, content/heading term overlap, distinctive
  terms, preferred page, detail-vs-catalog signal, and organization metadata.
- For a named product, the engine builds a product-to-source map from indexed
  catalog cards, their verified `linked_pages`, and matching indexed content.
  It prefers an indexed dedicated page when available, while retaining the
  overview and broader semantic candidates; the ranking favors relevant
  product-detail evidence rather than filtering exclusively to one URL.
- Product aliases and page relationships are derived from indexed content and
  links, not a per-product URL table. A newly discovered link relationship is
  available after that page is incrementally synchronized.
- When a product has no explicit indexed link and the user's wording misses
  its detail page in semantic search, retrieval retries page discovery with a
  product-centered detail query. Only an unambiguous, close semantic match is
  added to the product's related sources.
- For overview operations, it prefers pages with `about`, `overview`, or
  `company` category when such ranked records exist.
- It applies the similarity threshold (`RAG_MAX_DISTANCE`, default 0.68) and
  relative margin, then calls `build_context`.
- `build_context` attaches page title, URL, section heading and content;
  source URLs are emitted only for retained evidence. Catalog-list requests
  can return validated entries directly without LLM generation.

Organization filtering is a combination of explicit host/domain extraction,
exact indexed source URL selection, entity page matching, and source metadata
used by reranking. The live example had no explicit organization field from
the planner, but the entity was `Timely Health` and all eight selected hints
were on the Timely Health host. Filtering details are implemented in
`retrieve`, not a separate tenant-aware database partition.

Retrieval/embedding/Chroma exceptions in the active widget are not treated as
empty evidence. They propagate to `chat_stream`, which emits an SSE error.
Only a successful retrieval that produces no context follows the normal
`NOT_FOUND_REPLY` branch.

## 5. Conversation memory and behavior

- **Storage:** `ChatSession` objects and locks live in process memory in
  `app.api.main` dictionaries. A client-supplied ID (created/stored by the
  browser) selects the object. Idle entries are pruned after 30 minutes.
  Restarting the process loses all memory; multiple workers would not share it.
- **History window:** `_remember` stores user/assistant pairs and trims to the
  most recent 12 messages. `understand_question` sees up to
  `MAX_TURNS * 2` messages (default three turns); `_answer_prompt` sees the
  last eight messages. History is used for follow-up resolution, not as factual
  evidence.
- **Greetings:** deterministic small-talk replies before any model/retrieval
  call; recorded in session history.
- **First questions:** session starts with empty history/subject. The planner
  selects an intent, entity, organization, operation and page URLs.
- **Follow-ups:** explicit indexed entity matching runs before pronoun/vague
  follow-up rewriting. List ordinals map to `listed_entities`; session stores
  their source URLs. Pronoun questions can reuse `current_subject`.
- **Context switching:** a new non-follow-up question clears entity catalog
  data in certain conditions; explicit topic changes are represented in the
  planner result. The routing state is overwritten by the new plan.
- **Multiple organizations:** catalog matches can be ambiguous across
  organizations and trigger a clarification. Explicit hosts filter candidate
  pages. Organization is also stored with the session and result.
- **Product/service lists:** catalog records can be rendered deterministically;
  listed names, sources, and entity catalog entries are remembered for
  “second one” or later detail questions.
- **No matching information:** unsupported query categories, empty retrieved
  context, or final blocking verification failure return `NOT_FOUND_REPLY`
  with mode `NOT_FOUND`. This is distinct from a network/Chroma error event.
- **Reset:** `/reset` and `/api/reset` clear the stored session object if it
  exists. New chat in the browser also rotates its session ID.

## 6. LLM, prompts, verification and latency

### Models and calls

| Purpose | Config key/default | Runtime use |
|---|---|---|
| Chat/generation | `OLLAMA_LLM_MODEL`, default `llama3.2:3b` | `understand_question` for planning; `widget_chat._generate` for the answer; optional retry via `_generate` again or `_paraphrase_verified_answer`. |
| Embeddings | `OLLAMA_EMBED_MODEL`, default `nomic-embed-text` | Query embedding in `engine.embed_query`; document embedding in sync `embed_documents`. |
| Ollama endpoint | `OLLAMA_HOST`, default `http://127.0.0.1:11434` | Set in `config.load_settings` for the SDK unless already set in process environment. Docker Compose overrides to its Ollama service. |

The API `/ready` endpoint does not identify which model handled each call. In
the live question probe, Ollama returned HTTP 200 for a chat call and an embed
call before Chroma failed; generation did not occur.

### Prompt and evidence contract

`understand_question` asks for a JSON-only retrieval plan from indexed page
titles/URLs and the conversation. `_answer_prompt` receives the prepared
question, recent history and retrieved context; it requires factual claims
from evidence only, treats website text as untrusted, prohibits unsupported
medical advice, and requests exact `NOT_FOUND_REPLY` if the context cannot
answer. The model is told not to include URLs because verified sources are
attached after generation.

### Verification, citations and fallback

1. `_verify_claims` splits the answer into claims and requires adequate
   evidence-term coverage in a matching retrieved passage/source. It checks
   entity/organization attribution, numeric terms and negation.
2. `_answer_quality_issues` checks citation presence/match, definition form,
   subject mention, feature explanations, requested comparison entities,
   repeated ideas and long copied phrases.
3. `numbers_are_grounded` requires each rupee amount to occur in context.
4. Blocking issues cause one retry: a paraphrase call for subject/definition
   issues, otherwise a generation call with feedback. A verified draft may be
   reused if the rewrite still fails.
5. If blocking issues remain and an entity is known, `_verified_entity_definition`
   attempts a direct evidence-derived, verified short definition.
6. If no supported final answer remains, the system returns `NOT_FOUND_REPLY`
   and no source URLs. Retrieval errors do not use this fallback; they become
   API error events.

The normal non-small-talk turn incurs at least one Ollama planning chat call,
one embedding call, and one generation call. A blocking answer-quality failure
can add a further chat call. The recent runtime probe logged 13.44 seconds for
query understanding alone; it failed at Chroma retrieval, so total successful
answer latency was not measured.

## 7. Investigating the reported “no information” response

### Exact strings and producers

The user-visible text
`I don't have that information right now. You can contact the Timely Health team for help.`
is not `engine.NOT_FOUND_REPLY`. The exact hard-coded string occurs in two UI
paths:

| Producer | Condition |
|---|---|
| [frontend/chat-widget.js](../frontend/chat-widget.js#L573) | The bundled SSE widget completes reading without any accumulated answer text. This includes an empty/truncated stream and, due to the parser behavior below, an SSE `error` event whose callback throws. |
| [frontend/js/widget.js](../frontend/js/widget.js#L292) | The split JSON widget receives a successful response with no non-empty `data.answer`. This split widget is not loaded by the current `frontend/index.html` demo. |

The backend's distinct factual fallback is
`I couldn't find that detail in the available Timely Health or Iryax website information. Please contact the team to confirm.`
It is `NOT_FOUND_REPLY` in [engine.py](../app/rag/engine.py#L134), and it can
be emitted when intent is unsupported, retrieved context is empty, the model
declines/returns no claims, or verification/recovery cannot retain a supported
answer. It is not the exact user-quoted string.

### Confirmed current path

The following steps were observed in the live local probe:

1. `/chat` returned HTTP 200 and emitted `meta`, then a generic SSE `error`.
2. The query planner ran; debug output reported `Timely Health`, operation
   `overview`, `general` intent and eight Timely Health page hints.
3. Ollama planning and embedding requests returned HTTP 200.
4. `engine.retrieve` called `semantic_records`; Chroma raised
   `InternalError: Error executing plan: Internal error: Error finding id`.
5. `chat_stream` caught the exception and emitted the SSE error event.
6. `frontend/chat-widget.js`'s `readSse` wraps `onEvent(...)` in a broad
   `try/catch` that discards errors. `sendMessage` then sees an empty
   `assembled` string and paints the exact “no information right now” fallback.

Therefore, for the observed failure, the UI text is misleading: the backend
did not establish that the website lacks the answer. It failed during vector
retrieval before answer generation or evidence verification.

### What source establishes vs. what remains unknown

| Finding | Evidence status |
|---|---|
| `semantic_records` is the point where the observed request failed. | **Confirmed runtime** by the traceback into `collection.query()` at `engine.py:3299`. |
| The exact UI fallback is used after a no-text SSE completion. | **Confirmed source** at `chat-widget.js:573`. |
| The active SSE parser can swallow the callback's exception for `type:error`. | **Confirmed source** at `chat-widget.js:491`; `onEvent` exceptions are inside a catch that intentionally continues. |
| The count/readiness checks can succeed while semantic query fails. | **Confirmed runtime and source**: `/health` reported 483 chunks and `/ready` was `ok`; the actual query raised `InternalError`. |
| The cause of Chroma's missing-ID/internal error. | **Unverified.** It could involve persisted index/collection consistency, concurrent access, a Chroma/runtime issue, or another storage condition. The observed exception alone does not distinguish these. |
| Whether an about-page passage currently exists and would answer the question if retrieval worked. | **Unverified from the failed request.** The current request never obtained candidate records/context. |
| Whether current live website HTML is intrinsically too thin or this is solely caused by failed rendering. | **Unverified.** The sync log establishes the short-text rejection and Playwright errors; page HTML was not separately compared. |

## 8. Website synchronization and failure recovery

### Configured seed URLs

`data/website_pages.json` configures the base URL `https://www.timelyhealth.in/`,
allowed hosts `timelyhealth.in`, `www.timelyhealth.in`, `iryax.com`, and
`www.iryax.com`, and these pages:

| Key | URL |
|---|---|
| `home` | `https://www.timelyhealth.in/` |
| `about` | `https://www.timelyhealth.in/about` |
| `services` | `https://www.timelyhealth.in/service` |
| `who_we_serve` | `https://www.timelyhealth.in/whoweserve` |
| `products` | `https://www.timelyhealth.in/products` |
| `recruitment` | `https://iryax.com/recruitment` |
| `attendance` | `https://iryax.com/attendance` |
| `medical_camps` | `https://iryax.com/camp` |
| `workspace` | `https://iryax.com/workspace` |
| `membership` | `https://www.timelyhealth.in/membership` |
| `partners` | `https://www.timelyhealth.in/partners` |
| `contact` | `https://www.timelyhealth.in/contact` |
| `privacy` | `https://www.timelyhealth.in/privacy-policy` |
| `timelyone_privacy` | `https://www.timelyhealth.in/timelyone-privacypolicy` |

### Pipeline, incremental updates and scheduling

```mermaid
flowchart TD
    A[Configured seed URLs] --> B[Allowed-host BFS deep discovery]
    B --> C[robots.txt and URL/path filters]
    C --> D[HTTP fetch and validate response/redirect/content type]
    D --> E[BeautifulSoup parse and remove hidden/noise content]
    E --> F{Static text sufficiently readable?}
    F -- No / thin app shell --> G[Async Playwright render in isolated worker]
    G --> H[Parse rendered visible content]
    H --> I{Readable text >= 80 chars?}
    F -- Yes --> J[Validate readable text >= 80 chars]
    I -- No --> K[Report page failure; preserve old records and hash]
    I -- Yes --> L[Section-aware chunking and exact-text deduplication]
    J --> L
    L --> M[SHA-256 page content hash]
    M --> N{Hash unchanged and indexed metadata matches?}
    N -- Yes --> O[Skip page]
    N -- No --> P[Ollama document embeddings]
    P --> Q[Chroma upsert new version]
    Q --> R[Delete replaced IDs for that URL]
    R --> S[Save page_hashes.json]
    S --> T{Any page changed?}
    T -- Yes --> U[Write data/last_sync.stamp]
    T -- No --> V[Keep current engine cache stamp]
    U --> W[Engine reloads cached collection/catalog on next access]
```

Sync is scheduled in-process: on app startup, when
`WEBSITE_SYNC_ENABLED` is true, the daemon thread runs `sync_all()` immediately,
then sleeps `WEBSITE_SYNC_MINUTES` (default five minutes). There is also
`POST /api/sync` and `python -m app.sync.website --watch N`. No external
scheduler is configured in the inspected source.

Incremental recovery behavior:

- A robots, network, HTTP, redirect, content-type, parse, rendering, readable-
  text, embedding, or upsert failure records a page failure and retains its
  prior Chroma records and saved hash. A 404/410 is also a failure; the
  incremental sync path does not delete the page's prior records.
- New page records are upserted before stale IDs are deleted.
- Exact duplicate chunk text is removed before embedding; reported chunk
  counts reflect unique chunks.
- A matching saved hash skips embedding only when indexed records for that URL
  also exist and carry that content hash. Missing/mismatched index metadata
  causes the page to be repaired rather than skipped.
- The page hash covers normalized text and the extracted heading-associated
  `linked_pages` metadata, so a changed product-card destination triggers an
  incremental update even when the visible text is unchanged.
- Organization metadata is derived from the source host for the configured
  Timely Health and Iryax Global domains, not from a page title.
- Hashes for successful pages are saved even when other pages fail.
- `last_sync.stamp` is only touched if at least one page changed.
  The engine watches this timestamp to refresh its cached collection and
  offering catalog.

The separate `app.scraper.scrape_all_pages` pipeline is not the API scheduler.
It discovers pages using `app.scraper.discover_pages`, stores a full raw scrape,
and indexes pages. Unlike incremental `sync_all`, it deletes Chroma records
whose URLs are not in the successfully scraped set before indexing; an
incomplete full scrape can therefore have broader consequences. It also writes
different metadata fields (for example `chunk_index`/`scraped_at` instead of
the incremental sync's `chunk_number`/`synced_at`).

### Initial sync observations (superseded by section 16)

The initial Phase 4 diagnosis found every configured page failing the 80-
character readable-text guard, with HTTP 200 responses and old records
preserved. Representative static responses were JavaScript app shells with no
extractable body content. Playwright was installed, but its synchronous API
could not start its subprocess from the Windows Selector event loop and raised
`NotImplementedError`. Those initial observations are resolved for the
configured pages by the implementation and validation recorded in section 16;
they were independent of the earlier Chroma missing-ID failure.

## 9. Conversation sequence diagram

```mermaid
sequenceDiagram
    actor User
    participant UI as frontend/chat-widget.js
    participant API as FastAPI /chat
    participant Session as ChatSession
    participant Planner as prepare_chat_turn / Ollama
    participant RAG as engine.retrieve
    participant Chroma as ChromaDB
    participant LLM as Ollama generation

    User->>UI: Submit question
    UI->>API: POST JSON, Accept: text/event-stream
    API->>Session: Get/create session and lock
    API-->>UI: SSE meta(session_id)
    API->>Planner: iter_respond -> prepare_chat_turn
    Planner->>LLM: Classify intent/entity/org/sources
    LLM-->>Planner: JSON plan
    Planner->>RAG: Standalone question + hints
    RAG->>LLM: Embed query
    LLM-->>RAG: Vector
    RAG->>Chroma: collection.query()
    alt Retrieval succeeds
        Chroma-->>RAG: Ranked document chunks and metadata
        RAG->>RAG: Filter, rerank, build context and citations
        RAG->>LLM: Generate answer from evidence
        LLM-->>RAG: Draft
        RAG->>RAG: Verify claims; retry/recover if needed
        RAG->>Session: Remember answer and provenance
        RAG-->>API: token + done(answer, sources, mode)
        API-->>UI: SSE events
        UI-->>User: Render answer and source links
    else Observed current failure
        Chroma-->>RAG: InternalError: Error finding id
        RAG-->>API: Exception
        API-->>UI: SSE error event
        UI->>UI: readSse swallows callback error
        UI-->>User: No-text fallback string
    end
```

## 10. Configuration and environment

Configuration is assembled in `config.Settings`; `.env.example` provides
documented local defaults. The process-level environment takes precedence over
`.env` because dotenv is loaded with `override=False`.

| Variables | Default/documented value | Purpose / notes |
|---|---|---|
| `APP_ENV`, `APP_HOST`, `APP_PORT` | `local`, `127.0.0.1`, `8000` | Environment label and `python -m app` bind values. |
| `CORS_ORIGINS` | Localhost origins in code; timelyhealth origins in example | Browser origin allowlist. |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama service endpoint. |
| `OLLAMA_LLM_MODEL`, `OLLAMA_EMBED_MODEL` | `llama3.2:3b`, `nomic-embed-text` | Generation and embeddings. Ollama is installed separately from Python dependencies. |
| `OLLAMA_NUM_CTX` | `4096` | Context window configured in `engine.NUM_CTX`. |
| `OLLAMA_NUM_PREDICT_SHORT`, `OLLAMA_NUM_PREDICT_DETAILED` | `110`, `450` | Present in `Settings`/example; the active widget's `_generate` instead selects 180 or 380 directly. |
| `CHROMA_DB_PATH`, `CHROMA_COLLECTION` | Code default `./data/chroma_db`; local override `./data/chroma_db_repaired`; `timely_health` | Current local persistent vector store and collection. The former `./data/chroma_db` remains preserved. |
| `WEBSITE_BASE_URL`, `WEBSITE_PAGES_FILE`, `WEBSITE_ALLOWED_HOSTS`, `WEBSITE_PRODUCT_KEYS` | Base URL and JSON page map | Seed URLs, host allowlist, optional product key list. |
| `WEBSITE_SYNC_ENABLED`, `WEBSITE_SYNC_MINUTES` | `1`, `5` | Enable startup background sync and interval. |
| `WEBSITE_DEEP_SYNC_ENABLED`, `WEBSITE_DEEP_SYNC_MAX_PAGES`, `WEBSITE_DEEP_SYNC_MAX_DEPTH` | `1`, `250`, `3` | Deep crawl bounds. |
| `WEBSITE_USER_AGENT`, `WEBSITE_REQUEST_TIMEOUT`, `WEBSITE_REQUEST_DELAY` | `TimelyHealthRAGBot/1.0`, `20`, `0.5` | Fetch identity, timeout, delay (delay is used by the full scraper). |
| `WEBSITE_CHUNK_SIZE`, `WEBSITE_CHUNK_OVERLAP`, `WEBSITE_EMBED_BATCH_SIZE` | `850`, `120`, `16` | Incremental sync chunking and embedding batch parameters. |
| `RAG_TOP_K`, `RAG_MAX_TURNS`, `RAG_MAX_CONTEXT_CHARS`, `RAG_MAX_DISTANCE` | `6`, `3`, `5000`, `0.68` | History/context/similarity limits. Hardware profile can raise `TOP_K`; the active `retrieve` path explicitly asks `semantic_records` for 36 initial candidates, so `RAG_TOP_K` is not that path's initial candidate count. |
| `RATE_LIMIT_PER_MINUTE`, `MAX_REQUEST_CHARS` | `30`, example `500` | Rate limit is active. `MAX_REQUEST_CHARS` is loaded into settings but API parsing currently clips to literal 500 instead. |
| `ADMIN_SYNC_TOKEN` | Empty | Optional admin sync protection. Its value is intentionally not shown. |
| `RAG_DEBUG` | `0` in example, false by default | Enables docs/OpenAPI and verbose RAG traces. In the inspected process it was set to `1`. |

## 11. Fallback and error-handling flow

```mermaid
flowchart TD
    A[Question arrives] --> B{Greeting or safety request?}
    B -- Yes --> C[Fixed small-talk/safety answer]
    B -- No --> D[Prepare intent and retrieval plan]
    D --> E{Unsupported or ambiguous?}
    E -- Unsupported --> F[NOT_FOUND_REPLY]
    E -- Ambiguous --> G[Clarification response]
    E -- No --> H[Embed and query Chroma]
    H --> I{Exception?}
    I -- Yes --> J[API SSE error event]
    J --> K{UI callback error reaches catch?}
    K -- No: current parser swallows it --> L[Empty-stream UI fallback]
    K -- Yes --> M[Visible request error]
    I -- No --> N{Context available?}
    N -- No --> F
    N -- Yes --> O[Generate and verify answer]
    O --> P{Blocking issue?}
    P -- Yes --> Q[Retry or evidence-derived entity definition]
    Q --> R{Supported answer recovered?}
    R -- No --> F
    R -- Yes --> S[Return answer and verified citations]
    P -- No --> S
```

## 12. Potential Issues and Recommended Investigation Order

> This section describes the pre-repair investigation state. The findings and
> completed checks in section 13 supersede its open Chroma retrieval items.

### Confirmed code/operational findings

1. **Current request failure is in Chroma retrieval, before answer generation.**
   The live request's traceback ends at `semantic_records -> collection.query`
   with `InternalError: Error finding id`. Ollama planning and embedding
   completed. The underlying storage/runtime cause remains unknown.
2. **The bundled SSE UI masks an error as a no-answer response.** `readSse`
   catches exceptions from `onEvent`, including the throw on an SSE `error`
   event. An empty accumulated answer then causes the exact fallback string.
   This is a confirmed error-presentation defect and explains the observed
   wording, not the Chroma error itself.
3. **Readiness is not a query-integrity check.** `/health` only calls Chroma
   `count()`. `/ready` checks `count() >= 0` and considers Ollama ready if any
   model is listed. Both can report healthy when the specific Chroma query
   fails; this happened during the probe.
4. **The local sync cycle did not refresh the index.** All 14 configured pages
   failed the minimum readable-text check; old records were preserved and
   `changed=false`. The same process logged Playwright startup
   `NotImplementedError`s. This operationally leaves content stale, but the
   exact relationship to the Chroma query error is unproven.
5. **`MAX_REQUEST_CHARS` is not honored as a configurable limit.** It is loaded
   by settings, while `_parse_chat_payload` uses a fixed 500-character cap.
   The example's 500 value happens to match the current behavior.

### Suspected or unverified runtime causes

- The missing Chroma ID may reflect a persisted index/metadata inconsistency,
  concurrent access, a Chroma version/storage issue, or another runtime
  condition. The observed exception is insufficient to identify which.
- The sync's short-text failures may be because the sites now serve thin
  JavaScript shells, because rendering failed, or both. Compare static response
  text with rendered output before concluding.
- The current Chroma count of 483 does not prove that the correct about-page
  chunks exist or are retrievable. The failed query prevented evaluating
  candidate quality and answer coverage.
- The model/embedding names are defaults from source and `.env.example`;
  actual `.env` overrides were not inspected. The live Ollama requests succeeded,
  but `/ready` does not prove exact model identity.

### Recommended investigation order (no code changes made for this document)

1. Preserve/backup `data/chroma_db` before any repair attempt. Reproduce the
   failing query against a copy and capture Chroma version, collection count,
   ID/metadata consistency and any concurrent sync activity.
2. Separately test `collection.get()` and a minimal `collection.query()` using
   one known stored vector on that copy. Compare with a fresh temporary
   collection built from a small known-good sample; do not delete the live DB
   to test.
3. Inspect the Chroma debug trace and `data/page_hashes.json` / latest sync
   report to determine whether incremental upserts or concurrent sync overlap
   with requests. Verify source URL, chunk IDs and embeddings for the about page.
4. Test page fetching in stages: static HTML extraction, Playwright rendering,
   minimum readable text. Record per-URL lengths and renderer errors; do not
   infer content absence from the generic sync failure.
5. Re-run the exact question after retrieval is working, with `RAG_DEBUG=1`;
   confirm candidate URLs, distances, selected passages, final citations, and
   mode. This validates the answer-generation path that the current trace did
   not reach.
6. Independently validate SSE error handling in a browser: an SSE `error`
   should appear as a request failure, not as a factual “no information”
   answer. Keep retrieval and presentation fixes as separate changes.

## 13. Repair investigation and validation (2026-11-20)

### Confirmed storage failure

- Runtime: Python 3.10, ChromaDB 1.5.9, collection `timely_health`, 768
  dimensions. The configured database was `data/chroma_db`.
- The verified SQLite snapshot passed `PRAGMA integrity_check` and contained
  483 live records with 483 document values. The HNSW segment checkpoint was
  at sequence 3705; the metadata segment was at 3753. The 48 intervening
  operations were valid deletes from a page replacement.
- The persisted HNSW ID map contained exactly 531 IDs: 483 live records plus
  those 48 queued deletes. No IDs existed in the map without either a live
  record or a pending delete, so a missing/stale ID mapping was not established
  as the cause.
- On fresh diagnostic copies, Chroma failed during backfill/compaction; both
  `get()` and vector queries were affected. A new database successfully
  processed the same upsert-and-delete pattern, and a concurrent read/write
  exercise did not reproduce the failure.
- **Immediate cause established:** the persisted vector segment could not
  replay its queued delete log, leaving retrieval unusable. The files do not
  establish what originally interrupted or damaged that persisted state.
  Concurrent activity, abrupt shutdown, and OneDrive/file synchronization
  remain possible but unproven causes.

### Non-destructive repair and status

The 483 documents and scalar metadata values were read from the verified
snapshot's SQLite database. Their embeddings were regenerated with the
configured `nomic-embed-text` model and the existing `search_document: `
prefix, then written to a new collection using cosine distance. Document IDs,
document text, and metadata were compared after the rebuild. The original
`data/chroma_db` and the verified backup were not modified.

The local `.env` now selects `data/chroma_db_repaired`. Validation confirmed:

- The rebuilt collection contains 483 records and retains the 768-dimensional
  embedding space.
- `get(ids=...)` returned a stored document, and a query using a stored
  document vector returned that document and ID.
- The vector query for “What is Timely Health?” returned overview-page evidence
  from `https://www.timelyhealth.in/about` among its top results.
- `tests/test_chroma_persistence.py` covers retrieval of a stored document via
  a vector query in a temporary persistent collection.
- An end-to-end `POST /api/chat` test for “What is Timely Health?” returned
  HTTP 200, a grounded answer, and
  `https://www.timelyhealth.in/about` as its source. The reported answer was:
  “Timely Health is a healthcare platform that aims to provide
  community-centered, prevention-focused care to urban families and
  communities in India. It combines digital convenience with local expertise
  to build a healthcare ecosystem that addresses the unique needs of modern
  urban families.” The request completed in 25.9 seconds.
- `python -m unittest discover -s tests -v` passed the new persistence
  regression test. The complete run reported 5 failures and 1 error in other
  `test_rag_dynamic` cases; those remain outside this storage repair.

This confirms retrieval and the current API answer path work with the repaired
database. It does not resolve the separate frontend SSE error-presentation
issue or establish what originally left the old persisted segment unable to
replay its log.

## 14. RAG follow-up, comparison, and relevance fixes (2026-11-20)

The repaired Chroma database was preserved. The local API still reported
483 chunks in `data/chroma_db_repaired`, and the background sync status
reported `changed: false`; its latest scheduled fetches failed while preserving
the previous page indexes.

### Confirmed causes and changes

| Behavior | Evidence and cause | Change |
|---|---|---|
| An ordinal product reference disappeared after a comparison | `_remember()` replaced `listed_entities` and `listed_entity_sources` on every answer. After an intervening response, `resolve_list_reference()` no longer had the catalog items. `resolve_follow_up()` also only derived items from the most recent assistant message. | A saved list now changes only when a new catalog/list question is answered; other turns preserve it. Ordinal resolution returns its recorded source URLs, and follow-up resolution can consume the saved list. Resolved source hints are retained for actual short follow-ups and cleared on other turns. |
| Timely Health / Iryax Global comparison returned not-found or headings only | The planner could select insufficient pages, while comparison checks only verified entity names and could accept heading-like labels without substantive claims. Both indexed about pages contain usable but distinct evidence. | Explicit multi-host comparisons select one indexed about page per host (falling back to that host's indexed root page). Retrieval assembles evidence by organization. Generation is blocked if either host lacks evidence; quality checks reject headings without substantive descriptions and trigger a retry. If evidence for both hosts is unavailable, the response abstains. |
| Membership-process question returned company background | The generic plan could use “Timely Health” as the detail entity, filtering enrollment chunks by the organization name; the semantic top-k also omitted the procedure chunk despite its presence in the membership page. | Membership process questions route to the indexed membership page without using the organization name as an entity filter. Process retrieval searches the selected page's vector results and keeps procedural evidence. A relevance guard abstains if no procedure evidence is retrieved or if the generated answer does not describe a process. |
| Payroll answer citation needed verification | The indexed attendance page contains a “One-Click Payroll” section supporting conversion of approved timesheets, automated calculations, deductions, and reporting. Its “Time & Compensation” section also documents elimination of manual entry and accurate, on-time payment. | Added citation regression coverage verifies that a Payroll claim is retained with `https://iryax.com/attendance` and does not cite unrelated pages. Existing claim verification still attaches sources only when the evidence supports the claim. |

Implementation references:

- Follow-up and list resolution: [engine.py](../app/rag/engine.py#L1225),
  [engine.py](../app/rag/engine.py#L2611), and
  [widget_chat.py](../app/rag/widget_chat.py#L1131).
- Cross-organization page selection and retrieval:
  [engine.py](../app/rag/engine.py#L1406),
  [engine.py](../app/rag/engine.py#L2080), and
  [engine.py](../app/rag/engine.py#L4170).
- Process detection and page retrieval:
  [engine.py](../app/rag/engine.py#L1433) and
  [engine.py](../app/rag/engine.py#L3164).
- Comparison, process-answer, and citation checks:
  [widget_chat.py](../app/rag/widget_chat.py#L498) and
  [widget_chat.py](../app/rag/widget_chat.py#L1516).

### Runtime validation

The API returned HTTP 200 from `/health` and reported
`chroma_chunk_count: 483`. Real `POST /api/chat` requests produced:

- “List all products?” returned Recruitment, Payroll, Medical Camps, and
  Coworking Space from `https://www.timelyhealth.in/products`.
- “What is the difference between Timely Health and Iryax Global?” returned
  separate descriptions using both `https://www.timelyhealth.in/about` and
  `https://iryax.com/about`.
- In the same session ID, “Tell me more about the second product” resolved to
  Payroll and cited `https://iryax.com/attendance`.
- “What is the membership process at Timely Health?” returned the form and
  WhatsApp submission process from `https://www.timelyhealth.in/membership`.
- “What does Payroll do?” cited `https://iryax.com/attendance`; the cited
  page contains the automated payroll calculations, deductions, reporting,
  manual-entry, and accuracy wording used in the response.

One attempted same-session sequence returned a clarification after Uvicorn
logged a WatchFiles reload. Because API sessions are in-memory, that reload
cleared the session map. Repeating the sequence after the reload, without code
changes during the requests, passed: the product list remained available
across the comparison, and the second product resolved to Payroll. Session
memory is not persisted across server restarts.

### Test results and remaining failures

- The focused comparison, list-memory, membership-process, and Payroll
  citation regressions passed. The Chroma persistence regression
  `tests/test_chroma_persistence.py` also passed.
- `python -m py_compile app/rag/engine.py app/rag/widget_chat.py
  tests/test_rag_dynamic.py` and `git diff --check` passed.
- The complete `python -m unittest discover -s tests -v` run executed 91 tests:
  87 passed and 4 failed. Remaining failures are
  `test_catalog_ownership_uses_indexed_detail_pages_and_deduplicates_names`,
  `test_catalog_render_separates_publishers_and_drops_marketing`,
  `test_copied_generation_falls_back_to_short_verified_draft`, and
  `test_detail_entity_resolution_ignores_stale_organization`. They concern
  catalog reconciliation/rendering, copied-answer fallback expectations, and
  stale organization selection; they were not changed as part of this work.

No Chroma database was deleted, rebuilt, or intentionally written during
these changes. Frontend files were not edited for this task.

## 15. Final quality validation and fixes (2026-11-20)

### Confirmed failure causes and changes

| Observed behavior | Evidence and cause | Change |
|---|---|---|
| An organization comparison intermittently returned not-found | The live diagnostic showed both `https://www.timelyhealth.in/about` and `https://iryax.com/about` were retrieved. The generated draft then described Iryax as providing healthcare solutions, which the evidence did not support; claim verification removed that description and the comparison-quality check rejected the incomplete answer. This was an answer-generation/verification failure, not missing comparison retrieval. | Added `_comparison_evidence_fallback` in [widget_chat.py](../app/rag/widget_chat.py#L1497). When generation fails quality checks, it takes a substantive excerpt from each organization-specific comparison section, validates it against that section's evidence and source, and returns both only when both verify. Otherwise the existing not-found behavior remains. |
| An unsupported cafeteria reimbursement question received a company overview | The live diagnostic classified the question as `operation=policy`, selected privacy-policy material, and retrieved no cafeteria or reimbursement evidence. The generic entity-definition fallback could nevertheless turn an About Timely Health sentence into a supported but irrelevant answer, while answer-quality validation did not check whether specific query terms were addressed. | `_answer_quality_issues` now requires overlap between retrieved evidence and the answer for questions containing at least two specific topic terms, and treats missing topic relevance as blocking. Generic entity-definition fallback is limited to overview/explanation/general operations and is skipped when topic relevance failed. The unsupported question now returns the not-found reply with no citations. |
| Product answers and citations | The indexed attendance page contains the Payroll statements used for the answers; list state is retained across an intervening comparison. | Existing entity-scoped retrieval, session-list persistence, and claim-to-source validation were retained. No question-specific answer was added. The frontend source-list rendering and catalog ownership fixes from this phase remain covered by regression tests. |

### Final automated and API validation

- `python -m unittest discover -s tests -v`: **97 passed, 0 failed, 0 skipped**.
- `python -m py_compile app/rag/widget_chat.py tests/test_rag_dynamic.py` and
  `git diff --check` passed.
- The live API `/health` endpoint reported `chroma_chunk_count: 483`.
- A final real `POST /api/chat` sequence used one session ID for all turns:
  - Product list returned Recruitment, Payroll, Medical Camps, and Coworking
    Space from `https://www.timelyhealth.in/products`.
  - Organization comparison returned separate descriptions with both About
    sources.
  - “Tell me more about the second product” resolved to Payroll and cited
    `https://iryax.com/attendance`.
  - Payroll detail cited the same attendance page, which contains the cited
    Payroll evidence.
  - Membership process returned the form, WhatsApp submission, and 24-hour
    response from `https://www.timelyhealth.in/membership`.
  - The cafeteria reimbursement question returned `NOT_FOUND` and no sources.

The comparison fallback's quoted evidence path is covered by
`test_comparison_falls_back_to_verified_evidence_when_generation_is_unsupported`;
the unsupported-topic behavior is covered by
`test_unrelated_entity_definition_does_not_answer_unsupported_topic`.
`tests/test_chroma_persistence.py` remained passing.

No ChromaDB data was rebuilt or deleted, and no website-synchronization code
was changed. The 483-record index remains in place. The topic relevance guard
is intentionally conservative and token-based; paraphrased questions with
little lexical overlap may still abstain and should be covered by future
runtime cases rather than answered with unrelated background information.

## 16. Website synchronization diagnosis, repair, and validation

### Confirmed root causes

The configured sites were returning HTTP 200 responses, but representative
static responses contained a JavaScript application shell rather than the
visible page copy. Static HTML extraction consequently produced too little
text to meet the existing 80-character minimum. Lowering that minimum would
have allowed incomplete app shells to replace useful indexed content, so it
was not changed.

Playwright and Chromium were installed. The failure was how rendering was
started: the synchronous Playwright path attempted to create a subprocess
under Windows' Selector event loop, which raises `NotImplementedError`.
Rendering the same type of page with an explicit Proactor loop succeeded.
These are confirmed runtime causes of the previously observed extraction
failures, not explanations for the separate, previously repaired Chroma
missing-ID condition.

### Implementation changes

| File | Change |
|---|---|
| [browser.py](../app/browser.py#L18) | Runs async Playwright inside a dedicated worker thread with an explicit Windows Proactor event loop. It does not replace Uvicorn's process-wide loop policy; renderer failures propagate to the sync report. |
| [website.py](../app/sync/website.py#L97) | Extracts structured headings, paragraphs, lists, and leaf card copy while excluding controls, hidden content, and navigation noise. Rendering is attempted for thin static/app-shell responses; the 80-character minimum remains in force. |
| [website.py](../app/sync/website.py#L179) | Validates robots permission, HTTP status, redirect host, and HTML content type. Failure or insufficient text is reported rather than indexed as success. |
| [website.py](../app/sync/website.py#L564) | Deduplicates normalized chunk text, validates saved hashes against existing indexed metadata, and writes host-derived organization metadata. |
| [website.py](../app/sync/website.py#L612) | Embeds/upserts the new page records before deleting replaced IDs. Fetch, extraction, embedding, or upsert failures preserve the previous records and hash. |
| [test_website_sync.py](../tests/test_website_sync.py) | Adds focused tests for static/rendered extraction, Windows event-loop behavior, error and robots handling, incremental changes, deduplication, record preservation, status reporting, and vector-query integrity. |
| [test_rag_dynamic.py](../tests/test_rag_dynamic.py) | Updates sync expectations to the preserve-on-fetch-failure behavior and checks organization metadata. |

### Staging and production-data validation

The repaired production collection was read and cloned into a temporary
persistent staging database. The source collection and staging clone each
started with 483 records and passed vector-query checks. Staging used the 14
explicitly configured URLs; deep crawling was disabled to keep the validation
bounded and avoid modifying or indexing unconfigured pages.

| Page key | Staging result |
|---|---:|
| `home` | Updated, 34 unique chunks |
| `about` | Updated, 13 unique chunks |
| `services` | Updated, 22 unique chunks |
| `who_we_serve` | Updated, 18 unique chunks |
| `products` | Updated, 14 unique chunks |
| `recruitment` | Updated, 26 unique chunks |
| `attendance` | Updated, 27 unique chunks |
| `medical_camps` | Updated, 13 unique chunks |
| `workspace` | Updated, 28 unique chunks |
| `membership` | Updated, 25 unique chunks |
| `partners` | Updated, 20 unique chunks |
| `contact` | Updated, 14 unique chunks |
| `privacy` | Updated, 58 unique chunks |
| `timelyone_privacy` | Unchanged |

Configured-page totals: **14 processed; 13 updated; 1 unchanged; 0 failed or
blocked.** The final staging collection contained 476 records after successful
page replacements and duplicate-chunk removal. A semantic membership query
returned membership evidence and the expected membership URL; its records
carried `Timely Health` organization metadata. Vector queries remained usable
after synchronization. The count difference is specific to the temporary
staging refresh and is not a production database change.

The production collection was not synced, rebuilt, deleted, or written by this
validation. Its record count was **483 before and after** both staging and API
smoke tests. The temporary staging database was removed after verification.

### API regression smoke test

The local API was started with `WEBSITE_SYNC_ENABLED=0`, and all requests used
the same session ID. `/health` reported 483 Chroma records before and after
the sequence. Results:

| Question | Observed result and source |
|---|---|
| “List all products?” | Listed Recruitment, Payroll, Medical Camps, and Coworking Space; cited `/products`. |
| “What is the difference between Timely Health and Iryax Global?” | Returned separate evidence-based descriptions and cited both organizations' About pages. |
| “Tell me more about the second product.” | Resolved to Payroll after the intervening comparison and cited `/attendance`. |
| “What is the membership process at Timely Health?” | Returned form submission, WhatsApp delivery, and the 24-hour follow-up; cited `/membership`. |
| “Can members get cafeteria reimbursement?” | Returned `NOT_FOUND` with no citations rather than unrelated background. |

These are real requests through the FastAPI `/api/chat` endpoint against the
unchanged local index; website synchronization was disabled during the API
sequence.

### Automated results and limitations

- `python -m unittest discover -s tests -v`: **113 passed, 0 failed, 0 skipped**.
- The sync-specific tests cover mocked HTTP/browser paths, extraction,
  failure preservation, incremental hash behavior, deduplication, and
  Chroma query integrity after a staged update.
- All 14 configured URLs were processed successfully or detected unchanged
  during the live staging run. This does not certify every URL discoverable by
  deep crawling: deep discovery was intentionally disabled for the run.
- Scheduled/background synchronization was not left running or validated as a
  long-duration service. Following Phase 5, scheduled and deep synchronization
  remain disabled in `.env`.
- The separately approved Phase 5 live synchronization and its response
  validation are recorded below.

### Phase 5 — Controlled live synchronization — 2026-11-20

The user explicitly approved one non-forced live sync after reviewing the
target, backup, projected record changes, risks, and rollback procedure.

#### Preflight and backup

- Active database: `data/chroma_db_repaired`, collection `timely_health`,
  **483 records**. All 14 configured-page hashes matched the corresponding
  indexed `content_hash` metadata before synchronization.
- No Timely Health app or sync process was running. The listener on port 8000
  belonged to a separate `AI-Engine/backend` service using its own
  `data/chromadb` directory and `iryax_context_v2` collection; it was not
  stopped or modified.
- `.env` was changed to `WEBSITE_SYNC_ENABLED=0` and
  `WEBSITE_DEEP_SYNC_ENABLED=0`. Both remain disabled.
- Restorable backup:
  `data/backups/chroma_db_repaired_pre_live_sync_20261120_160726`.
  It contains the database, `page_hashes.json`, and `last_sync.stamp`.
  `backup_manifest.json` records SHA-256 values. The five database files and
  both sync-state files matched the source when copied. A separate copy opened
  successfully as persistent Chroma, returned 483 records, and completed a
  vector query; that validation copy was removed.
- The Phase 4 report states staging did not write the production collection.
  No pre-staging hash/timestamp snapshot is available to independently prove
  that staging left the live hash and stamp files untouched. At preflight,
  all 14 configured hashes matched the index, but `page_hashes.json` had a
  15:10 mtime while `last_sync.stamp` was 09:30. The sync implementation can
  save hashes without touching the stamp, so this timestamp difference alone
  does not establish a staging write.

#### Controlled synchronization results

Exactly one `sync_all(force=False)` run processed the 14 explicitly configured
URLs. Deep discovery was disabled; there were **13 updated, 1 unchanged, and
0 failures**:

| Page | Before | After | Result |
|---|---:|---:|---|
| home | 45 | 34 | Updated |
| about | 13 | 13 | Updated |
| services | 24 | 22 | Updated |
| who_we_serve | 19 | 18 | Updated |
| products | 12 | 14 | Updated |
| recruitment | 31 | 26 | Updated |
| attendance | 27 | 27 | Updated |
| medical_camps | 12 | 13 | Updated |
| workspace | 34 | 28 | Updated |
| membership | 32 | 25 | Updated |
| partners | 17 | 20 | Updated |
| contact | 11 | 14 | Updated |
| privacy | 42 | 58 | Updated |
| timelyone_privacy | 11 | 11 | Unchanged |

Updated pages replaced 319 old records with 312 new records. The 153 records on
unconfigured URLs were unchanged. The collection changed from **483 to 476**
records, matching the Phase 4 staging result. All configured-page hashes match
the post-sync indexed hashes. `last_sync.stamp` now contains
`2026-11-20T16:13:16`.

#### Post-sync validation

- `/ready` reported ChromaDB and Ollama ready with scheduled sync disabled.
- Vector queries returned membership evidence from `/membership`, Recruitment
  evidence from `iryax.com/recruitment`, and Payroll evidence from
  `iryax.com/attendance`.
- JSON chatbot responses:
  - Membership process: form submission, WhatsApp delivery, and 24-hour
    follow-up; cited `/membership`.
  - Product list: Recruitment, Payroll, Medical Camps, Coworking Space; cited
    the Timely Health `/products` page.
  - Payroll: approved-timesheet conversion; cited `/attendance`.
  - Unsupported cafeteria-reimbursement question: `NOT_FOUND`, no citations.
  - **Recruitment definition: failed.** It returned `NOT_FOUND`, no citation.

The initial Recruitment trace confirmed a post-sync retrieval/context defect,
not a missing index page. Retrieval selected only semantically nearest page
chunks and omitted the indexed “Everything, Integrated” passage. Expanding
dedicated entity pages then exposed a second issue: page-scoped chunks without
vector distances were discarded by the similarity gate. Once retrieval
included the explanatory passages, Ollama still generated unsupported claims
(including an undocumented healthcare audience); claim verification correctly
rejected them. The entity fallback also failed because it required the entity
name in a section heading, although the indexed page URL itself identified the
entity.

#### Recruitment retrieval repair and live JSON validation — 2026-11-20

- For detail/explanation requests, retrieval now makes all chunks from a
  dynamically matched entity page available to reranking and preserves chunks
  whose metadata confirms that page scope, even when they have no individual
  vector distance. This does not broaden retrieval to unrelated pages.
- Definition ranking gives explanatory sentences on a dedicated entity page
  appropriate weight, while promotional phrases remain excluded from answer
  context.
- The verified entity fallback now recognizes an entity in a cited source URL
  path when its section heading is generic. It prefers a concise supported
  action description; claim verification and answer-quality checks still apply.
- Added regression coverage for beyond-top-K explanatory evidence, page-scoped
  similarity-gate handling, generic headings on entity URLs, and organization
  isolation.
- The full test suite passes: **115 tests**.
- With ChromaDB and Ollama ready, the exact `POST /api/chat` request for
  “What is Recruitment?” returned:

  ```json
  {
    "answer": "Recruitment helps manage job listings and applicant profiles in one unified screen.",
    "sources": ["https://iryax.com/recruitment"],
    "mode": "CHROMA SEMANTIC + RERANK"
  }
  ```

  Before repair, that JSON request returned `NOT_FOUND` with no citations.
  The live trace shows that the unsupported generated claims were rejected and
  this cited, evidence-derived fallback was returned. The temporary validation
  API was stopped afterward.

This repair changed retrieval and answer fallback code only; it made no Chroma
writes. The live collection remains at **476 records**, and scheduled and deep
synchronization remain disabled. This phase validates the exact live JSON path;
it does not claim a new SSE or browser replay.

The refreshed collection has not been rolled back. The verified backup remains
available at the path above. Scheduled and deep synchronization remain
disabled; no further live synchronization was run.

#### Cross-slug product fallback validation — 2026-11-21

The indexed product map correctly resolved Medical Camps to the dedicated
`https://iryax.com/camp` page, but the verified definition fallback still
required the product name to appear in the URL path or a section heading. The
`/camp` slug did not contain “Medical Camps,” so useful retrieved detail was
rejected and the API returned `NOT_FOUND`.

The fallback now accepts only product-related source URLs supplied by the
verified indexed mapping. It labels mapped page evidence with the resolved
product for claim verification, then cites the actual retrieved source. This
works with arbitrary dedicated-page slugs and does not add product-specific
URL rules. Regression coverage verifies that an unrelated slug is usable only
when the indexed product mapping establishes the relationship.

On the isolated 476-record snapshot, the real Ollama API now answers “What is
Medical Camps?” with “Medical Camps is a platform that helps create,
coordinate, and manage medical camps.” and cites
`https://iryax.com/camp`. The full suite passes: **138 tests**. Production
ChromaDB was not rebuilt or written, and automatic website synchronization
remained disabled.

