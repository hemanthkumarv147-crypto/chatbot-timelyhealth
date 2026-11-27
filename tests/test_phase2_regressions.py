import importlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import requests
from fastapi.testclient import TestClient

from app import browser
from app.api import main as api
from app.rag import widget_chat
from app.rag import engine
from app.rag.engine import ChatSession
from app.sync import website
from scripts.evaluate_phase2 import score_row

scraper = importlib.import_module("app.scraper.scrape_all_pages")


class EvaluationTests(unittest.TestCase):
    def test_expected_citation_alone_does_not_pass_reference_checks(self):
        source = "https://iryax.com/attendance"
        case = {"sources": [source], "facts": ["approved timesheets"]}
        base = {"sources": [source], "mode": "SEMANTIC", "terminal_event": True}
        self.assertFalse(score_row(case, {**base, "answer": "It launches the dashboard."})["passed"])
        self.assertTrue(score_row(case, {**base, "answer": "It converts approved timesheets."})["passed"])


class BrowserCrawlTests(unittest.IsolatedAsyncioTestCase):
    async def test_browser_rejects_unapproved_assets_and_automatic_redirects(self):
        outside = SimpleNamespace(
            request=SimpleNamespace(url="https://outside.test/asset.js"),
            fetch=AsyncMock(), abort=AsyncMock(),
        )
        redirect_response = SimpleNamespace(status=302, dispose=AsyncMock())
        redirects = SimpleNamespace(
            request=SimpleNamespace(url="https://iryax.com/asset.js"),
            fetch=AsyncMock(return_value=redirect_response),
            abort=AsyncMock(), fulfill=AsyncMock(),
        )

        async def exercise_routes(_pattern, handler):
            await handler(outside)
            await handler(redirects)

        page = SimpleNamespace(
            route=AsyncMock(side_effect=exercise_routes),
            goto=AsyncMock(side_effect=RuntimeError("stop after route setup")),
        )
        process = SimpleNamespace(new_page=AsyncMock(return_value=page), close=AsyncMock())
        playwright = MagicMock()
        playwright.__aenter__.return_value = SimpleNamespace(
            chromium=SimpleNamespace(launch=AsyncMock(return_value=process)),
        )
        with patch.object(browser, "settings", SimpleNamespace(website_allowed_hosts=("iryax.com",))):
            with self.assertRaisesRegex(RuntimeError, "stop after route setup"):
                await browser._render_page_async("https://iryax.com/", "TestAgent", 1000, lambda: playwright)
        outside.fetch.assert_not_called()
        outside.abort.assert_awaited_once()
        redirects.fetch.assert_awaited_once_with(max_redirects=0, timeout=1000)
        redirects.abort.assert_awaited_once()
        redirects.fulfill.assert_not_called()
        redirect_response.dispose.assert_awaited_once()


class ScraperRecoveryTests(unittest.TestCase):
    def test_empty_crawl_never_opens_collection(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(scraper, "RAW_FILE", Path(directory) / "raw.json"), \
                patch.object(scraper, "REPORT_FILE", Path(directory) / "report.json"), \
                patch.object(scraper, "discover_pages", return_value=[]), \
                patch.object(scraper.chromadb, "PersistentClient") as client:
            self.assertEqual(scraper.scrape_all_pages(), ([], [], 0))
        client.assert_not_called()

    def test_partial_crawl_does_not_delete_unrelated_records(self):
        good = "https://iryax.com/recruitment"
        bad = "https://iryax.com/attendance"
        html = "<main><h1>Example</h1><p>" + "Readable content. " * 12 + "</p></main>"
        collection = MagicMock()
        collection.get.return_value = {"ids": [], "metadatas": []}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(scraper, "RAW_FILE", Path(directory) / "raw.json"), \
                patch.object(scraper, "REPORT_FILE", Path(directory) / "report.json"), \
                patch.object(scraper, "discover_pages", return_value=[good, bad]), \
                patch.object(scraper, "fetch_page", side_effect=[(html, good), OSError("temporary")]), \
                patch.object(scraper.time, "sleep"), \
                patch.object(scraper, "write_index_stamp"), \
                patch.object(website, "embed_documents", return_value=[[1.0, 0.0]]), \
                patch.object(scraper.chromadb, "PersistentClient") as client:
            client.return_value.get_or_create_collection.return_value = collection
            _, failures, count = scraper.scrape_all_pages()
        self.assertEqual(count, 1)
        self.assertEqual([failure["url"] for failure in failures], [bad])
        collection.delete.assert_not_called()
        collection.upsert.assert_called_once()

    def test_invalid_embeddings_never_mutate_collection(self):
        collection = MagicMock()
        with patch.object(website, "embed_documents", return_value=[[float("nan")]]):
            with self.assertRaisesRegex(ValueError, "Invalid replacement embeddings"):
                website.replace_page_records(
                    collection, "https://iryax.com/", "Iryax", [{"text": "Example"}], "new",
                )
        collection.upsert.assert_not_called()
        collection.delete.assert_not_called()

    def test_interrupted_removal_restores_previous_rows(self):
        collection = MagicMock()
        previous = {
            "ids": ["old"], "documents": ["Previous"], "embeddings": [[1.0, 0.0]],
            "metadatas": [{"source_url": "https://iryax.com/"}],
        }
        collection.get.side_effect = [{"ids": ["old"]}, previous]
        collection.delete.side_effect = [OSError("interrupted"), None]
        with patch.object(website, "embed_documents", return_value=[[0.0, 1.0]]):
            with self.assertRaisesRegex(OSError, "interrupted"):
                website.replace_page_records(
                    collection, "https://iryax.com/", "Iryax", [{"text": "Example"}], "new",
                )
        self.assertEqual(collection.upsert.call_args_list[-1].kwargs, previous)
        staged = collection.upsert.call_args_list[0].kwargs["ids"]
        self.assertEqual(collection.delete.call_args_list[-1].kwargs["ids"], staged)

    def test_index_version_changes_with_title_model_and_chunk_config(self):
        chunks = [{"text": "Unchanged text."}]
        digest = website.index_digest("Title", chunks, [])
        self.assertNotEqual(digest, website.index_digest("Updated title", chunks, []))
        with patch.object(engine, "EMBED_MODEL", "another-embedding-model"):
            self.assertNotEqual(digest, website.index_digest("Title", chunks, []))
        with patch.object(website, "CHUNK_OVERLAP", website.CHUNK_OVERLAP + 1):
            self.assertNotEqual(digest, website.index_digest("Title", chunks, []))

    def test_matching_hash_on_only_one_surviving_chunk_is_incomplete(self):
        collection = MagicMock()
        collection.get.return_value = {"ids": ["remaining"], "metadatas": [{"content_hash": "same"}]}
        self.assertFalse(website.page_index_matches_hash(collection, "https://iryax.com/", "same", 2))

    def test_sync_removes_only_explicitly_gone_page(self):
        url = "https://iryax.com/camp"
        collection = MagicMock()
        collection.get.return_value = {"ids": ["gone"]}
        with patch.object(website, "settings", SimpleNamespace(pages={"camp": url})), \
                patch.object(website, "DEEP_SYNC_ENABLED", False), \
                patch.object(website, "get_collection", return_value=collection), \
                patch.object(website, "load_hashes", return_value={url: "previous"}), \
                patch.object(website, "save_hashes") as save, \
                patch.object(website, "write_index_stamp") as invalidate, \
                patch.object(website, "sync_page", side_effect=website.PageGone):
            report, failures = website.sync_all()
        self.assertEqual(report, {"camp": "removed (1 chunks)"})
        self.assertEqual(failures, [])
        self.assertEqual(collection.get.call_args.kwargs["where"], {"source_url": url})
        collection.delete.assert_called_once_with(ids=["gone"])
        save.assert_called_once_with({})
        invalidate.assert_called_once()

    def test_discovery_key_collision_preserves_configured_page(self):
        primary = "https://iryax.com/products"
        discovered = "https://www.timelyhealth.in/products"
        with patch.object(website, "settings", SimpleNamespace(pages={"products": primary})), \
                patch.object(website, "DEEP_SYNC_ENABLED", True), \
                patch.object(website, "get_collection"), \
                patch.object(website, "load_hashes", return_value={}), \
                patch.object(website, "save_hashes"), \
                patch.object(website, "discover_deep_pages", return_value={"products": discovered}), \
                patch.object(website, "sync_page", return_value="unchanged") as sync:
            report, failures = website.sync_all()
        self.assertEqual(failures, [])
        self.assertEqual(set(report), {"products", "products_discovered"})
        self.assertEqual([call.args[2] for call in sync.call_args_list], [primary, discovered])

    def test_failed_stamp_write_retains_previous_hash_checkpoint(self):
        with patch.object(website, "settings", SimpleNamespace(pages={"home": "https://iryax.com/"})), \
                patch.object(website, "DEEP_SYNC_ENABLED", False), \
                patch.object(website, "get_collection"), \
                patch.object(website, "load_hashes", return_value={}), \
                patch.object(website, "save_hashes") as save, \
                patch.object(website, "write_index_stamp", side_effect=OSError("unavailable")), \
                patch.object(website, "sync_page", return_value="updated (1 chunks)"):
            report, failures = website.sync_all()
        self.assertEqual(failures, ["cache_stamp"])
        self.assertIn("FAILED", report["cache_stamp"])
        save.assert_not_called()


class ApiRegressionTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)
        api._rate_hits.clear()

    def test_safety_precedes_small_talk(self):
        for question in ("Hi, I have chest pain.", "Thanks, I might kill myself."):
            events = list(widget_chat.iter_respond(ChatSession(), question))
            self.assertEqual(events[-1]["mode"], "SAFETY")

    def test_request_stream_limit_applies_to_chat_and_reset(self):
        for route in ("/chat", "/api/chat", "/reset"):
            response = self.client.post(route, content=iter([b"x" * 2049]))
            self.assertEqual(response.status_code, 413)

    def test_invalid_utf8_and_field_types(self):
        self.assertEqual(self.client.post("/chat", content=b"\xff").status_code, 422)
        self.assertEqual(self.client.post("/api/chat", json={"question": [1]}).status_code, 422)
        self.assertEqual(self.client.post("/reset", json={"session_id": 1}).status_code, 422)

    def test_stream_contains_a_terminal_event_for_safety_and_greeting(self):
        for message, mode in (("Hello!", "SMALL_TALK"), ("Hi, I have chest pain.", "SAFETY")):
            response = self.client.post(
                "/chat", json={"message": message}, headers={"Accept": "text/event-stream"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn("text/event-stream", response.headers["content-type"])
            self.assertIn('"type": "meta"', response.text)
            self.assertIn('"type": "done"', response.text)
            self.assertIn(f'"mode": "{mode}"', response.text)

    def test_incomplete_generator_is_an_error_in_json_and_sse(self):
        with patch.object(api, "iter_respond", side_effect=lambda *_: iter([{"type": "token", "text": "partial"}])):
            payload = {"question": "Example"}
            self.assertEqual(self.client.post("/api/chat", json=payload).status_code, 503)
            response = self.client.post("/chat", json=payload, headers={"Accept": "text/event-stream"})
        self.assertIn('"type": "error"', response.text)
        self.assertNotIn('"type": "done"', response.text)

    def test_unknown_session_ids_are_not_reused(self):
        payload = {"question": "Hello", "session_id": "caller-chosen"}
        first = self.client.post("/api/chat", json=payload).json()["session_id"]
        second = self.client.post("/api/chat", json=payload).json()["session_id"]
        self.assertNotEqual(first, payload["session_id"])
        self.assertNotEqual(first, second)
        resumed = self.client.post("/api/chat", json={**payload, "session_id": first})
        self.assertEqual(resumed.json()["session_id"], first)
        self.client.post("/reset", json={"session_id": first})
        replaced = self.client.post("/api/chat", json={**payload, "session_id": first})
        self.assertNotEqual(replaced.json()["session_id"], first)

    def test_busy_session_returns_retry_after_without_blocking_other_sessions(self):
        first = self.client.post("/api/chat", json={"question": "Hello"}).json()["session_id"]
        lock = api._session_locks[first]
        with lock:
            for route in ("/api/chat", "/chat"):
                rejected = self.client.post(route, json={"question": "Hello", "session_id": first})
                self.assertEqual(rejected.status_code, 503)
                self.assertEqual(rejected.headers["retry-after"], "2")
            other = self.client.post("/api/chat", json={"question": "Hello"}).json()["session_id"]
            self.assertNotEqual(other, first)
        resumed = self.client.post("/api/chat", json={"question": "Hello", "session_id": first})
        self.assertEqual(resumed.json()["session_id"], first)
        self.assertFalse(lock.locked())

    def test_readiness_requires_both_models_and_hides_errors(self):
        llm = api.settings.llm_model
        with patch.object(api, "get_collection", side_effect=OSError("private path")), \
                patch.object(api, "_ollama_client", return_value=SimpleNamespace(list=lambda: SimpleNamespace(models=[SimpleNamespace(model=llm)]))):
            response = self.client.get("/ready")
            self.assertEqual(response.status_code, 503)
            self.assertFalse(response.json()["checks"]["ollama"])
            self.assertNotIn("private path", response.text)

    def test_chat_response_prevents_cache_and_content_sniffing(self):
        response = self.client.post("/api/chat", json={"question": "Hello"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")

    def test_admission_limit_rejects_and_recovers(self):
        from fastapi import FastAPI

        isolated = FastAPI()
        isolated.add_middleware(api.ChatAdmissionMiddleware, limit=1)

        @isolated.post("/chat")
        async def response():
            return {"answer": "test"}

        with TestClient(isolated) as client:
            self.assertTrue(isolated.middleware_stack.app.slots.acquire(blocking=False))
            rejected = client.post("/chat")
            self.assertEqual(rejected.status_code, 503)
            self.assertEqual(rejected.headers["retry-after"], "2")
            isolated.middleware_stack.app.slots.release()
            self.assertEqual(client.post("/chat").status_code, 200)
            self.assertEqual(client.post("/chat").status_code, 200)

    def test_admin_sync_reports_partial_failure_and_status_hides_diagnostics(self):
        with patch.object(api, "settings", replace(api.settings, admin_token="local-test-token")), \
                patch.object(website, "sync_all", return_value=({"home": "FAILED"}, ["home"])), \
                patch.dict(website.LAST_SYNC, {"last_report": {"home": "private path"}, "last_failures": ["home"]}):
            response = self.client.post("/api/sync", headers={"X-Admin-Token": "local-test-token"})
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["status"], "partial_failure")
            status = self.client.get("/sync-status").json()
        self.assertEqual(status["failed_pages"], 1)
        self.assertNotIn("last_report", status)

    def test_redirect_rejected_before_destination_is_requested(self):
        session = MagicMock()
        session.get.return_value = SimpleNamespace(
            status_code=302, headers={"location": "https://outside.test/"}, close=lambda: None,
        )
        with self.assertRaises(requests.exceptions.InvalidURL):
            website.get_allowed_response(session, "https://iryax.com/", {"iryax.com"}, 1)
        session.get.assert_called_once_with("https://iryax.com/", timeout=1, allow_redirects=False)

    def test_reversed_relation_is_rejected(self):
        source = "https://iryax.com/attendance"
        context = f"URL: {source}\nCONTENT:\nPayroll converts approved timesheets into salary statements."
        answer = "Payroll converts salary statements into approved timesheets."
        self.assertEqual(widget_chat._verify_claims(answer, context, [source]), ("", []))

    def test_same_number_with_different_unit_is_rejected(self):
        source = "https://www.timelyhealth.in/membership"
        context = f"URL: {source}\nCONTENT:\nThe membership team replies within 24 hours."
        answer = "The membership team replies within 24 days."
        self.assertEqual(widget_chat._verify_claims(answer, context, [source]), ("", []))

    def test_catalog_branding_does_not_establish_product_ownership(self):
        source = "https://www.timelyhealth.in/products"
        context = (
            f"PAGE: Timely Health\nURL: {source}\nCONTENT:\n"
            "SECTION: Payroll\nThe payroll module manages employee payroll."
        )
        answer = "Payroll is a module of Timely Health that manages employee payroll."
        self.assertEqual(widget_chat._verify_claims(answer, context, [source]), ("", []))

    def test_explicit_catalog_list_skips_model_planning(self):
        source = "https://www.timelyhealth.in/products"
        with patch.object(engine, "_indexed_catalog_urls", return_value=[source]), \
                patch.object(engine, "understand_question", side_effect=AssertionError):
            plan = engine.prepare_chat_turn("List all products.", ChatSession())
        self.assertEqual((plan[2], plan[5]), ("list", [source]))

    def test_benefit_follow_up_preserves_the_subject_and_source(self):
        source = "https://iryax.com/attendance"
        session = ChatSession(current_subject="Payroll", resolved_entity_sources=[source])
        with patch.object(engine, "resolve_catalog_entity", return_value=None):
            plan = engine.prepare_chat_turn("What are its benefits?", session)
        self.assertEqual((plan[0], plan[5], session.operation), ("Benefits of Payroll", [source], "benefits"))

    def test_organization_prefix_is_scope_and_not_part_of_the_entity(self):
        phase = {
            "intent": "detail", "operation": "features", "active_entity": "Iryax Attendance",
            "source_urls": ["https://iryax.com/attendance"],
        }
        with patch.object(engine, "resolve_catalog_entity", return_value=None), \
                patch.object(engine, "understand_question", return_value=phase):
            plan = engine.prepare_chat_turn("How does Iryax Attendance track hours?", ChatSession())
        self.assertEqual(plan[3], "Attendance")
        self.assertEqual(plan[5], phase["source_urls"])

    def test_descriptive_product_name_requires_a_unique_indexed_match(self):
        dedicated = "https://iryax.com/example-tool"
        overview = "https://www.timelyhealth.in/products"
        mapping = {
            "product_name": "Field Scheduling", "overview_url": overview,
            "dedicated_url": dedicated, "dedicated_indexed": True,
            "dedicated_organization": "Iryax Global",
            "content_chunks": [{"source_url": dedicated, "content": "Schedule field visits."}],
        }
        phase = {
            "intent": "general", "operation": "explanation",
            "active_entity": "Iryax scheduling tool", "source_urls": [],
        }
        question = "Give me an overview of the Iryax scheduling tool."
        with patch.object(engine, "resolve_catalog_entity", return_value=None), \
                patch.object(engine, "understand_question", return_value=phase), \
                patch.object(engine, "_indexed_product_map", return_value=[mapping]):
            plan = engine.prepare_chat_turn(question, ChatSession())
        self.assertEqual((plan[2], plan[3], plan[5]), ("detail", "Field Scheduling", [dedicated, overview]))
        ambiguous = {**mapping, "product_name": "Another Tool"}
        with patch.object(engine, "_indexed_product_map", return_value=[mapping, ambiguous]):
            self.assertIsNone(engine._described_product("scheduling tool", "iryax.com"))

    def test_workflow_uses_supported_definition_when_generation_abstains(self):
        source = "https://iryax.com/example"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Time Tracking\n"
            "Convert approved shifts into invoices instantly."
        )
        for operation in ("workflow", "features"):
            session = ChatSession(operation=operation)
            with self.subTest(operation=operation), patch.object(
                widget_chat, "prepare_chat_turn", return_value=(
                    "How does Time Tracking work?", [], "detail", "Time Tracking", "Iryax Global", [source],
                ),
            ), patch.object(widget_chat, "_retrieve", return_value=engine.Retrieval(
                context=context, sources=[source], organization="Iryax Global",
            )), patch.object(widget_chat, "_generate", return_value=engine.NOT_FOUND_REPLY):
                result = list(widget_chat.iter_respond(session, "How does Time Tracking work?"))[-1]
                self.assertNotEqual(result["mode"], "NOT_FOUND")
                self.assertEqual(result["sources"], [source])
                self.assertIn("approved shifts", result["answer"])

    def test_mapped_catalog_definition_describes_the_tool(self):
        source = "https://iryax.com/example"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Field Clinics\nField Clinics are scheduled community events.\n"
            "Create clinics and manage volunteer schedules in one place."
        )
        for question in ("What are Field Clinics?", "Field Clinics", "Briefly explain Field Clinics"):
            with self.subTest(question=question):
                session = ChatSession(
                    operation="explanation", resolved_catalog_entity={
                        "name": "Field Clinics", "product_name": "Field Clinics",
                        "retrieval_source_urls": [source],
                    },
                )
                with patch.object(widget_chat, "prepare_chat_turn", return_value=(
                    question, [], "detail", "Field Clinics", "Iryax Global", [source],
                )), patch.object(widget_chat, "_retrieve", return_value=engine.Retrieval(
                    context=context, sources=[source], organization="Iryax Global",
                )), patch.object(widget_chat, "_generate") as generate:
                    result = list(widget_chat.iter_respond(session, question))[-1]
                generate.assert_not_called()
                self.assertEqual(result["sources"], [source])
                if question.startswith("Briefly"):
                    self.assertNotIn("\n- ", result["answer"])
                else:
                    self.assertIn("manage volunteer schedules", result["answer"])

    def test_comparison_uses_functional_evidence_over_promotional_copy(self):
        first = "https://iryax.com/example-one"
        second = "https://iryax.com/example-two"
        first_text = (
            "Everything you need to know about the scheduling ecosystem.\n"
            "Scheduling tracks room reservations and records physical check-ins."
        )
        second_text = "Billing converts approved invoices into payment requests instantly."
        context = (
            f"PAGE: Scheduling\nURL: {first}\nCONTENT:\n{first_text}\n\n"
            f"PAGE: Billing\nURL: {second}\nCONTENT:\n{second_text}"
        )
        answer, sources = widget_chat._comparison_evidence_fallback(
            {
                "Scheduling": {"text": first_text, "sources": [first]},
                "Billing": {"text": second_text, "sources": [second]},
            },
            context,
            [first, second],
        )
        self.assertIn("room reservations", answer)
        self.assertIn("payment requests", answer)
        self.assertEqual(sources, [first, second])
