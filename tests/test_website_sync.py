import asyncio
import gc
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chromadb

from app import browser
from app.sync import website


class WebsiteSyncTests(unittest.TestCase):
    def test_static_html_keeps_membership_copy_and_removes_form_controls(self):
        html = """
        <html><head><title>Membership</title></head><body>
          <nav>Home Products</nav>
          <main>
            <h1>Become a Member</h1>
            <p>Fill out the form and our team will contact you within 24 hours.</p>
            <form>
              <label for="name">Full name</label>
              <input id="name" value="private value"/>
              <button type="submit">Submit application</button>
            </form>
          </main>
          <footer>Copyright</footer>
        </body></html>
        """

        title, text, _soup = website.parse_html(html)

        self.assertEqual(title, "Membership")
        self.assertIn("# Become a Member", text)
        self.assertIn("24 hours", text)
        self.assertIn("Full name", text)
        self.assertIn("Submit application", text)
        self.assertNotIn("private value", text)
        self.assertNotIn("Copyright", text)

    def test_product_card_links_are_associated_with_the_nearest_heading(self):
        html = """
        <main>
          <section>
            <h2>Products</h2>
            <div class="card">
              <h3>Alpha Product</h3>
              <p>Product overview copy.</p>
              <a href="https://iryax.com/alpha">Learn More</a>
            </div>
            <div class="card">
              <h3>Beta Product</h3>
              <a href="https://outside.example/other">Learn More</a>
            </div>
          </section>
        </main>
        """
        _title, _text, soup = website.parse_html(html)

        links = website.extract_page_links(
            soup,
            "https://www.timelyhealth.in/products",
        )

        self.assertEqual(
            links,
            [{
                "label": "Alpha Product",
                "url": "https://iryax.com/alpha",
            }],
        )

    def test_sync_page_persists_product_card_destination_in_index_metadata(self):
        url = "https://www.timelyhealth.in/products"
        html = """
        <main>
          <div class="card">
            <h3>Medical Camps</h3>
            <p>Coordinate health screenings, volunteers, patient records, and
               reporting for community outreach programs.</p>
            <a href="https://iryax.com/camp">Learn More</a>
          </div>
        </main>
        """
        title, text, soup = website.parse_html(html)
        chunk = {
            "text": "Medical Camps\nCoordinate health screenings and reporting.",
            "section_heading": "Medical Camps",
            "section_hierarchy": "Products > Medical Camps",
            "entity_name": "Medical Camps",
            "content_type": "card",
        }

        class Collection:
            def get(self, **_kwargs):
                return {"ids": []}

            def upsert(self, **kwargs):
                self.upsert_args = kwargs

        collection = Collection()
        with patch.object(
            website, "fetch_page", return_value=(title, text, soup)
        ), patch.object(
            website, "chunk_sections", return_value=[chunk]
        ), patch.object(
            website, "embed_documents", return_value=[[0.1, 0.2, 0.3]]
        ):
            status = website.sync_page(collection, "products", url, {})

        metadata = collection.upsert_args["metadatas"][0]
        self.assertTrue(status.startswith("updated"))
        self.assertEqual(
            json.loads(metadata["linked_pages"]),
            [{
                "label": "Medical Camps",
                "url": "https://iryax.com/camp",
            }],
        )

    def test_javascript_shell_uses_rendered_visible_content(self):
        url = "https://www.timelyhealth.in/membership"
        shell = (
            '<html><head><title>Timely Health</title></head>'
            '<body><div id="root"></div><script src="/app.js"></script></body></html>'
        )
        rendered = """
        <html><head><title>Timely Health</title></head><body>
          <main>
            <h1>Become a Member</h1>
            <p>Submit the membership form. The team will reply within 24 hours.</p>
            <p>Your application is sent via WhatsApp.</p>
          </main>
          <div style="display:none">hidden navigation text</div>
        </body></html>
        """
        response = SimpleNamespace(
            status_code=200,
            url=url,
            text=shell,
            headers={"content-type": "text/html; charset=utf-8"},
            raise_for_status=lambda: None,
        )
        with patch.object(website, "robots_allowed", return_value=True), \
                patch.object(website.SESSION, "get", return_value=response), \
                patch.object(website, "render_with_playwright", return_value=rendered):
            title, text, _soup = website.fetch_page(url)

        self.assertEqual(title, "Timely Health")
        self.assertIn("# Become a Member", text)
        self.assertIn("WhatsApp", text)
        self.assertIn("24 hours", text)

    @unittest.skipUnless(os.name == "nt", "Windows event-loop behavior")
    def test_renderer_uses_proactor_when_process_policy_is_selector(self):
        original_policy = asyncio.get_event_loop_policy()
        observed_loops = []

        async def fake_render(_url, _user_agent, _timeout_ms, _async_playwright):
            observed_loops.append(asyncio.get_running_loop())
            return "<html><body>rendered</body></html>"

        try:
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
            with patch.object(browser, "_render_page_async", side_effect=fake_render):
                result = browser.render_page_html(
                    "https://example.test/",
                    "TestAgent/1.0",
                )
        finally:
            asyncio.set_event_loop_policy(original_policy)

        self.assertEqual(result, "<html><body>rendered</body></html>")
        self.assertEqual(len(observed_loops), 1)
        self.assertIsInstance(observed_loops[0], asyncio.ProactorEventLoop)

    def test_windows_renderer_errors_propagate_instead_of_being_hidden(self):
        async def broken_render(_url, _user_agent, _timeout_ms, _async_playwright):
            raise NotImplementedError("subprocess transport unavailable")

        with patch.object(browser, "_render_page_async", side_effect=broken_render):
            with self.assertRaisesRegex(
                NotImplementedError, "subprocess transport unavailable"
            ):
                browser.render_page_html(
                    "https://example.test/",
                    "TestAgent/1.0",
                )

    def test_fetch_reports_renderer_failure_when_static_page_is_an_app_shell(self):
        url = "https://www.timelyhealth.in/about"
        response = SimpleNamespace(
            status_code=200,
            url=url,
            text=(
                "<html><head><title>Timely Health</title></head>"
                "<body><div id='root'></div></body></html>"
            ),
            headers={"content-type": "text/html"},
            raise_for_status=lambda: None,
        )
        with patch.object(website, "robots_allowed", return_value=True), \
                patch.object(website.SESSION, "get", return_value=response), \
                patch.object(
                    website,
                    "render_with_playwright",
                    side_effect=NotImplementedError("Windows selector loop"),
                ):
            with self.assertRaisesRegex(
                RuntimeError, "JavaScript rendering failed: NotImplementedError"
            ):
                website.fetch_page(url)

    def test_robots_fetch_error_blocks_the_page_and_is_not_cached_as_allowed(self):
        url = "https://timelyhealth.in/about"
        origin = "https://timelyhealth.in"
        website._ROBOTS_CACHE.pop(origin, None)

        def fail_read():
            raise OSError("robots request failed")

        parser = SimpleNamespace(
            set_url=lambda _url: None,
            read=fail_read,
        )
        with patch.object(website.robotparser, "RobotFileParser", return_value=parser), \
                patch.object(website, "get_allowed_response", side_effect=OSError("robots request failed")):
            with self.assertRaisesRegex(RuntimeError, "Could not verify robots.txt"):
                website.robots_allowed(url)

        self.assertNotIn(origin, website._ROBOTS_CACHE)

    def test_http_failure_preserves_existing_index_and_hash(self):
        url = "https://example.test/membership"
        response = SimpleNamespace(
            status_code=404,
            url=url,
            text="Not found",
            headers={"content-type": "text/html"},
            raise_for_status=lambda: None,
        )
        collection = SimpleNamespace(
            get=lambda **_kwargs: {"ids": ["previous-valid-record"]},
            delete=lambda **_kwargs: self.fail("failed fetch must not delete records"),
        )
        hashes = {url: "previous-hash"}

        with patch.object(website, "robots_allowed", return_value=True), \
                patch.object(website, "get_allowed_response", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "HTTP 404.*previous index preserved"):
                website.sync_page(collection, "membership", url, hashes)

        self.assertEqual(hashes[url], "previous-hash")

    def test_failed_fetch_does_not_change_hash_or_delete_records(self):
        url = "https://example.test/page"
        collection = SimpleNamespace(
            delete=lambda **_kwargs: self.fail("failed fetch must not delete records")
        )
        hashes = {url: "previous-hash"}
        with patch.object(
            website, "fetch_page", side_effect=RuntimeError("temporary network error")
        ):
            with self.assertRaisesRegex(RuntimeError, "temporary network error"):
                website.sync_page(collection, "page", url, hashes)

        self.assertEqual(hashes, {url: "previous-hash"})

    def test_hash_match_skips_embedding_only_when_existing_records_match(self):
        url = "https://example.test/page"
        text = (
            "This is a sufficiently long unchanged page with readable information "
            "and enough details to verify its current indexed state safely."
        )
        digest = website.index_digest("Example", website.chunk_sections(text), [])
        collection = SimpleNamespace(
            get=lambda **_kwargs: {
                "ids": ["existing"],
                "metadatas": [{"content_hash": digest}],
            }
        )
        page = (
            "Example",
            text,
            SimpleNamespace(find_all=lambda *_args, **_kwargs: []),
        )
        with patch.object(website, "fetch_page", return_value=page), \
                patch.object(
                    website, "replace_page_records",
                    side_effect=AssertionError("unchanged page must not be embedded"),
                ):
            status = website.sync_page(collection, "page", url, {url: digest})

        self.assertEqual(status, "unchanged")

    def test_missing_index_with_matching_hash_is_repaired(self):
        url = "https://example.test/page"
        text = (
            "This is a sufficiently long page whose index record is missing and "
            "must be restored by a safe synchronization pass."
        )
        digest = website.index_digest("Example", website.chunk_sections(text), [])
        collection = SimpleNamespace(
            get=lambda **_kwargs: {"ids": [], "metadatas": []}
        )
        page = (
            "Example",
            text,
            SimpleNamespace(find_all=lambda *_args, **_kwargs: []),
        )
        with patch.object(website, "fetch_page", return_value=page), \
                patch.object(website, "replace_page_records") as replace:
            status = website.sync_page(collection, "page", url, {url: digest})

        replace.assert_called_once()
        self.assertTrue(status.startswith("updated"))

    def test_changed_page_upserts_before_removing_old_records(self):
        url = "https://iryax.com/attendance"
        text = (
            "This is changed attendance and payroll source content for the page, "
            "including approved timesheets, deductions, and reporting details."
        )
        events = []

        class Collection:
            def get(self, **_kwargs):
                return {"ids": ["old-record"], "metadatas": [{"content_hash": "old"}]}

            def upsert(self, **kwargs):
                events.append(("upsert", kwargs))

            def delete(self, ids):
                events.append(("delete", ids))

        collection = Collection()
        page = (
            "Iyrax Global",
            text,
            SimpleNamespace(find_all=lambda *_args, **_kwargs: []),
        )
        with patch.object(website, "fetch_page", return_value=page), \
                patch.object(website, "embed_documents", return_value=[[0.1, 0.2, 0.3]]):
            status = website.sync_page(collection, "attendance", url, {url: "old"})

        self.assertTrue(status.startswith("updated"))
        self.assertEqual([event[0] for event in events], ["upsert", "delete"])
        metadata = events[0][1]["metadatas"][0]
        self.assertEqual(metadata["source_url"], url)
        self.assertEqual(metadata["organization"], "Iryax Global")
        self.assertEqual(events[1][1], ["old-record"])

    def test_duplicate_chunks_are_upserted_once(self):
        url = "https://www.timelyhealth.in/products"

        class Collection:
            def get(self, **_kwargs):
                return {"ids": []}

            def upsert(self, **kwargs):
                self.upsert_args = kwargs

        collection = Collection()
        duplicate = {
            "text": "Payroll processes employee salaries.",
            "section_heading": "Payroll",
            "section_hierarchy": "Products > Payroll",
            "entity_name": "Payroll",
            "content_type": "card",
        }
        with patch.object(website, "embed_documents", return_value=[[0.1, 0.2, 0.3]]):
            website.replace_page_records(
                collection,
                url,
                "Timely Health",
                [duplicate, dict(duplicate)],
                "page-digest",
            )

        self.assertEqual(len(collection.upsert_args["ids"]), 1)
        self.assertEqual(
            collection.upsert_args["documents"],
            ["Payroll processes employee salaries."],
        )

    def test_sync_status_reports_the_number_of_unique_chunks_upserted(self):
        url = "https://www.timelyhealth.in/products"
        text = (
            "The product page contains enough meaningful content to pass "
            "readability validation before duplicate chunks are removed."
        )
        chunk = {
            "text": "Payroll provides salary processing and reporting.",
            "section_heading": "Payroll",
            "section_hierarchy": "Products > Payroll",
            "entity_name": "Payroll",
            "content_type": "card",
        }

        class Collection:
            def get(self, **_kwargs):
                return {"ids": []}

            def upsert(self, **_kwargs):
                pass

        with patch.object(
            website,
            "fetch_page",
            return_value=(
                "Timely Health",
                text,
                SimpleNamespace(find_all=lambda *_args, **_kwargs: []),
            )
        ), patch.object(
            website, "chunk_sections", return_value=[chunk, dict(chunk)]
        ), patch.object(
            website, "embed_documents", return_value=[[0.1, 0.2, 0.3]]
        ):
            status = website.sync_page(Collection(), "products", url, {})

        self.assertEqual(status, "updated (1 chunks)")

    def test_embedding_failure_preserves_existing_records_and_hash(self):
        url = "https://example.test/page"
        text = (
            "This changed page has enough meaningful text to be indexed safely, "
            "including the details required for payroll reporting."
        )
        collection = SimpleNamespace(
            get=lambda **_kwargs: {"ids": ["previous-valid-record"]},
            upsert=lambda **_kwargs: self.fail("embedding failure must prevent upsert"),
            delete=lambda **_kwargs: self.fail("embedding failure must prevent delete"),
        )
        hashes = {url: "previous-hash"}
        page = (
            "Example",
            text,
            SimpleNamespace(find_all=lambda *_args, **_kwargs: []),
        )
        with patch.object(website, "fetch_page", return_value=page), \
                patch.object(
                    website,
                    "embed_documents",
                    side_effect=RuntimeError("embedding service unavailable"),
                ):
            with self.assertRaisesRegex(RuntimeError, "embedding service unavailable"):
                website.sync_page(collection, "page", url, hashes)

        self.assertEqual(hashes[url], "previous-hash")

    def test_sync_all_reports_successful_and_failed_pages_independently(self):
        previous_sync = website.LAST_SYNC.copy()
        try:
            with tempfile.TemporaryDirectory() as directory:
                stamp_file = Path(directory) / "last_sync.stamp"
                pages = {
                    "about": "https://www.timelyhealth.in/about",
                    "attendance": "https://iryax.com/attendance",
                }
                with patch.object(website, "settings", SimpleNamespace(pages=pages)), \
                        patch.object(website, "DEEP_SYNC_ENABLED", False), \
                        patch.object(website, "get_collection", return_value=object()), \
                        patch.object(website, "load_hashes", return_value={}), \
                        patch.object(website, "save_hashes"), \
                        patch.object(website.rag, "STAMP_FILE", stamp_file), \
                        patch.object(
                            website,
                            "sync_page",
                            side_effect=[
                                "updated (2 chunks)",
                                TimeoutError("page request timed out"),
                            ],
                        ):
                    report, failures = website.sync_all()
                    self.assertTrue(stamp_file.exists())

            self.assertEqual(report["about"], "updated (2 chunks)")
            self.assertIn("FAILED - TimeoutError", report["attendance"])
            self.assertEqual(failures, ["attendance"])
        finally:
            website.LAST_SYNC.clear()
            website.LAST_SYNC.update(previous_sync)

    def test_staged_chroma_collection_remains_queryable_after_sync_update(self):
        url = "https://www.timelyhealth.in/products"
        chunk = {
            "text": "Payroll provides timely salary processing and reporting.",
            "section_heading": "Payroll",
            "section_hierarchy": "Products > Payroll",
            "entity_name": "Payroll",
            "content_type": "card",
        }
        with tempfile.TemporaryDirectory() as directory:
            client = chromadb.PersistentClient(path=directory)
            try:
                collection = client.create_collection(
                    name="website-sync-staging",
                    metadata={"hnsw:space": "cosine"},
                )
                with patch.object(
                    website, "embed_documents", return_value=[[0.1, 0.2, 0.3]]
                ):
                    website.replace_page_records(
                        collection,
                        url,
                        "Timely Health",
                        [chunk],
                        "staged-page-hash",
                    )

                result = collection.query(
                    query_embeddings=[[0.1, 0.2, 0.3]],
                    n_results=1,
                    include=["documents", "metadatas"],
                )
                self.assertEqual(len(result["ids"][0]), 1)
                self.assertIn("Payroll", result["documents"][0][0])
                self.assertEqual(
                    result["metadatas"][0][0]["source_url"],
                    url,
                )
            finally:
                client._system.stop()
                del collection
                del client
                gc.collect()


if __name__ == "__main__":
    unittest.main()
