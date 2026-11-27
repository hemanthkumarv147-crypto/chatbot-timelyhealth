"""Browser regression checks for the FastAPI-served frontend.

Run with: python tests/frontend_browser.py
"""
import json
import os
import unittest

from playwright.sync_api import expect, sync_playwright

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.browser import use_project_browsers


BASE = "http://timelyhealth.test"
FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
ACTIONS = {
    "Our Services": "What services does Timely Health offer?",
    "Products Offering": "What products does Timely Health offer?",
    "Membership": "What membership options does Timely Health offer?",
    "About Us": "What is Timely Health and what is its mission?",
    "Contact Us": "How can I contact Timely Health?",
    "FAQs": "What are some common questions about Timely Health?",
}


def event(kind, **data):
    return "data: " + json.dumps({"type": kind, **data}) + "\n\n"


class FrontendBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        use_project_browsers()
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        engine = os.environ.get("TH_TEST_BROWSER", "chromium")
        cls.browser = getattr(cls.playwright, engine).launch(headless=True)
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.context = self.browser.new_context(viewport={"width": 1440, "height": 900})
        self.addCleanup(self.context.close)
        self.page = self.context.new_page()
        self.page.set_default_timeout(8000)
        self.requests = []
        self.reset_ids = []
        self.errors = []
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        # Exercise the exact served assets without consuming the running app's rate limit.
        self.page.route(BASE + "/", lambda route: route.fulfill(
            content_type="text/html; charset=utf-8", path=FRONTEND / "index.html",
        ))
        self.page.route("**/static/chat-widget.js", lambda route: route.fulfill(
            content_type="text/javascript; charset=utf-8", path=FRONTEND / "chat-widget.js",
        ))
        self.page.route("**/static/css/chat.css", lambda route: route.fulfill(
            content_type="text/css; charset=utf-8", path=FRONTEND / "css" / "chat.css",
        ))
        self.page.route("**/favicon.ico", lambda route: route.fulfill(status=204))
        self.page.route("**/ready", lambda route: route.fulfill(json={"status": "ok"}))
        self.page.route("**/chat", self.answer)
        self.page.route("**/reset", self.reset)

    def answer(self, route):
        data = route.request.post_data_json
        self.requests.append(data)
        route.fulfill(
            content_type="text/event-stream",
            body=event("meta", session_id="verified-session")
            + event("token", text="Partial")
            + event(
                "done", session_id="verified-session",
                answer="### Answer\n- **Indexed detail**\n- <img src=x onerror=alert(1)>\n[Bad](javascript:alert(1))",
                sources=[
                    "https://example.test/verified", "https://example.test/verified",
                    "https://example.test/verified/#details", "javascript:alert(1)",
                ],
            ),
        )

    def reset(self, route):
        self.reset_ids.append(route.request.post_data_json["session_id"])
        route.fulfill(json={"status": "ok"})

    def open(self):
        self.page.goto(BASE)
        expect(self.page.get_by_role("heading", name="Your Health, Our Priority")).to_be_visible()
        expect(self.page.get_by_role("status").first).to_have_text("Online")

    def test_quick_actions_and_reset_use_backend_contract(self):
        self.open()
        for title, question in ACTIONS.items():
            card = self.page.locator(".th-chat-card").filter(has_text=title)
            expect(card).to_be_visible()
            card.click()
            expect(self.page.get_by_role("heading", name="Answer", exact=True)).to_be_visible()
            expect(self.page.get_by_role("heading", name="Your Health, Our Priority")).to_be_hidden()
            self.assertEqual(self.requests[-1]["message"], question)
            expect(self.page.get_by_role("link", name="example.test/verified")).to_have_count(1)
            expect(self.page.get_by_role("link", name="example.test/verified")).to_have_attribute("rel", "noopener noreferrer")
            expect(self.page.locator(".th-chat-bubble img")).to_have_count(0)
            expect(self.page.locator('a[href^="javascript:"]')).to_have_count(0)
            expect(self.page.get_by_text("Indexed detail", exact=True)).to_be_visible()
            with self.page.expect_response("**/reset") as reset_response:
                self.page.get_by_role("button", name="New conversation").click()
            self.assertTrue(reset_response.value.ok)
            expect(self.page.get_by_role("heading", name="Your Health, Our Priority")).to_be_visible()
        self.assertEqual(self.reset_ids, ["verified-session"] * 6)
        self.assertEqual(len({data["session_id"] for data in self.requests}), 6)
        self.assertFalse(self.errors)

    def test_capacity_rejection_waits_for_manual_retry(self):
        self.open()
        attempts = []

        def capacity(route):
            attempts.append(route.request.post_data_json)
            if len(attempts) == 1:
                route.fulfill(status=503, headers={"Retry-After": "1"}, json={"detail": "Capacity"})
            else:
                self.answer(route)

        self.page.route("**/chat", capacity)
        composer = self.page.get_by_role("textbox")
        composer.fill("Test capacity retry")
        composer.press("Enter")
        expect(self.page.get_by_text("The chatbot is busy. Please try again shortly.")).to_be_visible()
        retry = self.page.get_by_role("button", name="Retry")
        expect(retry).to_be_disabled()
        expect(retry).to_be_enabled(timeout=3000)
        self.assertEqual(len(attempts), 1)
        retry.click()
        expect(self.page.get_by_text("Indexed detail", exact=True)).to_be_visible()
        self.assertEqual(len(attempts), 2)
        expect(self.page.get_by_text("Test capacity retry", exact=True)).to_have_count(1)

    def test_keyboard_and_persistent_theme(self):
        self.open()
        composer = self.page.get_by_role("textbox")
        expect(self.page.get_by_role("button", name="Send message")).to_be_disabled()
        composer.fill("  ")
        composer.press("Enter")
        self.assertEqual(self.requests, [])
        composer.fill("First line")
        composer.press("Shift+Enter")
        composer.type("Second line")
        self.assertEqual(composer.input_value(), "First line\nSecond line")
        composer.press("Enter")
        expect(self.page.get_by_role("heading", name="Answer", exact=True)).to_be_visible()
        self.assertEqual(self.requests[-1]["message"], "First line\nSecond line")
        self.page.get_by_role("button", name="Dark theme").press("Enter")
        expect(self.page.locator(".th-chat-root")).to_have_attribute("data-theme", "dark")
        self.page.reload()
        expect(self.page.get_by_role("button", name="Dark theme")).to_have_attribute("aria-pressed", "true")
        composer.focus()
        composer.press("Tab")
        # The disabled submit button is skipped until there is a question.
        composer.fill("A question")
        composer.focus()
        composer.press("Tab")
        expect(self.page.get_by_role("button", name="Send message")).to_be_focused()
        self.assertFalse(self.errors)

    def test_phone_and_email_links_use_each_backend_response(self):
        self.open()
        self.page.unroute("**/chat")
        contacts = iter((
            ("+1 (555) 010-1234", "support@example.test"),
            ("+44 20 7946 0958", "help+chat@another.example"),
        ))

        def contact_reply(route):
            number, email = next(contacts)
            route.fulfill(json={
                "answer": (
                    f"- **Phone:** {number} **Email:** {email}\n"
                    "- Reference: 123456789\n- [Invalid](tel:1234567)\n"
                    "- [Invalid](mailto:elsewhere@example.test)"
                ),
                "sources": ["https://example.test/contact"],
            })

        self.page.route("**/chat", contact_reply)
        for number, target, email in (
            ("+1 (555) 010-1234", "tel:+15550101234", "support@example.test"),
            ("+44 20 7946 0958", "tel:+442079460958", "help+chat@another.example"),
        ):
            self.page.get_by_role("button", name="Contact Us", exact=False).click()
            expect(self.page.get_by_role("link", name=number, exact=True)).to_have_attribute("href", target)
            expect(self.page.locator('a[href^="tel:"]')).to_have_count(1)
            expect(self.page.get_by_role("link", name=email, exact=True)).to_have_attribute("href", f"mailto:{email}")
            expect(self.page.locator('a[href^="mailto:"]')).to_have_count(1)
            self.page.get_by_role("button", name="New conversation").click()

    def test_incomplete_stream_network_failure_and_json_retry(self):
        self.open()
        self.page.unroute("**/chat")
        attempt = 0

        def reply(route):
            nonlocal attempt
            attempt += 1
            if attempt == 1:
                route.fulfill(content_type="text/event-stream", body=event("token", text="Incomplete"))
            elif attempt == 2:
                route.abort("failed")
            else:
                route.fulfill(json={"answer": "JSON answer", "session_id": "json-session", "sources": []})

        self.page.route("**/chat", reply)
        self.page.get_by_role("button", name="Our Services", exact=False).click()
        expect(self.page.get_by_text("ended early", exact=False)).to_be_visible()
        expect(self.page.get_by_text("Incomplete", exact=True)).to_have_count(0)
        self.page.get_by_role("button", name="Retry").click()
        expect(self.page.get_by_text("Could not reach", exact=False)).to_be_visible()
        expect(self.page.get_by_role("status").first).to_have_text("Offline")
        self.page.get_by_role("button", name="Retry").click()
        expect(self.page.get_by_text("JSON answer", exact=True)).to_be_visible()
        expect(self.page.get_by_role("status").first).to_have_text("Online")
        expect(self.page.locator(".th-chat-sources")).to_have_count(0)
        expect(self.page.locator(".th-chat-user")).to_have_count(1)
        self.assertFalse(self.errors)

    def test_cancel_timeout_and_unavailable_state(self):
        self.context.add_init_script("""
            window.TH_CHAT_OVERRIDES = { requestTimeoutMs: 1500 };
            const realFetch = window.fetch;
            window.fetch = (url, options) => {
                if (!url.endsWith('/chat')) return realFetch(url, options);
                return new Promise((_resolve, reject) => {
                    options.signal.addEventListener('abort', () => reject(options.signal.reason));
                });
            };
        """)
        self.page.unroute("**/ready")
        self.page.route("**/ready", lambda route: route.fulfill(status=503, json={"status": "unavailable"}))
        self.page.goto(BASE)
        expect(self.page.get_by_role("status").first).to_have_text("Unavailable")
        self.page.get_by_role("button", name="FAQs", exact=False).click()
        expect(self.page.get_by_text("Question received", exact=False)).to_be_visible()
        self.page.get_by_role("button", name="Stop").click()
        expect(self.page.get_by_text("Response stopped.", exact=False)).to_be_visible()
        self.page.get_by_role("button", name="Retry").click()
        expect(self.page.get_by_text("timed out", exact=False)).to_be_visible()
        self.assertFalse(self.errors)

    def test_progressive_tokens_and_duplicate_submission_guard(self):
        self.open()
        self.page.evaluate("""() => {
            const realFetch = window.fetch;
            window.chatSendCount = 0;
            window.fetch = (url, options) => {
                if (!url.endsWith('/chat')) return realFetch(url, options);
                window.chatSendCount += 1;
                const encoder = new TextEncoder();
                return Promise.resolve(new Response(new ReadableStream({
                    start(controller) {
                        const emit = (event) => controller.enqueue(
                            encoder.encode('data: ' + JSON.stringify(event) + '\\n\\n')
                        );
                        emit({ type: 'progress', stage: 'retrieve' });
                        window.sendFirstToken = () => emit({ type: 'token', text: 'Visible first token' });
                        window.finishChat = () => {
                            emit({ type: 'done', answer: 'Verified final answer', sources: [] });
                            controller.close();
                        };
                    }
                }), { headers: { 'Content-Type': 'text/event-stream' } }));
            };
        }""")
        composer = self.page.get_by_role("textbox")
        composer.fill("First question")
        composer.press("Enter")
        expect(self.page.get_by_text("Finding relevant website information", exact=False)).to_be_visible()
        self.page.evaluate("window.sendFirstToken()")
        expect(self.page.get_by_text("Visible first token", exact=True)).to_be_visible()
        composer.fill("Second question")
        composer.press("Enter")
        expect(self.page.get_by_role("button", name="Stop")).to_be_visible()
        self.assertEqual(self.page.evaluate("window.chatSendCount"), 1)
        self.page.evaluate("window.finishChat()")
        expect(self.page.get_by_text("Verified final answer", exact=True)).to_be_visible()
        expect(self.page.get_by_text("Visible first token", exact=True)).to_have_count(0)
        expect(composer).to_have_value("Second question")
        self.assertFalse(self.errors)

    def test_mobile_layout_and_embedded_launcher(self):
        self.open()
        for width, height, expected_columns in [(1440, 900, 2), (768, 900, 2), (390, 844, 2), (320, 568, 2)]:
            self.page.set_viewport_size({"width": width, "height": height})
            grid = self.page.locator(".th-chat-grid")
            expect(grid).to_be_visible()
            self.assertEqual(grid.evaluate("(el) => getComputedStyle(el).gridTemplateColumns.split(' ').length"), expected_columns)
            self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth === innerWidth"))
            self.assertLessEqual(self.page.get_by_role("textbox").bounding_box()["y"], height - 44)
        # Reuse the same script without the mount attribute to exercise embed mode.
        self.page.route("**/embed-test", lambda route: route.fulfill(
            content_type="text/html",
            body='<meta name="viewport" content="width=device-width,initial-scale=1"><script defer src="/static/chat-widget.js"></script>',
        ))
        self.page.goto(BASE + "/embed-test")
        self.page.get_by_role("button", name="Open Timely Health AI").click()
        expect(self.page.get_by_role("dialog")).to_be_visible()
        mobile = self.page.get_by_role("dialog").bounding_box()
        self.assertLessEqual(mobile["width"], 320)
        self.assertLessEqual(mobile["height"], 568)
        self.page.set_viewport_size({"width": 1875, "height": 997})
        desktop = self.page.get_by_role("dialog").bounding_box()
        self.assertEqual(desktop, {"x": 1263, "y": 211, "width": 576, "height": 750})
        self.page.set_viewport_size({"width": 1024, "height": 600})
        compact = self.page.get_by_role("dialog").bounding_box()
        self.assertGreaterEqual(compact["y"], 16)
        self.assertLessEqual(compact["y"] + compact["height"], 600)

        self.page.keyboard.press("Escape")
        expect(self.page.get_by_role("dialog")).to_be_hidden()
        expect(self.page.get_by_role("button", name="Open Timely Health AI")).to_be_focused()
        self.assertFalse(self.errors)

    def test_local_home_opens_at_reference_popup_dimensions(self):
        self.page.set_viewport_size({"width": 1875, "height": 997})
        self.open()
        self.assertEqual(self.page.get_by_role("dialog").bounding_box(),
                         {"x": 1263, "y": 211, "width": 576, "height": 750})

    def test_compatibility_embed_uses_reference_popup_dimensions(self):
        self.page.route("**/static/js/embed.js", lambda route: route.fulfill(
            content_type="text/javascript; charset=utf-8", path=FRONTEND / "js" / "embed.js",
        ))
        self.page.route("**/compatibility-embed", lambda route: route.fulfill(
            content_type="text/html",
            body='<script defer src="/static/js/embed.js"></script>',
        ))
        self.page.set_viewport_size({"width": 1875, "height": 997})
        self.page.goto(BASE + "/compatibility-embed")
        self.page.get_by_role("button", name="Open Timely Health AI").click()
        self.assertEqual(self.page.get_by_role("dialog").bounding_box(),
                         {"x": 1263, "y": 211, "width": 576, "height": 750})

    def test_preserves_scroll_position_while_answer_finishes(self):
        self.open()
        self.page.evaluate("""() => {
            const realFetch = window.fetch;
            window.fetch = (url, options) => {
                if (!url.endsWith('/chat')) return realFetch(url, options);
                const encoder = new TextEncoder();
                const text = Array.from({length: 70}, (_, i) => 'Evidence paragraph ' + (i + 1)).join('\\n');
                return Promise.resolve(new Response(new ReadableStream({
                    start(controller) {
                        const emit = (event) => controller.enqueue(
                            encoder.encode('data: ' + JSON.stringify(event) + '\\n\\n')
                        );
                        emit({type: 'token', text});
                        window.finishLongAnswer = () => {
                            emit({type: 'done', answer: text + '\\nFinal paragraph', sources: []});
                            controller.close();
                        };
                    }
                }), {headers: {'Content-Type': 'text/event-stream'}}));
            };
        }""")
        self.page.get_by_role("button", name="Our Services", exact=False).click()
        expect(self.page.get_by_text("Evidence paragraph 70", exact=True)).to_be_visible()
        messages = self.page.locator(".th-chat-messages")
        self.assertGreater(messages.evaluate("(el) => el.scrollTop"), 0)
        messages.evaluate("(el) => { el.scrollTop = 0; }")
        latest = self.page.get_by_role("button", name="Latest messages")
        expect(latest).to_be_visible()
        self.page.evaluate("window.finishLongAnswer()")
        expect(self.page.get_by_text("Final paragraph", exact=True)).to_be_visible()
        self.assertEqual(messages.evaluate("(el) => el.scrollTop"), 0)
        latest.click()
        self.assertGreater(messages.evaluate("(el) => el.scrollTop"), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
