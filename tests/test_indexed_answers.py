import unittest
from unittest.mock import patch

from app.rag import engine, widget_chat


class IndexedAnswersTests(unittest.TestCase):
    def test_repeated_question_is_removed_from_generated_answer(self):
        self.assertEqual(
            widget_chat._remove_question_echo(
                "### Why use this service?\n\nQuestion: Why this service? It supports appointment booking.",
                "Why this service?", "Why use this service?",
            ),
            "It supports appointment booking.",
        )

    def test_requested_answer_line_count_preserves_evidence_and_event_format(self):
        source = "https://example.test/guide"
        answer = "First supported fact. Second supported fact. Third supported fact."
        for suffix, count in (("in 2 lines only", 2), ("in three lines", 3)):
            with self.subTest(suffix=suffix), patch.object(
                widget_chat, "_iter_respond",
                return_value=iter([
                    {"type": "token", "text": answer},
                    {"type": "done", "answer": answer, "sources": [source], "mode": "INDEXED"},
                ]),
            ) as respond:
                session = engine.ChatSession()
                events = list(widget_chat.iter_respond(session, f"Explain the guide {suffix}"))
                respond.assert_called_once_with(session, "Explain the guide")
                self.assertEqual(len(events[-1]["answer"].splitlines()), count)
                self.assertEqual(events[0]["text"], events[-1]["answer"])
                self.assertEqual(events[-1]["sources"], [source])
                self.assertEqual(" ".join(events[-1]["answer"].splitlines()), answer)

    def test_audience_benefits_match_the_requested_indexed_group(self):
        source = engine.PAGES["who_we_serve"]
        records = [
            ("Urban Families\n- Family appointments",
             {"section_heading": "Urban Families", "section_hierarchy": "Programs for Groups > Urban Families"}),
            ("Local Teams\n- Workplace screenings",
             {"section_heading": "Local Teams", "section_hierarchy": "Programs for Groups > Local Teams"}),
        ]
        with patch.object(engine, "get_collection"), \
                patch.object(engine, "all_page_records", return_value=records), \
                patch.object(engine, "understand_question") as planner:
            for question, included, excluded in (
                ("how timely health benifitted for family?", "Family appointments", "Workplace screenings"),
                ("What does Timely Health offer local teams?", "Workplace screenings", "Family appointments"),
            ):
                with self.subTest(question=question):
                    answer = list(widget_chat.iter_respond(engine.ChatSession(), question))[-1]
                    self.assertIn(included, answer["answer"])
                    self.assertNotIn(excluded, answer["answer"])
                    self.assertEqual(answer["sources"], [source])
        planner.assert_not_called()

    def test_audience_question_uses_indexed_groups_and_their_page(self):
        source = engine.PAGES["who_we_serve"]
        records = [
            ("Local Teams\n- On-site wellness events",
             {"section_heading": "Local Teams", "section_hierarchy": "Programs for Groups > Local Teams"}),
            ("Testimonial\n- A customer quote",
             {"section_heading": "Testimonial", "section_hierarchy": "Testimonials > Testimonial"}),
        ]
        with patch.object(engine, "get_collection"), \
                patch.object(engine, "all_page_records", return_value=records), \
                patch.object(engine, "understand_question") as planner:
            for question in ("who have to use timely health?", "who will use timely health?"):
                with self.subTest(question=question):
                    answer = list(widget_chat.iter_respond(engine.ChatSession(), question))[-1]
                    self.assertIn("Local Teams", answer["answer"])
                    self.assertIn("On-site wellness events", answer["answer"])
                    self.assertNotIn("customer quote", answer["answer"])
                    self.assertEqual(answer["sources"], [source])
        planner.assert_not_called()

    def test_contact_card_uses_indexed_channels(self):
        source = engine.PAGES["contact"]
        records = [
            ("Email Us\nsupport@example.test", {"source_url": source, "section_heading": "Email Us"}),
            ("Call Us\n+1 555 010 1234", {"source_url": source, "section_heading": "Call Us"}),
        ]
        with patch.object(engine, "get_collection"), \
                patch.object(engine, "all_page_records", return_value=records), \
                patch.object(widget_chat, "_generate") as generate:
            reply = list(widget_chat.iter_respond(
                engine.ChatSession(), "How can I contact Timely Health?",
            ))[-1]
        self.assertIn("support@example.test", reply["answer"])
        self.assertIn("+1 555 010 1234", reply["answer"])
        self.assertEqual(reply["sources"], [source])
        generate.assert_not_called()

    def test_privacy_typo_uses_the_primary_indexed_policy(self):
        source = engine.PAGES["privacy"]
        records = [
            ("Data Retention\nWe keep records only while needed for the requested service.",
             {"source_url": source, "section_heading": "Data Retention"}),
        ]
        with patch.object(engine, "live_vocab", return_value=["privacy", "policy"]), \
                patch.object(engine, "get_collection"), \
                patch.object(engine, "all_page_records", return_value=records) as read_page, \
                patch.object(engine, "understand_question") as planner:
            answer = list(widget_chat.iter_respond(engine.ChatSession(), "privcacy policy"))[-1]
        self.assertIn("We keep records only while needed for the requested service.", answer["answer"])
        self.assertEqual(answer["sources"], [source])
        self.assertEqual(read_page.call_args.args[1], source)
        planner.assert_not_called()

    def test_renamed_membership_plan_is_answered_from_heading_and_content(self):
        source = engine.PAGES["membership"]
        records = [
            ("Continuity Plus\n₹725/mo\n- Annual review\nJoin Now",
             {"source_url": source, "section_heading": "Continuity Plus"}),
            ("Community Access\nNo cost\n- Member newsletter",
             {"source_url": source, "section_heading": "Community Access"}),
        ]
        with patch.object(engine, "get_collection"), \
                patch.object(engine, "all_page_records", return_value=records), \
                patch.object(engine, "embed_query") as embed, \
                patch.object(widget_chat, "_generate") as generate:
            for question in (
                "What membership plans are available?",
                "What membership options does Timely Health offer?",
            ):
                with self.subTest(question=question):
                    events = list(widget_chat.iter_respond(engine.ChatSession(), question))
                    self.assertIn("Continuity Plus (₹725/mo): Annual review", events[-1]["answer"])
                    self.assertIn("Community Access (No cost): Member newsletter", events[-1]["answer"])
                    self.assertEqual(events[-1]["sources"], [source])
        embed.assert_not_called()
        generate.assert_not_called()

    def test_product_added_to_index_appears_in_cited_list_and_ordinal_state(self):
        source = engine.PAGES["products"]
        records = []

        def add_product(name):
            records.append((
                f"{name}\nCoordinates verified suppliers and tracks recurring orders.",
                {"source_url": source, "section_heading": name, "content_type": "product",
                 "page_category": "products", "chunk_number": len(records)},
            ))

        add_product("Supply Desk")

        class Index:
            def get(self, where=None, include=None):
                return {"documents": [doc for doc, _ in records],
                        "metadatas": [meta for _, meta in records]}

        session = engine.ChatSession()
        with patch.object(engine, "get_collection", return_value=Index()), \
                patch.object(engine, "_stamp", return_value=1) as stamp, \
                patch.object(engine, "embed_query") as embed:
            first = list(widget_chat.iter_respond(session, "List all products"))[-1]
            add_product("Vendor Console")
            stamp.return_value = 2
            second = list(widget_chat.iter_respond(session, "List all products"))[-1]

        self.assertNotIn("Vendor Console", first["answer"])
        self.assertIn("Vendor Console", second["answer"])
        self.assertEqual(second["sources"], [source])
        self.assertEqual(engine.resolve_list_reference(
            "Tell me about the second product", session
        ), (True, "Vendor Console"))
        embed.assert_not_called()

    def test_missing_evidence_returns_status_without_citations(self):
        with patch.object(widget_chat, "prepare_chat_turn",
                          return_value=("What is the enrollment fee?", [], "general", "", "", [])), \
                patch.object(widget_chat, "_retrieve",
                             return_value=engine.Retrieval("", [], "general", "EMPTY")), \
                patch.object(widget_chat, "_generate") as generate:
            events = list(widget_chat.iter_respond(
                engine.ChatSession(), "What is the enrollment fee?"
            ))

        self.assertEqual(events[0], {"type": "token", "text": engine.NOT_FOUND_REPLY})
        self.assertEqual(events[-1]["mode"], "NOT_FOUND")
        self.assertEqual(events[-1]["sources"], [])
        generate.assert_not_called()
