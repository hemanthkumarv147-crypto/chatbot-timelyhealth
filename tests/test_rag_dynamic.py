import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app import content_filters
from app.rag import engine, widget_chat
from app.sync import website


class DynamicRetrievalTests(unittest.TestCase):
    def test_catalog_intent_requires_an_enumeration_question(self):
        for question, expected in (("services", "service"), ("Products?", "product")):
            with self.subTest(question=question), patch.object(
                engine, "_indexed_catalog_urls", return_value=["https://example.test/catalog"],
            ) as catalog_urls, patch.object(engine, "understand_question") as planner:
                session = engine.ChatSession()
                turn = engine.prepare_chat_turn(question, session)
                self.assertEqual(turn[2], "list")
                self.assertEqual(session.operation, "list")
                catalog_urls.assert_called_once_with(expected, question)
                planner.assert_not_called()
        self.assertEqual(
            engine._catalog_request_kind("What services do you provide?"),
            "service",
        )
        self.assertEqual(
            engine._catalog_request_kind("What solutions are available?"),
            "all",
        )
        self.assertEqual(
            engine._catalog_request_kind(
                "What does Quantum Dragon service provide?",
                intent="list",
            ),
            "",
        )

    def test_entity_filter_does_not_keep_unrelated_context_when_no_match_exists(self):
        source = "https://timely.test/services"
        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(
                    engine, "_exact_entity_records", return_value=([], [])
                ), \
                patch.object(
                    engine,
                    "semantic_records",
                    return_value=[
                        (
                            "Home Diagnostics provides sample collection.",
                            {
                                "source_url": source,
                                "section_heading": "Home Diagnostics",
                                "_distance": 0.2,
                            },
                        )
                    ],
                ):
            result = engine.retrieve(
                "What does Quantum Dragon provide?",
                intent="detail",
                entity="Quantum Dragon",
            )

        self.assertEqual(result.context, "")
        self.assertEqual(result.sources, [])

    def test_compound_entity_acronym_keeps_its_descriptive_passage(self):
        source = "https://iryax.com/camp"
        document = (
            "BMI & Health Analytics\n"
            "Track patient health metrics including BMI, blood pressure, "
            "and blood sugar. Generate detailed health reports and insights."
        )
        records = engine._filter_entity_scoped_records(
            "BMI & Health Analytics",
            [(
                document,
                {
                    "source_url": source,
                    "section_heading": "BMI & Health Analytics",
                },
            )],
        )

        self.assertEqual(len(records), 1)
        self.assertIn("Track patient health metrics", records[0][0])

    def test_entity_detail_ranking_downranks_incidental_policy_mentions(self):
        privacy = (
            "Employee payroll records may be retained for legal reasons. "
            "This policy describes employee data and support requests."
        )
        product = (
            "Payroll manages employee salary processing, payroll compliance, "
            "and reporting workflows."
        )
        ranked = engine._rerank_scored(
            "Tell me about Payroll.",
            [
                (
                    privacy,
                    {
                        "source_url": "https://timely.test/privacy-policy",
                        "page_category": "privacy_policy",
                        "section_heading": "Employee Rights",
                        "_distance": 0.18,
                    },
                ),
                (
                    product,
                    {
                        "source_url": "https://timely.test/products",
                        "page_category": "products",
                        "section_heading": "Payroll",
                        "_distance": 0.28,
                    },
                ),
            ],
            operation="explanation",
        )

        self.assertEqual(
            ranked[0][3]["source_url"],
            "https://timely.test/products",
        )

    def test_evaluation_dataset_covers_configured_pages_and_skips_fragments(self):
        from scripts import comprehensive_evaluation

        pages = {
            "products": "https://timely.test/products",
            "contact": "https://timely.test/contact",
        }
        documents = [
            (
                "payroll-id",
                "Payroll\nPayroll manages salary processing for businesses "
                "and provides detailed reports.",
                {
                    "source_url": pages["products"],
                    "section_heading": "Payroll",
                    "page_title": "Timely Health",
                    "chunk_number": 0,
                },
            ),
            (
                "contact-id",
                "Call Us\n+1 555 123 4567\nAvailable weekdays for customer support.",
                {
                    "source_url": pages["contact"],
                    "section_heading": "Call Us",
                    "page_title": "Timely Health",
                    "chunk_number": 0,
                },
            ),
            (
                "fragment-id",
                "Mission & Vision\nDriving our commitment to better healthcare.",
                {
                    "source_url": pages["products"],
                    "section_heading": "Mission & Vision",
                    "page_title": "Timely Health",
                    "chunk_number": 1,
                },
            ),
        ]
        collection = SimpleNamespace(
            get=lambda **_kwargs: {
                "ids": [item[0] for item in documents],
                "documents": [item[1] for item in documents],
                "metadatas": [item[2] for item in documents],
            }
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(engine, "PAGES", pages), \
                patch.object(engine, "get_collection", return_value=collection):
            dataset = comprehensive_evaluation.build_dataset(Path(directory))

        supported = [item for item in dataset if item["kind"] == "supported"]
        self.assertEqual(len(supported), 8)
        self.assertEqual(
            {item["expected_source"] for item in supported},
            set(pages.values()),
        )
        self.assertTrue(all(item["expected_document_ids"] for item in supported))
        self.assertFalse(any("Mission & Vision" in item["question"] for item in supported))

    def test_semantic_retrieval_preserves_chunk_ids_for_diagnostics(self):
        collection = SimpleNamespace(
            query=lambda **_kwargs: {
                "ids": [["chunk-42"]],
                "documents": [[
                    "Payroll manages employee salary processing and reporting."
                ]],
                "metadatas": [[{
                    "source_url": "https://iryax.com/attendance",
                    "section_heading": "Payroll",
                }]],
                "distances": [[0.2]],
            }
        )

        with patch.object(engine, "DEBUG", False):
            records = engine.semantic_records(
                collection,
                embedding=[0.1, 0.2],
                limit=1,
            )

        self.assertEqual(records[0][1]["_record_id"], "chunk-42")

    def test_structured_comparison_resolves_named_indexed_entities(self):
        source = "https://timely.test/products"
        entries = [
            {
                "name": "Recruitment",
                "summary": "Builds a precision-engineered recruitment ecosystem.",
                "document": (
                    "Recruitment\nBuilds a precision-engineered recruitment ecosystem."
                ),
                "source_url": source,
                "organization": "Timely Health",
            },
            {
                "name": "Payroll",
                "summary": "Manages payroll, compliance, and employee operations.",
                "document": (
                    "Payroll\nManages payroll, compliance, and employee operations."
                ),
                "source_url": source,
                "organization": "Timely Health",
            },
        ]
        session = engine.ChatSession()
        with patch.object(
            engine, "_indexed_catalog_entries", return_value=entries
        ), patch.object(
            engine, "question_hosts", return_value=["timely.test"]
        ):
            resolved = engine.resolve_catalog_entities(
                "Compare Recruitment and Payroll for Timely Health.", session
            )

        self.assertEqual(
            [entry["name"] for entry in resolved], ["Recruitment", "Payroll"]
        )

        context = (
            f"PAGE: Timely Health\nURL: {source}\nCONTENT:\n"
            "Recruitment builds hiring workflows. "
            "Payroll manages employee operations."
        )
        retrieval = engine.Retrieval(
            context=context,
            sources=[source],
            intent="comparison",
            mode="CHROMA SEMANTIC + RERANK",
        )
        with patch.object(
            widget_chat, "prepare_chat_turn",
            return_value=(
                "Compare Recruitment and Payroll",
                [],
                "comparison",
                "Recruitment and Payroll",
                "",
                [],
            ),
        ), patch.object(
            widget_chat, "_retrieve", return_value=retrieval
        ), patch.object(
            widget_chat, "_generate",
            return_value="Recruitment supports hiring workflows. Payroll manages employee operations.",
        ):
            events = list(widget_chat.iter_respond(
                session, "Compare Recruitment and Payroll"
            ))

        answer = events[-1]["answer"]
        self.assertIn("Recruitment", answer)
        self.assertIn("Payroll", answer)
        self.assertEqual(events[-1]["sources"], [source])
        self.assertEqual(events[-1]["mode"], "CHROMA SEMANTIC + RERANK")

    def test_query_understanding_uses_live_urls_for_paraphrases_and_followups(self):
        source = "https://new.example.test/features"
        plans = [
            {
                "standalone_question": "Describe the platform's features.",
                "intent": "detail",
                "source_urls": [source, "https://invented.test/page"],
            },
            {
                "standalone_question": "Describe the platform's features.",
                "intent": "detail",
                "source_urls": [source],
            },
        ]
        replies = [
            SimpleNamespace(message=SimpleNamespace(content=json.dumps(plan)))
            for plan in plans
        ]
        with patch.object(engine, "_indexed_source_catalog", return_value={source: "Features"}), \
                patch.object(engine.ollama, "chat", side_effect=replies):
            first = engine.understand_question("What can this platform do?")
            follow_up = engine.understand_question(
                "What are its features?",
                [{"role": "user", "content": "Tell me about the platform."}],
                "Tell me about the platform.",
            )

        self.assertEqual(first["standalone_question"], "Describe the platform's features.")
        self.assertEqual(first["intent"], "detail")
        self.assertEqual(first["source_urls"], [source])
        self.assertEqual(follow_up["standalone_question"], first["standalone_question"])
        self.assertEqual(follow_up["source_urls"], [source])

    def test_planner_organization_is_scope_not_the_entity_filter(self):
        cases = (
            (
                "What is Monitor in Real-Time according to Iryax Global?",
                "Iryax Global",
                "https://iryax.com/attendance",
            ),
            (
                "What does Timely Health say about its services?",
                "Timely Health",
                "https://www.timelyhealth.in/service",
            ),
        )
        for question, organization, source in cases:
            plan = {
                "standalone_question": question,
                "intent": "detail",
                "active_entity": organization,
                "operation": "explanation",
                "organization": "",
                "explicit_topic_change": False,
                "referenced_entities": [],
                "source_urls": [source],
            }
            with self.subTest(organization=organization), patch.object(
                engine, "understand_question", return_value=plan
            ):
                result = engine.prepare_chat_turn(question)

            self.assertEqual(result[3], "")
            self.assertEqual(result[4], organization)
            self.assertEqual(result[5], [source])

        self.assertFalse(
            engine._is_organization_entity(
                "Iryax Global Recruitment",
                "Tell me about Iryax Global Recruitment.",
            )
        )

    def test_specific_topic_does_not_inherit_organization_overview_routing(self):
        cases = (
            (
                "What is Monitor in Real-Time according to Iryax Global?",
                "Iryax Global",
                "",
                "https://iryax.com/attendance",
                "",
                "explanation",
            ),
            (
                "Tell me about Effortless Time Tracking at Iryax Global.",
                "Effortless Time Tracking",
                "Iryax Global",
                "https://iryax.com/attendance",
                "Effortless Time Tracking",
                "explanation",
            ),
            (
                "What is Iryax Global?",
                "Iryax Global",
                "",
                "https://iryax.com/about",
                "",
                "overview",
            ),
            (
                "What does this company do?",
                "Timely Health",
                "Timely Health",
                "",
                "",
                "overview",
            ),
        )
        for question, active_entity, organization, source, expected_entity, expected_operation in cases:
            plan = {
                "standalone_question": question,
                "intent": "detail",
                "active_entity": active_entity,
                "operation": "overview",
                "organization": organization,
                "explicit_topic_change": False,
                "referenced_entities": [],
                "source_urls": [source],
            }
            session = engine.ChatSession()
            with self.subTest(question=question), patch.object(
                engine, "understand_question", return_value=plan
            ), patch.object(
                engine, "resolve_catalog_entity", return_value=None
            ):
                result = engine.prepare_chat_turn(question, session)

            self.assertEqual(result[3], expected_entity)
            self.assertEqual(session.operation, expected_operation)

    def test_explicit_timelyone_privacy_question_uses_its_dedicated_page(self):
        with patch.object(engine, "indexed_offerings", return_value=[]), patch.object(
            engine, "exact_heading_keys", return_value=[]
        ):
            keys, operation = engine.detect_website_topic(
                "What does the Timely ONE app privacy policy say?"
            )

        self.assertEqual(keys, ["timelyone_privacy"])
        self.assertEqual(operation, "timelyone")

    def test_deterministic_contact_route_corrects_planner_source_hint(self):
        question = "What phone number is listed for Timely Health?"
        plan = {
            "standalone_question": question,
            "intent": "detail",
            "active_entity": "",
            "operation": "phone number",
            "organization": "Timely Health",
            "explicit_topic_change": False,
            "referenced_entities": [],
            "source_urls": [engine.PAGES["home"]],
        }
        session = engine.ChatSession()
        with patch.object(
            engine, "understand_question", return_value=plan
        ), patch.object(
            engine, "resolve_catalog_entity", return_value=None
        ), patch.object(
            engine,
            "detect_website_topic",
            return_value=(["contact"], "contact"),
        ):
            result = engine.prepare_chat_turn(question, session)

        self.assertEqual(result[5][0], engine.PAGES["contact"])
        self.assertEqual(session.operation, "contact")

    def test_query_planner_rejects_unknown_operation_labels(self):
        response = SimpleNamespace(
            message=SimpleNamespace(
                content=json.dumps({
                    "standalone_question": "What phone number is listed?",
                    "intent": "detail",
                    "active_entity": "",
                    "operation": "phone number",
                    "organization": "",
                    "explicit_topic_change": False,
                    "referenced_entities": [],
                    "source_urls": [],
                })
            )
        )
        with patch.object(engine, "_indexed_source_catalog", return_value={}), patch.object(
            engine.ollama, "chat", return_value=response
        ):
            plan = engine.understand_question("What phone number is listed?")

        self.assertEqual(plan["operation"], "general")

    def test_retrieval_uses_newly_indexed_selected_page(self):
        source = "https://new.example.test/features"
        chunk = (
            "The platform supports configurable workflows and approval tracking."
        )
        metadata = {
            "source_url": source,
            "page_title": "Features",
            "section_heading": "Workflow controls",
            "chunk_number": 0,
            "_distance": 0.2,
        }
        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[]), \
                patch.object(engine, "page_records", return_value=[(chunk, metadata)]):
            result = engine.retrieve(
                "How do approvals work?",
                intent="detail",
                preferred_urls=[source],
            )

        self.assertIn("configurable workflows", result.context)
        self.assertEqual(result.sources, [source])

    def test_company_overview_retrieval_uses_about_evidence_over_legal_pages(self):
        about = "https://www.timelyhealth.in/about"
        privacy = "https://www.timelyhealth.in/privacy-policy"
        about_record = (
            "Timely Health was founded to make healthcare community-centered, "
            "prevention-focused, and accessible to urban families.",
            {
                "source_url": about,
                "page_title": "Timely Health",
                "page_category": "about",
                "section_heading": "Our Story",
                "_distance": 0.2,
            },
        )
        privacy_record = (
            "Timely Health operates a connected healthcare technology platform.",
            {
                "source_url": privacy,
                "page_title": "Timely Health",
                "page_category": "legal",
                "section_heading": "About Timely Health",
                "_distance": 0.1,
            },
        )
        ranked = [
            (28.0, 0, privacy_record[0], privacy_record[1]),
            (26.0, 1, about_record[0], about_record[1]),
        ]
        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(
                    engine, "semantic_records",
                    return_value=[privacy_record, about_record],
                ), patch.object(
                    engine, "page_records", return_value=[]
                ), patch.object(
                    engine, "_rerank_scored", return_value=ranked
                ):
            result = engine.retrieve(
                "What is Timely Health?",
                intent="general",
                operation="overview",
                preferred_urls=[about, privacy],
                original_question="What is Timely Health?",
            )

        self.assertEqual(result.sources, [about])
        self.assertIn("community-centered", result.context)
        self.assertNotIn(privacy, result.context)

    def test_list_retrieval_expands_only_semantically_validated_hint_pages(self):
        source = "https://new.example.test/catalog"
        relevant = (
            "Catalog overview",
            {"source_url": source, "section_heading": "All Offerings", "_distance": 0.2},
        )
        page_rows = [
            ("Alpha manages scheduling.", {
                "source_url": source,
                "section_heading": "Alpha",
                "chunk_number": 0,
            }),
            ("Beta manages reporting.", {
                "source_url": source,
                "section_heading": "Beta",
                "chunk_number": 1,
            }),
        ]
        unrelated_url = "https://unrelated.example.test/page"
        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(
                    engine, "semantic_records",
                    return_value=[("Unrelated content", {"source_url": unrelated_url})],
                ), patch.object(
                    engine, "page_records", return_value=[relevant]
                ), patch.object(
                    engine, "all_page_records", return_value=page_rows
                ):
            result = engine.retrieve(
                "List the offerings",
                intent="list",
                preferred_urls=[source],
                entity="Example Organization",
            )

        self.assertIn("Alpha manages scheduling", result.context)
        self.assertIn("Beta manages reporting", result.context)
        self.assertNotIn("Unrelated content", result.context)
        self.assertEqual(result.sources, [source])

    def test_service_catalog_extracts_ordered_entries_not_category_rows(self):
        source = "https://new.example.test/services"
        def row(index, heading, content):
            return (
                f"{heading}\n{content}",
                {
                    "source_url": source,
                    "page_category": "service",
                    "section_heading": heading,
                    "chunk_number": index,
                },
            )

        page_rows = [
            row(0, "Health services", "A summary for this page."),
            row(1, "Corporate", "01"),
            row(2, "Second Opinions", "Consult an expert before making a decision."),
            row(3, "Consultation", "02"),
            row(4, "Home Diagnostics", "Collect samples at home and receive lab reports."),
            row(5, "6 Services", "All designed for your well-being."),
            row(6, "Fast & Reliable", "Quick appointments and reliable service."),
        ]
        relevant = (
            "Health services",
            {
                "source_url": source,
                "page_category": "service",
                "section_heading": "Health services",
                "_distance": 0.2,
            },
        )
        empty_collection = SimpleNamespace(
            get=lambda **kwargs: {"documents": [], "metadatas": []},
        )
        with patch.object(engine, "get_collection", return_value=empty_collection), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[]), \
                patch.object(engine, "page_records", return_value=[relevant]), \
                patch.object(engine, "all_page_records", return_value=page_rows):
            result = engine.retrieve(
                "list all services",
                intent="list",
                preferred_urls=[source],
            )

        self.assertEqual(
            [entry["name"] for entry in result.catalog_entries],
            ["Second Opinions", "Home Diagnostics"],
        )
        self.assertEqual(result.catalog_expected_count, 6)
        self.assertNotIn("Fast & Reliable", [
            entry["name"] for entry in result.catalog_entries
        ])
        self.assertEqual(result.sources, [source])

    def test_product_catalog_excludes_bundle_heading_and_keeps_page_order(self):
        source = "https://new.example.test/products"
        headings = [
            ("All Products", "Explore all available products."),
            ("Complete Product Bundle", "4 integrated solutions. One platform."),
            ("Alpha", "Automate planning and approval workflows. Learn More View Live"),
            ("Beta", "Manage team schedules and shifts. Learn More View Live"),
            ("Gamma", "Track reports and records in one place. Learn More View Live"),
            ("Delta", "Coordinate requests and daily operations. Learn More View Live"),
            ("Are you ready?", "Join today and manage your operations seamlessly."),
        ]
        page_rows = [
            (
                f"{heading}\n{content}",
                {
                    "source_url": source,
                    "page_category": "products",
                    "section_heading": heading,
                    "chunk_number": index,
                },
            )
            for index, (heading, content) in enumerate(headings)
        ]
        relevant = (
            "Product catalog",
            {
                "source_url": source,
                "page_category": "products",
                "section_heading": "All Products",
                "_distance": 0.2,
            },
        )
        empty_collection = SimpleNamespace(
            get=lambda **kwargs: {"documents": [], "metadatas": []},
        )
        with patch.object(engine, "get_collection", return_value=empty_collection), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[]), \
                patch.object(engine, "page_records", return_value=[relevant]), \
                patch.object(engine, "all_page_records", return_value=page_rows):
            result = engine.retrieve(
                "list all products",
                intent="list",
                preferred_urls=[source],
            )

        self.assertEqual(
            [entry["name"] for entry in result.catalog_entries],
            ["Alpha", "Beta", "Gamma", "Delta"],
        )
        self.assertNotIn(
            "Are you ready?",
            [entry["name"] for entry in result.catalog_entries],
        )
        self.assertEqual(result.catalog_expected_count, 4)
        self.assertEqual(result.sources, [source])

    def test_product_catalog_does_not_promote_unlinked_feature_cards(self):
        source = "https://new.example.test/products"
        records = [
            (
                "AI-driven insights\nTurn raw data into actionable intelligence.",
                {
                    "source_url": source,
                    "section_heading": "AI-driven insights",
                    "content_type": "card",
                    "chunk_number": 0,
                },
            ),
            (
                "Alpha\nAutomate planning and approval workflows.",
                {
                    "source_url": source,
                    "section_heading": "Alpha",
                    "content_type": "product",
                    "chunk_number": 1,
                },
            ),
            (
                "Beta\nManage team schedules and rotating shifts. Learn More View Live",
                {
                    "source_url": source,
                    "section_heading": "Beta",
                    "chunk_number": 2,
                },
            ),
        ]

        entries = engine._catalog_entries(records, "product")

        self.assertEqual([entry["name"] for entry in entries], ["Alpha", "Beta"])

    def test_product_map_resolves_verified_cross_domain_detail_link(self):
        overview_url = "https://www.timelyhealth.in/products"
        detail_url = "https://iryax.com/medical-camps"
        records = [
            (
                "product-card",
                "Medical Camps\nCoordinate community screening and volunteer "
                "logistics for outreach teams. Learn More",
                {
                    "source_url": overview_url,
                    "page_title": "Timely Health",
                    "page_category": "products",
                    "page_path": "/products",
                    "section_heading": "Medical Camps",
                    "content_type": "card",
                    "chunk_number": 2,
                    "linked_pages": json.dumps([{
                        "label": "Medical Camps",
                        "url": detail_url,
                    }]),
                },
            ),
            (
                "detail-card",
                "Create camps, coordinate volunteers, register patients, "
                "and track health metrics in one place.",
                {
                    "source_url": detail_url,
                    "page_title": "Iryax Global",
                    "page_category": "camp",
                    "page_path": "/medical-camps",
                    "section_heading": "Camp Management",
                    "chunk_number": 0,
                },
            ),
        ]
        collection = SimpleNamespace(
            get=lambda **_kwargs: {
                "ids": [record[0] for record in records],
                "documents": [record[1] for record in records],
                "metadatas": [record[2] for record in records],
            }
        )
        with patch.object(engine, "get_collection", return_value=collection):
            mapping = engine._indexed_product_map()
            match = engine.resolve_catalog_entity(
                "What are Medical Camps?",
                engine.ChatSession(),
            )

        self.assertEqual(len(mapping), 1)
        self.assertEqual(mapping[0]["product_name"], "Medical Camps")
        self.assertEqual(mapping[0]["overview_url"], overview_url)
        self.assertEqual(mapping[0]["dedicated_url"], detail_url)
        self.assertTrue(mapping[0]["link_verified"])
        self.assertIn("product-card", mapping[0]["indexed_document_ids"])
        self.assertIn("detail-card", mapping[0]["indexed_document_ids"])
        self.assertEqual(match["entry"]["source_url"], detail_url)
        self.assertEqual(
            match["entry"]["retrieval_source_urls"],
            [detail_url, overview_url],
        )
        self.assertEqual(match["entry"]["organization"], "Iryax Global")

    def test_product_map_resolves_all_catalog_items_and_name_variants(self):
        overview_url = "https://www.timelyhealth.in/products"
        products = [
            ("Shift Schedules", "https://iryax.com/shifts"),
            ("Care Programs", "https://iryax.com/care"),
        ]
        ids = []
        documents = []
        metadatas = []
        for index, (name, detail_url) in enumerate(products):
            ids.extend([f"catalog-{index}", f"detail-{index}"])
            documents.extend([
                f"{name}\nManage configurable teams and daily operations. Learn More",
                f"{name} tools support scheduling, coordination, and reporting.",
            ])
            metadatas.extend([
                {
                    "source_url": overview_url,
                    "page_title": "Timely Health",
                    "page_category": "products",
                    "page_path": "/products",
                    "section_heading": name,
                    "content_type": "card",
                    "chunk_number": index,
                    "linked_pages": json.dumps([{
                        "label": name,
                        "url": detail_url,
                    }]),
                },
                {
                    "source_url": detail_url,
                    "page_title": "Iryax Global",
                    "page_category": "product detail",
                    "page_path": "/" + detail_url.rsplit("/", 1)[-1],
                    "section_heading": name,
                    "chunk_number": 0,
                },
            ])
        collection = SimpleNamespace(
            get=lambda **_kwargs: {
                "ids": ids,
                "documents": documents,
                "metadatas": metadatas,
            }
        )
        questions = (
            "What is {name}?",
            "Explain {name}.",
            "What are the features of {name}?",
            "How does {name} work?",
            "Tell me more about {name}.",
        )
        with patch.object(engine, "get_collection", return_value=collection):
            mapping = engine._indexed_product_map()
            self.assertEqual(len(mapping), len(products))
            for name, detail_url in products:
                variants = [name]
                if name.endswith("s"):
                    variants.append(name[:-1])
                for variant in variants:
                    for template in questions:
                        match = engine.resolve_catalog_entity(
                            template.format(name=variant),
                            engine.ChatSession(),
                        )
                        self.assertEqual(
                            match["entry"]["product_name"],
                            name,
                        )
                        self.assertEqual(
                            match["entry"]["source_url"],
                            detail_url,
                        )

    def test_semantic_product_page_match_requires_clear_relevance_margin(self):
        mapping = {
            "overview_url": "https://timely.test/products",
        }
        records = [
            (
                "Workspace details",
                {
                    "source_url": "https://iryax.com/workspace",
                    "page_category": "workspace",
                    "_distance": 0.3025,
                },
            ),
            (
                "Task management",
                {
                    "source_url": "https://iryax.com/task-management",
                    "page_category": "task management",
                    "_distance": 0.3278,
                },
            ),
        ]

        self.assertEqual(
            engine._semantic_product_detail_urls(mapping, records),
            ["https://iryax.com/workspace"],
        )
        ambiguous_records = [
            (document, dict(metadata, _distance=0.3025 + index * 0.005))
            for index, (document, metadata) in enumerate(records)
        ]
        self.assertEqual(
            engine._semantic_product_detail_urls(mapping, ambiguous_records),
            [],
        )

    def test_product_detail_discovery_retries_with_product_centered_query(self):
        overview = "https://timely.test/products"
        detail = "https://iryax.com/workspace"
        initial_records = [
            (
                "Coworking Space\nManage your physical footprint.",
                {
                    "source_url": overview,
                    "content_type": "card",
                    "_distance": 0.18,
                },
            )
        ]
        focused_records = [
            (
                "Workspace booking and facilities management.",
                {
                    "source_url": detail,
                    "page_category": "workspace",
                    "_distance": 0.35,
                },
            ),
            (
                "Task management and team scheduling.",
                {
                    "source_url": "https://iryax.com/task-management",
                    "page_category": "task management",
                    "_distance": 0.38,
                },
            ),
        ]
        mapping = {
            "product_name": "Coworking Space",
            "overview_url": overview,
        }

        with patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(
                    engine,
                    "semantic_records",
                    return_value=focused_records,
                ):
            urls, records = engine._semantic_product_detail_sources(
                object(),
                mapping,
                initial_records,
            )

        self.assertEqual(urls, [detail])
        self.assertEqual(records, focused_records)

    def test_entity_filter_keeps_verified_related_product_page_evidence(self):
        source = "https://iryax.com/workspace"
        records = [
            (
                "Seamless desk and cabin resource management.",
                {
                    "source_url": source,
                    "section_heading": "Workspace Management",
                    "_product_source_match": True,
                },
            ),
            (
                "Coworking Space optimizes your physical footprint.",
                {
                    "source_url": "https://www.timelyhealth.in/products",
                    "section_heading": "Coworking Space",
                },
            ),
        ]

        filtered = engine._filter_entity_scoped_records(
            "Coworking Space",
            records,
        )

        self.assertIn(records[0], filtered)
        self.assertIn(records[1], filtered)

    def test_catalog_descriptions_drop_promotional_fragments(self):
        description = engine._catalog_description(
            "Payroll\nEverything, Integrated. Convert approved timesheets "
            "into payroll instantly. Automated calculations make payday a breeze.",
            "Payroll",
        )

        self.assertEqual(
            description,
            "Convert approved timesheets into payroll instantly. Automated calculations",
        )

    def test_catalog_ownership_preserves_publishers_and_matches_detail_owner(self):
        catalog_entries = [
            {
                "name": "Recruitment",
                "summary": "Build a recruitment ecosystem for enterprise teams.",
                "source_url": "https://www.timelyhealth.in/products",
                "document": "Recruitment\nBuild a recruitment ecosystem for enterprise teams.",
                "organization": "Timely Health",
                "entity_type": "product",
            },
            {
                "name": "Recruitment",
                "summary": "Build hiring workflows and applicant pipelines.",
                "source_url": "https://iryax.com/products",
                "document": "Recruitment\nBuild hiring workflows and applicant pipelines.",
                "organization": "Iryax Global",
                "entity_type": "product",
            },
        ]
        detail_records = [
            (
                "Recruitment manages job postings and applicant profiles.",
                {
                    "source_url": "https://iryax.com/recruitment",
                    "page_title": "Iryax Global",
                    "section_heading": "Recruitment",
                    "section_hierarchy": "Recruitment",
                    "content_type": "card",
                    "chunk_number": 1,
                },
            )
        ]

        entries = engine._reconcile_catalog_detail_entries(
            catalog_entries,
            {
                "recruitment": engine._indexed_detail_entries(
                    "Recruitment",
                    records=detail_records,
                )
            },
        )

        self.assertEqual(len(entries), 2)
        by_organization = {
            entry["organization"]: entry for entry in entries
        }
        timely_entry = by_organization["Timely Health"]
        iryax_entry = by_organization["Iryax Global"]
        self.assertFalse(timely_entry.get("detail_verified", False))
        self.assertNotIn("detail_source_urls", timely_entry)
        self.assertTrue(iryax_entry["detail_verified"])
        self.assertEqual(
            iryax_entry["source_url"],
            "https://iryax.com/products",
        )
        self.assertEqual(
            iryax_entry["detail_source_urls"],
            ["https://iryax.com/recruitment"],
        )

    def test_detail_retrieval_scopes_mixed_pages_but_keeps_dedicated_page_chunks(self):
        records = [
            (
                "One-Click Payroll\nConvert approved timesheets into payroll.",
                {
                    "source_url": "https://iryax.com/attendance",
                    "page_category": "attendance",
                    "page_path": "/attendance",
                    "section_heading": "One-Click Payroll",
                },
            ),
            (
                "Time & Compensation\nAttendance & Payroll. Track hours, "
                "manage leaves, and automate payroll seamlessly.",
                {
                    "source_url": "https://iryax.com/attendance",
                    "page_category": "attendance",
                    "page_path": "/attendance",
                    "section_heading": "Time & Compensation",
                },
            ),
            (
                "Smart Leave Management\nRequest and track time off.",
                {
                    "source_url": "https://iryax.com/attendance",
                    "page_category": "attendance",
                    "page_path": "/attendance",
                    "section_heading": "Smart Leave Management",
                },
            ),
            (
                "Automatically organize applicants.",
                {
                    "source_url": "https://iryax.com/recruitment",
                    "page_category": "recruitment",
                    "page_path": "/recruitment",
                    "section_heading": "Feature 1",
                },
            ),
        ]

        payroll_records = engine._filter_entity_scoped_records(
            "Payroll", records[:3]
        )
        recruitment_records = engine._filter_entity_scoped_records(
            "Recruitment", records[3:]
        )

        self.assertEqual(len(payroll_records), 2)
        self.assertIn("One-Click Payroll", payroll_records[0][0])
        self.assertIn("automate payroll seamlessly", payroll_records[1][0])
        self.assertNotIn("Track hours", payroll_records[1][0])
        self.assertNotIn("manage leaves", payroll_records[1][0])
        self.assertEqual(recruitment_records, records[3:])

    def test_broad_service_paraphrase_routes_only_to_indexed_service_pages(self):
        service_url = "https://timely.test/services"
        product_url = "https://timely.test/products"
        metadata = [
            {"source_url": service_url, "page_category": "service", "page_path": "/services"},
            {"source_url": product_url, "page_category": "products", "page_path": "/products"},
        ]
        plan = {
            "standalone_question": "What services do you provide?",
            "intent": "general",
            "active_entity": "",
            "operation": "overview",
            "organization": "",
            "explicit_topic_change": False,
            "referenced_entities": [],
            "source_urls": [product_url, service_url],
        }
        collection = SimpleNamespace(
            get=lambda **kwargs: {"metadatas": metadata}
        )
        with patch.object(engine, "understand_question", return_value=plan), \
                patch.object(engine, "get_collection", return_value=collection):
            _question, _keys, intent, _entity, _org, urls = (
                engine.prepare_chat_turn("What services do you provide?")
            )

        self.assertEqual(intent, "list")
        self.assertEqual(urls, [service_url])

    def test_ordinal_retrieval_stays_with_cited_entity_source(self):
        source = "https://www.timelyhealth.in/products"
        other_source = "https://iryax.com/recruitment"
        local_record = (
            "Recruitment builds hiring teams.",
            {"source_url": source, "section_heading": "Recruitment", "_distance": 0.2},
        )
        other_record = (
            "Recruitment manages applicant workflows.",
            {"source_url": other_source, "section_heading": "Recruitment", "_distance": 0.1},
        )
        collection = SimpleNamespace(
            get=lambda **kwargs: {
                "documents": [local_record[0]],
                "metadatas": [local_record[1]],
            }
        )
        with patch.object(engine, "get_collection", return_value=collection), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(
                    engine,
                    "_exact_entity_records",
                    return_value=(
                        [local_record, other_record],
                        [source, other_source],
                    ),
                ), \
                patch.object(
                    engine, "semantic_records", return_value=[other_record]
                ), patch.object(
                    engine, "page_records", return_value=[local_record]
                ):
            result = engine.retrieve(
                "Explain Recruitment",
                intent="detail",
                preferred_urls=[source],
                entity="Recruitment",
                source_lock=True,
            )

        self.assertIn(source, result.sources)
        self.assertNotIn(other_source, result.context)

    def test_detail_retrieval_expands_entity_pages_and_prefers_feature_evidence(self):
        catalog_url = "https://www.timelyhealth.in/products"
        detail_url = "https://iryax.com/recruitment"
        catalog = (
            "Recruitment\nBuild your dream team with a precision-engineered recruitment ecosystem.",
            {
                "source_url": catalog_url,
                "section_heading": "Recruitment",
                "page_category": "products",
                "page_title": "Timely Health",
                "chunk_number": 2,
                "_distance": 0.24,
            },
        )
        overview = (
            "Applicant Tracking System\nRecruitment. Reimagined. Source and hire the best talents with an agile, AI-powered pipeline.",
            {
                "source_url": detail_url,
                "section_heading": "Applicant Tracking System",
                "page_category": "recruitment",
                "page_path": "/recruitment",
                "page_title": "Iyrax Global",
                "chunk_number": 0,
                "_distance": 0.28,
            },
        )
        feature = (
            "Feature 1\nAutomatic data importing means less typing. Applicant information and resumes are attached to a candidate card instantly.",
            {
                "source_url": detail_url,
                "section_heading": "Feature 1",
                "page_category": "recruitment",
                "page_path": "/recruitment",
                "page_title": "Iyrax Global",
                "chunk_number": 11,
                "_distance": 0.31,
            },
        )

        def page_records(_collection, url, _embedding, limit):
            return [catalog] if url == catalog_url else [overview, feature]

        def all_page_records(_collection, url):
            return [catalog] if url == catalog_url else [overview, feature]

        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[]), \
                patch.object(
                    engine,
                    "_exact_entity_records",
                    return_value=([catalog, overview], [catalog_url, detail_url]),
                ), \
                patch.object(engine, "page_records", side_effect=page_records), \
                patch.object(
                    engine,
                    "all_page_records",
                    side_effect=all_page_records,
                ):
            result = engine.retrieve(
                "What are Recruitment's features?",
                intent="detail",
                entity="Recruitment",
                operation="features",
                organization="Timely Health",
            )

        self.assertEqual(result.sources, [detail_url])
        self.assertIn("Automatic data importing", result.context)
        self.assertNotIn(catalog_url, result.context)
        self.assertEqual(result.organization, "Iryax Global")

    def test_definition_retrieval_expands_dedicated_page_beyond_semantic_top_k(self):
        source = "https://iryax.com/recruitment"
        tagline = (
            "Recruitment. Reimagined.\n"
            "Source and hire the best talents with an agile, AI-powered pipeline.",
            {
                "source_url": source,
                "section_heading": "Recruitment. Reimagined.",
                "page_category": "recruitment",
                "page_path": "/recruitment",
                "page_title": "Iryax Global",
                "chunk_number": 0,
                "_distance": 0.26,
            },
        )
        definition = (
            "Everything, Integrated.\n"
            "Manage job listings, parsed applicant profiles, calendar invite "
            "timeslots, feedback scorecards, and clinical assessment evaluations "
            "in one unified screen.",
            {
                "source_url": source,
                "section_heading": "Everything, Integrated.",
                "page_category": "recruitment",
                "page_path": "/recruitment",
                "page_title": "Iryax Global",
                "chunk_number": 16,
            },
        )
        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[tagline]), \
                patch.object(
                    engine,
                    "_exact_entity_records",
                    return_value=([tagline], [source]),
                ), \
                patch.object(engine, "page_records", return_value=[tagline]), \
                patch.object(
                    engine,
                    "all_page_records",
                    return_value=[tagline, definition],
                ):
            result = engine.retrieve(
                "What is Recruitment?",
                intent="detail",
                preferred_urls=[source],
                entity="Recruitment",
                operation="explanation",
                organization="Iryax Global",
                original_question="What is Recruitment?",
            )

        self.assertIn("Manage job listings", result.context)
        self.assertEqual(result.sources, [source])
        self.assertNotIn("Source and hire the best talents", result.context)

    def test_explicit_organization_filters_entity_detail_pages(self):
        catalog_url = "https://www.timelyhealth.in/products"
        detail_url = "https://iryax.com/recruitment"
        catalog = (
            "Recruitment\nBuild your dream team with a precision-engineered recruitment ecosystem.",
            {
                "source_url": catalog_url,
                "section_heading": "Recruitment",
                "page_category": "products",
                "page_title": "Timely Health",
                "chunk_number": 2,
                "_distance": 0.24,
            },
        )
        detail = (
            "Applicant Tracking System\nRecruitment. Reimagined. Source and hire the best talents.",
            {
                "source_url": detail_url,
                "section_heading": "Applicant Tracking System",
                "page_category": "recruitment",
                "page_path": "/recruitment",
                "page_title": "Iyrax Global",
                "chunk_number": 0,
                "_distance": 0.28,
            },
        )

        def page_records(_collection, url, _embedding, limit):
            return [catalog] if url == catalog_url else [detail]

        def all_page_records(_collection, url):
            return [catalog] if url == catalog_url else [detail]

        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[detail]), \
                patch.object(
                    engine,
                    "_exact_entity_records",
                    return_value=([catalog, detail], [catalog_url, detail_url]),
                ), \
                patch.object(engine, "page_records", side_effect=page_records), \
                patch.object(
                    engine,
                    "all_page_records",
                    side_effect=all_page_records,
                ):
            result = engine.retrieve(
                "Explain Recruitment for Timely Health",
                intent="detail",
                entity="Recruitment",
                operation="explanation",
                organization="Timely Health",
                original_question="Explain Recruitment for Timely Health",
            )

        self.assertEqual(result.sources, [catalog_url])
        self.assertIn("precision-engineered recruitment ecosystem", result.context)
        self.assertNotIn(detail_url, result.context)

    def test_claim_verifier_cites_only_supported_claim_sources(self):
        source = "https://new.example.test/features"
        answer = "The platform supports configurable workflows."
        verified, sources = widget_chat._verify_claims(
            answer,
            f"URL: {source}\nCONTENT:\nThe platform supports configurable workflows.",
            [source],
        )

        self.assertEqual(verified, answer)
        self.assertNotIn("Source]", verified)
        self.assertNotIn("invented.test", verified)
        self.assertEqual(sources, [source])

    def test_payroll_claim_cites_the_attendance_page_that_supports_it(self):
        attendance = "https://iryax.com/attendance"
        about = "https://www.timelyhealth.in/about"
        context = (
            f"PAGE: Iryax Global\nURL: {attendance}\nCONTENT:\n"
            "SECTION: One-Click Payroll\n"
            "Convert approved timesheets into payroll instantly.\n\n"
            f"PAGE: Timely Health\nURL: {about}\nCONTENT:\n"
            "SECTION: Our Story\n"
            "Timely Health connects people with trusted healthcare providers."
        )
        answer = "Payroll converts approved timesheets into payroll instantly."

        verified, sources = widget_chat._verify_claims(
            answer,
            context,
            [attendance, about],
            entity="Payroll",
        )

        self.assertEqual(verified, answer)
        self.assertEqual(sources, [attendance])

    def test_claim_verifier_orders_citations_by_retrieval_relevance(self):
        about = "https://www.timelyhealth.in/about"
        privacy = "https://www.timelyhealth.in/privacy-policy"
        context = (
            f"PAGE: Timely Health\nURL: {about}\nCONTENT:\n"
            "SECTION: Our Story\n"
            "Timely Health connects individuals and communities with "
            "healthcare services and verified providers.\n\n"
            f"PAGE: Timely Health\nURL: {privacy}\nCONTENT:\n"
            "SECTION: About Timely Health\n"
            "Timely Health operates a connected healthcare technology "
            "platform designed to make healthcare more accessible, local, "
            "preventive, and convenient. The platform connects individuals "
            "and communities with healthcare services and verified providers."
        )
        answer = (
            "Timely Health operates a connected healthcare technology platform. "
            "Timely Health connects individuals and communities with healthcare "
            "services and verified providers."
        )

        verified, sources = widget_chat._verify_claims(
            answer,
            context,
            [about, privacy],
            entity="Timely Health",
        )

        self.assertEqual(verified, answer.replace(". Timely", ".\nTimely"))
        self.assertEqual(sources, [about, privacy])

    def test_claim_verifier_prefers_about_page_over_policy_for_overview_claims(self):
        about = "https://www.timelyhealth.in/about"
        privacy = "https://www.timelyhealth.in/privacy-policy"
        statement = (
            "Timely Health connects individuals and communities with "
            "healthcare services and verified providers."
        )
        context = (
            f"PAGE: Timely Health\nURL: {privacy}\nCONTENT:\n"
            f"SECTION: About Timely Health\n{statement}\n\n"
            f"PAGE: Timely Health\nURL: {about}\nCONTENT:\n"
            f"SECTION: Our Story\n{statement}"
        )

        verified, sources = widget_chat._verify_claims(
            statement,
            context,
            [privacy, about],
            entity="Timely Health",
        )

        self.assertEqual(verified, statement)
        self.assertEqual(sources[0], about)

    def test_verified_entity_definition_conjugates_action_heading(self):
        source = "https://iryax.com/attendance"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Payroll\n"
            "Convert approved timesheets into payroll instantly."
        )

        answer, sources = widget_chat._verified_entity_definition(
            context,
            [source],
            "Payroll",
            "Iryax Global",
        )

        self.assertEqual(
            answer,
            "Payroll converts approved timesheets into payroll instantly.",
        )
        self.assertEqual(sources, [source])

    def test_verified_definition_prefers_primary_product_page_to_incidental_mention(self):
        detail = "https://iryax.com/attendance"
        unrelated = "https://iryax.com/recruitment"
        context = (
            f"PAGE: Iryax Global\nURL: {detail}\nCONTENT:\n"
            "SECTION: One-Click Payroll\n"
            "Convert approved timesheets into payroll instantly.\n\n"
            f"PAGE: Iryax Global\nURL: {unrelated}\nCONTENT:\n"
            "SECTION: You're hired! Now what?\n"
            "Set up payroll instantly because everything is connected."
        )

        answer, sources = widget_chat._verified_entity_definition(
            context,
            [detail, unrelated],
            "Payroll",
            "Iryax Global",
        )

        self.assertIn("converts approved timesheets", answer)
        self.assertEqual(sources, [detail])

    def test_claim_verifier_preserves_markdown_sections_and_supported_bullets(self):
        source = "https://new.example.test/products"
        context = (
            f"PAGE: Example\nURL: {source}\nCONTENT:\n"
            "Recruitment\nBuild your dream team with a precision-engineered "
            "recruitment ecosystem.\n"
            "Payroll\nSeamlessly manage payroll, compliance, and employee operations."
        )
        answer = (
            "**Recruitment:**\n"
            "- Build your dream team with a precision-engineered recruitment ecosystem.\n"
            "**Payroll:**\n"
            "- Seamlessly manage payroll, compliance, and employee operations."
        )
        verified, sources = widget_chat._verify_claims(
            answer,
            context,
            [source],
            entity="Recruitment and Payroll",
        )

        self.assertEqual(verified, answer)
        self.assertEqual(sources, [source])

    def test_comparison_prefers_a_page_with_all_requested_indexed_entities(self):
        shared = "https://example.test/products"
        alpha_page = "https://alpha.test/alpha"
        beta_page = "https://beta.test/beta"
        with patch.object(
            engine,
            "indexed_offerings",
            return_value=[
                ("alpha", "Alpha", "products", shared),
                ("beta", "Beta", "products", shared),
                ("alpha", "Alpha", "alpha", alpha_page),
                ("beta", "Beta", "beta", beta_page),
            ],
        ):
            urls = engine._cooccurring_entity_urls(
                "Compare Alpha and Beta", "Alpha and Beta"
            )

        self.assertEqual(urls, [shared])

    def test_claim_verifier_ignores_unrelated_page_negation(self):
        source = "https://www.timelyhealth.in/about"
        context = (
            f"PAGE: About Timely Health\nURL: {source}\nCONTENT:\n"
            "Timely Health bridges traditional healthcare and digital "
            "convenience. We do not sell your health information."
        )
        answer = (
            "Timely Health bridges traditional healthcare and digital "
            "convenience."
        )
        verified, sources = widget_chat._verify_claims(
            answer,
            context,
            [source],
            entity="Timely Health",
        )

        self.assertEqual(verified, answer)
        self.assertEqual(sources, [source])

    def test_claim_verifier_rejects_wrong_entity_and_negation(self):
        source = "https://new.example.test/features"
        context = f"URL: {source}\nCONTENT:\nPayroll manages employee salaries."
        verified, sources = widget_chat._verify_claims(
            "Recruitment manages employee salaries.",
            context,
            [source],
            entity="Recruitment",
        )
        self.assertEqual(verified, "")
        self.assertEqual(sources, [])

        verified, sources = widget_chat._verify_claims(
            "Payroll does not manage employee salaries.",
            context,
            [source],
            entity="Payroll",
        )
        self.assertEqual(verified, "")
        self.assertEqual(sources, [])

    def test_claim_verifier_accepts_grounded_paraphrases_but_rejects_added_facts(self):
        source = "https://iryax.com/recruitment"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Applicant Tracking System\n"
            "Source and hire talent with an agile, AI-powered pipeline. "
            "Manage job postings, applicant profiles, interview timeslots, "
            "and feedback scorecards in one unified platform."
        )
        paraphrase = (
            "Recruitment is an agile applicant-tracking platform for "
            "sourcing and hiring."
        )
        verified, sources = widget_chat._verify_claims(
            paraphrase, context, [source], entity="Recruitment"
        )
        self.assertEqual(verified, paraphrase)
        self.assertEqual(sources, [source])

        natural_definition = (
            "Iryax Global is a recruitment platform that offers recruitment "
            "services, aiming to simplify the hiring process for businesses."
        )
        verified, sources = widget_chat._verify_claims(
            natural_definition, context, [source], entity="Recruitment"
        )
        self.assertEqual(verified, natural_definition)
        self.assertEqual(sources, [source])

        unsupported = (
            "Recruitment cures hiring delays by automatically selecting "
            "the best candidates."
        )
        verified, sources = widget_chat._verify_claims(
            unsupported, context, [source], entity="Recruitment"
        )
        self.assertEqual(verified, "")
        self.assertEqual(sources, [])

    def test_claim_verifier_keeps_sections_separate_and_drops_list_intros(self):
        source = "https://new.example.test/features"
        context = (
            f"PAGE: Recruitment\nURL: {source}\nCONTENT:\n"
            "SECTION: Applicant Tracking\n"
            "The platform stores applicant profiles and resumes.\n"
            "SECTION: Interview Scheduling\n"
            "Candidates choose interview slots and calendar integration "
            "prevents double bookings."
        )
        answer = (
            "Recruitment supports applicant tracking. "
            "It offers a range of capabilities, including:\n"
            "- The platform stores applicant profiles and resumes.\n"
            "- Applicant profiles are automatically scheduled for interviews."
        )
        verified, sources = widget_chat._verify_claims(
            answer, context, [source], entity="Recruitment"
        )

        self.assertEqual(
            verified,
            "Recruitment supports applicant tracking.\n"
            "- The platform stores applicant profiles and resumes.",
        )
        self.assertEqual(sources, [source])

    def test_claim_verifier_links_entity_heading_to_its_feature_sections(self):
        source = "https://iryax.com/recruitment"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Applicant Tracking System\nRecruitment.\n"
            "SECTION: Feature 3\n"
            "Smart applicant pipelines automatically capture and organize "
            "incoming applications. Set up custom stages with automated "
            "actions to send emails, screen candidates, and move applicants "
            "through the pipeline without manual effort."
        )
        answer = (
            "The Applicant Tracking System automatically organizes "
            "applications into custom hiring stages and can screen candidates."
        )

        verified, sources = widget_chat._verify_claims(
            answer,
            context,
            [source],
            entity="Applicant Tracking System",
            organization="Iyrax Global",
        )

        self.assertEqual(verified, answer)
        self.assertEqual(sources, [source])

    def test_claim_verifier_accepts_paraphrased_applicant_pipeline_steps(self):
        source = "https://iryax.com/recruitment"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Applicant Tracking System\nRecruitment.\n"
            "SECTION: Feature 3\n"
            "Smart applicant pipelines automatically capture and organize "
            "incoming applications. Set up custom stages with automated "
            "actions to send emails, screen candidates, and move applicants "
            "through the pipeline without manual effort."
        )
        answer = (
            "The Applicant Tracking System organizes applications and lets "
            "teams configure stages for review. It can automate email "
            "notifications, candidate screening, and stage progression."
        )

        verified, sources = widget_chat._verify_claims(
            answer,
            context,
            [source],
            entity="Applicant Tracking System",
            organization="Iyrax Global",
        )

        self.assertEqual(verified, answer.replace(". It", ".\nIt"))
        self.assertEqual(sources, [source])

        rewritten = (
            "An Applicant Tracking System (ATS) streamlines the hiring process "
            "by automating tasks, such as setting up custom stages and sending "
            "notifications, allowing for more efficient candidate management "
            "and reduced manual effort."
        )
        verified, sources = widget_chat._verify_claims(
            rewritten,
            context,
            [source],
            entity="Applicant Tracking System",
            organization="Iyrax Global",
        )
        self.assertEqual(verified, rewritten)
        self.assertEqual(sources, [source])

    def test_answer_prompt_matches_intent_and_quality_checks_fragments(self):
        definition = widget_chat._answer_prompt(
            "What is Recruitment?", [], "SECTION: Recruitment\nHiring evidence."
        )
        feature = widget_chat._answer_prompt(
            "What are Recruitment features?", [], "SECTION: Recruitment\nHiring evidence."
        )
        self.assertIn("not as a generic", definition)
        self.assertIn("explain what the evidence says it does", feature)
        self.assertIn("Do not add a list-introduction line", definition)
        self.assertIn("Do not copy long phrases", definition)
        self.assertNotIn("using the website wording", definition.lower())

        source = "https://iryax.com/recruitment"
        context = f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\nRecruitment supports hiring workflows."
        issues = widget_chat._answer_quality_issues(
            "What is Recruitment?",
            "Recruitment\nApplicant Tracking System\nReimagined.",
            [source],
            context,
            entity="Recruitment",
        )
        self.assertTrue(any("only headings" in issue for issue in issues))

    def test_quality_checks_reject_long_source_copy_but_allow_paraphrase(self):
        source = "https://iryax.com/recruitment"
        context = (
            f"PAGE: Recruitment\nURL: {source}\nCONTENT:\n"
            "SECTION: Hiring\n"
            "Manage job listings, parsed applicant profiles, calendar invite "
            "timeslots, feedback scorecards, and clinical assessment "
            "evaluations in one unified screen."
        )
        copied = (
            "Recruitment supports hiring. Manage job listings, parsed applicant "
            "profiles, calendar invite timeslots, feedback scorecards, and "
            "clinical assessment evaluations in one unified screen."
        )
        paraphrased = (
            "Recruitment supports hiring. The system keeps job and applicant "
            "records together with assessment results."
        )

        copied_issues = widget_chat._answer_quality_issues(
            "What is Recruitment?",
            copied,
            [source],
            context,
            entity="Recruitment",
        )
        paraphrased_issues = widget_chat._answer_quality_issues(
            "What is Recruitment?",
            paraphrased,
            [source],
            context,
            entity="Recruitment",
        )

        self.assertTrue(any("copies a long phrase" in issue for issue in copied_issues))
        self.assertFalse(any("copies a long phrase" in issue for issue in paraphrased_issues))

    def test_copied_claims_are_removed_without_losing_grounded_explanation(self):
        context = (
            "PAGE: Recruitment\nURL: https://iryax.com/recruitment\nCONTENT:\n"
            "Manage job listings, parsed applicant profiles, calendar invite "
            "timeslots, feedback scorecards, and clinical assessment "
            "evaluations in one unified screen."
        )
        answer = (
            "Recruitment is a platform for managing hiring.\n"
            "- Manage job listings, parsed applicant profiles, calendar invite "
            "timeslots, feedback scorecards, and clinical assessment evaluations "
            "in one unified screen.\n"
            "- It keeps candidate records and evaluation results together."
        )

        cleaned = widget_chat._remove_copied_claims(answer, context)

        self.assertIn("Recruitment is a platform", cleaned)
        self.assertIn("keeps candidate records and evaluation results together", cleaned)
        self.assertNotIn("clinical assessment evaluations in one unified screen", cleaned)

    def test_quality_checks_require_explanations_and_all_comparison_entities(self):
        source = "https://new.example.test/products"
        context = f"PAGE: Example\nURL: {source}\nCONTENT:\nRecruitment supports hiring workflows. Payroll manages employee salaries."
        feature_issues = widget_chat._answer_quality_issues(
            "What are Recruitment features?",
            "- Applicant tracking\n- Interview scheduling",
            [source],
            context,
            entity="Recruitment",
        )
        self.assertTrue(any("supporting explanation" in issue for issue in feature_issues))

        comparison_issues = widget_chat._answer_quality_issues(
            "Compare Recruitment and Payroll",
            "Recruitment supports hiring workflows.",
            [source],
            context,
            entity="Recruitment and Payroll",
            comparison_entities=["Recruitment", "Payroll"],
        )
        self.assertTrue(any("every requested entity" in issue for issue in comparison_issues))

    def test_quality_checks_subject_lead_for_contextual_followups(self):
        source = "https://iryax.com/attendance"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "Payroll converts approved timesheets into payroll instantly."
        )
        issues = widget_chat._answer_quality_issues(
            "Briefly explain Payroll.",
            "It provides automated calculations, deductions, and reporting "
            "for the payroll process.",
            [source],
            context,
            entity="Payroll",
        )

        self.assertIn(
            "The first sentence does not identify the requested subject.",
            issues,
        )

    def test_quality_checks_accept_contextual_lead_before_requested_entity(self):
        source = "https://iryax.com/attendance"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "Payroll provides payroll management and reporting."
        )
        issues = widget_chat._answer_quality_issues(
            "What is Payroll?",
            "On Iryax.com, Payroll is a tool for payroll management and reporting.",
            [source],
            context,
            entity="Payroll",
        )

        self.assertFalse(any("first sentence" in issue for issue in issues))

    def test_quality_checks_near_duplicate_explanations(self):
        source = "https://www.timelyhealth.in/about"
        context = (
            f"PAGE: Timely Health\nURL: {source}\nCONTENT:\n"
            "Timely Health focuses on community-centered, prevention-focused "
            "healthcare for urban families."
        )
        issues = widget_chat._answer_quality_issues(
            "What is Timely Health?",
            "Timely Health focuses on community-centered, prevention-focused "
            "healthcare for urban families.\n"
            "It offers community-centered and prevention-focused care.",
            [source],
            context,
            entity="Timely Health",
        )

        self.assertIn("The response repeats a supported idea.", issues)

    def test_quality_check_rejects_a_subject_followed_by_an_action_fragment(self):
        source = "https://iryax.com/recruitment"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "Recruitment automatically captures and organizes applications "
            "with customizable stages and actions."
        )
        issues = widget_chat._answer_quality_issues(
            "What is Recruitment?",
            "Recruitment: - Automatically capturing and organizing "
            "applications with customizable stages and actions to streamline hiring.",
            [source],
            context,
            entity="Recruitment",
        )

        self.assertIn(
            "The first sentence does not directly define the requested subject.",
            issues,
        )

    def test_invalid_definition_fragment_falls_back_to_a_supported_sentence(self):
        source = "https://iryax.com/recruitment"
        session = engine.ChatSession()
        retrieval = engine.Retrieval(
            context=(
                f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
                "SECTION: Modular Recruitment Command\n"
                "Manage job listings, parsed applicant profiles, calendar "
                "invite timeslots, feedback scorecards, and clinical "
                "assessment evaluations in one unified screen.\n"
                "SECTION: Feature 3\n"
                "Automatically capture and organize all incoming applications "
                "while posting jobs."
            ),
            sources=[source],
            mode="CHROMA SEMANTIC + RERANK",
            organization="Iryax Global",
        )
        fragment = (
            "Recruitment: - Automatically capturing and organizing "
            "applications with customizable stages and actions to streamline hiring."
        )
        with patch.object(
            widget_chat,
            "prepare_chat_turn",
            return_value=(
                "What is Recruitment?",
                [],
                "detail",
                "Recruitment",
                "Iryax Global",
                [],
            ),
        ), patch.object(
            widget_chat, "_retrieve", return_value=retrieval
        ), patch.object(
            widget_chat, "_generate", return_value=fragment
        ), patch.object(
            widget_chat, "_paraphrase_verified_answer", return_value=fragment
        ):
            events = list(widget_chat.iter_respond(session, "what is recruitment?"))

        answer = events[-1]["answer"]
        self.assertTrue(answer.startswith("Recruitment helps manage"))
        self.assertNotIn(": -", answer)
        self.assertEqual(events[-1]["sources"], [source])

    def test_repeated_supported_ideas_are_removed_instead_of_abstaining(self):
        source = "https://www.timelyhealth.in/about"
        session = engine.ChatSession()
        retrieval = engine.Retrieval(
            context=(
                f"PAGE: Timely Health\nURL: {source}\nCONTENT:\n"
                "We are building a healthcare ecosystem that serves the needs "
                "of modern urban families and communities. By combining digital "
                "convenience with local expertise, we're building a healthcare "
                "ecosystem that truly serves these families and communities."
            ),
            sources=[source],
            mode="CHROMA SEMANTIC + RERANK",
        )
        generated = (
            "Timely Health is building a healthcare ecosystem that serves "
            "urban families and communities.\n"
            "It combines digital convenience with local expertise to serve "
            "the needs of modern families.\n"
            "Timely Health provides a healthcare ecosystem for urban families "
            "and communities."
        )
        with patch.object(
            widget_chat,
            "prepare_chat_turn",
            return_value=(
                "What is Timely Health?",
                [],
                "overview",
                "Timely Health",
                "",
                [],
            ),
        ), patch.object(
            widget_chat, "_retrieve", return_value=retrieval
        ), patch.object(
            widget_chat, "_generate", return_value=generated
        ):
            events = list(widget_chat.iter_respond(session, "what is timely health?"))

        answer = events[-1]["answer"]
        self.assertNotEqual(events[-1]["mode"], "NOT_FOUND")
        self.assertIn("Timely Health is building a healthcare ecosystem", answer)
        self.assertIn("digital convenience with local expertise", answer)
        self.assertEqual(answer.count("healthcare ecosystem"), 1)
        self.assertEqual(events[-1]["sources"], [source])

    def test_low_quality_generation_is_retried_before_answer_is_returned(self):
        source = "https://iryax.com/recruitment"
        session = engine.ChatSession()
        retrieval = engine.Retrieval(
            context=(
                f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
                "SECTION: Applicant Tracking System\n"
                "Source and hire applicants with an agile pipeline on one platform."
            ),
            sources=[source],
            mode="CHROMA SEMANTIC + RERANK",
            organization="Iryax Global",
        )
        with patch.object(
            widget_chat,
            "prepare_chat_turn",
            return_value=(
                "What is Recruitment?",
                [],
                "detail",
                "Recruitment",
                "Iryax Global",
                [],
            ),
        ), patch.object(
            widget_chat, "_retrieve", return_value=retrieval
        ), patch.object(
            widget_chat,
            "_generate",
            return_value="Recruitment\nApplicant Tracking System\nReimagined.",
        ) as generate, patch.object(
            widget_chat,
            "_paraphrase_verified_answer",
            return_value="Recruitment is an applicant-tracking platform that sources and hires candidates.",
        ) as paraphrase:
            events = list(widget_chat.iter_respond(session, "What is Recruitment?"))

        generate.assert_called_once()
        paraphrase.assert_called_once()
        self.assertIn("is an applicant-tracking platform", events[-1]["answer"])
        self.assertEqual(events[-1]["sources"], [source])

    def test_copied_generation_falls_back_to_short_verified_draft(self):
        source = "https://iryax.com/recruitment"
        session = engine.ChatSession()
        retrieval = engine.Retrieval(
            context=(
                f"PAGE: Recruitment\nURL: {source}\nCONTENT:\n"
                "SECTION: Applicant Tracking System\n"
                "Manage job listings, parsed applicant profiles, calendar "
                "invite timeslots, feedback scorecards, and clinical "
                "assessment evaluations in one unified screen."
            ),
            sources=[source],
            mode="CHROMA SEMANTIC + RERANK",
        )
        copied_answer = (
            "Recruitment is an applicant tracking system. Manage job listings, "
            "parsed applicant profiles, calendar invite timeslots, feedback "
            "scorecards, and clinical assessment evaluations in one unified screen."
        )
        with patch.object(
            widget_chat,
            "prepare_chat_turn",
            return_value=(
                "What is Recruitment?",
                [],
                "detail",
                "Recruitment",
                "",
                [],
            ),
        ), patch.object(
            widget_chat, "_retrieve", return_value=retrieval
        ), patch.object(
            widget_chat, "_generate", return_value=copied_answer
        ) as generate, patch.object(
            widget_chat,
            "_paraphrase_verified_answer",
        ) as paraphrase:
            events = list(widget_chat.iter_respond(session, "What is Recruitment?"))

        generate.assert_called_once()
        paraphrase.assert_not_called()
        self.assertEqual(
            events[-1]["answer"], "Recruitment is an applicant tracking system."
        )
        self.assertNotIn("clinical assessment evaluations in one unified screen", events[-1]["answer"])
        self.assertEqual(events[-1]["sources"], [source])

    def test_answer_context_keeps_section_relationship_and_drops_taglines(self):
        source = "https://new.example.test/recruitment"
        original = (
            "Applicant Tracking System\n"
            "Everything, Integrated. Recruitment. Reimagined. "
            "Source and hire the best talents with an agile, AI-powered pipeline. "
            "Streamline everything from job postings to contract signatures on "
            "one unified platform.\n"
            "Ready to build your dream team? Join millions of users."
        )
        context, sources = engine.build_context(
            [(
                original,
                {
                    "source_url": source,
                    "page_title": "Example",
                    "section_heading": "Applicant Tracking System",
                },
            )],
            question="What is Recruitment?",
            operation="explanation",
        )
        self.assertEqual(sources, [source])
        self.assertIn("SECTION: Applicant Tracking System", context)
        self.assertNotIn("Source and hire the best talents", context)
        self.assertNotIn("Streamline everything from job postings", context)
        self.assertNotIn("Everything, Integrated", context)
        self.assertNotIn("Reimagined", context)
        self.assertNotIn("Join millions", context)
        self.assertIn("Everything, Integrated", original)

    def test_definition_ranking_prefers_explanatory_text_over_title_only_hits(self):
        source = "https://new.example.test/quantum"
        records = [
            (
                "Quantum Platform",
                {
                    "source_url": source,
                    "section_heading": "Quantum Platform",
                    "_distance": 0.25,
                },
            ),
            (
                "Quantum Platform manages approval workflows and tracks requests "
                "in one shared dashboard for the operations team.",
                {
                    "source_url": source,
                    "section_heading": "Platform overview",
                    "_distance": 0.35,
                },
            ),
        ]
        ranked = engine.rerank_records(
            "What is Quantum Platform?",
            records,
            operation="explanation",
        )
        self.assertIn("manages approval workflows", ranked[0][0])

    def test_definition_ranking_rejects_isolated_pricing_labels(self):
        label = (
            "- Coworking Space - Full Access",
            {
                "source_url": "https://iryax.com/price",
                "section_heading": "- Payroll - Full Access",
                "page_category": "price",
                "content_type": "card",
                "_distance": 0.1,
            },
        )
        description = (
            "Optimize your physical footprint with intuitive space management.",
            {
                "source_url": "https://www.timelyhealth.in/products",
                "section_heading": "Coworking Space",
                "page_category": "products",
                "_distance": 0.3,
            },
        )
        ranked = engine.rerank_records(
            "What is Coworking Space?",
            [label, description],
            operation="explanation",
        )

        self.assertIn("Optimize your physical footprint", ranked[0][0])

    def test_greeting_bypasses_retrieval_and_has_no_citations(self):
        session = engine.ChatSession()
        with patch.object(widget_chat, "_retrieve") as retrieve:
            events = list(widget_chat.iter_respond(session, "Hello"))

        retrieve.assert_not_called()
        self.assertEqual(events[-1]["mode"], "SMALL_TALK")
        self.assertEqual(events[-1]["sources"], [])
        self.assertIn("help", events[-1]["answer"].lower())

    def test_frontend_deduplicates_sources_before_rendering(self):
        widget = (
            Path(__file__).resolve().parents[1] / "frontend" / "chat-widget.js"
        ).read_text(encoding="utf-8")
        self.assertIn("const seen = new Set();", widget)
        self.assertIn("if (seen.has(key)) return;", widget)
        self.assertIn('const list = document.createElement("ul");', widget)
        self.assertIn('item.append(link);', widget)

    def test_followup_is_rewritten_before_retrieval_and_answer_is_verified(self):
        source = "https://new.example.test/features"
        answer = "The platform supports approvals.\nIt exports invoice records."
        session = engine.ChatSession(history=[
            {"role": "user", "content": "Tell me about the platform."},
            {"role": "assistant", "content": "The platform supports workflows."},
        ])
        retrieval = SimpleNamespace(
            context="URL: " + source + "\nCONTENT: workflows and approvals",
            sources=[source],
            mode="CHROMA SEMANTIC + RERANK",
        )
        with patch.object(
            widget_chat, "prepare_chat_turn",
            return_value=(
                "What are the platform's approval features?",
                [],
                "detail",
                "platform",
                "",
                [source],
            ),
        ), patch.object(widget_chat, "_retrieve", return_value=retrieval) as retrieve, \
                patch.object(widget_chat, "_generate", return_value=answer), \
                patch.object(
                    widget_chat, "_verify_claims",
                    return_value=(answer, [source]),
                ):
            events = list(widget_chat.iter_respond(session, "What are its features?", progress=True))

        retrieve.assert_called_once_with(
            "What are the platform's approval features?",
            "detail",
            [source],
            "platform",
            source_lock=False,
            operation="general",
            organization="",
            original_question="What are its features?",
        )
        self.assertEqual(events[-1]["sources"], [source])
        self.assertEqual([event["text"] for event in events if event["type"] == "token"],
                         answer.splitlines(keepends=True))
        self.assertIn("What are its features?", session.history[-2]["content"])

    def test_home_diagnostics_and_booking_use_relevant_pages(self):
        session = engine.ChatSession()
        _standalone, _keys, intent, entity, organization, urls = (
            engine.prepare_chat_turn("What is Home Diagnostics?", session)
        )
        self.assertEqual(intent, "detail")
        self.assertEqual(entity, "Home Diagnostics")
        self.assertEqual(organization, "Timely Health")
        hints = engine._indexed_page_hints("What is Home Diagnostics?", limit=8)
        self.assertIn(engine.PAGES["services"], hints)

        session.reset()
        _standalone, _keys, intent, entity, organization, urls = (
            engine.prepare_chat_turn(
                "How can I book a health checkup?",
                session,
            )
        )
        self.assertEqual(intent, "detail")
        hints = engine._indexed_page_hints("How can I book a health checkup?", limit=8)
        self.assertTrue(
            {
                engine.PAGES["membership"],
                engine.PAGES["contact"],
                engine.PAGES["services"],
            }.intersection(hints)
        )

    def test_sensitive_and_out_of_domain_questions_plan_as_unsupported(self):
        for question in (
            "What is the bank account number?",
            "What are the admin credentials?",
            "Can you guarantee a cure?",
            "What is the capital of Mars?",
        ):
            with patch.object(
                engine,
                "understand_question",
                side_effect=AssertionError("sensitive questions must not reach Ollama planning"),
            ):
                _standalone, _keys, intent, _entity, _organization, _urls = (
                    engine.prepare_chat_turn(question, engine.ChatSession())
                )
            self.assertEqual(intent, "unsupported")

    def test_comparison_retrieval_returns_separate_entity_sections(self):
        source_a = "https://example.test/alpha"
        source_b = "https://example.test/beta"
        entries = [
            {
                "name": "Alpha",
                "source_url": source_a,
                "summary": "Alpha manages approvals.",
                "document": "Alpha\nAlpha manages approvals.",
            },
            {
                "name": "Beta",
                "source_url": source_b,
                "summary": "Beta calculates payments.",
                "document": "Beta\nBeta calculates payments.",
            },
        ]
        alpha_records = [
            ("Alpha manages approvals.", {
                "source_url": source_a,
                "section_heading": "Alpha",
                "_distance": 0.2,
            })
        ]
        beta_records = [
            ("Beta calculates payments.", {
                "source_url": source_b,
                "section_heading": "Beta",
                "_distance": 0.2,
            })
        ]
        with patch.object(
            engine, "resolve_catalog_entities", return_value=entries
        ), patch.object(
            engine, "_exact_entity_records",
            side_effect=[(alpha_records, [source_a]), (beta_records, [source_b])],
        ), patch.object(
            engine, "get_collection", return_value=object()
        ), patch.object(
            engine, "embed_query", return_value=[0.1, 0.2]
        ), patch.object(
            engine, "semantic_records", return_value=[]
        ), patch.object(
            engine, "page_records",
            side_effect=lambda _collection, url, _embedding, limit: (
                alpha_records if url == source_a else beta_records
            ),
        ):
            result = engine.retrieve(
                "Compare Alpha and Beta",
                intent="comparison",
                entity="Alpha and Beta",
                operation="comparison",
                original_question="Compare Alpha and Beta",
            )

        self.assertEqual(set(result.comparison_sections), {"Alpha", "Beta"})
        self.assertIn("Alpha manages approvals.", result.comparison_sections["Alpha"]["text"])
        self.assertIn("Beta calculates payments.", result.comparison_sections["Beta"]["text"])

    def test_organization_comparison_retrieves_balanced_about_evidence(self):
        question = "What is the difference between Timely Health and Iryax Global?"
        timely_about = "https://www.timelyhealth.in/about"
        iryax_about = "https://iryax.com/about"
        indexed = {
            timely_about: "Timely Health",
            "https://www.timelyhealth.in/": "Timely Health",
            iryax_about: "Iyrax Global",
            "https://iryax.com/": "Iyrax Global",
        }
        rows_by_url = {
            timely_about: [
                (
                    "Timely Health connects communities with trusted healthcare "
                    "providers and preventive care.",
                    {
                        "source_url": timely_about,
                        "page_title": "Timely Health",
                        "section_heading": "Our Story",
                        "_distance": 0.2,
                    },
                )
            ],
            iryax_about: [
                (
                    "Iryax connects business tools into one unified ecosystem.",
                    {
                        "source_url": iryax_about,
                        "page_title": "Iyrax Global",
                        "section_heading": "Built in India",
                        "_distance": 0.2,
                    },
                )
            ],
        }
        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[]), \
                patch.object(engine, "resolve_catalog_entities", return_value=[]), \
                patch.object(engine, "_indexed_source_catalog", return_value=indexed), \
                patch.object(
                    engine,
                    "page_records",
                    side_effect=lambda _collection, url, _embedding, limit: (
                        rows_by_url.get(url, [])
                    ),
                ):
            result = engine.retrieve(
                question,
                intent="comparison",
                preferred_urls=[
                    "https://www.timelyhealth.in/",
                    "https://iryax.com/",
                ],
                operation="comparison",
                original_question=question,
            )

        self.assertEqual(set(result.sources), {timely_about, iryax_about})
        self.assertEqual(
            set(result.comparison_sections),
            {"Timely Health", "Iryax Global"},
        )
        self.assertIn(
            "trusted healthcare providers",
            result.comparison_sections["Timely Health"]["text"],
        )
        self.assertIn(
            "business tools",
            result.comparison_sections["Iryax Global"]["text"],
        )

    def test_explicit_organization_comparison_routes_to_both_organizations(self):
        question = "What is the difference between Timely Health and Iryax Global?"
        sources = [
            "https://www.timelyhealth.in/about",
            "https://iryax.com/about",
        ]
        with patch.object(
            engine,
            "_organization_comparison_urls",
            return_value=sources,
        ), patch.object(
            engine,
            "understand_question",
            side_effect=AssertionError("explicit organization comparisons need no planner guess"),
        ):
            standalone, _keys, intent, subject, organization, urls = (
                engine.prepare_chat_turn(question)
            )

        self.assertEqual(standalone, question)
        self.assertEqual(intent, "comparison")
        self.assertEqual(subject, "")
        self.assertEqual(organization, "")
        self.assertEqual(urls, sources)

    def test_cross_organization_comparison_abstains_without_both_sources(self):
        question = "What is the difference between Timely Health and Iryax Global?"
        timely_about = "https://www.timelyhealth.in/about"
        result = engine.Retrieval(
            context=(
                f"PAGE: Timely Health\nURL: {timely_about}\nCONTENT:\n"
                "Timely Health connects people with healthcare providers."
            ),
            sources=[timely_about],
            intent="comparison",
            comparison_sections={
                "Timely Health": {
                    "name": "Timely Health",
                    "sources": [timely_about],
                    "text": "Timely Health connects people with healthcare providers.",
                }
            },
        )
        session = engine.ChatSession()

        def prepare(_question, current_session):
            current_session.operation = "comparison"
            return _question, [], "comparison", "", "", [timely_about]

        with patch.object(widget_chat, "prepare_chat_turn", side_effect=prepare), \
                patch.object(widget_chat, "_retrieve", return_value=result), \
                patch.object(
                    widget_chat,
                    "_generate",
                    side_effect=AssertionError("incomplete comparisons must not be generated"),
                ):
            events = list(widget_chat.iter_respond(session, question))

        self.assertEqual(events[-1]["mode"], "NOT_FOUND")
        self.assertIn("both organizations", events[-1]["answer"])
        self.assertEqual(events[-1]["sources"], [])

    def test_comparison_falls_back_to_verified_evidence_when_generation_is_unsupported(self):
        question = "What is the difference between Timely Health and Iryax Global?"
        timely_about = "https://www.timelyhealth.in/about"
        iryax_about = "https://iryax.com/about"
        timely_text = (
            "We founded Timely Health with the belief that healthcare should "
            "be community-centered, prevention-focused, and easily accessible "
            "to everyone."
        )
        iryax_text = (
            "We connect the best tools into one platform. We create a unified "
            "ecosystem where businesses operate as one system."
        )
        context = (
            f"PAGE: Iryax Global\nURL: {iryax_about}\nCONTENT:\n{iryax_text}\n\n"
            f"PAGE: Timely Health\nURL: {timely_about}\nCONTENT:\n{timely_text}"
        )
        result = engine.Retrieval(
            context=context,
            sources=[iryax_about, timely_about],
            intent="comparison",
            mode="CHROMA SEMANTIC + RERANK",
            comparison_sections={
                "Iryax Global": {
                    "name": "Iryax Global",
                    "sources": [iryax_about],
                    "text": iryax_text,
                },
                "Timely Health": {
                    "name": "Timely Health",
                    "sources": [timely_about],
                    "text": timely_text,
                },
            },
        )
        session = engine.ChatSession()

        def prepare(_question, current_session):
            current_session.operation = "comparison"
            return _question, [], "comparison", "", "", []

        unsupported_draft = (
            "Timely Health focuses on community-centered healthcare. "
            "Iryax Global offers innovative healthcare solutions."
        )
        with patch.object(
            widget_chat, "prepare_chat_turn", side_effect=prepare
        ), patch.object(
            widget_chat, "_retrieve", return_value=result
        ), patch.object(
            widget_chat, "_generate", return_value=unsupported_draft
        ), patch.object(
            widget_chat,
            "_paraphrase_verified_answer",
            return_value=unsupported_draft,
        ):
            events = list(widget_chat.iter_respond(session, question))

        final = events[-1]
        self.assertEqual(final["mode"], "CHROMA SEMANTIC + RERANK")
        self.assertIn("community-centered", final["answer"])
        self.assertIn("We connect the best tools", final["answer"])
        self.assertNotIn("innovative healthcare solutions", final["answer"])
        self.assertEqual(set(final["sources"]), {timely_about, iryax_about})

    def test_comparison_validation_rejects_heading_only_organization_sections(self):
        question = "What is the difference between Timely Health and Iryax Global?"
        timely_about = "https://www.timelyhealth.in/about"
        iryax_about = "https://iryax.com/about"
        context = (
            f"PAGE: Timely Health\nURL: {timely_about}\nCONTENT:\n"
            "Timely Health connects communities with healthcare providers.\n\n"
            f"PAGE: Iryax Global\nURL: {iryax_about}\nCONTENT:\n"
            "Iryax Global connects business tools into one platform."
        )
        heading_only = widget_chat._answer_quality_issues(
            question,
            "Timely Health offers:\nIryax Global offers:",
            [timely_about, iryax_about],
            context,
            comparison_entities=["Timely Health", "Iryax Global"],
        )
        complete = widget_chat._answer_quality_issues(
            question,
            "Timely Health:\n"
            "Timely Health connects communities with healthcare providers.\n"
            "Iryax Global:\n"
            "Iryax Global connects business tools into one platform.",
            [timely_about, iryax_about],
            context,
            comparison_entities=["Timely Health", "Iryax Global"],
        )

        self.assertIn("The response contains only headings or fragments.", heading_only)
        self.assertTrue(any("lacks a substantive description" in issue for issue in heading_only))
        self.assertFalse(any("lacks a substantive description" in issue for issue in complete))

    def test_membership_process_retrieves_procedural_chunks_not_background(self):
        source = "https://www.timelyhealth.in/membership"
        process_text = (
            "Become a Member\nFill out the form below and our team will "
            "reach out within 24 hours. Your application will be sent via "
            "WhatsApp for faster processing."
        )
        background_text = (
            "Timely Health was founded to make healthcare more accessible "
            "to families and communities."
        )
        process_meta = {
            "source_url": source,
            "page_title": "Timely Health",
            "section_heading": "Become a Member",
        }
        background_meta = {
            "source_url": source,
            "page_title": "Timely Health",
            "section_heading": "Our Story",
        }

        class MembershipCollection:
            def __init__(self):
                self.query_arguments = None

            def count(self):
                return 2

            def query(self, **kwargs):
                self.query_arguments = kwargs
                return {
                    "documents": [[process_text, background_text]],
                    "metadatas": [[process_meta, background_meta]],
                    "distances": [[0.37, 0.2]],
                }

        collection = MembershipCollection()
        with patch.object(engine, "get_collection", return_value=collection), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(
                    engine,
                    "semantic_records",
                    return_value=[
                        (background_text, {**background_meta, "_distance": 0.2})
                    ],
                ):
            result = engine.retrieve(
                "What is the membership process at Timely Health?",
                intent="membership",
                preferred_urls=[source],
                operation="workflow",
                organization="Timely Health",
                original_question="What is the membership process at Timely Health?",
            )

        self.assertEqual(collection.query_arguments["n_results"], 2)
        self.assertIn("Fill out the form", result.context)
        self.assertNotIn("was founded", result.context)
        self.assertEqual(result.sources, [source])

    def test_membership_process_planning_avoids_organization_entity_filter(self):
        question = "What is the membership process at Timely Health?"
        source = "https://www.timelyhealth.in/membership"
        with patch.object(
            engine,
            "_indexed_source_catalog",
            return_value={source: "Timely Health"},
        ), patch.object(
            engine,
            "detect_website_topic",
            return_value=(["membership"], "membership"),
        ), patch.object(
            engine,
            "understand_question",
            side_effect=AssertionError("membership process must use its indexed route"),
        ):
            standalone, _keys, intent, subject, organization, urls = (
                engine.prepare_chat_turn(question)
            )

        self.assertEqual(standalone, question)
        self.assertEqual(intent, "membership")
        self.assertEqual(subject, "")
        self.assertEqual(organization, "Timely Health")
        self.assertEqual(urls, [source])

    def test_membership_process_quality_rejects_background_only_answers(self):
        source = "https://www.timelyhealth.in/membership"
        context = (
            f"PAGE: Timely Health\nURL: {source}\nCONTENT:\n"
            "Become a Member. Fill out the form and the team will reply "
            "within 24 hours."
        )
        issues = widget_chat._answer_quality_issues(
            "What is the membership process at Timely Health?",
            "Timely Health connects communities with healthcare providers.",
            [source],
            context,
        )

        self.assertTrue(any("does not describe the requested process" in issue for issue in issues))

    def test_membership_process_quality_requires_supported_channel_and_response_time(self):
        source = "https://www.timelyhealth.in/membership"
        context = (
            f"PAGE: Timely Health\nURL: {source}\nCONTENT:\n"
            "Fill out the form. Your application will be sent via WhatsApp. "
            "The team will reply within 24 hours."
        )
        question = "What is the membership process at Timely Health?"
        incomplete = widget_chat._answer_quality_issues(
            question,
            "To become a member, fill out the form.",
            [source],
            context,
        )
        complete = widget_chat._answer_quality_issues(
            question,
            "Fill out the form; the application is sent via WhatsApp, and "
            "the team replies within 24 hours.",
            [source],
            context,
        )

        self.assertTrue(any("submission channel WhatsApp" in issue for issue in incomplete))
        self.assertTrue(any("response time 24 hours" in issue for issue in incomplete))
        self.assertFalse(any("does not explain a supported process" in issue for issue in incomplete))
        self.assertFalse(any("omits documented process details" in issue for issue in complete))

    def test_process_fallback_uses_only_indexed_actions_channel_and_timing(self):
        source = "https://www.timelyhealth.in/membership"
        context = (
            f"PAGE: Timely Health\nURL: {source}\nCONTENT:\n"
            "Fill out the form below and our team will reach out to you within "
            "24 hours. By submitting this form, your application will be sent "
            "via WhatsApp for faster processing."
        )
        unsupported = (
            "To become a member, fill out the form. The team will review your "
            "application and reach out within 24 hours."
        )
        issues = widget_chat._answer_quality_issues(
            "What is the membership process at Timely Health?",
            unsupported,
            [source],
            context,
        )
        fallback, fallback_sources = widget_chat._process_evidence_answer(
            context,
            [source],
            organization="Timely Health",
        )
        fallback_issues = widget_chat._answer_quality_issues(
            "What is the membership process at Timely Health?",
            fallback,
            fallback_sources,
            context,
            extractive=True,
        )

        self.assertTrue(any("review" in issue for issue in issues))
        self.assertIn("WhatsApp", fallback)
        self.assertIn("24 hours", fallback)
        self.assertNotIn("review", fallback)
        self.assertEqual(fallback_sources, [source])
        self.assertFalse(fallback_issues)

    def test_feature_list_accepts_subject_heading_and_explained_items(self):
        source = "https://iryax.com/attendance"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: One-Click Payroll\n"
            "Convert approved timesheets into payroll instantly.\n"
            "SECTION: Accounting Integration\n"
            "Push payroll data into accounting ledgers."
        )
        answer = (
            "Payroll features include:\n"
            "- One-Click Payroll: This feature converts approved timesheets "
            "into payroll.\n"
            "- Accounting Integration: This feature pushes payroll data into "
            "accounting ledgers."
        )

        issues = widget_chat._answer_quality_issues(
            "What are Payroll features?",
            answer,
            [source],
            context,
            entity="Payroll",
        )

        self.assertFalse(any("listed feature has no supporting explanation" in issue for issue in issues))
        self.assertFalse(any("first sentence does not identify" in issue for issue in issues))

    def test_membership_process_without_procedure_evidence_returns_not_found(self):
        question = "What is the membership process at Timely Health?"
        source = "https://www.timelyhealth.in/membership"
        result = engine.Retrieval(
            context=(
                f"PAGE: Timely Health\nURL: {source}\nCONTENT:\n"
                "Timely Health connects families with healthcare providers."
            ),
            sources=[source],
            intent="membership",
        )
        session = engine.ChatSession()

        def prepare(_question, current_session):
            current_session.operation = "workflow"
            return _question, [], "membership", "", "Timely Health", [source]

        with patch.object(widget_chat, "prepare_chat_turn", side_effect=prepare), \
                patch.object(widget_chat, "_retrieve", return_value=result), \
                patch.object(
                    widget_chat,
                    "_generate",
                    side_effect=AssertionError("answers without process evidence must not be generated"),
                ):
            events = list(widget_chat.iter_respond(session, question))

        self.assertEqual(events[-1]["mode"], "NOT_FOUND")
        self.assertEqual(events[-1]["answer"], engine.NOT_FOUND_REPLY)
        self.assertEqual(events[-1]["sources"], [])

    def test_unrelated_entity_definition_does_not_answer_unsupported_topic(self):
        question = "What is the cafeteria reimbursement policy at Timely Health?"
        source = "https://www.timelyhealth.in/privacy-policy"
        context = (
            f"PAGE: Timely Health\nURL: {source}\nCONTENT:\n"
            "SECTION: About Timely Health\n"
            "Timely Health aims to bridge the gap between traditional "
            "healthcare and modern digital convenience by connecting "
            "individuals with healthcare providers and healthcare services."
        )
        result = engine.Retrieval(
            context=context,
            sources=[source],
            intent="detail",
            mode="CHROMA SEMANTIC + RERANK",
        )
        session = engine.ChatSession()

        def prepare(_question, current_session):
            current_session.operation = "policy"
            return _question, [], "detail", "Timely Health", "", [source]

        with patch.object(
            widget_chat, "prepare_chat_turn", side_effect=prepare
        ), patch.object(
            widget_chat, "_retrieve", return_value=result
        ), patch.object(
            widget_chat,
            "_generate",
            return_value=(
                "Timely Health bridges traditional healthcare and digital "
                "convenience by connecting people with healthcare providers."
            ),
        ):
            events = list(widget_chat.iter_respond(session, question))

        self.assertEqual(events[-1]["mode"], "NOT_FOUND")
        self.assertEqual(events[-1]["answer"], engine.NOT_FOUND_REPLY)
        self.assertEqual(events[-1]["sources"], [])

    def test_query_planner_can_abstain_for_unsupported_questions(self):
        session = engine.ChatSession()
        plan = {
            "standalone_question": "What is the stock price today?",
            "intent": "unsupported",
            "active_entity": "",
            "operation": "general",
            "organization": "",
            "explicit_topic_change": True,
            "referenced_entities": [],
            "source_urls": [],
        }
        with patch.object(widget_chat, "prepare_chat_turn", return_value=(
            "What is the stock price today?",
            [],
            "unsupported",
            "",
            "",
            [],
        )), patch.object(
            widget_chat, "_retrieve",
            side_effect=AssertionError("unsupported questions must not retrieve"),
        ):
            events = list(widget_chat.iter_respond(
                session, "What is the stock price today?"
            ))

        self.assertEqual(events[-1]["mode"], "NOT_FOUND")
        self.assertEqual(events[-1]["sources"], [])

    def test_sync_page_preserves_index_on_failed_or_missing_fetch(self):
        url = "https://example.test/page"
        collection = SimpleNamespace(
            get=lambda **kwargs: {"ids": ["old-page"]},
            delete=lambda **kwargs: setattr(collection, "deleted", kwargs["ids"]),
        )
        hashes = {url: "old-hash"}
        with patch.object(
            website,
            "fetch_page",
            side_effect=RuntimeError("temporary network failure"),
        ):
            with self.assertRaises(RuntimeError):
                website.sync_page(collection, "page", url, hashes)
        self.assertEqual(hashes[url], "old-hash")

        with patch.object(
            website,
            "fetch_page",
            return_value=None,
        ):
            with self.assertRaisesRegex(RuntimeError, "previous index preserved"):
                website.sync_page(collection, "page", url, hashes)
        self.assertEqual(hashes[url], "old-hash")
        self.assertFalse(hasattr(collection, "deleted"))

    def test_sync_page_replaces_changed_content_and_marks_unchanged(self):
        url = "https://example.test/page"
        hashes = {}
        text = (
            "This is changed source text with enough meaningful content to pass "
            "the configured readable-page validation and retain its details."
        )
        digest = website.index_digest("Example Page", website.chunk_sections(text), [])
        collection = SimpleNamespace(
            get=lambda **kwargs: {
                "ids": ["page-record"],
                "metadatas": [{"content_hash": digest}],
            }
        )
        fetched = (
            "Example Page",
            text,
            SimpleNamespace(find_all=lambda *_args, **_kwargs: []),
        )
        with patch.object(
            website,
            "fetch_page",
            return_value=fetched,
        ), patch.object(
            website,
            "replace_page_records",
            return_value=None,
        ):
            status = website.sync_page(collection, "page", url, hashes)
        self.assertIn("updated", status)
        self.assertIn(url, hashes)

        with patch.object(
            website,
            "fetch_page",
            return_value=fetched,
        ), patch.object(
            website,
            "replace_page_records",
            side_effect=AssertionError("unchanged page must not be embedded"),
        ):
            status = website.sync_page(collection, "page", url, hashes)
        self.assertEqual(status, "unchanged")

    def test_missing_evidence_falls_back_without_citations_or_cross_session_memory(self):
        first = engine.ChatSession()
        second = engine.ChatSession()
        with patch.object(
            widget_chat, "prepare_chat_turn",
            return_value=("unindexed feature", [], "detail", "unindexed feature", "", []),
        ), patch.object(
            widget_chat, "_retrieve",
            return_value=SimpleNamespace(context="", sources=[], mode="SEMANTIC"),
        ):
            events = list(widget_chat.iter_respond(first, "Tell me about an unindexed feature."))

        self.assertEqual(events[-1]["mode"], "NOT_FOUND")
        self.assertEqual(events[-1]["sources"], [])
        self.assertTrue(first.history)
        self.assertEqual(second.history, [])
        self.assertEqual(second.current_subject, "")

    def test_healthcare_safety_short_circuits_retrieval(self):
        session = engine.ChatSession()
        with patch.object(widget_chat, "_retrieve") as retrieve:
            events = list(widget_chat.iter_respond(session, "I have chest pain; what dose should I take?"))

        retrieve.assert_not_called()
        self.assertEqual(events[-1]["mode"], "SAFETY")
        self.assertIn("emergency services", events[-1]["answer"])
        self.assertEqual(events[-1]["sources"], [])

    def test_ingestion_preserves_relevant_copy_without_phrase_blacklists(self):
        text = (
            "Enterprise security and scalable solutions. "
            "Frequently asked questions: How does approval work? "
            "Feature 3 explains approval tracking."
        )
        cleaned, _metadata = content_filters.sanitize_record(text, {})
        self.assertIn("Enterprise security", cleaned)
        self.assertIn("Frequently asked questions", cleaned)
        self.assertIn("Feature 3", cleaned)

    def test_html_parser_preserves_headings_cards_and_excludes_navigation(self):
        html = """
        <html><head><title>Services</title></head><body>
          <nav><a>Home</a><a>Privacy</a></nav>
          <main>
            <h1>Solutions</h1>
            <article class="service-card">
              <h2>Payroll</h2>
              <p>Automates employee payments.</p>
              <ul><li>Salary calculation</li></ul>
            </article>
            <article class="service-card">
              <h2>Attendance</h2>
              <p>Tracks work schedules.</p>
            </article>
          </main>
          <footer>Copyright</footer>
        </body></html>
        """
        title, text, _soup = website.parse_html(html)
        self.assertEqual(title, "Services")
        self.assertIn("Payroll", text)
        self.assertIn("Salary calculation", text)
        self.assertIn("Attendance", text)
        self.assertNotIn("Copyright", text)
        self.assertNotIn("Privacy", text)

    def test_chunk_sections_keep_heading_with_associated_content(self):
        text = "## Payroll\nProcesses salary and attendance data.\n## Attendance\nTracks employee check-ins."
        chunks = website.chunk_sections(text, chunk_size=200, overlap=20)
        payroll = [item for item in chunks if "Payroll" in item["text"]]
        attendance = [item for item in chunks if "Attendance" in item["text"]]
        self.assertTrue(payroll)
        self.assertTrue(attendance)
        self.assertIn("Processes salary", payroll[0]["text"])
        self.assertIn("Tracks employee", attendance[0]["text"])
        self.assertNotIn("Tracks employee", payroll[0]["text"])

    def test_replace_page_records_adds_structured_metadata(self):
        class Collection:
            def __init__(self):
                self.upsert_args = None
            def get(self, **kwargs):
                return {"ids": ["old"]}
            def upsert(self, **kwargs):
                self.upsert_args = kwargs
            def delete(self, ids):
                self.deleted = ids

        collection = Collection()
        chunks = [{
            "text": "Payroll processes employee salaries.",
            "section_heading": "Payroll",
            "section_hierarchy": "Solutions > Payroll",
            "entity_name": "Payroll",
            "content_type": "card",
        }]
        with patch.object(website, "embed_documents", return_value=[[0.1, 0.2]]):
            website.replace_page_records(
                collection,
                "https://www.timelyhealth.in/products",
                "Products",
                chunks,
                "abc123",
            )

        metadata = collection.upsert_args["metadatas"][0]
        self.assertEqual(metadata["source_url"], "https://www.timelyhealth.in/products")
        self.assertEqual(metadata["source_domain"], "www.timelyhealth.in")
        self.assertEqual(metadata["organization"], "Timely Health")
        self.assertEqual(metadata["entity_name"], "Payroll")
        self.assertEqual(metadata["section_hierarchy"], "Solutions > Payroll")
        self.assertEqual(metadata["content_type"], "card")

    def test_crawl_filter_rejects_auth_and_external_pages(self):
        allowed = {"timelyhealth.in"}
        self.assertFalse(website._is_crawlable(
            "https://timelyhealth.in/login", allowed
        ))
        self.assertFalse(website._is_crawlable(
            "https://external.test/page", allowed
        ))
        self.assertTrue(website._is_crawlable(
            "https://timelyhealth.in/products", allowed
        ))

    def test_ordinal_followup_resolves_from_previous_answer_before_planning(self):
        session = engine.ChatSession(
            history=[
                {"role": "assistant", "content": "- Alpha: First item.\n- Beta: Second item."}
            ],
            listed_entities=["Alpha", "Beta"],
            listed_entity_sources={"Beta": ["https://example.test/catalog"]},
        )
        with patch.object(engine, "understand_question") as understand:
            _standalone, _keys, _intent, entity, _organization, urls = (
                engine.prepare_chat_turn("Explain the second one", session)
            )
        understand.assert_not_called()
        self.assertEqual(entity, "Beta")
        self.assertEqual(urls, ["https://example.test/catalog"])

    def test_ordinal_without_previous_list_requests_clarification(self):
        session = engine.ChatSession(
            history=[
                {"role": "assistant", "content": "Timely Health focuses on access to care."}
            ]
        )
        with patch.object(widget_chat, "prepare_chat_turn") as prepare, \
                patch.object(widget_chat, "_retrieve") as retrieve:
            events = list(widget_chat.iter_respond(session, "Explain the second one"))

        prepare.assert_not_called()
        retrieve.assert_not_called()
        self.assertEqual(events[-1]["mode"], "CLARIFICATION")
        self.assertIn("Which item", events[-1]["answer"])

    def test_intervening_answers_preserve_list_state_and_new_lists_replace_it(self):
        session = engine.ChatSession()
        widget_chat._remember(
            session,
            "List offerings",
            "- Recruitment: Supports hiring.\n- Payroll: Handles pay processing.",
            "",
            operation="list",
            section_headings=["Recruitment", "Payroll"],
            section_sources={
                "Recruitment": "https://example.test/products",
                "Payroll": "https://example.test/products",
            },
        )
        self.assertEqual(session.listed_entities, ["Recruitment", "Payroll"])

        widget_chat._remember(
            session,
            "What is the difference between Timely Health and Iryax Global?",
            engine.NOT_FOUND_REPLY,
            "",
            operation="comparison",
        )
        self.assertEqual(session.listed_entities, ["Recruitment", "Payroll"])
        self.assertEqual(
            engine.resolve_list_reference(
                "Tell me more about the second product", session
            ),
            (True, "Payroll"),
        )
        self.assertEqual(
            engine.resolve_follow_up(
                "Tell me more about the second product",
                [{"role": "assistant", "content": engine.NOT_FOUND_REPLY}],
                [],
                "",
                "",
                listed_entities=session.listed_entities,
            ),
            "Explain Payroll.",
        )

        widget_chat._remember(
            session,
            "List services",
            "- Home Diagnostics: Sample collection.\n- Second Opinions: Expert review.",
            "",
            operation="list",
            section_headings=["Home Diagnostics", "Second Opinions"],
            section_sources={
                "Home Diagnostics": "https://example.test/services",
                "Second Opinions": "https://example.test/services",
            },
        )
        self.assertEqual(
            session.listed_entities,
            ["Home Diagnostics", "Second Opinions"],
        )
        self.assertEqual(
            session.listed_entity_sources["Second Opinions"],
            ["https://example.test/services"],
        )

    def test_list_state_excludes_descriptive_bullets_as_entity_names(self):
        session = engine.ChatSession()
        widget_chat._remember(
            session,
            "List offerings",
            "- Timely Health Membership: member benefits.\n"
            "- Personalized care through a mix of digital and on-ground "
            "services, including: details.",
            "",
        )
        self.assertEqual(session.listed_entities, ["Timely Health Membership"])
        self.assertEqual(
            engine.resolve_list_reference("Explain the second one", session),
            (True, ""),
        )

    def test_list_state_intersects_answer_items_with_cited_page_headings(self):
        session = engine.ChatSession()
        widget_chat._remember(
            session,
            "List products",
            "- Complete Product Bundle\n- Recruitment\n- Payroll\n"
            "- Healthcare services, including:\nSecond Opinions\nHome Diagnostics",
            "",
            section_headings=[
                "All Products",
                "Complete Product Bundle",
                "Recruitment",
                "Payroll",
                "Healthcare Services",
                "Second Opinions",
                "Home Diagnostics",
            ],
            section_sources={
                "Recruitment": "https://www.timelyhealth.in/products",
            },
        )
        self.assertEqual(
            session.listed_entities,
            [
                "Complete Product Bundle", "Recruitment", "Payroll",
                "Second Opinions", "Home Diagnostics",
            ],
        )
        self.assertEqual(
            engine.resolve_list_reference("Explain the second one", session),
            (True, "Recruitment"),
        )
        self.assertEqual(
            session.listed_entity_sources["Recruitment"],
            ["https://www.timelyhealth.in/products"],
        )

    def test_catalog_response_uses_verified_index_entries_without_generation(self):
        source = "https://timely.test/services"
        result = SimpleNamespace(
            context="",
            sources=[source],
            mode="CHROMA SEMANTIC + RERANK",
            section_headings=["Alpha", "Beta"],
            section_sources={"Alpha": source, "Beta": source},
            catalog_expected_count=2,
            catalog_entries=[
                {
                    "name": "Alpha",
                    "summary": "Supports scheduling workflows.",
                    "source_url": source,
                    "document": "Alpha\nSupports scheduling workflows.",
                },
                {
                    "name": "Beta",
                    "summary": "Provides reporting tools.",
                    "source_url": source,
                    "document": "Beta\nProvides reporting tools.",
                },
                {
                    "name": "Unsupported",
                    "summary": "Not present in the evidence.",
                    "source_url": source,
                    "document": "Other item\nOther description.",
                },
                {
                    "name": "Gamma",
                    "summary": "Invented capabilities not stated by the source.",
                    "source_url": source,
                    "document": "Gamma\nThe source only describes current capabilities.",
                },
            ],
        )
        session = engine.ChatSession()
        with patch.object(
            widget_chat, "prepare_chat_turn",
            return_value=("list services", [], "list", "", "", [source]),
        ), patch.object(
            widget_chat, "_retrieve", return_value=result
        ), patch.object(
            widget_chat, "_generate", side_effect=AssertionError("generation should be bypassed")
        ):
            events = list(widget_chat.iter_respond(session, "list all services"))

        answer = events[-1]["answer"]
        self.assertIn("The indexed catalog lists 2 entries:", answer)
        self.assertIn("- Alpha", answer)
        self.assertIn("- Beta", answer)
        self.assertNotIn("Supports scheduling workflows", answer)
        self.assertNotIn("Provides reporting tools", answer)
        self.assertNotIn("Unsupported", answer)
        self.assertNotIn("Gamma", answer)
        self.assertEqual(events[-1]["sources"], [source])
        self.assertEqual(session.listed_entities, ["Alpha", "Beta"])

    def test_catalog_provenance_accumulates_across_product_and_service_lists(self):
        products_url = "https://timely.test/products"
        services_url = "https://timely.test/services"
        recruitment = {
            "name": "Recruitment",
            "summary": "Build a precision-engineered recruitment ecosystem.",
            "document": "Recruitment\nBuild a precision-engineered recruitment ecosystem.",
            "source_url": products_url,
            "entity_type": "product",
            "organization": "Timely Health",
            "source_domain": "timely.test",
            "page_identity": "timely.test/products",
            "section_hierarchy": "Recruitment",
            "chunk_number": 2,
            "chunk_id": "",
        }
        service = {
            "name": "Home Diagnostics",
            "summary": "Trusted lab services with sample collection at home.",
            "document": "Home Diagnostics\nTrusted lab services with sample collection at home.",
            "source_url": services_url,
            "entity_type": "service",
            "organization": "Timely Health",
            "source_domain": "timely.test",
            "page_identity": "timely.test/services",
            "section_hierarchy": "Home Diagnostics",
            "chunk_number": 4,
            "chunk_id": "",
        }
        session = engine.ChatSession()
        widget_chat._remember(
            session,
            "list all products",
            "The indexed catalog lists 1 entry:\n- Recruitment: Build a precision-engineered recruitment ecosystem.",
            "",
            "list",
            section_headings=["Recruitment"],
            section_sources={"Recruitment": products_url},
            catalog_entries=[recruitment],
        )
        widget_chat._remember(
            session,
            "list all services",
            "The indexed catalog lists 1 entry:\n- Home Diagnostics: Trusted lab services with sample collection at home.",
            "",
            "list",
            section_headings=["Home Diagnostics"],
            section_sources={"Home Diagnostics": services_url},
            catalog_entries=[service],
        )

        self.assertIn("recruitment", session.entity_catalog)
        self.assertIn("home diagnostics", session.entity_catalog)
        self.assertEqual(session.organization, "Timely Health")
        self.assertEqual(session.listed_entities, ["Home Diagnostics"])
        self.assertEqual(
            session.entity_catalog["recruitment"][0]["chunk_number"], 2
        )

    def test_named_catalog_entity_resolves_before_ollama_and_keeps_source(self):
        source = "https://timely.test/products"
        entry = {
            "name": "Recruitment",
            "summary": "Build a precision-engineered recruitment ecosystem.",
            "document": "Recruitment\nBuild a precision-engineered recruitment ecosystem.",
            "source_url": source,
            "entity_type": "product",
            "organization": "Timely Health",
            "source_domain": "timely.test",
            "page_identity": "timely.test/products",
            "section_hierarchy": "Recruitment",
            "chunk_number": 2,
            "chunk_id": "",
        }
        session = engine.ChatSession(
            organization="Timely Health",
            entity_catalog={"recruitment": [entry]},
        )
        with patch.object(
            engine, "understand_question",
            side_effect=AssertionError("catalog entity lookup must precede planning"),
        ):
            standalone, _keys, intent, entity, organization, urls = (
                engine.prepare_chat_turn("what is recruitment?", session)
            )

        self.assertEqual(standalone, "what is recruitment?")
        self.assertEqual(intent, "detail")
        self.assertEqual(entity, "Recruitment")
        self.assertEqual(organization, "Timely Health")
        self.assertEqual(urls, [source])
        self.assertEqual(session.resolved_catalog_entity, entry)

    def test_listed_entity_keeps_its_organization_and_source_for_definition(self):
        timely_url = "https://www.timelyhealth.in/products"
        iryax_url = "https://iryax.com/recruitment"
        coworking = {
            "name": "Coworking Space",
            "summary": "Optimize your physical footprint with intuitive space management.",
            "document": (
                "Coworking Space\n"
                "SPACES Optimize your physical footprint with intuitive space management."
            ),
            "source_url": timely_url,
            "organization": "Timely Health",
            "chunk_number": 5,
        }
        recruitment = {
            "name": "Recruitment",
            "summary": "Manage job listings and applicant profiles.",
            "document": "Recruitment\nManage job listings and applicant profiles.",
            "source_url": iryax_url,
            "organization": "Iryax Global",
            "chunk_number": 0,
        }
        session = engine.ChatSession()
        widget_chat._remember(
            session,
            "list all products",
            "Offerings by indexed organization:\n"
            "Iryax Global:\n- Recruitment\n"
            "Timely Health:\n- Coworking Space",
            "",
            "list",
            section_headings=["Recruitment", "Coworking Space"],
            section_sources={
                "Recruitment": iryax_url,
                "Coworking Space": timely_url,
            },
            catalog_entries=[recruitment, coworking],
        )

        standalone, _keys, intent, entity, organization, sources = (
            engine.prepare_chat_turn("what is coworking space?", session)
        )

        self.assertEqual(standalone, "what is coworking space?")
        self.assertEqual(intent, "detail")
        self.assertEqual(entity, "Coworking Space")
        self.assertEqual(organization, "Timely Health")
        self.assertEqual(sources, [timely_url])
        self.assertEqual(
            session.entity_catalog["coworking space"][0]["organization"],
            "Timely Health",
        )

    def test_explicit_organization_switches_to_matching_listed_entity(self):
        timely = {
            "name": "Recruitment",
            "summary": "Timely Health recruitment summary.",
            "document": "Recruitment\nTimely Health recruitment summary.",
            "source_url": "https://www.timelyhealth.in/products",
            "organization": "Timely Health",
            "chunk_number": 2,
        }
        iryax = {
            "name": "Recruitment",
            "summary": "Iryax recruitment summary.",
            "document": "Recruitment\nIryax recruitment summary.",
            "source_url": "https://iryax.com/recruitment",
            "organization": "Iryax Global",
            "chunk_number": 3,
        }
        session = engine.ChatSession(
            organization="Timely Health",
            entity_catalog={"recruitment": [timely, iryax]},
        )
        with patch.object(engine, "_indexed_catalog_entries", return_value=[]):
            _question, _keys, intent, entity, organization, sources = (
                engine.prepare_chat_turn(
                    "What is Recruitment from Iryax?", session
                )
            )

        self.assertEqual(intent, "detail")
        self.assertEqual(entity, "Recruitment")
        self.assertEqual(organization, "Iryax Global")
        self.assertEqual(sources, [iryax["source_url"]])

    def test_followup_pronoun_resolves_to_active_catalog_entity(self):
        source = "https://timely.test/products"
        entry = {
            "name": "Recruitment",
            "summary": "Build a precision-engineered recruitment ecosystem.",
            "document": "Recruitment\nBuild a precision-engineered recruitment ecosystem.",
            "source_url": source,
            "entity_type": "product",
            "organization": "Timely Health",
            "chunk_number": 2,
        }
        session = engine.ChatSession(
            current_subject="Recruitment",
            active_entity="Recruitment",
            organization="Timely Health",
            entity_catalog={"recruitment": [entry]},
        )

        match = engine.resolve_catalog_entity("What are its features?", session)

        self.assertEqual(match["entry"], entry)

    def test_fresh_entity_query_uses_dynamic_indexed_catalog_entries(self):
        source = "https://new.example.test/products"
        entry = {
            "name": "New Offering",
            "summary": "Supports configurable workflows and approval tracking.",
            "document": "New Offering\nSupports configurable workflows and approval tracking.",
            "source_url": source,
            "entity_type": "product",
            "organization": "New Organization",
            "chunk_number": 5,
        }
        session = engine.ChatSession()
        with patch.object(engine, "_indexed_catalog_entries", return_value=[entry]), \
                patch.object(
                    engine, "understand_question",
                    side_effect=AssertionError("indexed entity lookup should precede planning"),
                ):
            _standalone, _keys, intent, entity, organization, urls = (
                engine.prepare_chat_turn("What is New Offering?", session)
            )

        self.assertEqual(intent, "detail")
        self.assertEqual(entity, "New Offering")
        self.assertEqual(organization, "New Organization")
        self.assertEqual(urls, [source])
        self.assertEqual(session.resolved_catalog_entity, entry)

    def test_named_catalog_entity_uses_dynamic_retrieval(self):
        source = "https://timely.test/products"
        entry = {
            "name": "Recruitment",
            "summary": "Build a precision-engineered recruitment ecosystem.",
            "document": "Recruitment\nBuild a precision-engineered recruitment ecosystem.",
            "source_url": source,
        }
        session = engine.ChatSession(
            organization="Timely Health",
            entity_catalog={"recruitment": [entry]},
        )
        context = (
            f"PAGE: Timely Health\nURL: {source}\nCONTENT:\n"
            "Recruitment supports configurable hiring workflows."
        )
        result = engine.Retrieval(
            context=context,
            sources=[source],
            organization="Timely Health",
        )
        with patch.object(
            widget_chat, "_retrieve", return_value=result
        ) as retrieve, patch.object(
            widget_chat, "_generate",
            return_value="Recruitment supports configurable hiring workflows.",
        ):
            events = list(widget_chat.iter_respond(session, "what is recruitment?"))

        retrieve.assert_called_once()
        self.assertEqual(retrieve.call_args.args[1], "detail")
        self.assertEqual(retrieve.call_args.args[2], [source])
        self.assertEqual(retrieve.call_args.args[3], "Recruitment")
        self.assertIn("configurable hiring workflows", events[-1]["answer"])
        self.assertEqual(events[-1]["sources"], [source])
        self.assertEqual(events[-1]["mode"], result.mode)

    def test_explicit_product_switch_does_not_prompt_with_previous_product_history(self):
        source = "https://iryax.com/attendance"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: One-Click Payroll\n"
            "Convert approved timesheets into payroll instantly."
        )
        session = engine.ChatSession(
            current_subject="Recruitment",
            active_entity="Recruitment",
            history=[
                {"role": "user", "content": "Explain Recruitment."},
                {"role": "assistant", "content": "Recruitment manages hiring."},
            ],
        )
        result = engine.Retrieval(
            context=context,
            sources=[source],
            organization="Iryax Global",
        )

        def switch_topic(_question, active_session):
            active_session.current_subject = "Payroll"
            active_session.active_entity = "Payroll"
            active_session.operation = "explanation"
            active_session.explicit_topic_change = True
            return (
                "Explain Payroll.",
                [],
                "detail",
                "Payroll",
                "Iryax Global",
                [source],
            )

        with patch.object(
            widget_chat, "prepare_chat_turn", side_effect=switch_topic
        ), patch.object(
            widget_chat, "_retrieve", return_value=result
        ), patch.object(
            widget_chat, "_generate",
            return_value="Payroll converts approved timesheets into payroll instantly.",
        ) as generate:
            events = list(
                widget_chat.iter_respond(session, "Now explain Payroll.")
            )

        self.assertEqual(generate.call_args.args[1], [])
        self.assertEqual(events[-1]["sources"], [source])
        self.assertIn("Payroll", events[-1]["answer"])

    def test_feature_query_falls_back_to_supported_product_evidence(self):
        source = "https://iryax.com/attendance"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: One-Click Payroll\n"
            "Convert approved timesheets into payroll instantly."
        )
        session = engine.ChatSession()
        result = engine.Retrieval(
            context=context,
            sources=[source],
            organization="Iryax Global",
        )

        def prepare_features(_question, active_session):
            active_session.operation = "features"
            active_session.current_subject = "Payroll"
            active_session.active_entity = "Payroll"
            return (
                "Features of Payroll",
                [],
                "detail",
                "Payroll",
                "Iryax Global",
                [source],
            )

        with patch.object(
            widget_chat, "prepare_chat_turn", side_effect=prepare_features
        ), patch.object(
            widget_chat, "_retrieve", return_value=result
        ), patch.object(
            widget_chat, "_generate", return_value=widget_chat.NOT_FOUND_REPLY
        ):
            events = list(
                widget_chat.iter_respond(session, "What are its features?")
            )

        self.assertIn("converts approved timesheets", events[-1]["answer"])
        self.assertEqual(events[-1]["sources"], [source])
        self.assertNotEqual(events[-1]["mode"], "NOT_FOUND")

    def test_ambiguous_catalog_entity_uses_organization_context_or_clarifies(self):
        timely = {
            "name": "Recruitment",
            "summary": "Timely indexed description for the recruitment entity.",
            "document": "Recruitment\nTimely indexed description for the recruitment entity.",
            "source_url": "https://timely.test/products",
            "organization": "Timely Health",
            "chunk_number": 2,
        }
        iryax = {
            "name": "Recruitment",
            "summary": "Iryax indexed description for the recruitment entity.",
            "document": "Recruitment\nIryax indexed description for the recruitment entity.",
            "source_url": "https://iryax.com/products",
            "organization": "Iryax",
            "chunk_number": 3,
        }
        ambiguous_session = engine.ChatSession(
            entity_catalog={"recruitment": [timely, iryax]}
        )
        self.assertTrue(
            engine.resolve_catalog_entity(
                "what is recruitment?", ambiguous_session
            )["ambiguous"]
        )

        timely_session = engine.ChatSession(
            organization="Timely Health",
            entity_catalog={"recruitment": [timely, iryax]},
        )
        resolved = engine.resolve_catalog_entity(
            "what is recruitment?", timely_session
        )
        self.assertEqual(resolved["entry"]["source_url"], timely["source_url"])

        with patch.object(engine, "_indexed_catalog_entries", return_value=[]):
            explicit = engine.resolve_catalog_entity(
                "what is recruitment at Iryax?", timely_session
            )
        self.assertEqual(explicit["entry"]["source_url"], iryax["source_url"])

    def test_explicit_topic_change_discards_previous_entity(self):
        session = engine.ChatSession(
            active_entity="Old Topic",
            operation="explanation",
            referenced_entities=["Old Topic"],
        )
        plan = {
            "standalone_question": "Explain the new service",
            "intent": "detail",
            "active_entity": "New Service",
            "operation": "explanation",
            "organization": "",
            "explicit_topic_change": True,
            "referenced_entities": ["New Service"],
            "source_urls": [],
        }
        with patch.object(engine, "understand_question", return_value=plan):
            _standalone, _keys, _intent, entity, _organization, _urls = (
                engine.prepare_chat_turn("Now explain a new service", session)
            )
        self.assertEqual(entity, "New Service")


    def test_entity_excerpt_recovers_false_fallback(self):
        context = (
            "PAGE: Products\nURL: https://example.test/products\nCONTENT:\n"
            "Payroll\nSystems seamlessly manage payroll, compliance, and employee operations."
        )
        excerpt = widget_chat._entity_excerpt(context, "Payroll")
        self.assertIn("Payroll", excerpt)
        self.assertIn("compliance", excerpt)

    def test_detail_fallback_paraphrases_supported_entity_actions(self):
        source = "https://iryax.com/recruitment"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Modular Recruitment Command\n"
            "Manage job listings, parsed applicant profiles, calendar invite "
            "timeslots, feedback scorecards, and clinical assessment evaluations "
            "in one unified screen."
        )
        answer, sources = widget_chat._verified_entity_definition(
            context,
            [source],
            "Recruitment",
            "Iryax Global",
        )
        self.assertIn("helps manage job listings", answer)
        self.assertIn("applicant profiles", answer)
        self.assertEqual(sources, [source])

    def test_detail_fallback_rejects_call_to_action_as_a_definition(self):
        source = "https://iryax.com/camp"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Medical Camps\n"
            "Start organizing your medical camps today."
        )

        answer, sources = widget_chat._verified_entity_definition(
            context,
            [source],
            "Medical Camps",
            "Iryax Global",
        )

        self.assertEqual(answer, "")
        self.assertEqual(sources, [])

    def test_detail_fallback_uses_entity_path_when_section_heading_is_generic(self):
        source = "https://iryax.com/recruitment"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Don't waste time typing\n"
            "Automatic data importing means less typing.\n"
            "SECTION: Everything, Integrated.\n"
            "Manage job listings, parsed applicant profiles, calendar invite "
            "timeslots, feedback scorecards, and clinical assessment evaluations "
            "in one unified screen."
        )

        answer, sources = widget_chat._verified_entity_definition(
            context,
            [source],
            "Recruitment",
            "Iryax Global",
        )

        self.assertIn("Recruitment helps manage job listings", answer)
        self.assertIn("applicant profiles", answer)
        self.assertEqual(sources, [source])
        self.assertEqual(
            widget_chat._answer_quality_issues(
                "What is Recruitment?",
                answer,
                sources,
                context,
                entity="Recruitment",
            ),
            [],
        )

    def test_detail_fallback_uses_verified_product_source_when_slug_differs(self):
        source = "https://iryax.com/camp"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Camp Management & Operations\n"
            "Create camps, coordinate volunteers, register patients, and "
            "track health metrics all in one place."
        )

        self.assertEqual(
            widget_chat._verified_entity_definition(
                context, [source], "Medical Camps", "Iryax Global"
            ),
            ("", []),
        )

        answer, sources = widget_chat._verified_entity_definition(
            context,
            [source],
            "Medical Camps",
            "Iryax Global",
            related_product_sources=[source],
        )

        self.assertEqual(
            answer,
            "Medical Camps helps users create camps, coordinate volunteers, "
            "register patients, and track health metrics all in one place.",
        )
        self.assertEqual(sources, [source])
        issues = widget_chat._answer_quality_issues(
            "What is Medical Camps?",
            answer,
            sources,
            context,
            entity="Medical Camps",
        )
        self.assertFalse(any(
            "does not directly define" in issue
            or "does not identify the requested subject" in issue
            for issue in issues
        ))

    def test_definition_uses_short_descriptive_evidence_and_rejects_price_labels(self):
        product_url = "https://www.timelyhealth.in/products"
        product_record = (
            "Coworking Space\n"
            "SPACES Optimize your physical footprint with intuitive space management.",
            {
                "source_url": product_url,
                "page_title": "Timely Health",
                "page_category": "products",
                "section_heading": "Coworking Space",
                "_distance": 0.2,
            },
        )
        context, sources = engine.build_context(
            [product_record],
            question="What is Coworking Space?",
            operation="explanation",
        )
        answer, cited = widget_chat._verified_entity_definition(
            context, sources, "Coworking Space", "Timely Health"
        )

        self.assertEqual(
            answer,
            "Coworking Space helps optimize your physical footprint with intuitive space management.",
        )
        self.assertEqual(cited, [product_url])

        price_url = "https://iryax.com/price"
        price_context = (
            f"PAGE: Iryax Global\nURL: {price_url}\nCONTENT:\n"
            "SECTION: - Payroll - Full Access\n"
            "- Payroll - Full Access\n"
            "- Medical Camps - Full Access\n"
            "- Coworking Space - Full Access"
        )
        self.assertEqual(
            widget_chat._verified_entity_definition(
                price_context, [price_url], "Coworking Space", "Iryax Global"
            ),
            ("", []),
        )

    def test_pricing_label_filter_covers_dynamically_named_entities(self):
        source = "https://iryax.com/price"
        for entity in ("Coworking Space", "Payroll"):
            record = (
                f"- {entity} - Full Access",
                {
                    "source_url": source,
                    "page_category": "price",
                    "content_type": "card",
                    "section_heading": f"- {entity} - Full Access",
                },
            )
            self.assertTrue(
                engine._is_pricing_label_record(
                    f"What is {entity}?", record[0], record[1]
                )
            )
            self.assertTrue(
                engine._is_auxiliary_detail_record(
                    f"What is {entity}?", record[0], record[1]
                )
            )
            self.assertFalse(
                engine._is_pricing_label_record(
                    f"What is the price of {entity}?", record[0], record[1]
                )
            )

    def test_detail_retrieval_uses_listed_description_over_weak_price_match(self):
        catalog_url = "https://www.timelyhealth.in/products"
        price_url = "https://iryax.com/price"
        descriptions = {
            "Coworking Space": (
                "Optimize your physical footprint with intuitive space management."
            ),
            "Payroll": (
                "Seamlessly manage payroll, compliance, and employee operations."
            ),
        }
        for entity, description_text in descriptions.items():
            description = (
                f"{entity}\n{description_text}",
                {
                    "source_url": catalog_url,
                    "page_title": "Timely Health",
                    "page_category": "products",
                    "section_heading": entity,
                    "chunk_number": 5,
                },
            )
            price_label = (
                f"- {entity} - Full Access",
                {
                    "source_url": price_url,
                    "page_title": "Iryax Global",
                    "page_category": "price",
                    "content_type": "card",
                    "section_heading": f"- {entity} - Full Access",
                    "_distance": 0.1,
                },
            )
            with patch.object(engine, "get_collection", return_value=object()), \
                    patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                    patch.object(
                        engine, "semantic_records", return_value=[price_label]
                    ), patch.object(
                        engine, "_exact_entity_records",
                        return_value=([price_label], []),
                    ), patch.object(
                        engine, "page_records", return_value=[]
                    ), patch.object(
                        engine, "all_page_records",
                        side_effect=lambda _collection, url: (
                            [description] if url == catalog_url else [price_label]
                        ),
                    ):
                result = engine.retrieve(
                    f"What is {entity}?",
                    intent="detail",
                    preferred_urls=[catalog_url],
                    entity=entity,
                    operation="explanation",
                    organization="Timely Health",
                )

            self.assertEqual(result.sources, [catalog_url])
            self.assertIn(description_text, result.context)
            self.assertNotIn("Full Access", result.context)

    def test_detail_entity_resolution_ignores_stale_organization(self):
        session = engine.ChatSession(
            current_subject="Timely Health",
            organization="Timely Health",
        )
        for entity in ("Recruitment", "Payroll"):
            match = engine.resolve_catalog_entity(f"What is {entity}?", session)
            self.assertFalse(match.get("ambiguous", False))
            self.assertIn(engine.page_host(match["entry"]["source_url"]), {"iryax.com"})

    def test_catalog_list_clears_stale_entity_and_organization(self):
        session = engine.ChatSession(
            current_subject="Payroll",
            active_entity="Payroll",
            organization="Iryax Global",
        )
        standalone, _keys, intent, entity, organization, urls = (
            engine.prepare_chat_turn("list all products", session)
        )
        self.assertEqual(standalone.casefold(), "list all products")
        self.assertEqual(intent, "list")
        self.assertEqual(entity, "")
        self.assertEqual(organization, "")
        self.assertEqual(len(urls), 2)

    def test_brief_followup_rewrites_to_active_entity(self):
        session = engine.ChatSession(
            current_subject="Payroll",
            active_entity="Payroll",
            organization="Iryax Global",
            resolved_entity_sources=["https://iryax.com/attendance"],
        )
        standalone, _keys, intent, entity, organization, urls = (
            engine.prepare_chat_turn("explain in brief", session)
        )
        self.assertIn("Payroll", standalone)
        self.assertEqual(intent, "detail")
        self.assertEqual(entity, "Payroll")
        self.assertEqual(organization, "Iryax Global")
        self.assertEqual(urls, ["https://iryax.com/attendance"])

    def test_quality_check_does_not_consume_a_predicate_as_a_domain_suffix(self):
        source = "https://iryax.com/attendance"
        context = (
            f"PAGE: Iryax Global\nURL: {source}\nCONTENT:\n"
            "SECTION: Timesheets approved! Now what?\n"
            "Convert approved timesheets into payroll instantly."
        )
        answer = (
            "Payroll on iryax.com converts approved timesheets into payroll instantly."
        )
        issues = widget_chat._answer_quality_issues(
            "Briefly explain Payroll.",
            answer,
            [source],
            context,
            entity="Payroll",
        )

        self.assertNotIn(
            "The first sentence does not identify the requested subject.",
            issues,
        )
        self.assertTrue(
            widget_chat._has_entity_explanation(
                "Payroll on Iryax Global converts approved timesheets into payroll.",
                "Payroll",
            )
        )

    def test_catalog_render_separates_publishers_without_marketing_summaries(self):
        result = engine.Retrieval(
            catalog_entries=[
                {
                    "name": "Recruitment",
                    "summary": "Build hiring workflows and applicant pipelines.",
                    "document": "Recruitment\nBuild hiring workflows and applicant pipelines.",
                    "source_url": "https://iryax.com/recruitment",
                    "organization": "Iryax Global",
                },
                {
                    "name": "Recruitment",
                    "summary": "A recruitment ecosystem for enterprise teams.",
                    "document": "Recruitment\nA recruitment ecosystem for enterprise teams.",
                    "source_url": "https://www.timelyhealth.in/products",
                    "organization": "Timely Health",
                    "detail_verified": False,
                },
                {
                    "name": "Are you ready?",
                    "summary": "Join today and manage your operations seamlessly.",
                    "document": "Are you ready?\nJoin today and manage your operations seamlessly.",
                    "source_url": "https://iryax.com/products",
                    "organization": "Iryax Global",
                },
            ]
        )
        answer, sources = widget_chat._render_catalog_entries(result)
        self.assertIn("Iryax Global:", answer)
        self.assertIn("Timely Health:", answer)
        self.assertNotIn("Are you ready?", answer)
        self.assertIn("- Recruitment", answer)
        self.assertNotIn("A recruitment ecosystem for enterprise teams.", answer)
        self.assertEqual(
            set(sources),
            {"https://iryax.com/recruitment", "https://www.timelyhealth.in/products"},
        )


if __name__ == "__main__":
    unittest.main()
