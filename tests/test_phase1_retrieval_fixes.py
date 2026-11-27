"""Regression tests for safe intent-aware retrieval changes.

These tests use mocks; they never open or mutate the persistent Chroma index.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.rag import engine
from scripts.evaluate_phase2 import score_row


class RetrievalFixTests(unittest.TestCase):
    def test_planner_url_hint_does_not_hide_semantic_evidence(self):
        correct = "https://iryax.com/camp"
        wrong = "https://iryax.com/unrelated"
        row = (
            "Medical camps coordinate local health screenings and community outreach programs.",
            {"source_url": correct, "page_title": "Medical Camps",
             "section_heading": "Medical Camps", "_distance": 0.18},
        )
        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[row]), \
                patch.object(engine, "page_records", return_value=[]):
            result = engine.retrieve(
                "What do medical camps coordinate?",
                intent="general", preferred_urls=[wrong],
            )
        self.assertIn("health screenings", result.context)
        self.assertIn(correct, result.sources)

    def test_explicit_source_lock_restricts_other_urls(self):
        correct = "https://iryax.com/camp"
        wrong = "https://iryax.com/unrelated"
        row = (
            "Medical camps coordinate local health screenings and community outreach programs.",
            {"source_url": correct, "page_title": "Medical Camps",
             "section_heading": "Medical Camps", "_distance": 0.18},
        )
        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[row]), \
                patch.object(engine, "page_records", return_value=[]):
            result = engine.retrieve(
                "What do medical camps coordinate?", intent="general",
                preferred_urls=[wrong], source_lock=True,
            )
        self.assertNotIn(correct, result.sources)

    def test_strong_semantic_paraphrase_survives_zero_word_overlap(self):
        row = (
            "Medical camps coordinate neighborhood screenings and community outreach programs.",
            {"source_url": "https://iryax.com/camp", "page_title": "Medical Camps",
             "section_heading": "Medical Camps", "_distance": 0.18},
        )
        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[row]):
            result = engine.retrieve(
                "How can residents access local health events?", intent="general",
            )
        self.assertIn("neighborhood screenings", result.context)

    def test_weak_unrelated_semantic_match_is_rejected(self):
        row = (
            "Medical camps coordinate neighborhood screenings and community outreach programs.",
            {"source_url": "https://iryax.com/camp", "page_title": "Medical Camps",
             "section_heading": "Medical Camps", "_distance": 0.65},
        )
        with patch.object(engine, "get_collection", return_value=object()), \
                patch.object(engine, "embed_query", return_value=[0.1, 0.2]), \
                patch.object(engine, "semantic_records", return_value=[row]):
            result = engine.retrieve(
                "How are quantum rockets manufactured?", intent="general",
            )
        self.assertEqual(result.sources, [])

    def test_unrelated_about_page_is_not_a_source_hint(self):
        fake = SimpleNamespace(get=lambda **_kwargs: {
            "documents": ["We provide healthcare support to families."],
            "metadatas": [{"source_url": "https://iryax.com/about",
                           "page_title": "About Iryax", "page_category": "about",
                           "section_heading": "Our Mission"}],
        })
        with patch.object(engine, "get_collection", return_value=fake):
            self.assertEqual(engine._indexed_page_hints("Neptune orbital velocity"), [])

    def test_feature_bonus_applies_without_pricing_question(self):
        row = (
            "Payroll features include employee records and attendance processing.",
            {"source_url": "https://iryax.com/attendance", "section_heading": "Overview",
             "_distance": 0.2},
        )
        features = engine._rerank_scored(
            "What are the capabilities of Payroll?", [row], operation="features",
        )[0][0]
        benefits = engine._rerank_scored(
            "What are the capabilities of Payroll?", [row], operation="benefits",
        )[0][0]
        self.assertGreaterEqual(features - benefits, 3)


class HoldoutScoringTests(unittest.TestCase):
    def test_matching_url_with_wrong_facts_fails(self):
        source = "https://iryax.com/attendance"
        case = {"sources": [source], "facts": ["approved timesheets"]}
        response = {"sources": [source], "mode": "SEMANTIC", "terminal_event": True}
        self.assertFalse(score_row(case, {**response, "answer": "The dashboard is available."})["passed"])
        self.assertTrue(score_row(case, {**response, "answer": "It converts approved timesheets."})["passed"])

    def test_missing_terminal_event_fails(self):
        self.assertFalse(score_row(
            {"sources": [], "facts": ["hello"]},
            {"answer": "hello", "sources": [], "mode": "SEMANTIC", "terminal_event": False},
        )["passed"])


if __name__ == "__main__":
    unittest.main()
