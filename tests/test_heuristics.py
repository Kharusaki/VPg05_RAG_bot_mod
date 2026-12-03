"""Юнит-тесты эвристик без обращения к сети и Pinecone.

Запуск:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from rag_agent import (
    _content_to_text,
    chunk_text,
    extract_urls,
    extract_user_facts,
    is_web_search_request,
    remove_urls,
    web_query_from_request,
)
from vector_store import safe_namespace


class UrlHeuristicsTest(unittest.TestCase):
    def test_extract_urls_normalizes_and_deduplicates(self) -> None:
        text = (
            "Смотри https://example.com/page?x=1, и ещё "
            "https://example.com/page?x=1. А также www.python.org."
        )
        self.assertEqual(
            extract_urls(text),
            ["https://example.com/page?x=1", "https://www.python.org"],
        )

    def test_remove_urls_keeps_question(self) -> None:
        text = "Что здесь написано? https://example.com/article"
        self.assertEqual(remove_urls(text), "Что здесь написано?")

    def test_extract_urls_ignores_plain_text(self) -> None:
        self.assertEqual(extract_urls("Просто текст без ссылок"), [])


class UserFactsTest(unittest.TestCase):
    def test_extracts_russian_facts(self) -> None:
        text = (
            "Меня зовут Алексей. Я живу в Москве. "
            "Мне 32 года. Я люблю Python."
        )
        facts = extract_user_facts(text)
        types = {fact_type for _, fact_type in facts}
        self.assertIn("name", types)
        self.assertIn("location", types)
        self.assertIn("age", types)
        self.assertIn("preference", types)

    def test_extracts_english_facts(self) -> None:
        text = "My name is Alice. I live in London. I love tea."
        facts = extract_user_facts(text)
        self.assertEqual(
            [fact_type for _, fact_type in facts],
            ["name", "location", "preference"],
        )

    def test_does_not_save_questions(self) -> None:
        self.assertEqual(extract_user_facts("Как меня зовут?"), [])

    def test_deduplicates_repeated_facts(self) -> None:
        text = "Я живу в Москве. Я живу в Москве."
        self.assertEqual(len(extract_user_facts(text)), 1)


class ChunkingTest(unittest.TestCase):
    def test_splits_long_text_with_overlap(self) -> None:
        text = "Предложение номер один. " * 200
        chunks = chunk_text(text, chunk_size=300, overlap=50)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 300 for chunk in chunks))

    def test_empty_text(self) -> None:
        self.assertEqual(chunk_text("   ", chunk_size=300, overlap=50), [])

    def test_invalid_overlap(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("текст", chunk_size=100, overlap=100)


class NamespaceTest(unittest.TestCase):
    def test_sanitizes_user_id(self) -> None:
        self.assertEqual(
            safe_namespace("user/123 привет", prefix="user-facts-"),
            "user-facts-user-123",
        )

    def test_empty_user_id(self) -> None:
        self.assertEqual(safe_namespace("", prefix="user-facts-"), "user-facts-anonymous")


class WebSearchIntentTest(unittest.TestCase):
    def test_detects_explicit_web_search(self) -> None:
        for text in (
            "Найди в интернете график новогодних каникул в январе 2027",
            "Поищи, пожалуйста, в сети последние новости",
            "Погугли курс биткоина",
            "Search the web for Python tutorials",
            "Что пишут в интернете о новом iPhone?",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_web_search_request(text))

    def test_does_not_trigger_on_knowledge_base_questions(self) -> None:
        for text in (
            "Что известно о Джимми Хендриксе?",
            "Найди в базе знаний факты о музыкантах",
            "Какая погода в Москве?",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_web_search_request(text))

    def test_cleans_search_query(self) -> None:
        self.assertEqual(
            web_query_from_request(
                "Найди в интернете график новогодних каникул в январе 2027"
            ),
            "график новогодних каникул в январе 2027",
        )
        self.assertEqual(
            web_query_from_request("Search the web for Python tutorials"),
            "Python tutorials",
        )
        self.assertEqual(
            web_query_from_request("Поищи, пожалуйста, в сети новости"),
            "новости",
        )


class ContentTest(unittest.TestCase):
    def test_content_blocks(self) -> None:
        content = [
            {"type": "text", "text": "Привет"},
            {"type": "text", "text": "мир"},
        ]
        self.assertEqual(_content_to_text(content), "Привет\nмир")

    def test_content_string(self) -> None:
        self.assertEqual(_content_to_text("  ответ  "), "ответ")


if __name__ == "__main__":
    unittest.main()
