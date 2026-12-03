"""Тесты PineconeManager без обращения к реальной сети.

Проверяются косинусное сходство, фильтрация дубликатов, поддержка
``OPENAI_BASE_URL`` и удаление служебных полей из сохраняемых данных.

Запуск:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import Mock, patch

from pinecone_manager import (
    DEFAULT_SIMILARITY_THRESHOLD,
    PineconeManager,
    cosine_similarity,
)


def make_manager(
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    update_on_similarity: bool = True,
) -> PineconeManager:
    """Создать менеджер с поддельным document-индексом."""
    manager = PineconeManager.__new__(PineconeManager)
    manager.similarity_threshold = threshold
    manager.update_on_similarity = update_on_similarity
    manager.namespace = "test-namespace"
    manager.is_document_index = True
    manager.text_field = "chunk_text"
    manager.embed_field = "chunk_text"
    manager.dimension = 3
    manager.embedding_dimensions = 3
    manager.openai_model = "text-embedding-3-small"
    manager.index = Mock()
    manager.index.documents = Mock()
    manager.index.documents.search = Mock(return_value={"matches": []})
    manager.index.documents.upsert = Mock()
    return manager


class CosineSimilarityTest(unittest.TestCase):
    def test_identical_vectors(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)

    def test_orthogonal_vectors(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_opposite_vectors(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0)

    def test_zero_vector(self) -> None:
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)

    def test_different_lengths(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity([1.0], [1.0, 2.0])


class SimilarityFilteringTest(unittest.TestCase):
    def test_similar_document_is_updated(self) -> None:
        manager = make_manager()
        manager.index.documents.search.return_value = {
            "matches": [
                {
                    "_id": "old-id",
                    "_score": 0.7463,
                    "chunk_text": "Хочу на Марс",
                    "kind": "user_message",
                    "created_at": "2026-01-01T00:00:00+00:00",
                }
            ]
        }

        result = manager.upsert_document(
            "Я полечу на Марс",
            metadata={"user_id": "42", "kind": "user_message"},
            namespace="test-namespace",
        )

        self.assertEqual(result["action"], "updated")
        self.assertEqual(result["existing_id"], "old-id")
        self.assertEqual(result["id"], "old-id")
        self.assertAlmostEqual(result["similarity_score"], 0.7463)
        manager.index.documents.upsert.assert_called_once()
        document = manager.index.documents.upsert.call_args.kwargs["documents"][0]
        self.assertEqual(document["_id"], "old-id")
        self.assertEqual(document["chunk_text"], "Я полечу на Марс")
        self.assertEqual(document["created_at"], "2026-01-01T00:00:00+00:00")
        self.assertIn("updated_at", document)

    def test_new_document_is_inserted(self) -> None:
        manager = make_manager()
        manager.index.documents.search.return_value = {"matches": []}

        result = manager.upsert_document(
            "Я люблю пиццу",
            metadata={"user_id": "42"},
            namespace="test-namespace",
        )

        self.assertEqual(result["action"], "inserted")
        self.assertIsNone(result["existing_id"])
        manager.index.documents.upsert.assert_called_once()
        document = manager.index.documents.upsert.call_args.kwargs["documents"][0]
        self.assertEqual(document["_id"], result["id"])
        self.assertEqual(document["chunk_text"], "Я люблю пиццу")

    def test_high_similarity_can_be_skipped(self) -> None:
        manager = make_manager(update_on_similarity=False)
        manager.index.documents.search.return_value = {
            "matches": [
                {
                    "_id": "old-id",
                    "_score": 0.9,
                    "chunk_text": "Хочу на Марс",
                }
            ]
        }

        result = manager.upsert_document(
            "Я полечу на Марс",
            metadata={"user_id": "42"},
            namespace="test-namespace",
        )

        self.assertEqual(result["action"], "skipped")
        self.assertEqual(result["existing_id"], "old-id")
        manager.index.documents.upsert.assert_not_called()

    def test_threshold_boundary_counts_as_duplicate(self) -> None:
        manager = make_manager(threshold=0.5)
        manager.index.documents.search.return_value = {
            "matches": [{"_id": "old-id", "_score": 0.5, "chunk_text": "Хочу на Марс"}]
        }

        result = manager.upsert_document(
            "Я полечу на Марс",
            metadata={"user_id": "42"},
            namespace="test-namespace",
        )

        self.assertEqual(result["action"], "updated")

    def test_check_similarity_false_always_inserts(self) -> None:
        manager = make_manager()
        manager.index.documents.search.return_value = {
            "matches": [{"_id": "old-id", "_score": 0.99, "chunk_text": "Хочу на Марс"}]
        }

        result = manager.upsert_document(
            "Я полечу на Марс",
            metadata={"user_id": "42"},
            namespace="test-namespace",
            check_similarity=False,
        )

        self.assertEqual(result["action"], "inserted")
        manager.index.documents.search.assert_not_called()

    def test_service_bot_fields_are_not_saved(self) -> None:
        manager = make_manager()
        manager.index.documents.search.return_value = {"matches": []}

        manager.upsert_document(
            "Хочу на Марс",
            metadata={
                "user_id": "42",
                "bot_response": "Ответ бота, который нельзя сохранять",
                "assistant_response": "Ещё один служебный ответ",
            },
            namespace="test-namespace",
        )

        document = manager.index.documents.upsert.call_args.kwargs["documents"][0]
        self.assertNotIn("bot_response", document)
        self.assertNotIn("assistant_response", document)
        self.assertEqual(document["user_id"], "42")

    def test_empty_text_is_rejected(self) -> None:
        manager = make_manager()
        with self.assertRaises(ValueError):
            manager.upsert_document("   ", namespace="test-namespace")


class OpenAIConfigTest(unittest.TestCase):
    def _fake_pc(self) -> Mock:
        pc = Mock()
        pc.list_indexes.return_value = ["test-index"]
        pc.describe_index.return_value = {
            "dimension": 3,
            "metric": "cosine",
        }
        pc.Index.return_value = Mock()
        return pc

    def test_openai_base_url_is_read_from_env(self) -> None:
        fake_pc = self._fake_pc()
        with (
            patch("pinecone_manager.Pinecone", return_value=fake_pc),
            patch("pinecone_manager.OpenAI") as openai_cls,
            patch.dict(
                os.environ,
                {"OPENAI_BASE_URL": "https://example.test/v1"},
                clear=False,
            ),
        ):
            manager = PineconeManager(
                api_key="pinecone-key",
                index_name="test-index",
                openai_api_key="openai-key",
            )
            manager._build_openai_client()

        self.assertEqual(manager.openai_base_url, "https://example.test/v1")
        openai_cls.assert_called_once()
        self.assertEqual(
            openai_cls.call_args.kwargs["base_url"],
            "https://example.test/v1",
        )
        self.assertEqual(openai_cls.call_args.kwargs["api_key"], "openai-key")
        self.assertFalse(manager.is_document_index)

    def test_explicit_base_url_wins_over_env(self) -> None:
        fake_pc = self._fake_pc()
        with (
            patch("pinecone_manager.Pinecone", return_value=fake_pc),
            patch.dict(
                os.environ,
                {"OPENAI_BASE_URL": "https://env.test/v1"},
                clear=False,
            ),
        ):
            manager = PineconeManager(
                api_key="pinecone-key",
                index_name="test-index",
                openai_api_key="openai-key",
                openai_base_url="https://explicit.test/v1",
            )

        self.assertEqual(manager.openai_base_url, "https://explicit.test/v1")

    def test_threshold_validation(self) -> None:
        fake_pc = self._fake_pc()
        with patch("pinecone_manager.Pinecone", return_value=fake_pc):
            with self.assertRaises(ValueError):
                PineconeManager(
                    api_key="pinecone-key",
                    index_name="test-index",
                    similarity_threshold=1.5,
                )


if __name__ == "__main__":
    unittest.main()
