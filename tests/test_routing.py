"""Тесты маршрутизации: прямой веб-поиск без Pinecone."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag_agent import RAGAgent


def make_agent() -> RAGAgent:
    """Создать агент без Pinecone и сети, чтобы проверить маршрут запроса."""
    agent = RAGAgent.__new__(RAGAgent)
    agent.settings = SimpleNamespace(
        request_timeout=10,
        top_k=5,
        pinecone_namespace="__default__",
        user_namespace_prefix="user-facts-",
    )
    agent.store = Mock()
    agent.store.search = Mock(
        side_effect=AssertionError("Pinecone не должен вызываться")
    )
    agent._agent = Mock()
    agent._agent.invoke.return_value = {
        "messages": [{"content": "Ответ по результатам поиска"}]
    }
    return agent


WEB_RESULT = {
    "status": "ok",
    "query": "график новогодних каникул в январе 2027",
    "providers": ["Wikipedia (ru)"],
    "results": [
        {
            "title": "Новогодние каникулы",
            "url": "https://example.com/holidays",
            "snippet": "В январе 2027 года ожидаются каникулы.",
            "provider": "Wikipedia",
        }
    ],
}


class DirectWebRoutingTest(unittest.TestCase):
    @patch("rag_agent.web_search")
    def test_explicit_web_search_skips_pinecone(self, web_mock: Mock) -> None:
        web_mock.return_value = WEB_RESULT
        agent = make_agent()

        reply = agent.ask_with_sources(
            "Найди в интернете график новогодних каникул в январе 2027",
            user_id="user-1",
            thread_id="thread-1",
        )

        self.assertEqual(reply.text, "Ответ по результатам поиска")
        self.assertEqual(reply.hits, [])
        agent.store.search.assert_not_called()
        web_mock.assert_called_once_with(
            "график новогодних каникул в январе 2027",
            timeout=10,
        )

        prompt = agent._agent.invoke.call_args.args[0]["messages"][0]["content"]
        self.assertIn("https://example.com/holidays", prompt)
        self.assertIn("Pinecone не использовался", prompt)

        context = agent._agent.invoke.call_args.kwargs["context"]
        self.assertTrue(context.skip_knowledge_base)

    @patch("rag_agent.web_search")
    def test_normal_question_uses_pinecone(self, web_mock: Mock) -> None:
        agent = make_agent()
        agent.store.search = Mock(return_value=[])

        agent.ask_with_sources("Что известно о Джимми Хендриксе?")

        web_mock.assert_not_called()
        agent.store.search.assert_called_once()

        prompt = agent._agent.invoke.call_args.args[0]["messages"][0]["content"]
        self.assertIn("Контекст из Pinecone", prompt)

        context = agent._agent.invoke.call_args.kwargs["context"]
        self.assertFalse(context.skip_knowledge_base)


if __name__ == "__main__":
    unittest.main()
