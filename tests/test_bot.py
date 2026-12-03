"""Тесты вспомогательных функций Telegram-бота."""

from __future__ import annotations

import unittest

from bot import split_telegram_text, thread_id_for


class TelegramTextTest(unittest.TestCase):
    def test_short_text_stays_single_chunk(self) -> None:
        self.assertEqual(split_telegram_text("Привет, мир!"), ["Привет, мир!"])

    def test_empty_text_returns_empty_list(self) -> None:
        self.assertEqual(split_telegram_text("   \n  "), [])

    def test_long_text_is_split_within_limit(self) -> None:
        text = " ".join(
            f"Это предложение номер {index} с небольшим количеством текста."
            for index in range(80)
        )
        chunks = split_telegram_text(text, limit=120)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk for chunk in chunks))
        self.assertTrue(all(len(chunk) <= 120 for chunk in chunks))
        self.assertEqual(" ".join(chunks), " ".join(text.split()))

    def test_long_word_is_hard_split(self) -> None:
        text = "x" * 250
        chunks = split_telegram_text(text, limit=100)

        self.assertEqual([len(chunk) for chunk in chunks], [100, 100, 50])

    def test_prefers_paragraph_boundary(self) -> None:
        first = "Первый абзац. " * 10
        second = "Второй абзац. " * 10
        chunks = split_telegram_text(first + "\n\n" + second, limit=200)

        self.assertTrue(chunks[0].startswith("Первый абзац"))
        self.assertTrue(any(chunk.startswith("Второй абзац") for chunk in chunks[1:]))

    def test_invalid_limit(self) -> None:
        with self.assertRaises(ValueError):
            split_telegram_text("текст", limit=0)


class TelegramIdsTest(unittest.TestCase):
    def test_thread_id_depends_on_chat(self) -> None:
        self.assertEqual(thread_id_for(123456), "tg-chat-123456")
        self.assertNotEqual(thread_id_for(1), thread_id_for(2))


if __name__ == "__main__":
    unittest.main()
