"""Тесты вспомогательных функций Telegram-бота."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bot
from bot import (
    build_user_metadata,
    memory_namespace_for,
    split_telegram_text,
    thread_id_for,
)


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

    def test_memory_namespace_uses_user_id(self) -> None:
        self.assertEqual(memory_namespace_for("42"), "user-facts-42")
        self.assertEqual(
            memory_namespace_for("user/42 привет"),
            "user-facts-user-42",
        )


def make_message(
    user: object | None,
    chat_id: int = 100,
    message_id: int = 1,
) -> SimpleNamespace:
    """Создать минимальную замену aiogram.Message для тестов."""
    return SimpleNamespace(
        from_user=user,
        chat=SimpleNamespace(id=chat_id, type="private"),
        message_id=message_id,
        text="",
    )


class UserMetadataTest(unittest.TestCase):
    def test_first_name_only(self) -> None:
        user = SimpleNamespace(
            id=42,
            first_name="Иван",
            last_name=None,
            username=None,
            is_bot=False,
        )
        metadata = build_user_metadata(make_message(user), "Привет")

        self.assertEqual(metadata["display_name"], "Иван")
        self.assertEqual(metadata["first_name"], "Иван")
        self.assertNotIn("last_name", metadata)
        self.assertNotIn("username", metadata)

    def test_no_name_falls_back_to_user_id(self) -> None:
        user = SimpleNamespace(
            id=42,
            first_name=None,
            last_name=None,
            username=None,
            is_bot=False,
        )
        metadata = build_user_metadata(make_message(user), "Привет")

        self.assertEqual(metadata["display_name"], "user 42")
        self.assertEqual(metadata["user_id"], "42")
        self.assertNotIn("first_name", metadata)
        self.assertNotIn("last_name", metadata)

    def test_username_only(self) -> None:
        user = SimpleNamespace(
            id=42,
            first_name=None,
            last_name=None,
            username="alice",
            is_bot=False,
        )
        metadata = build_user_metadata(make_message(user), "Привет")

        self.assertEqual(metadata["display_name"], "@alice")
        self.assertEqual(metadata["username"], "alice")

    def test_no_from_user_falls_back_to_chat_id(self) -> None:
        metadata = build_user_metadata(make_message(None, chat_id=777), "Привет")

        self.assertEqual(metadata["display_name"], "777")
        self.assertEqual(metadata["chat_id"], "777")
        self.assertNotIn("user_id", metadata)

    def test_bot_service_fields_are_not_added(self) -> None:
        user = SimpleNamespace(
            id=42,
            first_name="Иван",
            last_name="Петров",
            username="ivan",
            is_bot=False,
        )
        metadata = build_user_metadata(make_message(user), "Хочу на Марс")

        for key in ("bot_response", "bot_reply", "assistant_response"):
            self.assertNotIn(key, metadata)
        self.assertEqual(metadata["kind"], "user_message")
        self.assertEqual(metadata["source"], "telegram")


class UserMemorySaveTest(unittest.IsolatedAsyncioTestCase):
    async def test_saves_only_user_text_with_safe_metadata(self) -> None:
        user = SimpleNamespace(
            id=5,
            first_name=None,
            last_name=None,
            username=None,
            is_bot=False,
        )
        message = make_message(user)
        settings = SimpleNamespace(user_namespace_prefix="user-facts-")
        fake_memory = SimpleNamespace(
            upsert_document=Mock(return_value={"action": "inserted"})
        )

        with patch.object(bot, "_memory", fake_memory):
            result = await bot.save_user_message_to_memory(
                message,
                "Хочу на Марс",
                settings,
            )

        self.assertEqual(result["action"], "inserted")
        args, _ = fake_memory.upsert_document.call_args
        self.assertEqual(args[0], "Хочу на Марс")
        metadata = args[1]
        self.assertEqual(metadata["display_name"], "user 5")
        self.assertNotIn("bot_response", metadata)
        self.assertNotIn("assistant_response", metadata)
        self.assertEqual(args[3], "user-facts-5")


if __name__ == "__main__":
    unittest.main()
