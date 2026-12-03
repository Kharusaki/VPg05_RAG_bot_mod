"""Валидация умной памяти через тот же код, что использует Telegram-бот.

Скрипт:
1. подключается к Pinecone через ``bot.build_memory``;
2. очищает отдельный тестовый namespace;
3. сохраняет две похожие по смыслу фразы через
   ``bot.save_user_message_to_memory``;
4. проверяет, что первая запись получила ``inserted``, а вторая —
   ``updated`` или ``skipped``;
5. удаляет тестовые записи.

Запуск:

    python validate_memory.py

Оставить тестовые записи в базе:

    python validate_memory.py --keep
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from types import SimpleNamespace

import bot
from config import get_settings

# Заведомо тестовый пользователь, чтобы не затронуть реальные namespace.
TEST_USER_ID = 999_999_999


def make_fake_message(text: str) -> SimpleNamespace:
    """Создать сообщение с неполным профилем (без фамилии и username)."""
    user = SimpleNamespace(
        id=TEST_USER_ID,
        first_name="Тестовый",
        last_name=None,
        username=None,
        is_bot=False,
    )
    return SimpleNamespace(
        from_user=user,
        chat=SimpleNamespace(id=TEST_USER_ID, type="private"),
        message_id=1,
        text=text,
    )


async def run_validation(keep: bool = False) -> int:
    settings = get_settings()
    memory = await asyncio.to_thread(bot.build_memory, settings)
    bot._memory = memory

    namespace = bot.memory_namespace_for(
        str(TEST_USER_ID),
        prefix=settings.user_namespace_prefix,
    )
    print(f"=== Тестовый namespace: {namespace} ===")
    print(
        "Порог сходства: "
        f"{memory.similarity_threshold:.2f}, "
        f"режим индекса: {'document' if memory.is_document_index else 'vector'}"
    )

    # Чистим только тестовый namespace.
    await asyncio.to_thread(memory.delete_all, namespace)

    first_text = "Хочу на Марс"
    second_text = "Я полечу на Марс"

    print("\n=== Фраза 1 ===")
    first = await bot.save_user_message_to_memory(
        make_fake_message(first_text),
        first_text,
        settings,
    )
    print(json.dumps(first, ensure_ascii=False, indent=2, default=str))

    print("\n=== Фраза 2 (похожая по смыслу) ===")
    second = await bot.save_user_message_to_memory(
        make_fake_message(second_text),
        second_text,
        settings,
    )
    print(json.dumps(second, ensure_ascii=False, indent=2, default=str))

    ok = True
    if not first or first.get("action") != "inserted":
        print("ОШИБКА: первая фраза должна получить action=inserted")
        ok = False
    if not second or second.get("action") not in {"updated", "skipped"}:
        print(
            "ОШИБКА: вторая фраза должна получить action=updated или skipped, "
            f"получено {second.get('action') if second else None!r}"
        )
        ok = False

    if not keep:
        await asyncio.to_thread(memory.delete_all, namespace)
        print("\nТестовые записи удалены.")

    if ok:
        print(
            "\nУСПЕХ: бот сохранил сообщения через PineconeManager, "
            "а смысловой дубликат был отфильтрован (action: updated/skipped)."
        )
        return 0
    print("\nТЕСТ НЕ ПРОЙДЕН.")
    return 1


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Валидация памяти Telegram-бота")
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Не удалять тестовые записи после проверки",
    )
    args = parser.parse_args(argv)
    return asyncio.run(run_validation(keep=args.keep))


if __name__ == "__main__":
    raise SystemExit(main())
