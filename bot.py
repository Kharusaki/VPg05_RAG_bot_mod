"""Telegram-бот для RAG-агента.

Запуск:

    python bot.py

Проверка без запуска polling:

    python bot.py --check

Бот использует aiogram 3.x, отвечает на текстовые сообщения, хранит историю
диалога по chat_id и вызывает синхронный RAGAgent в отдельном потоке, чтобы
не блокировать event loop.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from aiogram.utils.chat_action import ChatActionSender

from config import Settings, get_settings
from pinecone_manager import PineconeManager
from rag_agent import RAGAgent
from vector_store import safe_namespace

logger = logging.getLogger(__name__)

TELEGRAM_TEXT_LIMIT = 4000
MAX_CONCURRENT_REQUESTS = 4

START_TEXT = """Привет! Я RAG-бот с доступом к Pinecone и интернету.

Умею:
• искать по базе знаний;
• запоминать факты и сообщения о вас;
• не дублировать похожие по смыслу записи;
• читать веб-страницы по ссылкам;
• показывать погоду через Open-Meteo;
• искать в интернете через DuckDuckGo и Wikipedia.

Просто напишите вопрос. Если нужен свежий поиск, попросите:
«Найди в интернете …».

Команды: /help, /status, /reset
"""

HELP_TEXT = """Как со мной работать:

• Задайте вопрос текстом — я сначала поищу в Pinecone.
• Пришлите ссылку — я сохраню страницу и смогу отвечать по ней.
• Напишите «Найди в интернете …» — выполню прямой поиск без Pinecone.
• Напишите «Какая погода в Москве?» — запрошу Open-Meteo.
• Сообщите факт о себе — запомню его в отдельном namespace.
• Похожие по смыслу сообщения обновляют существующую запись, а не
  создают дубликат.

Команды:
/start — приветствие
/help — эта справка
/status — состояние индекса и модели
/reset — очистить историю текущего диалога
"""

router = Router()

_agent: RAGAgent | None = None
_memory: PineconeManager | None = None
_semaphore: asyncio.Semaphore | None = None


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
def thread_id_for(chat_id: int) -> str:
    """Вернуть идентификатор диалога для Telegram-чата."""
    return f"tg-chat-{chat_id}"


def user_id_for(message: Message) -> str:
    """Вернуть идентификатор пользователя для памяти фактов."""
    if message.from_user is not None:
        return str(message.from_user.id)
    return str(message.chat.id)


def memory_namespace_for(user_id: str, prefix: str = "user-facts-") -> str:
    """Вернуть namespace для долговременной памяти пользователя.

    Тот же namespace использует RAGAgent для фактов, поэтому сохранённые
    сообщения становятся доступны при поиске в базе знаний.
    """
    return safe_namespace(user_id, prefix=prefix)


def build_memory(settings: Settings) -> PineconeManager:
    """Создать PineconeManager с настройками проекта."""
    return PineconeManager(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index,
        openai_api_key=settings.proxyapi_key,
        openai_base_url=settings.proxyapi_base_url,
        openai_model=settings.embedding_model,
        similarity_threshold=settings.similarity_threshold,
        namespace=settings.pinecone_namespace,
    )


def get_memory() -> PineconeManager | None:
    """Вернуть инициализированный менеджер памяти."""
    return _memory


def build_user_metadata(message: Message, text: str) -> dict[str, Any]:
    """Собрать метаданные сообщения, не падая на отсутствующих полях.

    Telegram не всегда передаёт ``first_name``, ``last_name`` или
    ``username``. В этом случае подставляем доступный идентификатор.
    Служебные ответы бота сюда не добавляются: сохраняется только
    оригинальный текст сообщения пользователя.

    Args:
        message: Сообщение Telegram.
        text: Оригинальный текст сообщения пользователя.

    Returns:
        dict[str, Any]: Метаданные для Pinecone.
    """
    user = getattr(message, "from_user", None)
    chat = getattr(message, "chat", None)
    now = datetime.now(timezone.utc).isoformat()

    metadata: dict[str, Any] = {
        "kind": "user_message",
        "source": "telegram",
        "created_at": now,
        "text_length": len(text or ""),
    }

    if chat is not None:
        chat_id = getattr(chat, "id", None)
        if chat_id is not None:
            metadata["chat_id"] = str(chat_id)
        chat_type = getattr(chat, "type", None)
        if chat_type is not None:
            metadata["chat_type"] = str(getattr(chat_type, "value", chat_type))

    if user is None:
        # В каналах и некоторых служебных апдейтах from_user отсутствует.
        metadata["display_name"] = str(getattr(chat, "id", "anonymous"))
        return metadata

    user_id = getattr(user, "id", None)
    username = getattr(user, "username", None)
    first_name = getattr(user, "first_name", None)
    last_name = getattr(user, "last_name", None)

    if user_id is not None:
        metadata["user_id"] = str(user_id)
    if username:
        metadata["username"] = str(username)
    if first_name:
        metadata["first_name"] = str(first_name)
    if last_name:
        metadata["last_name"] = str(last_name)
    if getattr(user, "is_bot", False):
        metadata["is_bot"] = True

    display_name = " ".join(
        part for part in (first_name, last_name) if part
    ).strip()
    if not display_name:
        if username:
            display_name = f"@{username}"
        elif user_id is not None:
            display_name = f"user {user_id}"
        else:
            display_name = "anonymous"
    metadata["display_name"] = display_name
    return metadata


async def save_user_message_to_memory(
    message: Message,
    text: str,
    settings: Settings,
) -> dict[str, Any] | None:
    """Сохранить сообщение пользователя в Pinecone с фильтрацией дублей.

    В память попадает только текст пользователя. Ответ бота и служебные
    формулировки не сохраняются.
    """
    memory = get_memory()
    if memory is None:
        return None

    user_id = user_id_for(message)
    namespace = memory_namespace_for(
        user_id,
        prefix=settings.user_namespace_prefix,
    )
    metadata = build_user_metadata(message, text)
    result = await asyncio.to_thread(
        memory.upsert_document,
        text,
        metadata,
        None,
        namespace,
    )
    logger.info(
        "Память пользователя: action: %s (similarity=%s, namespace=%s)",
        result.get("action"),
        result.get("similarity_score"),
        namespace,
    )
    return result


def split_telegram_text(
    text: str,
    limit: int = TELEGRAM_TEXT_LIMIT,
) -> list[str]:
    """Разбить длинный ответ на части, помещающиеся в Telegram.

    Telegram ограничивает одно сообщение 4096 символами, поэтому по
    умолчанию используется запас в 4000. Сначала пытаемся резать по
    абзацам, затем по строкам, предложениям и пробелам.

    Args:
        text: Текст ответа.
        limit: Максимальная длина одной части.

    Returns:
        list[str]: Непустые части текста.
    """
    if limit <= 0:
        raise ValueError("limit должен быть положительным")

    remaining = (text or "").strip()
    if not remaining:
        return []

    chunks: list[str] = []
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break

        window = remaining[: limit + 1]
        minimum = max(1, int(limit * 0.5))

        split_at = window.rfind("\n\n")
        if split_at < minimum:
            split_at = window.rfind("\n")
        if split_at < minimum:
            sentence = window.rfind(". ")
            if sentence >= minimum:
                split_at = sentence + 1
        if split_at < minimum:
            split_at = window.rfind(" ")
        if split_at < minimum:
            split_at = limit

        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].lstrip()

    return chunks


def get_agent() -> RAGAgent:
    """Вернуть инициализированный RAG-агент."""
    if _agent is None:
        raise RuntimeError("RAG-агент ещё не инициализирован")
    return _agent


def get_semaphore() -> asyncio.Semaphore:
    """Вернуть семафор, ограничивающий одновременные запросы к агенту."""
    if _semaphore is None:
        raise RuntimeError("Семафор ещё не инициализирован")
    return _semaphore


async def ask_agent(text: str, user_id: str, thread_id: str):
    """Выполнить синхронный RAGAgent в отдельном потоке."""
    agent = get_agent()
    async with get_semaphore():
        return await asyncio.to_thread(
            agent.handle_message,
            text,
            user_id=user_id,
            thread_id=thread_id,
        )


# ---------------------------------------------------------------------------
# События запуска и остановки
# ---------------------------------------------------------------------------
async def on_startup(dispatcher: Dispatcher) -> None:
    """Создать агента, менеджер памяти и семафор при старте бота."""
    global _agent, _memory, _semaphore
    settings = get_settings()
    logger.info("Инициализация RAG-агента...")
    _agent = await asyncio.to_thread(RAGAgent, settings)

    try:
        logger.info("Инициализация PineconeManager...")
        _memory = await asyncio.to_thread(build_memory, settings)
        logger.info(
            "PineconeManager готов: index=%s, порог сходства=%.2f",
            _memory.index_name,
            _memory.similarity_threshold,
        )
    except Exception:
        # Бот должен уметь отвечать даже если долговременная память временно
        # недоступна. Причина попадёт в лог.
        logger.exception(
            "Не удалось инициализировать PineconeManager. "
            "Сохранение сообщений в память отключено."
        )
        _memory = None

    _semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    logger.info("RAG-агент готов, бот запущен")


async def on_shutdown(dispatcher: Dispatcher) -> None:
    """Освободить ссылки на агента и менеджер памяти при остановке."""
    global _agent, _memory
    _agent = None
    _memory = None
    logger.info("RAG-агент и PineconeManager остановлены")


# ---------------------------------------------------------------------------
# Обработчики команд
# ---------------------------------------------------------------------------
@router.message(CommandStart())
async def handle_start(message: Message) -> None:
    """Ответить на /start."""
    await message.answer(START_TEXT)


@router.message(Command("help"))
async def handle_help(message: Message) -> None:
    """Ответить на /help."""
    await message.answer(HELP_TEXT)


@router.message(Command("reset"))
async def handle_reset(message: Message) -> None:
    """Очистить историю текущего диалога."""
    agent = get_agent()
    thread_id = thread_id_for(message.chat.id)
    await asyncio.to_thread(agent.reset_memory, thread_id)
    await message.answer(
        "История этого диалога очищена. "
        "Сохранённые факты о вас остаются в долгой памяти."
    )


@router.message(Command("status"))
async def handle_status(message: Message) -> None:
    """Показать состояние Pinecone и модели."""
    agent = get_agent()
    try:
        info = await asyncio.to_thread(agent.healthcheck)
    except Exception:
        logger.exception("Не удалось получить статус агента")
        await message.answer("Не удалось получить статус. Попробуйте позже.")
        return

    tools = ", ".join(str(item) for item in info.get("tools", [])) or "—"
    memory = get_memory()
    memory_line = "—"
    if memory is not None:
        memory_line = (
            f"{memory.index_name}, порог сходства "
            f"{memory.similarity_threshold:.2f}"
        )
    text = (
        "Статус RAG-агента:\n"
        f"Индекс: {info.get('index', '—')}\n"
        f"Режим: {info.get('mode', '—')}\n"
        f"Записей: {info.get('total_vector_count', '—')}\n"
        f"Модель: {info.get('chat_model', '—')}\n"
        f"Память: {memory_line}\n"
        f"Инструменты: {tools}"
    )
    await message.answer(text)


# ---------------------------------------------------------------------------
# Обработчики сообщений
# ---------------------------------------------------------------------------
@router.message(F.text)
async def handle_text(message: Message) -> None:
    """Обработать текстовое сообщение через RAG-агента."""
    text = (message.text or "").strip()
    if not text:
        return

    # Не сохраняем сообщения от других ботов и служебные ответы.
    if message.from_user is not None and getattr(message.from_user, "is_bot", False):
        return

    user_id = user_id_for(message)
    thread_id = thread_id_for(message.chat.id)
    settings = get_settings()

    try:
        await save_user_message_to_memory(message, text, settings)
    except Exception:
        # Ошибка памяти не должна мешать ответу пользователю.
        logger.exception("Не удалось сохранить сообщение в память")

    try:
        async with ChatActionSender.typing(
            bot=message.bot,
            chat_id=message.chat.id,
        ):
            reply = await ask_agent(text, user_id=user_id, thread_id=thread_id)
    except Exception:
        logger.exception("Ошибка обработки сообщения от %s", user_id)
        await message.answer(
            "Не удалось обработать сообщение. Попробуйте ещё раз позже."
        )
        return

    answer = (reply.text or "").strip() or "Не удалось получить ответ."
    for chunk in split_telegram_text(answer):
        await message.answer(chunk)


@router.message()
async def handle_unsupported(message: Message) -> None:
    """Ответить на нетекстовые сообщения."""
    await message.answer(
        "Пока я понимаю только текст. Пришлите вопрос или ссылку."
    )


# ---------------------------------------------------------------------------
# Запуск
# ---------------------------------------------------------------------------
def build_bot(settings: Settings) -> Bot:
    """Создать Bot с безопасными настройками по умолчанию."""
    return Bot(
        token=settings.telegram_bot_token,
        default=DefaultBotProperties(link_preview_is_disabled=True),
    )


async def run_bot() -> None:
    """Запустить Telegram-бота в режиме long polling."""
    settings = get_settings()
    if not settings.telegram_bot_token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN не задан. Добавьте токен от @BotFather в .env."
        )

    bot = build_bot(settings)
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    dispatcher.startup.register(on_startup)
    dispatcher.shutdown.register(on_shutdown)

    logger.info("Запуск Telegram-бота...")
    await dispatcher.start_polling(
        bot,
        allowed_updates=dispatcher.resolve_used_update_types(),
    )


async def run_check() -> int:
    """Проверить токен, подключение к Telegram и настройки агента."""
    settings = get_settings()
    if not settings.telegram_bot_token:
        print("TELEGRAM_BOT_TOKEN не задан. Добавьте токен от @BotFather в .env.")
        return 1

    bot = build_bot(settings)
    memory_error: str | None = None
    try:
        me = await bot.get_me()
        logger.info("Telegram: @%s", me.username)
        agent = await asyncio.to_thread(RAGAgent, settings)
        info = await asyncio.to_thread(agent.healthcheck)
    except Exception as exc:
        print(f"Проверка не удалась: {exc}")
        return 1
    finally:
        await bot.session.close()

    try:
        memory = await asyncio.to_thread(build_memory, settings)
        memory_info = await asyncio.to_thread(memory.healthcheck)
    except Exception as exc:
        logger.exception("PineconeManager не прошёл проверку")
        memory_info = None
        memory_error = str(exc)

    print(
        json.dumps(
            {
                "bot": {
                    "id": me.id,
                    "username": me.username,
                    "name": me.full_name,
                },
                "agent": info,
                "memory": memory_info,
                "memory_error": memory_error,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
    return 0 if memory_error is None else 1


def main(argv: list[str] | None = None) -> int:
    """Точка входа Telegram-бота."""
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

    parser = argparse.ArgumentParser(description="Telegram-бот RAG-агента")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Проверить токен и подключение, не запуская polling",
    )
    args = parser.parse_args(argv)

    if args.check:
        return asyncio.run(run_check())

    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        print("\nБот остановлен.")
        return 0
    except Exception as exc:
        logger.exception("Бот завершился с ошибкой")
        print(f"Ошибка запуска бота: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
