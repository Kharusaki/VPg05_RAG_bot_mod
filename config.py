"""Настройки проекта RAG-агента.

Все параметры читаются из переменных окружения. Если рядом с проектом есть
файл ``.env``, он загружается автоматически (уже заданные переменные окружения
не перезаписываются).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_PATH = BASE_DIR / ".env"


def _get(name: str, default: str = "") -> str:
    """Вернуть значение переменной окружения без лишних пробелов."""
    return os.getenv(name, default).strip()


def _get_int(name: str, default: int) -> int:
    """Прочитать целочисленную настройку и дать понятную ошибку."""
    raw = _get(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} должен быть целым числом, получено: {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    """Прочитать дробную настройку и дать понятную ошибку."""
    raw = _get(name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} должен быть числом, получено: {raw!r}") from exc


@dataclass(slots=True)
class Settings:
    """Настройки приложения.

    Attributes:
        pinecone_api_key: Ключ Pinecone.
        pinecone_index: Имя индекса Pinecone.
        pinecone_cloud: Облако для создания индекса.
        pinecone_region: Регион для создания индекса.
        pinecone_dimension: Размерность векторов для нового классического индекса.
        pinecone_metric: Метрика сходства.
        pinecone_mode: ``auto``, ``document`` или ``vector``.
        pinecone_namespace: Основной namespace для документов и веб-страниц.
        proxyapi_key: Ключ ProxyAPI (OpenAI-совместимый провайдер).
        proxyapi_base_url: Базовый URL ProxyAPI.
        chat_model: Модель для ответов и вызова инструментов.
        embedding_model: Модель эмбеддингов OpenAI.
        embedding_dimensions: Размерность эмбеддингов OpenAI.
        temperature: Температура генерации.
        top_k: Сколько фрагментов искать в Pinecone по умолчанию.
        chunk_size: Размер чанка при чтении URL.
        chunk_overlap: Перекрытие чанков.
        max_url_chars: Максимум символов, сохраняемых с одной страницы.
        request_timeout: Таймаут HTTP-запросов, секунды.
        user_namespace_prefix: Префикс namespace для фактов пользователя.
        similarity_threshold: Порог косинусного сходства для фильтрации
            смысловых дубликатов в PineconeManager.
        telegram_bot_token: Токен Telegram-бота от @BotFather.
    """

    pinecone_api_key: str
    pinecone_index: str
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_dimension: int = 1024
    pinecone_metric: str = "cosine"
    pinecone_mode: str = "auto"
    pinecone_namespace: str = "__default__"
    proxyapi_key: str = ""
    proxyapi_base_url: str = "https://api.proxyapi.ru/openai/v1"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = field(default=1024)
    temperature: float = 0.2
    top_k: int = 5
    chunk_size: int = 1200
    chunk_overlap: int = 200
    max_url_chars: int = 200_000
    request_timeout: int = 30
    user_namespace_prefix: str = "user-facts-"
    similarity_threshold: float = 0.5
    telegram_bot_token: str = ""
    env_path: Path = DEFAULT_ENV_PATH

    def validate(self) -> None:
        """Проверить обязательные настройки.

        Raises:
            ValueError: Если ключ Pinecone или ProxyAPI не задан, либо
                числовые параметры выходят за допустимые границы.
        """
        if not self.pinecone_api_key:
            raise ValueError(
                "PINECONE_API_KEY не задан. Скопируйте .env.example в .env "
                "и заполните ключ Pinecone."
            )
        if not self.proxyapi_key:
            raise ValueError(
                "PROXYAPI_KEY не задан. Скопируйте .env.example в .env "
                "и заполните ключ ProxyAPI."
            )
        if not self.pinecone_index:
            raise ValueError("PINECONE_INDEX не задан")
        if self.pinecone_mode not in {"auto", "document", "vector"}:
            raise ValueError(
                "PINECONE_MODE должен быть одним из: auto, document, vector"
            )
        if self.pinecone_dimension <= 0:
            raise ValueError("PINECONE_DIMENSION должен быть положительным")
        if self.top_k <= 0:
            raise ValueError("TOP_K должен быть положительным")
        if self.chunk_size < 200:
            raise ValueError("CHUNK_SIZE должен быть не меньше 200")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP должен быть меньше CHUNK_SIZE")
        if not self.proxyapi_base_url.startswith(("http://", "https://")):
            raise ValueError("PROXYAPI_BASE_URL должен начинаться с http:// или https://")
        if not 0 <= self.similarity_threshold <= 1:
            raise ValueError("SIMILARITY_THRESHOLD должен быть в диапазоне от 0 до 1")


def get_settings(env_path: str | Path | None = None) -> Settings:
    """Загрузить ``.env`` и собрать настройки приложения.

    Args:
        env_path: Путь к ``.env``. По умолчанию — файл рядом с проектом.

    Returns:
        Settings: Проверенные настройки.

    Raises:
        ValueError: Если обязательные переменные отсутствуют или некорректны.
    """
    path = Path(env_path) if env_path else DEFAULT_ENV_PATH
    load_dotenv(dotenv_path=path, override=False)

    # Поддерживаем оба распространённых имени ключа: PROXYAPI_KEY и OPENAI_API_KEY.
    proxyapi_key = _get("PROXYAPI_KEY") or _get("OPENAI_API_KEY")
    base_url = _get("PROXYAPI_BASE_URL") or _get(
        "OPENAI_BASE_URL", "https://api.proxyapi.ru/openai/v1"
    )

    dimension = _get_int("PINECONE_DIMENSION", 1024)
    embedding_dimensions = _get_int("EMBEDDING_DIMENSIONS", dimension)

    settings = Settings(
        pinecone_api_key=_get("PINECONE_API_KEY"),
        pinecone_index=(
            _get("PINECONE_INDEX_NAME")
            or _get("PINECONE_INDEX", "zerotest")
            or "zerotest"
        ),
        pinecone_cloud=_get("PINECONE_CLOUD", "aws") or "aws",
        pinecone_region=_get("PINECONE_REGION", "us-east-1") or "us-east-1",
        pinecone_dimension=dimension,
        pinecone_metric=_get("PINECONE_METRIC", "cosine") or "cosine",
        pinecone_mode=_get("PINECONE_MODE", "auto").lower() or "auto",
        pinecone_namespace=_get("PINECONE_NAMESPACE", "__default__")
        or "__default__",
        proxyapi_key=proxyapi_key,
        proxyapi_base_url=base_url,
        chat_model=_get("CHAT_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
        embedding_model=_get("EMBEDDING_MODEL", "text-embedding-3-small")
        or "text-embedding-3-small",
        embedding_dimensions=embedding_dimensions,
        temperature=_get_float("TEMPERATURE", 0.2),
        top_k=_get_int("TOP_K", 5),
        chunk_size=_get_int("CHUNK_SIZE", 1200),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 200),
        max_url_chars=_get_int("MAX_URL_CHARS", 200_000),
        request_timeout=_get_int("REQUEST_TIMEOUT", 30),
        user_namespace_prefix=_get("USER_NAMESPACE_PREFIX", "user-facts-")
        or "user-facts-",
        similarity_threshold=_get_float(
            "SIMILARITY_THRESHOLD", 0.5
        ),
        telegram_bot_token=_get("TELEGRAM_BOT_TOKEN"),
        env_path=path,
    )
    settings.validate()
    return settings
