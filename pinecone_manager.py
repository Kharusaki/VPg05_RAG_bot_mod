"""Менеджер векторной памяти Pinecone.

Модуль закрывает требования урока VPg05:

* чтение и запись в Pinecone (векторы и документы);
* эмбеддинги через OpenAI-совместимый API с поддержкой ``OPENAI_BASE_URL``;
* проверка косинусного сходства перед записью и фильтрация смысловых
  дубликатов с настраиваемым порогом;
* ручной тест в конце файла (``python pinecone_manager.py``).

Поддерживаются оба режима индексов Pinecone:

* классический vector-индекс — эмбеддинги считает приложение через OpenAI;
* индекс с документной схемой (integrated inference) — эмбеддинги считает
  сам Pinecone по полю ``chunk_text``.

Переменные окружения:

* ``PINECONE_API_KEY`` — ключ Pinecone;
* ``PINECONE_INDEX_NAME`` или ``PINECONE_INDEX`` — имя индекса;
* ``OPENAI_API_KEY`` (запасной вариант — ``PROXYAPI_KEY``);
* ``OPENAI_BASE_URL`` (запасной вариант — ``PROXYAPI_BASE_URL``);
* ``EMBEDDING_MODEL`` — модель эмбеддингов;
* ``SIMILARITY_THRESHOLD`` — порог косинусного сходства (по умолчанию 0.5).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)

# Глобальный переключатель границы косинусного сходства. Значение можно
# переопределить аргументом ``similarity_threshold`` или переменной окружения
# ``SIMILARITY_THRESHOLD``.
DEFAULT_SIMILARITY_THRESHOLD = 0.5

DEFAULT_INDEX_NAME = "rag-memory"
DEFAULT_NAMESPACE = "__default__"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_DIMENSION = 1536
TEXT_FIELD = "chunk_text"

# Поля, которые имеет смысл возвращать из документного поиска.
_INCLUDE_FIELDS = [
    "chunk_text",
    "text",
    "title",
    "source",
    "url",
    "kind",
    "chunk_index",
    "created_at",
    "updated_at",
    "user_id",
    "chat_id",
    "message_id",
    "username",
    "first_name",
    "last_name",
    "display_name",
    "fact_type",
]

# Служебные ответы бота не должны попадать в долговременную память.
_SERVICE_METADATA_KEYS = {
    "bot_response",
    "bot_reply",
    "assistant_response",
    "assistant_reply",
}


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Посчитать косинусное сходство двух векторов.

    Args:
        a: Первый вектор.
        b: Второй вектор.

    Returns:
        float: Значение от -1.0 до 1.0. Чем ближе к 1, тем больше сходство.

    Raises:
        ValueError: Если длины векторов не совпадают.
    """
    if len(a) != len(b):
        raise ValueError("Векторы должны быть одинаковой длины")
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    norm_a = math.sqrt(sum(float(x) ** 2 for x in a))
    norm_b = math.sqrt(sum(float(y) ** 2 for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _to_dict(value: Any) -> dict[str, Any]:
    """Привести ответ Pinecone SDK к обычному словарю."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "to_dict"):
        try:
            data = value.to_dict()
            if isinstance(data, dict):
                return data
        except Exception:  # pragma: no cover - защита от нестандартных ответов SDK
            pass
    if hasattr(value, "__dict__"):
        try:
            return dict(value.__dict__)
        except Exception:  # pragma: no cover
            pass
    return {"raw": str(value)}


def _utc_now() -> str:
    """Вернуть текущее время в ISO-формате UTC."""
    return datetime.now(timezone.utc).isoformat()


def _is_missing_namespace_error(exc: Exception) -> bool:
    """Проверить, что ошибка означает отсутствующий namespace."""
    text = str(exc).lower()
    return (
        "namespace not found" in text
        or "namespace_not_found" in text
        or ("404" in text and "namespace" in text)
        or ("not found" in text and "namespace" in text)
    )


@dataclass(slots=True)
class MemoryResult:
    """Результат записи в память.

    Attributes:
        action: ``inserted``, ``updated`` или ``skipped``.
        similarity_score: Сходство с найденной записью или ``None``.
        existing_id: ID найденной похожей записи или ``None``.
        id: ID итоговой записи.
        namespace: Namespace Pinecone.
        text: Текст, который сохранялся.
    """

    action: str
    similarity_score: float | None = None
    existing_id: str | None = None
    id: str | None = None
    namespace: str = DEFAULT_NAMESPACE
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Преобразовать результат в словарь для логов и тестов."""
        return {
            "action": self.action,
            "similarity_score": self.similarity_score,
            "existing_id": self.existing_id,
            "id": self.id,
            "namespace": self.namespace,
            "text": self.text,
        }


class PineconeManager:
    """Класс для управления чтением и записью в Pinecone.

    Args:
        api_key: Ключ Pinecone. Если не задан, берётся из ``.env``.
        index_name: Имя индекса. Если не задано, берётся из
            ``PINECONE_INDEX_NAME`` или ``PINECONE_INDEX``.
        openai_api_key: Ключ OpenAI-совместимого API.
        openai_model: Модель эмбеддингов.
        openai_base_url: Базовый URL API. Если не задан, берётся из
            ``OPENAI_BASE_URL``, затем из ``PROXYAPI_BASE_URL``.
        similarity_threshold: Порог косинусного сходства. Если сходство
            больше или равно порогу, запись считается дубликатом.
        namespace: Namespace по умолчанию.
        dimension: Размерность вектора для создания нового индекса.
        metric: Метрика сходства (обычно ``cosine``).
        create_if_missing: Создавать индекс, если его ещё нет.
        update_on_similarity: Обновлять существующую запись при высоком
            сходстве. Если ``False``, запись пропускается (``skipped``).
        env_path: Путь к ``.env``. По умолчанию — файл рядом с модулем.
        pc: Готовый клиент Pinecone (удобно для тестов).
        openai_client: Готовый клиент OpenAI (удобно для тестов).
    """

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        openai_api_key: str | None = None,
        openai_model: str | None = None,
        openai_base_url: str | None = None,
        similarity_threshold: float | None = None,
        namespace: str | None = None,
        dimension: int | None = None,
        metric: str | None = None,
        cloud: str | None = None,
        region: str | None = None,
        create_if_missing: bool = True,
        update_on_similarity: bool = True,
        env_path: str | Path | None = None,
        pc: Any | None = None,
        openai_client: Any | None = None,
    ) -> None:
        self._load_env(env_path)

        self.api_key = api_key or os.getenv("PINECONE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "PINECONE_API_KEY не найден. Укажите его в параметрах или в .env."
            )

        self.index_name = (
            index_name
            or os.getenv("PINECONE_INDEX_NAME")
            or os.getenv("PINECONE_INDEX")
            or DEFAULT_INDEX_NAME
        )
        self.namespace = namespace or os.getenv("PINECONE_NAMESPACE") or DEFAULT_NAMESPACE
        self.cloud = cloud or os.getenv("PINECONE_CLOUD", "aws") or "aws"
        self.region = region or os.getenv("PINECONE_REGION", "us-east-1") or "us-east-1"
        self.metric = (metric or os.getenv("PINECONE_METRIC", "cosine") or "cosine").lower()
        self.mode = (os.getenv("PINECONE_MODE", "auto") or "auto").lower()

        raw_dimension = dimension or os.getenv("PINECONE_DIMENSION")
        try:
            self.dimension = int(raw_dimension or DEFAULT_EMBEDDING_DIMENSION)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"PINECONE_DIMENSION должен быть целым числом, получено: {raw_dimension!r}"
            ) from exc
        self.embedding_dimensions = self.dimension

        self.openai_api_key = (
            openai_api_key
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("PROXYAPI_KEY")
        )
        # Явный параметр важнее переменных окружения. Поддерживаем оба
        # распространённых имени: OPENAI_BASE_URL и PROXYAPI_BASE_URL.
        self.openai_base_url = (
            openai_base_url
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("PROXYAPI_BASE_URL")
        )
        self.openai_model = (
            openai_model
            or os.getenv("EMBEDDING_MODEL")
            or DEFAULT_EMBEDDING_MODEL
        )

        if similarity_threshold is None:
            similarity_threshold = os.getenv(
                "SIMILARITY_THRESHOLD", str(DEFAULT_SIMILARITY_THRESHOLD)
            )
        self.similarity_threshold = self._parse_threshold(similarity_threshold)
        self.update_on_similarity = bool(update_on_similarity)

        self._openai_client = openai_client
        self.pc = pc or Pinecone(api_key=self.api_key)
        self.index: Any = None
        self.is_document_index = False
        self.text_field = TEXT_FIELD
        self.embed_field = TEXT_FIELD
        self._connect(create_if_missing=create_if_missing)

        logger.info(
            "PineconeManager готов: index=%s, mode=%s, threshold=%.2f, "
            "openai_base_url=%s",
            self.index_name,
            "document" if self.is_document_index else "vector",
            self.similarity_threshold,
            self.openai_base_url or "default",
        )

    # ------------------------------------------------------------------
    # Настройка и подключение
    # ------------------------------------------------------------------
    @staticmethod
    def _load_env(env_path: str | Path | None) -> None:
        """Загрузить ``.env``, не перезаписывая уже заданные переменные."""
        path = Path(env_path) if env_path else Path(__file__).resolve().parent / ".env"
        if path.exists():
            load_dotenv(dotenv_path=path, override=False)
        else:
            load_dotenv(override=False)

    @staticmethod
    def _parse_threshold(value: Any) -> float:
        """Проверить и привести порог к float."""
        try:
            threshold = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"SIMILARITY_THRESHOLD должен быть числом, получено: {value!r}"
            ) from exc
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "SIMILARITY_THRESHOLD должен быть в диапазоне от 0.0 до 1.0"
            )
        return threshold

    @property
    def openai_api_base(self) -> str | None:
        """Псевдоним для совместимости с параметром ``openai_api_base``."""
        return self.openai_base_url

    def _index_names(self) -> list[str]:
        """Получить список имён индексов в проекте Pinecone."""
        indexes = self.pc.list_indexes()
        names: list[str] = []
        for item in indexes:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict):
                names.append(str(item.get("name", "")))
            else:
                names.append(str(getattr(item, "name", "")))
        return [name for name in names if name]

    def _connect(self, create_if_missing: bool = True) -> None:
        """Подключиться к индексу, при необходимости создав его."""
        names = self._index_names()
        if self.index_name not in names:
            if not create_if_missing:
                raise RuntimeError(
                    f"Индекс Pinecone {self.index_name!r} не найден. "
                    "Создайте его или включите create_if_missing."
                )
            self._create_index()

        description = self.pc.describe_index(self.index_name)
        self._apply_description(description)
        self.index = self.pc.Index(self.index_name)

    def _create_index(self) -> None:
        """Создать индекс в соответствии с выбранным режимом."""
        if self.mode == "document":
            logger.info(
                "Создаю документный Pinecone-индекс %s (встроенные эмбеддинги)",
                self.index_name,
            )
            self.pc.create_index_for_model(
                name=self.index_name,
                cloud=self.cloud,
                region=self.region,
                embed={
                    "model": "llama-text-embed-v2",
                    "field_map": {"text": TEXT_FIELD},
                },
            )
            return

        logger.info(
            "Создаю классический Pinecone-индекс %s (dimension=%s, metric=%s)",
            self.index_name,
            self.dimension,
            self.metric,
        )
        self.pc.create_index(
            name=self.index_name,
            dimension=self.dimension,
            metric=self.metric,
            spec=ServerlessSpec(cloud=self.cloud, region=self.region),
        )

    def _apply_description(self, description: Any) -> None:
        """Определить режим индекса и фактическую размерность."""
        data = _to_dict(description)
        schema = data.get("schema") or {}
        fields = schema.get("fields") if isinstance(schema, dict) else None
        fields = fields or {}

        self.is_document_index = bool(fields)
        self.text_field = TEXT_FIELD
        self.embed_field = TEXT_FIELD

        if self.is_document_index:
            for field_name, field_config in fields.items():
                if not isinstance(field_config, dict) or not field_config.get("embed"):
                    continue
                self.text_field = field_name
                self.embed_field = field_name
                embed_config = field_config.get("embed") or {}
                self.dimension = int(
                    embed_config.get("dimension")
                    or data.get("dimension")
                    or self.dimension
                )
                self.metric = str(
                    embed_config.get("metric")
                    or data.get("metric")
                    or self.metric
                ).lower()
                break
        else:
            self.dimension = int(data.get("dimension") or self.dimension)
            self.metric = str(data.get("metric") or self.metric).lower()

        # Эмбеддинги OpenAI должны совпадать с размерностью индекса.
        self.embedding_dimensions = self.dimension

    # ------------------------------------------------------------------
    # Эмбеддинги и OpenAI
    # ------------------------------------------------------------------
    def _build_openai_client(self) -> OpenAI:
        """Создать клиент OpenAI с учётом ``OPENAI_BASE_URL``."""
        if self._openai_client is None:
            if not self.openai_api_key:
                raise ValueError(
                    "OPENAI_API_KEY (или PROXYAPI_KEY) не найден. "
                    "Укажите ключ в параметрах или в .env."
                )
            kwargs: dict[str, Any] = {"api_key": self.openai_api_key}
            if self.openai_base_url:
                kwargs["base_url"] = self.openai_base_url
            self._openai_client = OpenAI(**kwargs)
        return self._openai_client

    @property
    def openai_client(self) -> OpenAI:
        """Лениво создать клиент OpenAI."""
        return self._build_openai_client()

    def create_embedding(self, text: str) -> list[float]:
        """Создать эмбеддинг текста через OpenAI-совместимый API.

        Args:
            text: Текст для векторизации.

        Returns:
            list[float]: Вектор эмбеддинга.

        Raises:
            ValueError: Если текст пустой.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("Нельзя создать эмбеддинг для пустого текста")

        kwargs: dict[str, Any] = {
            "model": self.openai_model,
            "input": text,
        }
        # Параметр dimensions поддерживают модели text-embedding-3-*.
        if self.embedding_dimensions and 256 <= self.embedding_dimensions <= 3072:
            kwargs["dimensions"] = self.embedding_dimensions
        response = self._build_openai_client().embeddings.create(**kwargs)
        return list(response.data[0].embedding)

    # ------------------------------------------------------------------
    # Служебные преобразования
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        """Оставить только безопасные для Pinecone значения.

        Служебные ответы бота (``bot_response`` и похожие поля) удаляются,
        чтобы в памяти хранился только оригинальный текст пользователя.
        """
        result: dict[str, Any] = {}
        for key, value in (metadata or {}).items():
            if key in _SERVICE_METADATA_KEYS or value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                result[str(key)] = value
            elif isinstance(value, (list, tuple)) and all(
                isinstance(item, (str, int, float, bool)) for item in value
            ):
                result[str(key)] = list(value)
            else:
                result[str(key)] = str(value)
        return result

    @staticmethod
    def _generate_id(namespace: str, text: str, prefix: str = "mem") -> str:
        """Сгенерировать стабильный идентификатор записи."""
        digest = hashlib.sha256(f"{namespace}\x1f{text}".encode("utf-8")).hexdigest()[:32]
        return f"{prefix}-{digest}"

    @staticmethod
    def _extract_hit(item: Mapping[str, Any], namespace: str) -> dict[str, Any]:
        """Преобразовать один match Pinecone в единый формат."""
        text = str(
            item.get(TEXT_FIELD)
            or item.get("chunk_text")
            or item.get("text")
            or ""
        ).strip()
        metadata = {
            key: value
            for key, value in item.items()
            if key not in {"_id", "id", "_score", "score", TEXT_FIELD}
            and value is not None
        }
        return {
            "id": str(item.get("_id") or item.get("id") or ""),
            "score": float(item.get("_score") or item.get("score") or 0.0),
            "text": text,
            "metadata": metadata,
            "namespace": namespace,
        }

    # ------------------------------------------------------------------
    # Низкоуровневая запись и поиск
    # ------------------------------------------------------------------
    def _write_document(
        self,
        text: str,
        metadata: Mapping[str, Any],
        record_id: str,
        namespace: str,
    ) -> None:
        """Записать один документ в document- или vector-индекс."""
        clean = self._normalize_metadata(metadata)

        if self.is_document_index:
            record: dict[str, Any] = {"_id": str(record_id), self.text_field: text}
            record.update(clean)
            self.index.documents.upsert(namespace=namespace, documents=[record])
            return

        vector = self.create_embedding(text)
        clean["text"] = text
        self.index.upsert(
            vectors=[
                {
                    "id": str(record_id),
                    "values": vector,
                    "metadata": clean,
                }
            ],
            namespace=namespace,
        )

    def _search_records(
        self,
        query: str,
        top_k: int = 5,
        namespace: str | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Найти записи по тексту с учётом режима индекса."""
        namespace = namespace or self.namespace
        query = (query or "").strip()
        if not query:
            return []

        if self.is_document_index:
            response = self.index.documents.search(
                namespace=namespace,
                top_k=top_k,
                score_by=[
                    {
                        "type": "embed",
                        "field": self.embed_field,
                        "query": query,
                    }
                ],
                include_fields=_INCLUDE_FIELDS,
                filter=dict(filter) if filter else None,
            )
        else:
            response = self.index.query(
                vector=self.create_embedding(query),
                top_k=top_k,
                namespace=namespace,
                filter=dict(filter) if filter else None,
                include_metadata=True,
                include_values=False,
            )

        data = _to_dict(response)
        matches = data.get("matches") or []
        return [self._extract_hit(_to_dict(match), namespace) for match in matches]

    def _find_most_similar(
        self,
        text: str,
        namespace: str | None = None,
    ) -> dict[str, Any] | None:
        """Найти самую похожую запись по тексту (top-1)."""
        hits = self._search_records(text, top_k=1, namespace=namespace)
        return hits[0] if hits else None

    def _find_most_similar_vector(
        self,
        vector: Sequence[float],
        namespace: str | None = None,
    ) -> dict[str, Any] | None:
        """Найти самую похожую запись по готовому вектору."""
        if self.is_document_index:
            raise ValueError(
                "Для document-индекса поиск по вектору недоступен: "
                "используйте query_by_text()."
            )
        namespace = namespace or self.namespace
        response = self.index.query(
            vector=list(vector),
            top_k=1,
            namespace=namespace,
            include_metadata=True,
            include_values=False,
        )
        matches = _to_dict(response).get("matches") or []
        if not matches:
            return None
        return self._extract_hit(_to_dict(matches[0]), namespace)

    def _log_result(self, result: MemoryResult) -> None:
        """Записать единообразный лог с действием памяти."""
        logger.info(
            "PineconeManager: action: %s | similarity=%s | id=%s | "
            "existing_id=%s | namespace=%s | text=%r",
            result.action,
            f"{result.similarity_score:.4f}"
            if result.similarity_score is not None
            else "—",
            result.id,
            result.existing_id,
            result.namespace,
            result.text[:120],
        )

    # ------------------------------------------------------------------
    # Публичная запись
    # ------------------------------------------------------------------
    def upsert_document(
        self,
        text: str,
        metadata: Mapping[str, Any] | None = None,
        document_id: str | None = None,
        namespace: str | None = None,
        check_similarity: bool = True,
        update_existing: bool | None = None,
    ) -> dict[str, Any]:
        """Записать документ с проверкой косинусного сходства.

        Если в namespace уже есть запись со сходством не ниже порога,
        действие будет ``updated`` (обновить существующую запись) или
        ``skipped`` (если ``update_existing=False``). Иначе — ``inserted``.

        Args:
            text: Текст документа.
            metadata: Метаданные записи.
            document_id: ID записи. Если не задан, генерируется.
            namespace: Namespace Pinecone.
            check_similarity: Проверять ли сходство перед записью.
            update_existing: Обновлять ли существующую запись. По умолчанию
                берётся значение ``update_on_similarity`` из конструктора.

        Returns:
            dict[str, Any]: Результат с ключами ``action``,
            ``similarity_score``, ``existing_id``, ``id``, ``namespace``.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("Нельзя сохранить пустой текст")

        namespace = namespace or self.namespace
        metadata = dict(metadata or {})
        if update_existing is None:
            update_existing = self.update_on_similarity
        document_id = str(document_id) if document_id else self._generate_id(namespace, text)

        similarity: float | None = None
        existing_id: str | None = None

        if check_similarity:
            similar = self._find_most_similar(text, namespace=namespace)
            if similar:
                similarity = float(similar["score"])
                if similarity >= self.similarity_threshold:
                    existing_id = str(similar["id"])
                    if update_existing:
                        # Сохраняем полезные поля старой записи и добавляем новые.
                        merged = dict(similar.get("metadata") or {})
                        merged.update(metadata)
                        merged.setdefault("created_at", _utc_now())
                        merged["updated_at"] = _utc_now()
                        self._write_document(text, merged, existing_id, namespace)
                        result = MemoryResult(
                            action="updated",
                            similarity_score=similarity,
                            existing_id=existing_id,
                            id=existing_id,
                            namespace=namespace,
                            text=text,
                        )
                    else:
                        result = MemoryResult(
                            action="skipped",
                            similarity_score=similarity,
                            existing_id=existing_id,
                            id=existing_id,
                            namespace=namespace,
                            text=text,
                        )
                    self._log_result(result)
                    return result.to_dict()

        metadata.setdefault("created_at", _utc_now())
        self._write_document(text, metadata, document_id, namespace)
        result = MemoryResult(
            action="inserted",
            similarity_score=similarity,
            existing_id=existing_id,
            id=document_id,
            namespace=namespace,
            text=text,
        )
        self._log_result(result)
        return result.to_dict()

    def upsert_documents(
        self,
        texts: Sequence[str],
        metadatas: Sequence[Mapping[str, Any]] | None = None,
        ids: Sequence[str] | None = None,
        namespace: str | None = None,
        check_similarity: bool = True,
        update_existing: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Записать несколько документов с проверкой дубликатов."""
        text_list = list(texts)
        metadata_list = list(metadatas or [{} for _ in text_list])
        id_list = list(ids or [None for _ in text_list])  # type: ignore[list-item]
        if len(metadata_list) != len(text_list):
            raise ValueError("metadatas должен иметь ту же длину, что и texts")
        if len(id_list) != len(text_list):
            raise ValueError("ids должен иметь ту же длину, что и texts")

        results: list[dict[str, Any]] = []
        for text, metadata, record_id in zip(text_list, metadata_list, id_list):
            results.append(
                self.upsert_document(
                    text=text,
                    metadata=metadata,
                    document_id=record_id,
                    namespace=namespace,
                    check_similarity=check_similarity,
                    update_existing=update_existing,
                )
            )
        return results

    def upsert_vector(
        self,
        vector_id: str,
        vector: Sequence[float],
        metadata: Mapping[str, Any] | None = None,
        namespace: str | None = None,
        check_similarity: bool = True,
        update_existing: bool | None = None,
        text: str | None = None,
    ) -> dict[str, Any]:
        """Записать вектор с проверкой косинусного сходства.

        Для document-индекса Pinecone сам считает эмбеддинги, поэтому нужно
        передать текст (``text`` или ``metadata["text"]``): запись уйдёт через
        ``upsert_document``. Для классического vector-индекса используется
        переданный вектор.
        """
        namespace = namespace or self.namespace
        metadata = dict(metadata or {})
        if update_existing is None:
            update_existing = self.update_on_similarity

        if self.is_document_index:
            document_text = text or str(metadata.get("text") or "").strip()
            if not document_text:
                raise ValueError(
                    "Для document-индекса нужен текст документа: передайте "
                    "text=... или metadata={'text': ...}."
                )
            metadata.pop("text", None)
            return self.upsert_document(
                text=document_text,
                metadata=metadata,
                document_id=vector_id,
                namespace=namespace,
                check_similarity=check_similarity,
                update_existing=update_existing,
            )

        vector = [float(value) for value in vector]
        if self.dimension and len(vector) != self.dimension:
            raise ValueError(
                f"Размерность вектора {len(vector)} не совпадает с индексом "
                f"{self.dimension}"
            )
        clean = self._normalize_metadata(metadata)

        similarity: float | None = None
        existing_id: str | None = None
        if check_similarity:
            similar = self._find_most_similar_vector(vector, namespace=namespace)
            if similar:
                similarity = float(similar["score"])
                if similarity >= self.similarity_threshold:
                    existing_id = str(similar["id"])
                    if update_existing:
                        clean["updated_at"] = _utc_now()
                        self.index.upsert(
                            vectors=[
                                {
                                    "id": existing_id,
                                    "values": vector,
                                    "metadata": clean,
                                }
                            ],
                            namespace=namespace,
                        )
                        result = MemoryResult(
                            action="updated",
                            similarity_score=similarity,
                            existing_id=existing_id,
                            id=existing_id,
                            namespace=namespace,
                            text=str(metadata.get("text") or ""),
                        )
                    else:
                        result = MemoryResult(
                            action="skipped",
                            similarity_score=similarity,
                            existing_id=existing_id,
                            id=existing_id,
                            namespace=namespace,
                            text=str(metadata.get("text") or ""),
                        )
                    self._log_result(result)
                    return result.to_dict()

        clean.setdefault("created_at", _utc_now())
        if "text" in metadata:
            clean["text"] = str(metadata["text"])
        self.index.upsert(
            vectors=[
                {
                    "id": str(vector_id),
                    "values": vector,
                    "metadata": clean,
                }
            ],
            namespace=namespace,
        )
        result = MemoryResult(
            action="inserted",
            similarity_score=similarity,
            existing_id=existing_id,
            id=str(vector_id),
            namespace=namespace,
            text=str(metadata.get("text") or ""),
        )
        self._log_result(result)
        return result.to_dict()

    def upsert_vectors(
        self,
        vectors: Iterable[Any],
        namespace: str | None = None,
        check_similarity: bool = True,
        update_existing: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Записать несколько векторов.

        Каждый элемент может быть словарём с ключами ``id``/``values``/
        ``metadata`` или кортежем ``(id, values[, metadata])``.
        """
        results: list[dict[str, Any]] = []
        for item in vectors:
            if isinstance(item, Mapping):
                vector_id = str(item.get("id") or "")
                values = item.get("values") or []
                metadata = item.get("metadata") or {}
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                vector_id = str(item[0])
                values = item[1]
                metadata = item[2] if len(item) > 2 else {}
            else:
                raise ValueError(
                    "Вектор должен быть словарём или кортежем (id, values[, metadata])"
                )
            if not vector_id:
                raise ValueError("У каждого вектора должен быть id")
            results.append(
                self.upsert_vector(
                    vector_id=vector_id,
                    vector=values,
                    metadata=metadata,
                    namespace=namespace,
                    check_similarity=check_similarity,
                    update_existing=update_existing,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Чтение
    # ------------------------------------------------------------------
    def query_by_text(
        self,
        query: str,
        top_k: int = 5,
        namespace: str | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Найти записи по тексту.

        Returns:
            list[dict[str, Any]]: Записи с полями ``id``, ``score``,
            ``text``, ``metadata``, ``namespace``.
        """
        return self._search_records(
            query=query,
            top_k=top_k,
            namespace=namespace,
            filter=filter,
        )

    def query_by_vector(
        self,
        vector: Sequence[float],
        top_k: int = 5,
        namespace: str | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Найти записи по готовому вектору (только vector-индекс)."""
        if self.is_document_index:
            raise ValueError(
                "Для document-индекса поиск по вектору недоступен: "
                "используйте query_by_text()."
            )
        namespace = namespace or self.namespace
        response = self.index.query(
            vector=list(vector),
            top_k=top_k,
            namespace=namespace,
            filter=dict(filter) if filter else None,
            include_metadata=True,
            include_values=False,
        )
        matches = _to_dict(response).get("matches") or []
        return [self._extract_hit(_to_dict(match), namespace) for match in matches]

    def fetch_vectors(
        self,
        ids: Sequence[str],
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Получить записи по их ID."""
        namespace = namespace or self.namespace
        clean_ids = [str(item) for item in ids if str(item).strip()]
        if not clean_ids:
            return {}
        if self.is_document_index:
            response = self.index.documents.fetch(
                namespace=namespace,
                ids=clean_ids,
                include_fields=_INCLUDE_FIELDS,
            )
        else:
            response = self.index.fetch(ids=clean_ids, namespace=namespace)
        return _to_dict(response)

    # ------------------------------------------------------------------
    # Удаление и обновление метаданных
    # ------------------------------------------------------------------
    def delete(self, ids: Sequence[str], namespace: str | None = None) -> None:
        """Удалить записи по ID."""
        namespace = namespace or self.namespace
        clean_ids = [str(item) for item in ids if str(item).strip()]
        if not clean_ids:
            return
        if self.is_document_index:
            self.index.documents.delete(namespace=namespace, ids=clean_ids)
        else:
            self.index.delete(ids=clean_ids, namespace=namespace)

    def delete_by_filter(
        self,
        filter: Mapping[str, Any],
        namespace: str | None = None,
    ) -> None:
        """Удалить записи по фильтру метаданных."""
        namespace = namespace or self.namespace
        if self.is_document_index:
            self.index.documents.delete(namespace=namespace, filter=dict(filter))
        else:
            self.index.delete(filter=dict(filter), namespace=namespace)

    def delete_all(self, namespace: str | None = None) -> None:
        """Удалить все записи в namespace (по умолчанию — в основном)."""
        namespace = namespace or self.namespace
        try:
            if self.is_document_index:
                self.index.documents.delete(namespace=namespace, delete_all=True)
            else:
                self.index.delete(namespace=namespace, delete_all=True)
        except Exception as exc:
            if _is_missing_namespace_error(exc):
                logger.info("Namespace %s не найден, очищать нечего", namespace)
                return
            raise
        logger.info("Все записи namespace %s удалены", namespace)

    def delete_namespace(self, namespace: str) -> None:
        """Удалить namespace целиком."""
        try:
            self.index.delete_namespace(name=namespace)
        except Exception as exc:
            if _is_missing_namespace_error(exc):
                logger.info("Namespace %s уже отсутствует", namespace)
                return
            raise

    def delete_index(self) -> None:
        """Удалить сам индекс Pinecone (опасно, для тестовых индексов)."""
        logger.warning("Удаляю индекс Pinecone %s", self.index_name)
        self.pc.delete_index(self.index_name)
        self.index = None

    def update_metadata(
        self,
        record_id: str,
        metadata: Mapping[str, Any],
        namespace: str | None = None,
    ) -> None:
        """Обновить метаданные записи."""
        namespace = namespace or self.namespace
        clean = self._normalize_metadata(metadata)
        if not clean:
            return
        if self.is_document_index:
            self.index.documents.update(
                namespace=namespace,
                documents=[{"_id": str(record_id), **clean}],
            )
        else:
            self.index.update(
                id=str(record_id),
                set_metadata=clean,
                namespace=namespace,
            )

    # ------------------------------------------------------------------
    # Статистика
    # ------------------------------------------------------------------
    def describe_index_stats(self) -> dict[str, Any]:
        """Вернуть статистику индекса."""
        return _to_dict(self.index.describe_index_stats())

    def healthcheck(self) -> dict[str, Any]:
        """Проверить подключение и вернуть сведения об индексе."""
        stats = self.describe_index_stats()
        return {
            "index": self.index_name,
            "mode": "document" if self.is_document_index else "vector",
            "dimension": self.dimension,
            "metric": self.metric,
            "text_field": self.text_field,
            "namespace": self.namespace,
            "similarity_threshold": self.similarity_threshold,
            "openai_base_url": self.openai_base_url or "default",
            "total_vector_count": stats.get("total_vector_count")
            or stats.get("total_record_count"),
            "namespaces": stats.get("namespaces"),
        }


# ---------------------------------------------------------------------------
# Ручной тест: подключение, запись и проверка фильтрации дубликатов
# ---------------------------------------------------------------------------
def _run_manual_test() -> int:
    """Проверить подключение к Pinecone и работу косинусного сходства."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    test_namespace = "pinecone-manager-selftest"
    print("=== Подключение к Pinecone ===")
    manager = PineconeManager(namespace=test_namespace)
    print(json.dumps(manager.healthcheck(), ensure_ascii=False, indent=2, default=str))

    # Чистим только собственный тестовый namespace, не трогая рабочие данные.
    manager.delete_all(namespace=test_namespace)

    first_text = "Хочу на Марс"
    second_text = "Я полечу на Марс"
    third_text = "Я люблю пиццу"
    metadata = {
        "kind": "manual_test",
        "user_id": "selftest",
        "display_name": "Ручной тест",
    }

    print("\n=== Запись первой фразы ===")
    first = manager.upsert_document(
        first_text,
        metadata=dict(metadata, phrase="first"),
        namespace=test_namespace,
    )
    print(json.dumps(first, ensure_ascii=False, indent=2))

    print("\n=== Запись похожей фразы ===")
    second = manager.upsert_document(
        second_text,
        metadata=dict(metadata, phrase="second"),
        namespace=test_namespace,
    )
    print(json.dumps(second, ensure_ascii=False, indent=2))

    print("\n=== Запись новой по смыслу фразы ===")
    third = manager.upsert_document(
        third_text,
        metadata=dict(metadata, phrase="third"),
        namespace=test_namespace,
    )
    print(json.dumps(third, ensure_ascii=False, indent=2))

    print("\n=== Поиск по смыслу ===")
    hits = manager.query_by_text("Полет на Марс", top_k=3, namespace=test_namespace)
    for index, hit in enumerate(hits, 1):
        print(
            f"{index}. score={hit['score']:.4f} id={hit['id']} "
            f"text={hit['text']!r}"
        )

    ok = True
    if first["action"] != "inserted":
        print("ОШИБКА: первая фраза должна была получить action=inserted")
        ok = False
    if second["action"] not in {"updated", "skipped"}:
        print(
            "ОШИБКА: похожая фраза должна получить action=updated или skipped, "
            f"получено {second['action']!r}"
        )
        ok = False
    if third["action"] != "inserted":
        print("ОШИБКА: новая по смыслу фраза должна была получить action=inserted")
        ok = False

    # Оставляем базу чистой после ручного теста.
    manager.delete_all(namespace=test_namespace)

    if ok:
        print(
            "\nУСПЕХ: менеджер подключился к Pinecone, а фильтрация дубликатов "
            "сработала (action: updated/skipped)."
        )
        return 0
    print("\nТЕСТ НЕ ПРОЙДЕН: проверьте порог сходства и настройки индекса.")
    return 1


def main(argv: list[str] | None = None) -> int:
    """Точка входа ручного теста."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass
    return _run_manual_test()


if __name__ == "__main__":
    raise SystemExit(main())
