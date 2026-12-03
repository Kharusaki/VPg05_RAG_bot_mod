"""Обёртка над Pinecone с поддержкой документных и классических индексов.

Pinecone в 2025–2026 годах поддерживает два режима индексов:

* классический векторный индекс — приложение само считает эмбеддинги
  (например, через OpenAI) и передаёт ``values`` в ``upsert``/``query``;
* индекс с документной схемой (document schema) — Pinecone сам считает
  эмбеддинги для поля ``chunk_text`` с помощью встроенной модели
  (например, ``llama-text-embed-v2``), а чтение идёт через Documents API.

Класс ниже автоматически определяет режим существующего индекса. Это важно,
потому что индекс ``zerotest`` из примера использует документную схему, и
обычный векторальный ``query`` для него возвращает ошибку 400.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec

from config import Settings

logger = logging.getLogger(__name__)

# Поля, которые полезно вернуть из документного поиска. Pinecone разрешает
# хранить дополнительные поля даже если они не описаны в schema, но
# фильтровать по ним нельзя.
_INCLUDE_FIELDS = [
    "chunk_text",
    "title",
    "source",
    "url",
    "kind",
    "chunk_index",
    "created_at",
    "user_id",
    "fact_type",
    "text",
]


@dataclass(slots=True)
class SearchHit:
    """Один результат поиска в Pinecone.

    Attributes:
        id: Идентификатор записи.
        score: Оценка сходства (чем больше, тем лучше для cosine).
        text: Найденный текст.
        metadata: Остальные метаданные записи.
        namespace: Namespace, из которого получен результат.
    """

    id: str
    score: float
    text: str
    metadata: dict[str, Any]
    namespace: str = ""

    @property
    def source(self) -> str:
        """Вернуть URL или иной источник фрагмента."""
        for key in ("url", "source", "title"):
            value = self.metadata.get(key)
            if value:
                return str(value)
        return self.namespace or "pinecone"

    def as_context(self, index: int | None = None) -> str:
        """Отформатировать результат для передачи модели."""
        prefix = f"[{index}] " if index is not None else ""
        source = self.source
        return f"{prefix}source={source} score={self.score:.4f}\n{self.text}"

    def to_dict(self) -> dict[str, Any]:
        """Преобразовать результат в обычный словарь."""
        return {
            "id": self.id,
            "score": self.score,
            "text": self.text,
            "metadata": dict(self.metadata),
            "namespace": self.namespace,
        }


def safe_namespace(value: str, prefix: str = "", limit: int = 80) -> str:
    """Сделать безопасное имя namespace из пользовательского идентификатора.

    Args:
        value: Исходное значение (например, Telegram user id).
        prefix: Префикс namespace.
        limit: Максимальная длина результата.

    Returns:
        str: Имя namespace, содержащее только буквы, цифры, ``_`` и ``-``.
    """
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "-", str(value).strip()).strip("-")
    if not cleaned:
        cleaned = "anonymous"
    return f"{prefix}{cleaned}"[:limit]


def _to_dict(value: Any) -> dict[str, Any]:
    """Привести ответ Pinecone SDK к словарю."""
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


def _is_missing_namespace_error(exc: Exception) -> bool:
    """Проверить, что ошибка означает отсутствующий namespace."""
    text = str(exc).lower()
    return (
        "namespace not found" in text
        or "namespace_not_found" in text
        or ("404" in text and "namespace" in text)
        or ("not found" in text and "namespace" in text)
    )


class PineconeStore:
    """Хранилище Pinecone с автоматическим выбором API.

    Args:
        settings: Настройки приложения.
        create_if_missing: Создавать индекс, если его ещё нет.

    Attributes:
        pc: Клиент Pinecone SDK.
        index: Подключённый индекс.
        is_document_index: ``True`` для индекса с документной схемой.
        dimension: Фактическая размерность индекса.
        text_field: Поле с текстом (``chunk_text`` для документного индекса).
        metric: Метрика сходства.
    """

    def __init__(self, settings: Settings, create_if_missing: bool = True) -> None:
        self.settings = settings
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.index_name = settings.pinecone_index
        self.namespace = settings.pinecone_namespace
        self.is_document_index = False
        self.dimension = settings.pinecone_dimension
        self.metric = settings.pinecone_metric
        self.text_field = "chunk_text"
        self.embed_field = "chunk_text"
        self.index: Any = None
        self._embeddings: OpenAIEmbeddings | None = None
        self._connect(create_if_missing=create_if_missing)

    # ------------------------------------------------------------------
    # Подключение и служебная информация
    # ------------------------------------------------------------------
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
        mode = self.settings.pinecone_mode
        if mode == "document":
            self._create_document_index()
            return
        self._create_vector_index()

    def _create_vector_index(self) -> None:
        """Создать классический векторный индекс."""
        logger.info(
            "Создаю классический Pinecone-индекс %s (dimension=%s, metric=%s)",
            self.index_name,
            self.settings.pinecone_dimension,
            self.settings.pinecone_metric,
        )
        self.pc.create_index(
            name=self.index_name,
            dimension=self.settings.pinecone_dimension,
            metric=self.settings.pinecone_metric,
            spec=ServerlessSpec(
                cloud=self.settings.pinecone_cloud,
                region=self.settings.pinecone_region,
            ),
        )

    def _create_document_index(self) -> None:
        """Создать индекс с встроенной моделью эмбеддингов Pinecone."""
        logger.info(
            "Создаю документный Pinecone-индекс %s (llama-text-embed-v2)",
            self.index_name,
        )
        self.pc.create_index_for_model(
            name=self.index_name,
            cloud=self.settings.pinecone_cloud,
            region=self.settings.pinecone_region,
            embed={
                "model": "llama-text-embed-v2",
                "field_map": {"text": "chunk_text"},
            },
        )

    def _apply_description(self, description: Any) -> None:
        """Прочитать схему индекса и определить режим работы."""
        data = _to_dict(description)
        schema = data.get("schema") or {}
        fields = schema.get("fields") if isinstance(schema, dict) else None
        fields = fields or {}

        self.is_document_index = bool(fields)
        self.text_field = "chunk_text"
        self.embed_field = "chunk_text"

        if self.is_document_index:
            for field_name, field_config in fields.items():
                if isinstance(field_config, dict) and field_config.get("embed"):
                    self.text_field = field_name
                    self.embed_field = field_name
                    embed_config = field_config.get("embed") or {}
                    self.dimension = int(
                        embed_config.get("dimension")
                        or data.get("dimension")
                        or self.settings.pinecone_dimension
                    )
                    self.metric = str(
                        embed_config.get("metric")
                        or data.get("metric")
                        or self.settings.pinecone_metric
                    )
                    break
        else:
            self.dimension = int(
                data.get("dimension") or self.settings.pinecone_dimension
            )
            self.metric = str(data.get("metric") or self.settings.pinecone_metric)

        logger.info(
            "Pinecone-индекс %s: mode=%s, dimension=%s, metric=%s",
            self.index_name,
            "document" if self.is_document_index else "vector",
            self.dimension,
            self.metric,
        )

    @property
    def embeddings(self) -> OpenAIEmbeddings:
        """Лениво создать клиент OpenAI-эмбеддингов для векторного индекса."""
        if self._embeddings is None:
            kwargs: dict[str, Any] = {
                "model": self.settings.embedding_model,
                "api_key": self.settings.proxyapi_key,
                "base_url": self.settings.proxyapi_base_url,
                "timeout": self.settings.request_timeout,
            }
            # text-embedding-3-* позволяет задать размерность. Для нестандартных
            # моделей параметр не передаём, чтобы не получить ошибку провайдера.
            if 256 <= self.dimension <= 3072:
                kwargs["dimensions"] = self.dimension
            self._embeddings = OpenAIEmbeddings(**kwargs)
        return self._embeddings

    def healthcheck(self) -> dict[str, Any]:
        """Проверить подключение и вернуть сведения об индексе."""
        stats = _to_dict(self.index.describe_index_stats())
        return {
            "index": self.index_name,
            "mode": "document" if self.is_document_index else "vector",
            "dimension": self.dimension,
            "metric": self.metric,
            "text_field": self.text_field,
            "namespace": self.namespace,
            "total_vector_count": stats.get("total_vector_count")
            or stats.get("total_record_count"),
            "namespaces": stats.get("namespaces"),
        }

    # ------------------------------------------------------------------
    # Запись
    # ------------------------------------------------------------------
    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Sequence[dict[str, Any]] | None = None,
        ids: Sequence[str] | None = None,
        namespace: str | None = None,
    ) -> list[str]:
        """Добавить тексты в Pinecone.

        В документном индексе Pinecone сам считает эмбеддинги по полю
        ``chunk_text``. В классическом индексе тексты сначала преобразуются
        в векторы через OpenAI.

        Args:
            texts: Тексты для сохранения.
            metadatas: Метаданные для каждого текста.
            ids: Идентификаторы записей. Если не заданы, генерируются.
            namespace: Namespace Pinecone. По умолчанию основной.

        Returns:
            list[str]: Идентификаторы сохранённых записей.

        Raises:
            ValueError: Если тексты или метаданные некорректны.
        """
        text_list = [str(text).strip() for text in texts if str(text).strip()]
        if not text_list:
            return []

        namespace = namespace or self.namespace
        if len(text_list) != len(metadatas or []):
            if metadatas is not None:
                raise ValueError("metadatas должен иметь ту же длину, что и texts")

        meta_list = list(metadatas or [{} for _ in text_list])
        id_list = list(ids) if ids is not None else [
            hashlib.sha256(f"{namespace}:{text}".encode("utf-8")).hexdigest()[:32]
            for text in text_list
        ]
        if len(id_list) != len(text_list):
            raise ValueError("ids должен иметь ту же длину, что и texts")

        if self.is_document_index:
            self._add_documents(text_list, meta_list, id_list, namespace)
        else:
            self._add_vectors(text_list, meta_list, id_list, namespace)
        return id_list

    def _add_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]],
        ids: list[str],
        namespace: str,
    ) -> None:
        """Записать документы через Documents API."""
        records: list[dict[str, Any]] = []
        for text, metadata, record_id in zip(texts, metadatas, ids):
            record: dict[str, Any] = {"_id": str(record_id), self.text_field: text}
            for key, value in metadata.items():
                if key in {"_id", self.text_field} or value is None:
                    continue
                if isinstance(value, (str, int, float, bool)):
                    record[key] = value
                elif isinstance(value, (list, tuple)) and all(
                    isinstance(item, (str, int, float, bool)) for item in value
                ):
                    record[key] = list(value)
                else:
                    record[key] = str(value)
            records.append(record)

        for start in range(0, len(records), 50):
            batch = records[start : start + 50]
            self.index.documents.upsert(namespace=namespace, documents=batch)

    def _add_vectors(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]],
        ids: list[str],
        namespace: str,
    ) -> None:
        """Записать тексты как плотные векторы OpenAI."""
        for start in range(0, len(texts), 64):
            text_batch = texts[start : start + 64]
            id_batch = ids[start : start + 64]
            meta_batch = metadatas[start : start + 64]
            vectors = self.embeddings.embed_documents(text_batch)
            payload: list[dict[str, Any]] = []
            for text, vector, metadata, record_id in zip(
                text_batch, vectors, meta_batch, id_batch
            ):
                clean_metadata: dict[str, Any] = {"text": text}
                for key, value in metadata.items():
                    if key == "text" or value is None:
                        continue
                    if isinstance(value, (str, int, float, bool)):
                        clean_metadata[key] = value
                    elif isinstance(value, (list, tuple)) and all(
                        isinstance(item, (str, int, float, bool)) for item in value
                    ):
                        clean_metadata[key] = list(value)
                    else:
                        clean_metadata[key] = str(value)
                payload.append(
                    {
                        "id": str(record_id),
                        "values": vector,
                        "metadata": clean_metadata,
                    }
                )
            self.index.upsert(vectors=payload, namespace=namespace)

    # ------------------------------------------------------------------
    # Поиск
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int | None = None,
        namespaces: Sequence[str] | None = None,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Найти похожие фрагменты в одном или нескольких namespace.

        Args:
            query: Поисковый запрос.
            top_k: Сколько результатов вернуть. По умолчанию из настроек.
            namespaces: Список namespace. По умолчанию основной.
            filter: Метаданные-фильтр Pinecone (работает только для полей,
                объявленных в схеме индекса).

        Returns:
            list[SearchHit]: Результаты, отсортированные по убыванию score.
        """
        query = query.strip()
        if not query:
            return []

        limit = top_k or self.settings.top_k
        target_namespaces = list(namespaces or [self.namespace])
        # Убираем пустые и повторяющиеся namespace, сохраняя порядок.
        ordered: list[str] = []
        for namespace in target_namespaces:
            if namespace and namespace not in ordered:
                ordered.append(namespace)

        hits: list[SearchHit] = []
        for namespace in ordered:
            try:
                if self.is_document_index:
                    hits.extend(
                        self._search_documents(query, limit, namespace, filter)
                    )
                else:
                    hits.extend(self._search_vectors(query, limit, namespace, filter))
            except Exception as exc:
                if _is_missing_namespace_error(exc):
                    logger.info("Namespace %s не найден, пропускаю", namespace)
                    continue
                raise

        # Дедупликация по id + namespace, затем сортировка по score.
        unique: dict[tuple[str, str], SearchHit] = {}
        for hit in hits:
            key = (hit.id, hit.namespace)
            current = unique.get(key)
            if current is None or hit.score > current.score:
                unique[key] = hit
        return sorted(unique.values(), key=lambda item: item.score, reverse=True)[:limit]

    def _search_documents(
        self,
        query: str,
        top_k: int,
        namespace: str,
        filter: dict[str, Any] | None,
    ) -> list[SearchHit]:
        """Поиск через Documents API (встроенные эмбеддинги Pinecone)."""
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
            filter=filter,
        )
        data = _to_dict(response)
        matches = data.get("matches") or []
        hits: list[SearchHit] = []
        for match in matches:
            item = _to_dict(match)
            if not item:
                item = {
                    "id": getattr(match, "id", ""),
                    "score": getattr(match, "score", 0.0),
                }
                if hasattr(match, "to_dict"):
                    item.update(match.to_dict())
            text = str(
                item.get(self.text_field)
                or item.get("chunk_text")
                or item.get("text")
                or ""
            ).strip()
            metadata = {
                key: value
                for key, value in item.items()
                if key not in {"_id", "id", "_score", "score", self.text_field}
                and value is not None
            }
            hits.append(
                SearchHit(
                    id=str(item.get("_id") or item.get("id") or ""),
                    score=float(item.get("_score") or item.get("score") or 0.0),
                    text=text,
                    metadata=metadata,
                    namespace=namespace,
                )
            )
        return hits

    def _search_vectors(
        self,
        query: str,
        top_k: int,
        namespace: str,
        filter: dict[str, Any] | None,
    ) -> list[SearchHit]:
        """Поиск по классическому векторному индексу."""
        vector = self.embeddings.embed_query(query)
        response = self.index.query(
            vector=vector,
            top_k=top_k,
            namespace=namespace,
            filter=filter,
            include_metadata=True,
            include_values=False,
        )
        data = _to_dict(response)
        matches = data.get("matches") or []
        hits: list[SearchHit] = []
        for match in matches:
            item = _to_dict(match)
            metadata = dict(item.get("metadata") or {})
            text = str(
                metadata.pop("text", "")
                or metadata.pop(self.text_field, "")
                or ""
            ).strip()
            hits.append(
                SearchHit(
                    id=str(item.get("id", "")),
                    score=float(item.get("score", 0.0) or 0.0),
                    text=text,
                    metadata=metadata,
                    namespace=namespace,
                )
            )
        return hits

    # ------------------------------------------------------------------
    # Удаление (полезно для тестов и переиндексации)
    # ------------------------------------------------------------------
    def delete_ids(self, ids: Sequence[str], namespace: str | None = None) -> None:
        """Удалить записи по идентификаторам."""
        clean_ids = [str(item) for item in ids if str(item).strip()]
        if not clean_ids:
            return
        namespace = namespace or self.namespace
        if self.is_document_index:
            self.index.documents.delete(namespace=namespace, ids=clean_ids)
        else:
            self.index.delete(ids=clean_ids, namespace=namespace)

    def delete_namespace(self, namespace: str) -> None:
        """Удалить namespace целиком."""
        self.index.delete_namespace(name=namespace)
