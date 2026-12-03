"""RAG-агент для будущего Telegram-бота.

Класс :class:`RAGAgent` умеет:

1. подключаться к Pinecone и искать по векторной базе;
2. читать веб-страницы по ссылке, разбивать их на чанки и сохранять;
3. находить важные факты о пользователе эвристиками и запоминать их;
4. отвечать на вопросы с предварительным поиском по Pinecone;
5. вызывать инструменты агента: реальную погоду (Open-Meteo) и поиск
   в интернете (DuckDuckGo + Wikipedia).

Запуск без аргументов выполняет тестовую проверку подключения и поиска:

    python rag_agent.py

Другие режимы:

    python rag_agent.py "Какой факт о музыкантах есть в базе?"
    python rag_agent.py --url https://example.com "О чём эта страница?"
    python rag_agent.py --interactive
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote, urlparse

import requests
from bs4 import BeautifulSoup
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from config import Settings, get_settings
from vector_store import PineconeStore, SearchHit, safe_namespace

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Контекст и результаты
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class RAGContext:
    """Контекст, который передаётся инструментам агента.

    Attributes:
        user_id: Идентификатор пользователя (для Telegram — chat/user id).
        thread_id: Идентификатор диалога для памяти LangGraph.
        skip_knowledge_base: Не искать в Pinecone, если ответ строится на
            прямом запросе к внешнему API.
    """

    user_id: str
    thread_id: str
    skip_knowledge_base: bool = False


@dataclass(slots=True)
class IngestResult:
    """Результат сохранения веб-страницы.

    Attributes:
        url: Адрес страницы.
        title: Заголовок страницы.
        chunks: Количество сохранённых чанков.
        ids: Идентификаторы записей в Pinecone.
        chars: Количество символов в извлечённом тексте.
    """

    url: str
    title: str
    chunks: int
    ids: list[str]
    chars: int


@dataclass(slots=True)
class AgentReply:
    """Ответ агента с дополнительными сведениями.

    Attributes:
        text: Текст ответа для пользователя.
        hits: Фрагменты, найденные в Pinecone.
        saved_facts: Факты о пользователе, сохранённые в этом сообщении.
        ingested_urls: Страницы, сохранённые в этом сообщении.
    """

    text: str
    hits: list[SearchHit] = field(default_factory=list)
    saved_facts: list[str] = field(default_factory=list)
    ingested_urls: list[IngestResult] = field(default_factory=list)

    def __str__(self) -> str:
        """Позволяет передавать объект туда, где ожидается строка."""
        return self.text


# ---------------------------------------------------------------------------
# Внешние API: погода (Open-Meteo) и поиск (DuckDuckGo + Wikipedia)
# ---------------------------------------------------------------------------
WEATHER_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DUCKDUCKGO_API_URL = "https://api.duckduckgo.com/"
WIKIPEDIA_API_URL = "https://{lang}.wikipedia.org/w/api.php"
DEFAULT_EXTERNAL_TIMEOUT = 15

_EXTERNAL_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36 RAGBot/1.0"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}

# Wikimedia блокирует запросы с браузерным User-Agent без контакта (HTTP 429).
# Для Wikipedia используем отдельный честный User-Agent.
_WIKIPEDIA_HEADERS = {
    "User-Agent": "RAGBot/1.0 (educational RAG project)",
    "Accept": "application/json",
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}

# Коды WMO, которые возвращает Open-Meteo в поле weather_code.
_WMO_DESCRIPTIONS: dict[int, str] = {
    0: "Ясно",
    1: "Преимущественно ясно",
    2: "Переменная облачность",
    3: "Пасмурно",
    45: "Туман",
    48: "Изморозь и туман",
    51: "Слабая морось",
    53: "Умеренная морось",
    55: "Сильная морось",
    56: "Слабая ледяная морось",
    57: "Сильная ледяная морось",
    61: "Небольшой дождь",
    63: "Умеренный дождь",
    65: "Сильный дождь",
    66: "Небольшой ледяной дождь",
    67: "Сильный ледяной дождь",
    71: "Небольшой снег",
    73: "Умеренный снег",
    75: "Сильный снег",
    77: "Снежная крупа",
    80: "Небольшие ливни",
    81: "Умеренные ливни",
    82: "Сильные ливни",
    85: "Небольшие снежные ливни",
    86: "Сильные снежные ливни",
    95: "Гроза",
    96: "Гроза с небольшим градом",
    99: "Гроза с сильным градом",
}


def _external_get_json(
    url: str,
    params: dict[str, Any],
    timeout: int,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Выполнить GET-запрос и вернуть JSON-объект.

    Args:
        url: Адрес API.
        params: Query-параметры запроса.
        timeout: Таймаут в секундах.
        headers: HTTP-заголовки. По умолчанию — общий браузерный User-Agent.

    Returns:
        dict[str, Any]: Разобранный JSON-объект.

    Raises:
        requests.RequestException: Если запрос завершился ошибкой.
        ValueError: Если ответ не является JSON-объектом.
    """
    logger.info("Внешний GET: %s", url)
    response = requests.get(
        url,
        params=params,
        timeout=timeout,
        headers=headers or _EXTERNAL_HEADERS,
    )
    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError(f"{url} вернул ответ, который не удалось разобрать как JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{url} вернул JSON неожидаемого формата")
    return payload


def _round_number(value: Any, digits: int = 1) -> Any:
    """Округлить число, если значение приводится к float."""
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return value


def _weather_description(code: Any) -> str:
    """Преобразовать код WMO в описание на русском."""
    try:
        return _WMO_DESCRIPTIONS.get(int(code), "Нет данных")
    except (TypeError, ValueError):
        return "Нет данных"


def fetch_weather(
    city: str,
    timeout: int = DEFAULT_EXTERNAL_TIMEOUT,
) -> dict[str, Any]:
    """Получить текущую погоду в городе через Open-Meteo.

    Сначала выполняется геокодирование названия города, затем запрос
    текущей погоды по найденным координатам. Ошибки сети и некорректные
    ответы API возвращаются как ``{"status": "error", ...}``, чтобы агент
    мог объяснить проблему пользователю, а не падать.

    Args:
        city: Название города.
        timeout: Таймаут HTTP-запросов в секундах.

    Returns:
        dict[str, Any]: Данные о погоде или описание ошибки.
    """
    city = " ".join((city or "").split())
    if not city:
        return {"status": "error", "error": "Не указан город."}

    logger.info("Запрос погоды для города: %s", city)

    try:
        geocode = _external_get_json(
            WEATHER_GEOCODE_URL,
            {
                "name": city,
                "count": 1,
                "language": "ru",
                "format": "json",
            },
            timeout,
        )
    except (requests.RequestException, ValueError) as exc:
        return {
            "status": "error",
            "city": city,
            "error": f"Не удалось получить координаты города: {exc}",
        }

    places = geocode.get("results")
    if not isinstance(places, list) or not places:
        return {
            "status": "error",
            "city": city,
            "error": "Город не найден. Уточните название.",
        }

    place = places[0]
    if not isinstance(place, dict):
        return {
            "status": "error",
            "city": city,
            "error": "API геокодирования вернул неожидаемый формат.",
        }

    latitude = place.get("latitude")
    longitude = place.get("longitude")
    if latitude is None or longitude is None:
        return {
            "status": "error",
            "city": city,
            "error": "API геокодирования не вернул координаты города.",
        }

    try:
        forecast = _external_get_json(
            WEATHER_FORECAST_URL,
            {
                "latitude": latitude,
                "longitude": longitude,
                "current": (
                    "temperature_2m,apparent_temperature,"
                    "relative_humidity_2m,precipitation,"
                    "weather_code,wind_speed_10m"
                ),
                "timezone": "auto",
                "temperature_unit": "celsius",
                "wind_speed_unit": "kmh",
                "precipitation_unit": "mm",
            },
            timeout,
        )
    except (requests.RequestException, ValueError) as exc:
        return {
            "status": "error",
            "city": city,
            "error": f"Не удалось получить прогноз погоды: {exc}",
        }

    current = forecast.get("current")
    if not isinstance(current, dict) or "temperature_2m" not in current:
        return {
            "status": "error",
            "city": city,
            "error": "Погодный API не вернул текущие данные.",
        }

    weather_code = current.get("weather_code")
    return {
        "status": "ok",
        "city": place.get("name") or city,
        "country": place.get("country") or "",
        "latitude": latitude,
        "longitude": longitude,
        "timezone": forecast.get("timezone") or place.get("timezone") or "",
        "time": current.get("time"),
        "temperature_c": _round_number(current.get("temperature_2m")),
        "feels_like_c": _round_number(current.get("apparent_temperature")),
        "humidity_percent": current.get("relative_humidity_2m"),
        "precipitation_mm": _round_number(current.get("precipitation")),
        "wind_speed_kmh": _round_number(current.get("wind_speed_10m")),
        "weather_code": weather_code,
        "conditions": _weather_description(weather_code),
        "source": "Open-Meteo",
    }


def _strip_html(text: Any) -> str:
    """Убрать HTML-теги и лишние пробелы из фрагмента ответа API."""
    value = html.unescape(str(text or ""))
    value = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _add_search_result(
    results: list[dict[str, str]],
    seen: set[str],
    *,
    title: str,
    url: str,
    snippet: str,
    provider: str,
) -> None:
    """Добавить результат поиска, если URL корректен и ещё не встречался."""
    url = (url or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        return
    key = url.rstrip("/")
    if key in seen:
        return
    seen.add(key)
    results.append(
        {
            "title": _strip_html(title) or provider,
            "url": url,
            "snippet": _strip_html(snippet),
            "provider": provider,
        }
    )


def _duckduckgo_results(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Разобрать ответ DuckDuckGo Instant Answer API."""
    results: list[dict[str, str]] = []
    seen: set[str] = set()

    heading = str(payload.get("Heading") or "")
    abstract = str(payload.get("AbstractText") or "")
    if abstract:
        _add_search_result(
            results,
            seen,
            title=heading or "DuckDuckGo",
            url=str(payload.get("AbstractURL") or ""),
            snippet=abstract,
            provider="DuckDuckGo",
        )

    for item in payload.get("Results") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("Text") or "")
        _add_search_result(
            results,
            seen,
            title=text[:80] or "DuckDuckGo",
            url=str(item.get("FirstURL") or ""),
            snippet=text,
            provider="DuckDuckGo",
        )

    def walk(topics: Any) -> None:
        if not isinstance(topics, list):
            return
        for topic in topics:
            if not isinstance(topic, dict):
                continue
            nested = topic.get("Topics")
            if isinstance(nested, list):
                walk(nested)
                continue
            url = str(topic.get("FirstURL") or "")
            # Ссылки вида duckduckgo.com/c/... ведут на рубрики, а не на ответ.
            if "duckduckgo.com/c/" in url:
                continue
            text = str(topic.get("Text") or "")
            _add_search_result(
                results,
                seen,
                title=text[:80] or "DuckDuckGo",
                url=url,
                snippet=text,
                provider="DuckDuckGo",
            )

    walk(payload.get("RelatedTopics"))
    return results


def _wikipedia_results(
    payload: dict[str, Any],
    lang: str,
) -> list[dict[str, str]]:
    """Разобрать ответ Wikipedia Search API."""
    results: list[dict[str, str]] = []
    seen: set[str] = set()
    query = payload.get("query")
    search = query.get("search") if isinstance(query, dict) else None
    if not isinstance(search, list):
        return results

    for item in search:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        url = (
            f"https://{lang}.wikipedia.org/wiki/"
            f"{quote(title.replace(' ', '_'))}"
        )
        _add_search_result(
            results,
            seen,
            title=title,
            url=url,
            snippet=str(item.get("snippet") or ""),
            provider="Wikipedia",
        )
    return results


def web_search(
    query: str,
    timeout: int = DEFAULT_EXTERNAL_TIMEOUT,
) -> dict[str, Any]:
    """Найти информацию в интернете без API-ключа.

    Используется DuckDuckGo Instant Answer API, а если он не дал
    результатов — поиск Wikipedia на русском или английском языке.
    Сетевые ошибки и пустые ответы возвращаются как
    ``{"status": "error", ...}``.

    Args:
        query: Поисковый запрос.
        timeout: Таймаут HTTP-запросов в секундах.

    Returns:
        dict[str, Any]: Найденные результаты или описание ошибки.
    """
    query = " ".join((query or "").split())
    if not query:
        return {"status": "error", "error": "Пустой поисковый запрос."}

    logger.info("Веб-поиск: %s", query)

    results: list[dict[str, str]] = []
    providers: list[str] = []
    errors: list[str] = []

    try:
        duckduckgo = _external_get_json(
            DUCKDUCKGO_API_URL,
            {
                "q": query,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1,
                "t": "rag-agent",
            },
            timeout,
        )
    except (requests.RequestException, ValueError) as exc:
        errors.append(f"DuckDuckGo: {exc}")
    else:
        providers.append("DuckDuckGo")
        results.extend(_duckduckgo_results(duckduckgo))

    if not results:
        lang = "ru" if re.search(r"[А-Яа-яЁё]", query) else "en"
        try:
            wikipedia = _external_get_json(
                WIKIPEDIA_API_URL.format(lang=lang),
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": 5,
                    "format": "json",
                    "utf8": 1,
                },
                timeout,
                headers=_WIKIPEDIA_HEADERS,
            )
        except (requests.RequestException, ValueError) as exc:
            errors.append(f"Wikipedia: {exc}")
        else:
            providers.append(f"Wikipedia ({lang})")
            results.extend(_wikipedia_results(wikipedia, lang))

    if not results:
        logger.warning("Веб-поиск не дал результатов: %s", "; ".join(errors))
        return {
            "status": "error",
            "query": query,
            "error": "; ".join(errors)
            or "Поисковые API не вернули результатов. Попробуйте переформулировать запрос.",
            "results": [],
        }

    logger.info(
        "Веб-поиск: %s результатов, провайдеры: %s",
        len(results),
        ", ".join(providers),
    )
    return {
        "status": "ok",
        "query": query,
        "providers": providers,
        "results": results[:5],
    }


# ---------------------------------------------------------------------------
# Эвристики: ссылки, факты, чанки
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"(?:(?:https?://)|(?:www\.))[^\s<>\"']+", re.IGNORECASE)
_TRAILING_URL_CHARS = ".,;:!?)]}»\"'"


def extract_urls(text: str) -> list[str]:
    """Найти ссылки в сообщении без полноценного парсинга HTML.

    Args:
        text: Сообщение пользователя.

    Returns:
        list[str]: Нормализованные URL без повторений.
    """
    urls: list[str] = []
    for match in _URL_RE.findall(text or ""):
        url = match.rstrip(_TRAILING_URL_CHARS)
        if not url:
            continue
        if url.lower().startswith("www."):
            url = "https://" + url
        if url not in urls:
            urls.append(url)
    return urls


def remove_urls(text: str) -> str:
    """Убрать ссылки из сообщения, оставив сам вопрос."""
    cleaned = _URL_RE.sub(" ", text or "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(" \t\n-—:;,.")


_WEB_SEARCH_REQUEST_RE = re.compile(
    r"(?:"
    r"\b(?:найди|поищи|посмотри|узнай|проверь|погугли|загугли|search|google|look\s+up)\b"
    r"[^.!?\n]{0,60}?"
    r"(?:\bв\s+интернете\b|\bв\s+сети\b|\bонлайн\b|\bonline\b|\bweb\b|\binternet\b)"
    r"|"
    r"\b(?:поиск|search)\s+(?:в\s+интернете|в\s+сети|web|internet)\b"
    r"|"
    r"\b(?:погугли|загугли)\b"
    r"|"
    r"\bчто\s+(?:пишут|говорят)\s+в\s+интернете\b"
    r")",
    re.IGNORECASE,
)

_WEB_ACTION_PREFIX_RE = re.compile(
    r"^\s*(?:(?:пожалуйста|please)[,\s]+)?"
    r"(?:найди|поищи|посмотри|узнай|проверь|погугли|загугли|search|google|look\s+up)\b"
    r"(?:\s*,?\s*(?:пожалуйста|please)\b)?[\s,:-]*",
    re.IGNORECASE,
)

_WEB_MARKER_PREFIX_RE = re.compile(
    r"^\s*(?:мне\s+)?"
    r"(?:on\s+the\s+internet|on\s+the\s+web|the\s+web|"
    r"в\s+интернете|в\s+сети|онлайн|web|internet)\b[\s,:-]*",
    re.IGNORECASE,
)

_ABOUT_PREFIX_RE = re.compile(r"^\s*(?:о|об|про|for|about)\s+", re.IGNORECASE)


def is_web_search_request(text: str) -> bool:
    """Понять, просит ли пользователь явно искать в интернете.

    Args:
        text: Сообщение пользователя.

    Returns:
        bool: ``True`` для запросов вроде «найди в интернете…»,
        «поищи в сети…», «search the web…», «погугли…».
    """
    return bool(_WEB_SEARCH_REQUEST_RE.search(text or ""))


def web_query_from_request(text: str) -> str:
    """Убрать из запроса слова «найди в интернете», оставив суть.

    Args:
        text: Исходное сообщение пользователя.

    Returns:
        str: Очищенный поисковый запрос.
    """
    cleaned = _WEB_ACTION_PREFIX_RE.sub("", text or "")
    cleaned = _WEB_MARKER_PREFIX_RE.sub("", cleaned)
    cleaned = _ABOUT_PREFIX_RE.sub("", cleaned)
    cleaned = cleaned.strip(" \t\n,.:;-—")
    return cleaned or (text or "").strip()


def format_web_search_context(result: dict[str, Any]) -> str:
    """Преобразовать ответ ``web_search`` в текст для модели.

    Args:
        result: Результат ``web_search``.

    Returns:
        str: Готовый блок контекста с URL источников.
    """
    if result.get("status") != "ok":
        return (
            "Прямой поиск в интернете не удался: "
            f"{result.get('error') or 'неизвестная ошибка'}."
        )

    query = result.get("query") or ""
    lines = [f"Результаты прямого поиска в интернете по запросу «{query}»:"]
    for index, item in enumerate(result.get("results") or [], 1):
        lines.append(
            f"{index}. {item.get('title', '')}\n"
            f"URL: {item.get('url', '')}\n"
            f"{item.get('snippet', '')}".strip()
        )
    return "\n\n".join(lines)


_FACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bменя\s+зовут\s+[^.,;!?\n]+", re.IGNORECASE), "name"),
    (re.compile(r"\bя\s+живу\s+в\s+[^.,;!?\n]+", re.IGNORECASE), "location"),
    (re.compile(r"\bя\s+(?:работаю|тружусь)\s+[^.,;!?\n]+", re.IGNORECASE), "work"),
    (re.compile(r"\bя\s+учусь\s+[^.,;!?\n]+", re.IGNORECASE), "study"),
    (re.compile(r"\bмне\s+\d{1,3}\s+(?:год|года|лет)\b", re.IGNORECASE), "age"),
    (re.compile(r"\bмой\s+день\s+рождения\s+[^.,;!?\n]+", re.IGNORECASE), "birthday"),
    (re.compile(r"\bя\s+люблю\s+[^.,;!?\n]+", re.IGNORECASE), "preference"),
    (re.compile(r"\bмо[её]\s+хобби\s*[-—:]\s*[^.,;!?\n]+", re.IGNORECASE), "hobby"),
    (re.compile(r"\bя\s+предпочитаю\s+[^.,;!?\n]+", re.IGNORECASE), "preference"),
    (re.compile(r"\bзапомни,?\s+что\s+[^.!?\n]+", re.IGNORECASE), "explicit_memory"),
    (re.compile(r"\bу\s+меня\s+есть\s+[^.,;!?\n]+", re.IGNORECASE), "possession"),
    (re.compile(r"\bmy\s+name\s+is\s+[^.,;!?\n]+", re.IGNORECASE), "name"),
    (re.compile(r"\bi\s+live\s+in\s+[^.,;!?\n]+", re.IGNORECASE), "location"),
    (
        re.compile(
            r"\bi\s+(?:work|study)\s+(?:as|at|in)?\s*[^.,;!?\n]+",
            re.IGNORECASE,
        ),
        "work",
    ),
    (
        re.compile(r"\bi\s+am\s+\d{1,3}\s+years?\s+old\b", re.IGNORECASE),
        "age",
    ),
    (re.compile(r"\bi\s+(?:like|love)\s+[^.,;!?\n]+", re.IGNORECASE), "preference"),
    (re.compile(r"\bremember\s+that\s+[^.!?\n]+", re.IGNORECASE), "explicit_memory"),
]


def extract_user_facts(text: str) -> list[tuple[str, str]]:
    """Найти в сообщении важные факты о пользователе.

    Это простая эвристика без вызова модели: она ищет характерные
    конструкции вроде «меня зовут…», «я живу в…», «запомни, что…».

    Args:
        text: Сообщение пользователя.

    Returns:
        list[tuple[str, str]]: Пары «факт, тип факта» без повторов.
    """
    if not text or not text.strip():
        return []

    sentences = [
        part.strip(" \t\r\n—–-")
        for part in re.split(r"(?<=[.!?])\s+|\n+", text)
        if part.strip()
    ]
    facts: list[tuple[str, str]] = []
    seen: set[str] = set()
    for sentence in sentences:
        for pattern, fact_type in _FACT_PATTERNS:
            if not pattern.search(sentence):
                continue
            fact = re.sub(r"\s+", " ", sentence).strip()
            # Не сохраняем слишком короткие обрывки и сами вопросы.
            if len(fact) < 5 or fact.endswith("?"):
                continue
            key = fact.lower()
            if key not in seen:
                seen.add(key)
                facts.append((fact, fact_type))
            break
    return facts


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    """Разбить текст на перекрывающиеся чанки.

    Сначала по возможности режем по абзацам/предложениям, а не посреди слова.

    Args:
        text: Исходный текст.
        chunk_size: Целевой размер чанка в символах.
        overlap: Перекрытие соседних чанков.

    Returns:
        list[str]: Список непустых чанков.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть положительным")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap должен быть в диапазоне [0, chunk_size)")

    normalized = re.sub(r"[ \t]+", " ", text or "")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    length = len(normalized)
    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            # Ищем удобную границу не в самом начале чанка.
            floor = start + int(chunk_size * 0.55)
            best = -1
            for separator in ("\n\n", "\n", ". ", "! ", "? ", " "):
                position = normalized.rfind(separator, floor, end)
                if position > best:
                    best = position + len(separator)
            if best > start:
                end = best

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(start + 1, end - overlap)

    return chunks


def _clean_page_text(text: str) -> str:
    """Убрать пустые строки и лишние пробелы из текста страницы."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned: list[str] = []
    blank = False
    for line in lines:
        if not line:
            if not blank:
                cleaned.append("")
            blank = True
            continue
        blank = False
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def _fetch_page(url: str, timeout: int, max_chars: int) -> tuple[str, str]:
    """Скачать страницу и извлечь заголовок и основной текст.

    Args:
        url: Адрес страницы.
        timeout: Таймаут запроса в секундах.
        max_chars: Максимум символов текста.

    Returns:
        tuple[str, str]: Заголовок и очищенный текст.

    Raises:
        requests.RequestException: Если запрос не удался.
        ValueError: Если на странице не найден текст.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36 RAGBot/1.0"
        ),
        "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
    }
    response = requests.get(url, timeout=timeout, headers=headers)
    response.raise_for_status()

    content_type = response.headers.get("content-type", "").lower()
    if "html" not in content_type and "xml" not in content_type:
        text = response.text
        title = urlparse(url).netloc or url
    else:
        if not response.encoding or response.encoding.lower() in {"iso-8859-1", "ascii"}:
            response.encoding = response.apparent_encoding or "utf-8"
        soup = BeautifulSoup(response.text, "html.parser")
        title = _clean_page_text(soup.title.get_text(" ", strip=True)) if soup.title else ""
        for tag in soup(
            [
                "script",
                "style",
                "noscript",
                "svg",
                "form",
                "nav",
                "header",
                "footer",
                "aside",
                "iframe",
            ]
        ):
            tag.decompose()
        main = (
            soup.find("article")
            or soup.find("main")
            or soup.find(attrs={"role": "main"})
            or soup.body
            or soup
        )
        text = main.get_text("\n")
        if not title:
            title = urlparse(url).netloc or url

    text = _clean_page_text(text)[:max_chars]
    if not text:
        raise ValueError(f"На странице {url} не найден текст")
    return title.strip() or url, text


def _sha_id(prefix: str, *parts: str) -> str:
    """Сделать стабильный идентификатор записи."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]
    return f"{prefix}-{digest}"


# ---------------------------------------------------------------------------
# RAG-агент
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """Ты — умный помощник, который отвечает на вопросы по базе знаний.
Твои правила:
1. Сначала опирайся на контекст, переданный в сообщении: это могут быть
   фрагменты Pinecone или результаты прямого запроса к интернету.
2. Если контекста недостаточно или нужны подробности, вызови инструмент
   search_knowledge_base с новым поисковым запросом. Если в контексте уже
   есть результаты прямого поиска в интернете, не вызывай search_web снова.
3. Если пользователь спрашивает о погоде, вызови get_weather с названием
   города. Если нужны свежие данные из интернета, вызови search_web и
   опирайся на полученные результаты. Не придумывай данные, если API
   вернул ошибку — честно сообщи о проблеме.
4. Если пользователь сообщает важный факт о себе, вызови
   remember_user_fact, чтобы сохранить его в долгую память.
5. Если нужен текст веб-страницы по ссылке, вызови read_web_page.
6. Не выдумывай факты. Если ответа нет в контексте и инструментах,
   так и скажи.
7. В ответе указывай источник (URL или название фрагмента), если он есть.
8. Отвечай на языке пользователя, кратко и по делу.
"""


class RAGAgent:
    """RAG-агент с Pinecone, OpenAI-совместимым провайдером и инструментами.

    Args:
        settings: Настройки приложения. Если не переданы, читаются из ``.env``.
        store: Готовое хранилище Pinecone. Если не передано, создаётся.

    Attributes:
        settings: Настройки приложения.
        store: Хранилище Pinecone.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        store: PineconeStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.validate()
        self.store = store or PineconeStore(self.settings)

        self._checkpointer = InMemorySaver()
        self._tools = self._build_tools()
        self._agent = create_agent(
            model=self._build_model(),
            tools=self._tools,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=self._checkpointer,
            context_schema=RAGContext,
        )

    # ------------------------------------------------------------------
    # Сборка модели и инструментов
    # ------------------------------------------------------------------
    def _build_model(self) -> ChatOpenAI:
        """Создать чат-модель через ProxyAPI (OpenAI-совместимый endpoint)."""
        return ChatOpenAI(
            model=self.settings.chat_model,
            api_key=self.settings.proxyapi_key,
            base_url=self.settings.proxyapi_base_url,
            temperature=self.settings.temperature,
            timeout=self.settings.request_timeout,
            max_retries=2,
        )

    def _build_tools(self) -> list[Any]:
        """Собрать инструменты агента, включая привязанные к этому агенту."""
        agent = self

        @tool
        def search_knowledge_base(query: str, runtime: ToolRuntime[RAGContext]) -> str:
            """Найти информацию в личной базе знаний Pinecone.

            Args:
                query: Поисковый запрос.

            Returns:
                str: Найденные фрагменты с источниками.
            """
            if runtime.context.skip_knowledge_base:
                return (
                    "Поиск по Pinecone отключён: для этого запроса уже "
                    "выполнен прямой запрос к интернету."
                )
            hits = agent.search(query, user_id=runtime.context.user_id, top_k=5)
            if not hits:
                return "В базе знаний ничего не найдено."
            return "\n\n".join(hit.as_context(i) for i, hit in enumerate(hits, 1))

        @tool
        def remember_user_fact(
            fact: str, runtime: ToolRuntime[RAGContext]
        ) -> str:
            """Сохранить важный факт о пользователе в долгую память.

            Args:
                fact: Факт, который нужно запомнить.

            Returns:
                str: Подтверждение сохранения.
            """
            saved = agent.remember_fact(
                fact=fact,
                user_id=runtime.context.user_id,
                fact_type="explicit_memory",
            )
            if saved is None:
                return "Факт не сохранён: текст слишком короткий."
            return "Факт сохранён в памяти пользователя."

        @tool
        def read_web_page(
            url: str, runtime: ToolRuntime[RAGContext]
        ) -> str:
            """Прочитать веб-страницу, сохранить её чанки в Pinecone.

            Args:
                url: Адрес страницы.

            Returns:
                str: Краткий отчёт о сохранении.
            """
            result = agent.ingest_url(url=url, user_id=runtime.context.user_id)
            return (
                f"Страница «{result.title}» сохранена: "
                f"{result.chunks} чанков, {result.chars} символов."
            )

        @tool
        def get_weather(city: str) -> dict[str, Any]:
            """Узнать текущую погоду в городе через Open-Meteo.

            Args:
                city: Название города, например «Москва» или «Berlin».

            Returns:
                dict[str, Any]: Температура, ощущения, влажность, ветер и
                описание погоды либо словарь с ошибкой.
            """
            return fetch_weather(
                city,
                timeout=agent.settings.request_timeout,
            )

        @tool
        def search_web(query: str) -> dict[str, Any]:
            """Найти свежую информацию в интернете.

            Использует DuckDuckGo Instant Answer API и Wikipedia.
            Подходит для новостей, фактов и ссылок на источники.

            Args:
                query: Поисковый запрос.

            Returns:
                dict[str, Any]: Список результатов с заголовком, URL и
                фрагментом текста либо словарь с ошибкой.
            """
            return web_search(
                query,
                timeout=agent.settings.request_timeout,
            )

        return [
            get_weather,
            search_web,
            search_knowledge_base,
            remember_user_fact,
            read_web_page,
        ]

    # ------------------------------------------------------------------
    # Namespace и память
    # ------------------------------------------------------------------
    def facts_namespace(self, user_id: str) -> str:
        """Вернуть namespace для личных фактов пользователя."""
        return safe_namespace(
            user_id,
            prefix=self.settings.user_namespace_prefix,
        )

    def search(
        self,
        query: str,
        user_id: str = "default",
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Найти релевантные фрагменты в общей базе и памяти пользователя.

        Args:
            query: Поисковый запрос.
            user_id: Пользователь, чью память нужно учесть.
            top_k: Количество результатов.

        Returns:
            list[SearchHit]: Результаты поиска.
        """
        namespaces = [
            self.settings.pinecone_namespace,
            self.facts_namespace(user_id),
        ]
        return self.store.search(query, top_k=top_k, namespaces=namespaces)

    def remember_fact(
        self,
        fact: str,
        user_id: str = "default",
        fact_type: str = "note",
    ) -> str | None:
        """Сохранить факт о пользователе в Pinecone.

        Args:
            fact: Текст факта.
            user_id: Идентификатор пользователя.
            fact_type: Тип факта (name, location, preference и т.п.).

        Returns:
            str | None: Идентификатор записи или ``None``, если факт пустой.
        """
        fact = re.sub(r"\s+", " ", (fact or "").strip())
        if len(fact) < 3:
            return None
        record_id = _sha_id("fact", user_id, fact.lower())
        metadata = {
            "title": "Факт о пользователе",
            "kind": "user_fact",
            "fact_type": fact_type,
            "user_id": str(user_id),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.store.add_texts(
            [fact],
            [metadata],
            [record_id],
            namespace=self.facts_namespace(user_id),
        )
        logger.info("Сохранён факт о пользователе %s: %s", user_id, fact)
        return record_id

    def remember_user_facts(self, message: str, user_id: str = "default") -> list[str]:
        """Найти и сохранить факты о пользователе из сообщения.

        Args:
            message: Сообщение пользователя.
            user_id: Идентификатор пользователя.

        Returns:
            list[str]: Сохранённые факты (без дублей).
        """
        saved: list[str] = []
        for fact, fact_type in extract_user_facts(message):
            if self.remember_fact(fact, user_id=user_id, fact_type=fact_type):
                saved.append(fact)
        return saved

    # ------------------------------------------------------------------
    # Чтение URL
    # ------------------------------------------------------------------
    def ingest_url(
        self,
        url: str,
        user_id: str = "default",
        extra_metadata: dict[str, Any] | None = None,
    ) -> IngestResult:
        """Скачать страницу, разбить на чанки и сохранить в Pinecone.

        Args:
            url: Адрес страницы.
            user_id: Пользователь, по чьей просьбе сохраняется страница.
            extra_metadata: Дополнительные метаданные для всех чанков.

        Returns:
            IngestResult: Сведения о сохранении.

        Raises:
            ValueError: Если URL некорректен или на странице нет текста.
            requests.RequestException: Если страницу не удалось скачать.
        """
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Некорректный URL: {url}")

        title, text = _fetch_page(
            url,
            timeout=self.settings.request_timeout,
            max_chars=self.settings.max_url_chars,
        )
        chunks = chunk_text(
            text,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"Не удалось разбить страницу {url} на чанки")

        created_at = datetime.now(timezone.utc).isoformat()
        ids: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for index, chunk in enumerate(chunks):
            chunk_id = _sha_id("web", url, str(index), chunk)
            ids.append(chunk_id)
            metadata: dict[str, Any] = {
                "title": title,
                "source": url,
                "url": url,
                "kind": "web_page",
                "chunk_index": index,
                "created_at": created_at,
                "user_id": str(user_id),
            }
            if extra_metadata:
                metadata.update(extra_metadata)
            metadatas.append(metadata)

        self.store.add_texts(
            chunks,
            metadatas,
            ids,
            namespace=self.settings.pinecone_namespace,
        )
        logger.info(
            "Сохранена страница %s (%s чанков) в namespace %s",
            url,
            len(chunks),
            self.settings.pinecone_namespace,
        )
        return IngestResult(
            url=url,
            title=title,
            chunks=len(chunks),
            ids=ids,
            chars=len(text),
        )

    # ------------------------------------------------------------------
    # Ответы
    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        user_id: str = "default",
        thread_id: str | None = None,
        top_k: int | None = None,
    ) -> str:
        """Ответить на вопрос с предварительным поиском в Pinecone.

        Args:
            question: Вопрос пользователя.
            user_id: Идентификатор пользователя.
            thread_id: Идентификатор диалога для памяти LangGraph.
            top_k: Количество фрагментов контекста.

        Returns:
            str: Текст ответа.
        """
        return self.ask_with_sources(
            question=question,
            user_id=user_id,
            thread_id=thread_id,
            top_k=top_k,
        ).text

    def _direct_web_context(self, question: str) -> str | None:
        """Выполнить прямой веб-поиск, если пользователь явно его просит.

        Args:
            question: Вопрос пользователя.

        Returns:
            str | None: Контекст с результатами API или ``None``, если
            запрос не требует прямого веб-поиска.
        """
        if not is_web_search_request(question):
            return None

        query = web_query_from_request(question)
        logger.info("Прямой веб-поиск без Pinecone: %s", query)
        result = web_search(query, timeout=self.settings.request_timeout)
        return format_web_search_context(result)

    def ask_with_sources(
        self,
        question: str,
        user_id: str = "default",
        thread_id: str | None = None,
        top_k: int | None = None,
    ) -> AgentReply:
        """Ответить на вопрос и вернуть найденные источники.

        Если пользователь прямо просит «найти в интернете», сначала
        выполняется GET-запрос к поисковому API, а Pinecone не используется.

        Args:
            question: Вопрос пользователя.
            user_id: Идентификатор пользователя.
            thread_id: Идентификатор диалога для памяти LangGraph.
            top_k: Количество фрагментов контекста.

        Returns:
            AgentReply: Ответ и найденные фрагменты.

        Raises:
            ValueError: Если вопрос пустой.
        """
        question = (question or "").strip()
        if not question:
            raise ValueError("Вопрос не должен быть пустым")

        direct_context = self._direct_web_context(question)
        skip_knowledge_base = direct_context is not None

        if skip_knowledge_base:
            hits: list[SearchHit] = []
            context = direct_context or ""
            prompt = (
                f"Вопрос пользователя: {question}\n\n"
                "Пользователь явно попросил поиск в интернете. Ниже — "
                "результаты прямого API-запроса (Pinecone не использовался):\n"
                f"{context}\n\n"
                "Ответь по этим результатам и укажи URL источников. "
                "Не вызывай search_web повторно."
            )
        else:
            hits = self.search(question, user_id=user_id, top_k=top_k)
            context = (
                "\n\n".join(hit.as_context(i) for i, hit in enumerate(hits, 1))
                if hits
                else "В базе знаний пока нет релевантных фрагментов."
            )
            prompt = (
                f"Вопрос пользователя: {question}\n\n"
                f"Контекст из Pinecone:\n{context}"
            )

        thread_id = thread_id or f"user-{user_id}"
        result = self._agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config={"configurable": {"thread_id": thread_id}},
            context=RAGContext(
                user_id=str(user_id),
                thread_id=thread_id,
                skip_knowledge_base=skip_knowledge_base,
            ),
        )
        return AgentReply(text=_extract_answer_text(result), hits=hits)

    def handle_message(
        self,
        message: str,
        user_id: str = "default",
        thread_id: str | None = None,
        top_k: int | None = None,
    ) -> AgentReply:
        """Обработать сообщение как это будет делать Telegram-бот.

        Метод:
        1. сохраняет важные факты о пользователе;
        2. находит ссылки и сохраняет страницы в Pinecone;
        3. отвечает на оставшийся вопрос.

        Args:
            message: Сообщение пользователя.
            user_id: Идентификатор пользователя.
            thread_id: Идентификатор диалога.
            top_k: Количество фрагментов контекста.

        Returns:
            AgentReply: Ответ и служебные сведения.
        """
        message = (message or "").strip()
        if not message:
            return AgentReply(text="Напишите вопрос или пришлите ссылку.")

        saved_facts = self.remember_user_facts(message, user_id=user_id)
        urls = extract_urls(message)
        question = remove_urls(message)

        ingested: list[IngestResult] = []
        url_errors: list[str] = []
        for url in urls:
            try:
                ingested.append(self.ingest_url(url, user_id=user_id))
            except Exception as exc:  # сеть/сайт могут быть недоступны
                logger.warning("Не удалось прочитать %s: %s", url, exc)
                url_errors.append(f"{url}: {exc}")

        if question:
            reply = self.ask_with_sources(
                question=question,
                user_id=user_id,
                thread_id=thread_id,
                top_k=top_k,
            )
            reply.saved_facts = saved_facts
            reply.ingested_urls = ingested
            if url_errors:
                reply.text += "\n\nНе удалось прочитать: " + "; ".join(url_errors)
            return reply

        lines: list[str] = []
        for item in ingested:
            lines.append(
                f"Сохранил страницу «{item.title}» ({item.url}): "
                f"{item.chunks} чанков."
            )
        for error in url_errors:
            lines.append(f"Не удалось прочитать {error}")
        if not lines:
            lines.append("Ссылка не найдена.")
        if saved_facts:
            lines.append(f"Запомнил фактов: {len(saved_facts)}.")
        return AgentReply(
            text="\n".join(lines),
            saved_facts=saved_facts,
            ingested_urls=ingested,
        )

    # ------------------------------------------------------------------
    # Служебное
    # ------------------------------------------------------------------
    def healthcheck(self) -> dict[str, Any]:
        """Вернуть сведения о подключении и настройках агента."""
        info = self.store.healthcheck()
        info.update(
            {
                "chat_model": self.settings.chat_model,
                "embedding_model": self.settings.embedding_model,
                "top_k": self.settings.top_k,
                "tools": [getattr(item, "name", str(item)) for item in self._tools],
            }
        )
        return info

    def reset_memory(self, thread_id: str) -> None:
        """Удалить историю диалога из памяти процесса.

        Args:
            thread_id: Идентификатор диалога, который нужно забыть.
        """
        # InMemorySaver хранит checkpoint'ы в памяти процесса. Для удаления
        # достаточно убрать их из внутреннего хранилища, если API это позволяет.
        storage = getattr(self._checkpointer, "storage", None)
        if isinstance(storage, dict):
            storage.pop(thread_id, None)


def _extract_answer_text(result: Any) -> str:
    """Достать текст последнего ответа агента из результата LangGraph."""
    messages = result.get("messages", []) if isinstance(result, dict) else []
    for message in reversed(messages):
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        text = _content_to_text(content)
        if text:
            return text
    return "Не удалось получить ответ от модели."


def _content_to_text(content: Any) -> str:
    """Преобразовать content сообщения в строку (OpenAI может вернуть блоки)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif "text" in block:
                    parts.append(str(block["text"]))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _configure_stdio() -> None:
    """Включить UTF-8 в консоли Windows, чтобы русский текст не ломался."""
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _print_hits(hits: list[SearchHit]) -> None:
    """Напечатать результаты поиска в удобном виде."""
    if not hits:
        print("Ничего не найдено.")
        return
    for index, hit in enumerate(hits, 1):
        preview = re.sub(r"\s+", " ", hit.text)[:280]
        print(f"{index}. score={hit.score:.4f} id={hit.id} source={hit.source}")
        print(f"   {preview}")


def _run_smoke_test(agent: RAGAgent) -> int:
    """Проверить подключение к Pinecone и выполнить тестовый поиск."""
    print("=== Проверка подключения ===")
    info = agent.healthcheck()
    print(json.dumps(info, ensure_ascii=False, indent=2, default=str))

    question = "Какие факты о музыкантах есть в базе?"
    print(f"\n=== Тестовый поиск: {question} ===")
    hits = agent.search(question, user_id="demo", top_k=5)
    _print_hits(hits)
    if not hits:
        print(
            "\nПоиск не вернул результатов. Это не ошибка подключения: "
            "возможно, основной namespace пуст."
        )

    print("\n=== Проверка ответа агента (ответ не обязателен) ===")
    try:
        reply = agent.handle_message(
            question,
            user_id="demo",
            thread_id="smoke-test",
        )
        print(reply.text)
    except Exception as exc:
        print(f"Ответ агента не получен: {exc}")
        print("Подключение к Pinecone при этом уже проверено выше.")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    _configure_stdio()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="RAG-агент с Pinecone")
    parser.add_argument("question", nargs="*", help="Вопрос агенту")
    parser.add_argument(
        "--url",
        action="append",
        default=[],
        help="Ссылка, которую нужно прочитать перед ответом (можно несколько)",
    )
    parser.add_argument("--user-id", default="cli-user", help="Идентификатор пользователя")
    parser.add_argument("--thread-id", default="cli-thread", help="Идентификатор диалога")
    parser.add_argument("--interactive", action="store_true", help="Чат в консоли")
    args = parser.parse_args(argv)

    try:
        agent = RAGAgent()
    except Exception as exc:
        print(f"Не удалось создать RAG-агента: {exc}")
        return 1

    if args.interactive:
        print("Введите вопрос или ссылку. Для выхода: выход")
        while True:
            try:
                message = input("Вы: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if message.lower() in {"выход", "exit", "quit", "q"}:
                break
            if not message:
                continue
            try:
                print(agent.handle_message(message, user_id=args.user_id, thread_id=args.thread_id))
            except Exception as exc:
                print(f"Ошибка: {exc}")
        return 0

    if args.question or args.url:
        message = " ".join(args.question)
        if args.url:
            message = " ".join(args.url + [message])
        try:
            reply = agent.handle_message(
                message,
                user_id=args.user_id,
                thread_id=args.thread_id,
            )
        except Exception as exc:
            print(f"Ошибка: {exc}")
            return 1
        print(reply.text)
        return 0

    return _run_smoke_test(agent)


if __name__ == "__main__":
    raise SystemExit(main())
