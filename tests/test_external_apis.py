"""Тесты внешних API без реальных сетевых запросов.

Запуск:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import patch

import requests

from rag_agent import fetch_weather, web_search


class FakeResponse:
    """Минимальная замена requests.Response для тестов."""

    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


GEOCODE_OK = {
    "results": [
        {
            "name": "Москва",
            "country": "Россия",
            "latitude": 55.75,
            "longitude": 37.62,
            "timezone": "Europe/Moscow",
        }
    ]
}

FORECAST_OK = {
    "timezone": "Europe/Moscow",
    "current": {
        "time": "2026-12-03T12:00",
        "temperature_2m": -4.24,
        "apparent_temperature": -8.06,
        "relative_humidity_2m": 82,
        "precipitation": 0.0,
        "weather_code": 71,
        "wind_speed_10m": 11.54,
    },
}


class WeatherTest(unittest.TestCase):
    @patch("rag_agent.requests.get")
    def test_fetch_weather_parses_two_step_response(self, get_mock: Any) -> None:
        get_mock.side_effect = [
            FakeResponse(GEOCODE_OK),
            FakeResponse(FORECAST_OK),
        ]

        weather = fetch_weather("  Москва  ")

        self.assertEqual(weather["status"], "ok")
        self.assertEqual(weather["city"], "Москва")
        self.assertEqual(weather["country"], "Россия")
        self.assertEqual(weather["temperature_c"], -4.2)
        self.assertEqual(weather["feels_like_c"], -8.1)
        self.assertEqual(weather["wind_speed_kmh"], 11.5)
        self.assertEqual(weather["conditions"], "Небольшой снег")
        self.assertEqual(weather["source"], "Open-Meteo")

        self.assertEqual(get_mock.call_count, 2)
        first_call = get_mock.call_args_list[0]
        self.assertIn("geocoding-api.open-meteo.com", first_call.args[0])
        self.assertEqual(first_call.kwargs["params"]["name"], "Москва")
        second_call = get_mock.call_args_list[1]
        self.assertIn("api.open-meteo.com", second_call.args[0])
        self.assertEqual(second_call.kwargs["params"]["latitude"], 55.75)

    @patch("rag_agent.requests.get")
    def test_fetch_weather_city_not_found(self, get_mock: Any) -> None:
        get_mock.return_value = FakeResponse({"results": []})

        weather = fetch_weather("Атлантида")

        self.assertEqual(weather["status"], "error")
        self.assertIn("не найден", weather["error"].lower())
        self.assertEqual(get_mock.call_count, 1)

    @patch("rag_agent.requests.get")
    def test_fetch_weather_handles_network_error(self, get_mock: Any) -> None:
        get_mock.side_effect = requests.ConnectionError("network down")

        weather = fetch_weather("Москва")

        self.assertEqual(weather["status"], "error")
        self.assertIn("координаты", weather["error"])

    @patch("rag_agent.requests.get")
    def test_fetch_weather_handles_empty_current(self, get_mock: Any) -> None:
        get_mock.side_effect = [
            FakeResponse(GEOCODE_OK),
            FakeResponse({"current": {}}),
        ]

        weather = fetch_weather("Москва")

        self.assertEqual(weather["status"], "error")
        self.assertIn("текущие данные", weather["error"])

    @patch("rag_agent.requests.get")
    def test_fetch_weather_handles_invalid_json(self, get_mock: Any) -> None:
        get_mock.return_value = FakeResponse(ValueError("not json"))

        weather = fetch_weather("Москва")

        self.assertEqual(weather["status"], "error")
        self.assertIn("JSON", weather["error"])

    def test_fetch_weather_empty_city(self) -> None:
        weather = fetch_weather("   ")

        self.assertEqual(weather["status"], "error")
        self.assertIn("город", weather["error"].lower())


DDG_OK = {
    "Heading": "Python",
    "AbstractText": "Python is a high-level programming language.",
    "AbstractURL": "https://en.wikipedia.org/wiki/Python_(programming_language)",
    "Results": [
        {
            "Text": "Python official website",
            "FirstURL": "https://www.python.org/",
        },
        {
            "Text": "Duplicate result",
            "FirstURL": "https://www.python.org",
        },
    ],
    "RelatedTopics": [
        {
            "Topics": [
                {
                    "Text": "Python documentation",
                    "FirstURL": "https://docs.python.org/3/",
                },
                {
                    "Text": "Категория",
                    "FirstURL": "https://duckduckgo.com/c/Python",
                },
            ]
        }
    ],
}

WIKI_OK = {
    "query": {
        "search": [
            {
                "title": "Джеймс Уэбб",
                "snippet": "<span class=\"searchmatch\">Телескоп</span> на орбите.",
            }
        ]
    }
}


class WebSearchTest(unittest.TestCase):
    @patch("rag_agent.requests.get")
    def test_web_search_uses_duckduckgo_and_deduplicates(self, get_mock: Any) -> None:
        get_mock.return_value = FakeResponse(DDG_OK)

        result = web_search("python")

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["providers"], ["DuckDuckGo"])
        urls = [item["url"] for item in result["results"]]
        self.assertIn("https://www.python.org/", urls)
        self.assertIn("https://docs.python.org/3/", urls)
        self.assertEqual(urls.count("https://www.python.org"), 0)
        self.assertFalse(any("duckduckgo.com/c/" in url for url in urls))
        self.assertEqual(get_mock.call_count, 1)

    @patch("rag_agent.requests.get")
    def test_web_search_falls_back_to_wikipedia(self, get_mock: Any) -> None:
        get_mock.side_effect = [
            FakeResponse({"AbstractText": "", "Results": [], "RelatedTopics": []}),
            FakeResponse(WIKI_OK),
        ]

        result = web_search("телескоп Джеймс Уэбб")

        self.assertEqual(result["status"], "ok")
        self.assertIn("Wikipedia (ru)", result["providers"])
        self.assertEqual(result["results"][0]["title"], "Джеймс Уэбб")
        self.assertIn("wikipedia.org/wiki/", result["results"][0]["url"])
        self.assertNotIn("<span", result["results"][0]["snippet"])
        self.assertEqual(get_mock.call_count, 2)

        wiki_call = get_mock.call_args_list[1]
        wiki_agent = wiki_call.kwargs["headers"]["User-Agent"]
        self.assertIn("RAGBot", wiki_agent)
        self.assertNotIn("Chrome", wiki_agent)

    @patch("rag_agent.requests.get")
    def test_web_search_returns_error_when_both_apis_empty(self, get_mock: Any) -> None:
        get_mock.side_effect = [
            FakeResponse({}),
            FakeResponse({"query": {"search": []}}),
        ]

        result = web_search("очень редкий запрос")

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["results"], [])
        self.assertIn("не вернули результатов", result["error"])

    @patch("rag_agent.requests.get")
    def test_web_search_handles_network_error(self, get_mock: Any) -> None:
        get_mock.side_effect = requests.Timeout("timeout")

        result = web_search("python")

        self.assertEqual(result["status"], "error")
        self.assertIn("DuckDuckGo", result["error"])
        self.assertIn("Wikipedia", result["error"])

    @patch("rag_agent.requests.get")
    def test_web_search_empty_query_does_not_call_network(self, get_mock: Any) -> None:
        result = web_search("   ")

        self.assertEqual(result["status"], "error")
        self.assertIn("Пустой", result["error"])
        get_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
