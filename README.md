# VPg04 RAG Bot

RAG-агент на Python с Telegram-ботом. Ядро — класс `RAGAgent`;
`python bot.py` запускает бота, а `python rag_agent.py` выполняет проверку
Pinecone и поиска без Telegram.

## Что умеет

- Подключается к Pinecone, автоматически определяет тип индекса и ищет по
  векторной базе.
- Сохраняет веб-страницы: находит ссылку в сообщении, скачивает HTML, извлекает
  текст, режет на чанки с перекрытием, считает эмбеддинги и пишет в Pinecone.
- Запоминает важные факты о пользователе простыми эвристиками («меня зовут…»,
  «я живу в…», «запомни, что…» и т.п.).
- Отвечает на вопросы с предварительным поиском в Pinecone и передаёт контекст
  модели.
- Даёт агенту инструменты `@tool`: поиск по базе, сохранение факта, чтение URL,
  реальную погоду через Open-Meteo и поиск в интернете через DuckDuckGo и
  Wikipedia (без API-ключей).
- Помнит историю диалога через `InMemorySaver` и `thread_id`.
- Поддерживает OpenAI-совместимый ProxyAPI через `base_url`.
- Работает как Telegram-бот на `aiogram` 3.x: команды `/start`, `/help`,
  `/status`, `/reset`, индикатор набора текста, разбивка длинных ответов и
  обработка ошибок.

## Стек

- Python 3.11+ (проверено на Python 3.14)
- `langchain` 1.x, `langchain-openai` 1.x, `langgraph` 1.x
- `pinecone` 10.x
- `openai` 3.x
- `aiogram` 3.x
- `python-dotenv`, `requests`, `beautifulsoup4`

## Структура проекта

```text
.
├── bot.py                # Telegram-бот на aiogram
├── rag_agent.py          # RAGAgent, инструменты, эвристики, CLI
├── vector_store.py       # PineconeStore: document/vector API, поиск и запись
├── config.py             # настройки из .env
├── tests/
│   ├── test_bot.py
│   ├── test_external_apis.py
│   ├── test_heuristics.py
│   └── test_routing.py
├── requirements.txt
├── .env.example
├── .env                  # локальные секреты, в git не попадает
└── README.md
```

## Быстрый старт

1. Создайте виртуальное окружение и установите зависимости:

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install --upgrade -r requirements.txt
```

На Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --upgrade -r requirements.txt
```

2. Скопируйте `.env.example` в `.env` и заполните ключи:

```env
PINECONE_API_KEY=...
PINECONE_INDEX=zerotest
PINECONE_DIMENSION=1024
PINECONE_MODE=auto
PROXYAPI_KEY=...
PROXYAPI_BASE_URL=https://api.proxyapi.ru/openai/v1
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1024
TELEGRAM_BOT_TOKEN=...
```

Токен бота выдаёт [@BotFather](https://t.me/BotFather) командой `/newbot`.
Для CLI-агента токен не нужен — он требуется только для `bot.py`.

3. Запустите тестовую проверку:

```bash
python rag_agent.py
```

Скрипт выведет режим индекса, размерность, количество записей, выполнит
поиск по вопросу «Какие факты о музыкантах есть в базе?» и, если всё
настроено, попробует получить ответ агента. Ответ на этом шаге не важен —
главное, что подключение и поиск работают.

4. Проверьте и запустите Telegram-бота:

```bash
# Проверить токен и подключение, не запуская polling
python bot.py --check

# Запустить бота
python bot.py
```

Остановить бота можно сочетанием `Ctrl+C`.

## Использование класса

```python
from rag_agent import RAGAgent

agent = RAGAgent()

# 1. Проверка подключения
print(agent.healthcheck())

# 2. Поиск без вызова модели
hits = agent.search("Что известно о Джимми Хендриксе?", user_id="123", top_k=5)
for hit in hits:
    print(hit.score, hit.source, hit.text[:200])

# 3. Ответ на вопрос с предварительным поиском и памятью диалога
answer = agent.ask(
    "Расскажи кратко, что есть в базе о Джимми Хендриксе.",
    user_id="123",
    thread_id="chat-123",
)
print(answer)

# 4. Сообщение как из Telegram: факты + ссылки + вопрос
reply = agent.handle_message(
    "Меня зовут Алексей, я живу в Москве. "
    "Прочитай https://example.com/article и ответь, о чём эта страница.",
    user_id="123",
    thread_id="chat-123",
)
print(reply.text)
print("Сохранённые факты:", reply.saved_facts)
print("Сохранённые страницы:", [item.url for item in reply.ingested_urls])
```

`handle_message()` возвращает `AgentReply` с полями:

- `text` — готовый ответ для Telegram;
- `hits` — найденные фрагменты;
- `saved_facts` — факты, сохранённые в этом сообщении;
- `ingested_urls` — страницы, сохранённые в этом сообщении.

Объект можно передавать как строку: `str(reply)` вернёт `reply.text`.

## CLI

```bash
# Тестовая проверка подключения и поиска
python rag_agent.py

# Один вопрос
python rag_agent.py "Какие факты о музыкантах есть в базе?"

# Сначала прочитать страницу, затем ответить на вопрос
python rag_agent.py --url https://example.com/article "О чём эта страница?"

# Интерактивный чат в консоли
python rag_agent.py --interactive
```

## Как работает Pinecone

Класс `PineconeStore` поддерживает два режима и определяет нужный
автоматически по описанию индекса.

### 1. Индекс с документной схемой (document schema)

Именно такой индекс `zerotest` используется в примере. Pinecone сам считает
эмбеддинги для поля `chunk_text` встроенной моделью `llama-text-embed-v2`.
Запись идёт через `index.documents.upsert()`, поиск — через
`index.documents.search()`:

```python
score_by=[{"type": "embed", "field": "chunk_text", "query": query}]
```

Для такого индекса **нельзя** использовать обычные `index.query()` и
`index.upsert()` с векторами: Pinecone вернёт ошибку 400
`This index has a document schema, so reads must go through the documents API`.
Поэтому проект использует современный Documents API из `pinecone>=10.3`.

### 2. Классический векторный индекс

Если индекс создан как обычный dense-индекс, `PineconeStore` считает
эмбеддинги через OpenAI (`text-embedding-3-small`) и вызывает
`index.upsert()` / `index.query()` с векторами. Размерность эмбеддингов
подстраивается под размерность индекса через параметр `dimensions`.

### Про `langchain-pinecone`

В некоторых окружениях пакет `langchain-pinecone` содержит только класс
`Pinecone` и не экспортирует `PineconeVectorStore`. Если вы захотите
использовать LangChain-обёртку, применяйте совместимый импорт:

```python
try:
    from langchain_pinecone import PineconeVectorStore
except ImportError:
    from langchain_pinecone import Pinecone as PineconeVectorStore
```

Но для документного индекса `zerotest` эта обёртка не подходит: она работает
с векторами, а не с Documents API. Поэтому основной код проекта использует
прямой Pinecone SDK — так он одинаково работает с обоими типами индексов.

### Namespace'ы

- `PINECONE_NAMESPACE` — общая база: веб-страницы и знания (по умолчанию
  `__default__`).
- `user-facts-<user_id>` — личные факты пользователя. Отдельный namespace
  изолирует память разных пользователей.

При поиске агент объединяет результаты из общей базы и памяти пользователя,
убирает дубли и сортирует по score.

## Память и эвристики

`extract_user_facts()` ищет характерные конструкции в русском и английском
тексте:

- «меня зовут…», «я живу в…», «я работаю…», «мне N лет»;
- «я люблю…», «я предпочитаю…», «моё хобби…»;
- «запомни, что…», «у меня есть…»;
- `my name is…`, `I live in…`, `I love…`, `remember that…`.

Найденный факт сохраняется в Pinecone с детерминированным ID. Повторное
сообщение с тем же фактом обновляет запись, а не создаёт дубль.

Если пользователь явно просит запомнить что-то, агент может вызвать
инструмент `remember_user_fact`.

## Инструменты агента

| Инструмент | Назначение |
| --- | --- |
| `search_knowledge_base` | Дополнительный поиск по Pinecone |
| `remember_user_fact` | Сохранить факт о пользователе |
| `read_web_page` | Прочитать URL и сохранить чанки |
| `get_weather` | Текущая погода через Open-Meteo |
| `search_web` | Поиск в интернете: DuckDuckGo + Wikipedia |

### Погода: Open-Meteo

`get_weather(city)` выполняет два GET-запроса:

1. геокодирование города:
   `https://geocoding-api.open-meteo.com/v1/search`;
2. текущая погода по координатам:
   `https://api.open-meteo.com/v1/forecast`.

API бесплатный и не требует ключа. Ответ содержит температуру, ощущаемую
температуру, влажность, осадки, ветер и описание погоды (коды WMO
переводятся на русский). Пример:

```json
{
  "status": "ok",
  "city": "Москва",
  "temperature_c": -5.5,
  "feels_like_c": -9.8,
  "conditions": "Небольшой снег",
  "source": "Open-Meteo"
}
```

Если город не найден, API недоступен или вернул неполный JSON, инструмент
не выбрасывает исключение наружу, а возвращает словарь со `status: "error"`
и понятным текстом ошибки.

### Поиск в интернете

`search_web(query)` сначала обращается к DuckDuckGo Instant Answer API
(`https://api.duckduckgo.com/`). Если результатов нет, используется
Wikipedia Search API на русском или английском языке. Оба API работают без
ключа. Результаты приводятся к виду:

```json
{
  "status": "ok",
  "query": "телескоп Джеймс Уэбб",
  "providers": ["DuckDuckGo", "Wikipedia (ru)"],
  "results": [
    {
      "title": "Джеймс Уэбб (телескоп)",
      "url": "https://ru.wikipedia.org/wiki/...",
      "snippet": "Космический телескоп ...",
      "provider": "DuckDuckGo"
    }
  ]
}
```

Рубрики DuckDuckGo (`duckduckgo.com/c/...`), дубли URL и пустые результаты
отфильтровываются. При сетевой ошибке или пустом ответе возвращается
`status: "error"`, чтобы агент мог честно сообщить о проблеме.

Если пользователь явно просит «найди в интернете…», «поищи в сети…»,
«погугли…» или `search the web…`, агент выполняет прямой GET-запрос к
поисковому API **без предварительного поиска в Pinecone**. В логах это
видно по строкам:

```text
Прямой веб-поиск без Pinecone: ...
Внешний GET: https://api.duckduckgo.com/
Внешний GET: https://ru.wikipedia.org/w/api.php
```

Для Wikipedia используется отдельный User-Agent `RAGBot/1.0`, потому что
Wikimedia отвечает `429 Too Many Requests` на браузерный User-Agent без
контактных данных. Обычные вопросы по-прежнему ищутся в Pinecone.

Оба инструмента используют таймаут из `REQUEST_TIMEOUT` и общий
User-Agent. Для полноценного веб-поиска с большими лимитами позже можно
подключить платный провайдер (Brave, Tavily, SerpAPI) — достаточно заменить
реализацию `web_search()`.

## Настройки

| Переменная | По умолчанию | Описание |
| --- | --- | --- |
| `PINECONE_API_KEY` | — | Ключ Pinecone |
| `PINECONE_INDEX` | `zerotest` | Имя индекса |
| `PINECONE_DIMENSION` | `1024` | Размерность нового классического индекса |
| `PINECONE_METRIC` | `cosine` | Метрика сходства |
| `PINECONE_MODE` | `auto` | `auto`, `document` или `vector` |
| `PINECONE_NAMESPACE` | `__default__` | Основной namespace |
| `PINECONE_CLOUD` / `PINECONE_REGION` | `aws` / `us-east-1` | Для создания индекса |
| `PROXYAPI_KEY` | — | Ключ ProxyAPI |
| `PROXYAPI_BASE_URL` | `https://api.proxyapi.ru/openai/v1` | OpenAI-совместимый endpoint |
| `CHAT_MODEL` | `gpt-4o-mini` | Модель ответов |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Модель эмбеддингов для vector-индекса |
| `EMBEDDING_DIMENSIONS` | `1024` | Размерность эмбеддингов OpenAI |
| `TOP_K` | `5` | Фрагментов на запрос |
| `CHUNK_SIZE` | `1200` | Размер чанка |
| `CHUNK_OVERLAP` | `200` | Перекрытие чанков |
| `MAX_URL_CHARS` | `200000` | Максимум текста со страницы |
| `REQUEST_TIMEOUT` | `30` | Таймаут HTTP, секунды |
| `TEMPERATURE` | `0.2` | Температура модели |
| `USER_NAMESPACE_PREFIX` | `user-facts-` | Префикс памяти пользователя |
| `TELEGRAM_BOT_TOKEN` | — | Токен бота от @BotFather (нужен только `bot.py`) |

`PROXYAPI_KEY` также можно задать как `OPENAI_API_KEY`, а
`PROXYAPI_BASE_URL` — как `OPENAI_BASE_URL`.

## Тесты

```bash
python -m unittest discover -s tests -v
```

Тесты проверяют эвристики, разбор ответов внешних API (погода, поиск),
прямой веб-маршрут без Pinecone, а также разбивку длинных ответов и
идентификаторы диалога Telegram-бота. Внешние вызовы замоканы — сеть и
Pinecone для тестов не нужны.

## Возможные проблемы

### Ошибка импорта Pinecone

Если `PineconeVectorStore` не импортируется, используйте
`from langchain_pinecone import Pinecone as PineconeVectorStore` (см. раздел
выше). В этом проекте основной код не зависит от `langchain-pinecone`.

### Ошибка 400 про document schema

Значит, индекс использует Documents API. Не вызывайте для него
`index.query()`/`index.upsert()` с векторами. Проект делает это автоматически,
но убедитесь, что установлен `pinecone>=10.3` и `PINECONE_MODE=auto`.

### Несовпадение размерности

Для document-индекса размерность эмбеддингов задаёт сам Pinecone (например,
`1536` для `zerotest-1`), а `PINECONE_DIMENSION` и `EMBEDDING_DIMENSIONS` в
этом режиме не используются. Для классического векторного индекса
размерность OpenAI-эмбеддингов должна совпадать с размерностью индекса.

### Внешние API не отвечают

Open-Meteo и DuckDuckGo могут быть недоступны из-за сети, прокси или
ограничений по частоте запросов. Инструменты в этом случае возвращают
`status: "error"` с текстом проблемы — агент сообщит об этом пользователю.
Повторите запрос позже или проверьте доступ к `api.open-meteo.com`,
`api.duckduckgo.com` и `*.wikipedia.org`.

### Проблемы после обновления пакетов

Обновите зависимости и пересоздайте окружение:

```bash
python -m pip install --upgrade -r requirements.txt
```

Если ошибки остались:

```bash
deactivate
rmdir /s /q venv
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Русский текст в консоли Windows

CLI сам переключает stdout/stderr на UTF-8. Если запускаете код из другого
скрипта, используйте `PYTHONUTF8=1` или `sys.stdout.reconfigure(encoding="utf-8")`.

## Telegram-бот

Бот построен на `aiogram` 3.x и запускается из `bot.py`. Ядро (`RAGAgent`)
не зависит от aiogram, поэтому его можно тестировать и использовать без
Telegram.

### Запуск

```bash
# Проверить токен, бота и подключение к Pinecone
python bot.py --check

# Запустить long polling
python bot.py
```

`--check` выводит JSON с именем бота и состоянием агента, но не запускает
обработку сообщений. Если `TELEGRAM_BOT_TOKEN` не задан, бот завершится с
понятной ошибкой — CLI-агенту токен не нужен.

### Команды

| Команда | Что делает |
| --- | --- |
| `/start` | Приветствие и краткая инструкция |
| `/help` | Как работать с ботом |
| `/status` | Индекс, режим, число записей, модель и инструменты |
| `/reset` | Очищает историю текущего диалога |

Сохранённые факты о пользователе при `/reset` не удаляются: очищается
только история сообщений (`thread_id`).

### Как бот обрабатывает сообщения

- Текст передаётся в `RAGAgent.handle_message()`.
- Ссылки в сообщении сохраняются в Pinecone, после чего агент отвечает по
  вопросу.
- Факты вида «меня зовут…», «я живу в…» запоминаются в отдельном namespace.
- «Найди в интернете…» запускает прямой веб-поиск без Pinecone.
- Каждый чат получает свой `thread_id` (`tg-chat-<chat_id>`), поэтому
  истории диалогов не смешиваются. Факты привязаны к `from_user.id`.
- Синхронный `RAGAgent` вызывается через `asyncio.to_thread`, чтобы не
  блокировать event loop. Одновременно выполняется не больше четырёх
  запросов к агенту.
- Пока агент думает, в чате показывается статус «печатает…».
- Ответы длиннее 4000 символов разбиваются на несколько сообщений по
  абзацам, строкам или предложениям.
- Ошибки логируются, а пользователь получает понятное сообщение вместо
  падения бота.

### Проверка в Telegram

1. Запустите `python bot.py`.
2. Откройте бота по имени из `--check` и отправьте `/start`.
3. Проверьте `/help`, `/status` и `/reset`.
4. Задайте обычный вопрос по базе знаний.
5. Пришлите ссылку и спросите, о чём страница.
6. Напишите «Найди в интернете …» — в логах должен быть прямой GET без
   строки `Searching documents in namespace`.
7. Спросите «Какая погода в Москве?».
