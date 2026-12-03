# VPg04 RAG Bot

RAG-бот на Python: отвечает на вопросы по базе знаний Pinecone, читает
веб-страницы по ссылкам, запоминает факты о пользователе, показывает погоду и
умеет искать в интернете. Работает в терминале и в Telegram.

## Возможности

- Поиск по Pinecone с поддержкой document- и vector-индексов.
- Сохранение веб-страниц: извлечение текста, разбивка на чанки и запись в базу.
- Долгая память: факты о пользователе хранятся отдельно от общей базы.
- История диалога через `thread_id`.
- Инструменты агента: поиск по базе, сохранение факта, чтение URL, погода,
  интернет-поиск.
- Погода через Open-Meteo и поиск через DuckDuckGo/Wikipedia без API-ключей.
- Прямой веб-поиск по запросам вида «Найди в интернете…» без обращения к
  Pinecone.
- Telegram-бот на `aiogram` 3.x: команды, индикатор набора текста, разбивка
  длинных ответов, обработка ошибок.
- OpenAI-совместимый провайдер ProxyAPI.

## Стек

- Python 3.11+ (проверено на 3.14)
- `langchain` 1.x, `langchain-openai` 1.x, `langgraph` 1.x
- `pinecone` 10.x
- `openai` 3.x
- `aiogram` 3.x
- `python-dotenv`, `requests`, `beautifulsoup4`

## Структура проекта

```text
.
├── bot.py                # Telegram-бот
├── rag_agent.py          # RAGAgent, инструменты, эвристики, CLI
├── vector_store.py       # PineconeStore: запись и поиск
├── config.py             # настройки из .env
├── tests/
│   ├── test_bot.py
│   ├── test_external_apis.py
│   ├── test_heuristics.py
│   └── test_routing.py
├── requirements.txt
├── .env.example
├── .env                  # локальные секреты, не коммитится
└── README.md
```

## Установка

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Настройка

Скопируйте `.env.example` в `.env` и заполните ключи:

```powershell
Copy-Item .env.example .env
```

```bash
cp .env.example .env
```

Минимальный набор:

```env
PINECONE_API_KEY=...
PINECONE_INDEX=your-index
PROXYAPI_KEY=...
TELEGRAM_BOT_TOKEN=...
```

`TELEGRAM_BOT_TOKEN` нужен только для бота. Токен выдаёт
[@BotFather](https://t.me/BotFather) командой `/newbot`.

### Переменные окружения

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `PINECONE_API_KEY` | — | Ключ Pinecone |
| `PINECONE_INDEX` | `zerotest` | Имя индекса |
| `PINECONE_MODE` | `auto` | `auto`, `document` или `vector` |
| `PINECONE_DIMENSION` | `1024` | Размерность нового vector-индекса |
| `PINECONE_METRIC` | `cosine` | Метрика сходства |
| `PINECONE_NAMESPACE` | `__default__` | Основной namespace |
| `PINECONE_CLOUD` | `aws` | Облако для создания индекса |
| `PINECONE_REGION` | `us-east-1` | Регион для создания индекса |
| `PROXYAPI_KEY` | — | Ключ ProxyAPI |
| `PROXYAPI_BASE_URL` | `https://api.proxyapi.ru/openai/v1` | OpenAI-совместимый endpoint |
| `CHAT_MODEL` | `gpt-4o-mini` | Модель ответов |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Модель эмбеддингов для vector-индекса |
| `EMBEDDING_DIMENSIONS` | `PINECONE_DIMENSION` | Размерность эмбеддингов OpenAI |
| `TEMPERATURE` | `0.2` | Температура генерации |
| `TOP_K` | `5` | Фрагментов контекста на запрос |
| `CHUNK_SIZE` | `1200` | Размер чанка при чтении URL |
| `CHUNK_OVERLAP` | `200` | Перекрытие чанков |
| `MAX_URL_CHARS` | `200000` | Максимум текста с одной страницы |
| `REQUEST_TIMEOUT` | `30` | Таймаут HTTP-запросов, секунды |
| `USER_NAMESPACE_PREFIX` | `user-facts-` | Префикс namespace для фактов пользователя |
| `TELEGRAM_BOT_TOKEN` | — | Токен Telegram-бота |

`PROXYAPI_KEY` можно заменить на `OPENAI_API_KEY`, а `PROXYAPI_BASE_URL` — на
`OPENAI_BASE_URL`.

## Запуск

### Telegram-бот

Проверка токена и подключения:

```powershell
python bot.py --check
```

Запуск:

```powershell
python bot.py
```

Остановка — `Ctrl+C`.

| Команда | Действие |
| --- | --- |
| `/start` | Приветствие и краткая инструкция |
| `/help` | Справка по возможностям |
| `/status` | Индекс, режим, число записей, модель, инструменты |
| `/reset` | Очистить историю текущего диалога |

`/reset` не удаляет сохранённые факты о пользователе. У каждого чата свой
`thread_id` (`tg-chat-<chat_id>`), факты привязаны к `from_user.id`.

Бот показывает статус «печатает…», разбивает ответы длиннее 4000 символов на
несколько сообщений и не блокирует event loop: `RAGAgent` вызывается через
`asyncio.to_thread`. Одновременно выполняется не больше четырёх запросов.

### CLI

```powershell
# Проверка подключения и тестовый поиск
python rag_agent.py

# Один вопрос
python rag_agent.py "Что известно о Джимми Хендриксе?"

# Сначала прочитать страницы, затем ответить
python rag_agent.py --url https://example.com/article "О чём эта страница?"

# Несколько ссылок
python rag_agent.py --url https://example.com/a --url https://example.com/b "Сравни статьи"

# Свой пользователь и диалог
python rag_agent.py --user-id alice --thread-id chat-1 "Какие факты в базе?"

# Интерактивный режим
python rag_agent.py --interactive
```

В интерактивном режиме выход — `выход`, `exit`, `quit` или `q`.

## Ключевые функции

```python
from rag_agent import RAGAgent

agent = RAGAgent()

# Состояние подключения и настроек
print(agent.healthcheck())

# Поиск без вызова модели
hits = agent.search("Что известно о Джимми Хендриксе?", user_id="123", top_k=5)
for hit in hits:
    print(hit.score, hit.source, hit.text[:200])

# Ответ с предварительным поиском и памятью диалога
print(agent.ask("Расскажи кратко о Джимми Хендриксе.", user_id="123", thread_id="chat-123"))

# Полная обработка сообщения: факты, ссылки, вопрос
reply = agent.handle_message(
    "Меня зовут Алексей, я живу в Москве. Прочитай https://example.com/article и ответь, о чём она.",
    user_id="123",
    thread_id="chat-123",
)
print(reply.text)
print(reply.saved_facts)
print([item.url for item in reply.ingested_urls])

# Очистить историю диалога
agent.reset_memory("chat-123")
```

| Метод | Назначение |
| --- | --- |
| `healthcheck()` | Проверить Pinecone и вернуть настройки |
| `search(question, user_id, top_k)` | Найти фрагменты в базе |
| `ask(question, user_id, thread_id)` | Ответить с контекстом и памятью |
| `ask_with_sources(...)` | То же, но вернуть `AgentReply` с найденными фрагментами |
| `handle_message(message, user_id, thread_id)` | Сохранить факты и URL, затем ответить |
| `reset_memory(thread_id)` | Удалить историю диалога |

`handle_message()` возвращает `AgentReply`:

- `text` — готовый ответ;
- `hits` — найденные фрагменты;
- `saved_facts` — сохранённые факты;
- `ingested_urls` — прочитанные страницы.

### Инструменты агента

| Инструмент | Назначение |
| --- | --- |
| `search_knowledge_base` | Дополнительный поиск по Pinecone |
| `remember_user_fact` | Сохранить факт о пользователе |
| `read_web_page` | Прочитать URL и сохранить чанки |
| `get_weather` | Текущая погода через Open-Meteo |
| `search_web` | Поиск в интернете: DuckDuckGo и Wikipedia |

## База знаний

`PineconeStore` определяет тип индекса автоматически.

- **Document-индекс** — Pinecone сам считает эмбеддинги для поля `chunk_text`
  встроенной моделью `llama-text-embed-v2`. Запись и поиск идут через
  Documents API.
- **Vector-индекс** — эмбеддинги считаются через OpenAI, запись и поиск идут
  через `upsert()` и `query()`. Размерность подстраивается под индекс.

Для document-индекса `PINECONE_DIMENSION` и `EMBEDDING_DIMENSIONS` не
используются: размерность задаёт сам Pinecone.

Данные разделены по namespace:

- `PINECONE_NAMESPACE` — общая база со страницами и знаниями;
- `user-facts-<user_id>` — личные факты пользователя.

При поиске результаты из обоих namespace объединяются, дубли удаляются,
сортировка идёт по score.

Факты ищутся эвристиками: «меня зовут…», «я живу в…», «я работаю…», «мне N
лет», «я люблю…», «запомни, что…», `my name is…`, `I live in…`, `remember
that…`. Повторное сообщение с тем же фактом обновляет запись.

## Веб-поиск и погода

`get_weather(city)` делает два запроса к Open-Meteo: геокодирование города и
текущую погоду по координатам. API бесплатный, ключ не нужен.

`search_web(query)` сначала обращается к DuckDuckGo Instant Answer API, затем
к Wikipedia Search API. Оба API работают без ключа. При ошибке инструмент
возвращает `status: "error"` с текстом проблемы, а не выбрасывает исключение.

Если пользователь явно просит «найди в интернете…», «поищи в сети…»,
«погугли…» или `search the web…`, агент делает прямой запрос к поисковому API
и не ищет в Pinecone. В логах это выглядит так:

```text
Прямой веб-поиск без Pinecone: ...
Внешний GET: https://api.duckduckgo.com/
Внешний GET: https://ru.wikipedia.org/w/api.php
```

Обычные вопросы по-прежнему идут через Pinecone.

## Тесты

```powershell
python -m unittest discover -s tests -v
```

Тесты не требуют сети и Pinecone: внешние вызовы замоканы. Проверяются
эвристики, погода, веб-поиск, прямой маршрут без Pinecone, разбивка ответов и
идентификаторы диалога.

## Частые проблемы

**Ошибка 400 про document schema.** Индекс использует Documents API. Проверьте,
что установлен `pinecone>=10.3`, а `PINECONE_MODE` равен `auto` или
`document`. Для такого индекса нельзя вызывать `index.query()` и
`index.upsert()` с векторами.

**Несовпадение размерности.** Для vector-индекса размерность
`EMBEDDING_DIMENSIONS` должна совпадать с размерностью индекса. Для
document-индекса эти параметры не используются.

**Внешние API не отвечают.** Проверьте доступ к `api.open-meteo.com`,
`api.duckduckgo.com` и `*.wikipedia.org`. Инструменты вернут
`status: "error"`, агент сообщит о проблеме пользователю.

**История диалога пропала после перезапуска.** История хранится в памяти
процесса (`InMemorySaver`) и не переживает перезапуск. Факты пользователя при
этом остаются в Pinecone.
