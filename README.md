# Async RAG Ingestion Pipeline

An asynchronous Python pipeline that crawls web pages, extracts and validates text, chunks it for retrieval, generates embeddings, and stores the results in PostgreSQL with `pgvector` for RAG workflows.

## What It Does

- **Polite async crawling:** Fetches pages with `httpx`, checks `robots.txt` rules using `Protego`, bounds concurrency with `asyncio.Semaphore`, and handles rate limits/errors safely.
- **Extraction & validation:** Extracts main article text and metadata via `Trafilatura`, validates schemas with `Pydantic`, and loads runtime configuration from `.env` using `pydantic-settings` (`DB_*` variables).
- **Token-aware chunking:** Splits extracted documents into overlapping chunks (configured for retrieval sizing, typically around 500 tokens with overlap—verify exact defaults in `chunking.py`).
- **Embeddings & `pgvector` storage:** Encodes chunks off the event loop (`asyncio.to_thread`) and writes sources and vectors to PostgreSQL using `psycopg` and `pgvector` (verify the exact embedding model and index settings in `storage.py`).
- **Run reporting:** Logs progress during execution and writes per-URL chunk summaries to `chunk_stats.json`.

## Tech Stack

- **Runtime & tooling:** Python (WSL / Linux), `uv`, `ruff`, `mypy`, `pytest`
- **Scraping & parsing:** `httpx`, `Protego`, `Trafilatura`
- **Config & models:** `Pydantic`, `pydantic-settings`
- **Chunking & embeddings:** `tiktoken` / `langchain-text-splitters`, `sentence-transformers`, `torch`, `numpy`
- **Database:** PostgreSQL, `psycopg`, `pgvector`

## Project Layout

```text
async-scraper-project/
├── .github/workflows/          # CI checks (lint, types, tests)
├── docs/                       # Additional project documentation
├── evals/                      # Evaluation scripts and checks
├── infra/                      # Infrastructure / environment configs
├── src/async_scraper_project/
│   ├── __init__.py
│   ├── chunking.py             # Text splitting logic
│   ├── config.py               # Settings & Pydantic config models
│   ├── models.py               # Data schemas
│   ├── pipeline.py             # Orchestration & ingestion flow
│   ├── scraper.py              # Async crawler & extraction helpers
│   └── storage.py              # PostgreSQL / pgvector persistence
├── tests/
│   └── test_pipeline.py        # Pipeline unit/integration tests
├── main.py                     # CLI / pipeline entrypoint
├── research.md                 # Research notes and experiments
├── pyproject.toml              # Dependencies and ruff/mypy/pytest config
├── uv.lock                     # Locked dependency graph
├── chunk_stats.json            # Generated per-URL chunk stats
└── README.md