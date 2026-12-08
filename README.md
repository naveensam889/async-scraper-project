# Async RAG Ingestion Pipeline

An asynchronous pipeline that crawls web pages, cleans and validates extracted text, chunks it by token count, generates embeddings, and stores the results in PostgreSQL with `pgvector` for Retrieval-Augmented Generation (RAG).

---

## What It Does

1. **Crawls pages politely:** Fetches URLs asynchronously with `httpx`, checks `robots.txt` rules with `Protego`, caps concurrent requests using `asyncio.Semaphore`, and backs off on HTTP `429` responses.
2. **Extracts and validates content:** Pulls main article text and metadata with `Trafilatura`, then validates links, documents, and chunks with `Pydantic` models. Loads database settings from `.env` using `pydantic-settings` (`DB_*` variables).
3. **Chunks by token count:** Splits text with LangChain's `RecursiveCharacterTextSplitter` and `tiktoken` (`cl100k_base`), defaulting to 500-token chunks with a 50-token overlap.
4. **Embeds and saves to `pgvector`:** Encodes chunks into 384-dimensional vectors using `SentenceTransformer` (`BAAI/bge-small-en-v1.5`) inside `asyncio.to_thread` with `torch.inference_mode()`. Writes `sources` and `chunks` to PostgreSQL via `psycopg` and `pgvector`, replacing prior chunks for re-ingested sources and indexing embeddings with HNSW (`vector_cosine_ops`).
5. **Logs progress and saves stats:** Prints structured logs during the run and writes a per-URL chunk summary to `chunk_stats.json`.

---

## Tech Stack

- **Python 3.10+** managed with **`uv`**
- **HTTP & parsing:** `httpx`, `Protego`, `Trafilatura`
- **Schemas & config:** `Pydantic`, `pydantic-settings`
- **Chunking:** `tiktoken`, `langchain-text-splitters`
- **Embeddings & storage:** `sentence-transformers`, `torch`, `numpy`, `psycopg`, `pgvector`, PostgreSQL

---

## Getting Started

1. Start PostgreSQL with `pgvector` installed.
2. Add your database settings to a `.env` file:

   ```env
   DB_HOST=localhost
   DB_PORT=5432
   DB_DBNAME=your_database
   DB_USER=your_username
   DB_PASSWORD=your_password
   ```

3. Run the pipeline:

   ```bash
   uv run python main.py
   ```

---

## Project Layout

```text
async-scraper-project/
├── main.py              # End-to-end async crawl, chunk, embed, and pgvector upsert script
├── pyproject.toml       # Project dependencies and metadata
├── chunk_stats.json     # Generated per-URL chunk counts (created on run)
└── README.md
```