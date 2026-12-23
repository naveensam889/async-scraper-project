import asyncio
import json
import logging
import sys
from urllib.parse import urlsplit
import httpx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field, HttpUrl, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from protego import Protego
from trafilatura import extract
import psycopg
from pgvector.psycopg import register_vector_async
from typing import Any, cast
from sentence_transformers import SentenceTransformer
import numpy as np
import numpy.typing as npt

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


class ValidLink(BaseModel):
    links: list[HttpUrl] = Field(..., description="List of target URLs to process")


class Structure(BaseModel):
    text: str = Field(
        ..., min_length=1, description="Extracted clean text from the source")
    title: str = Field(default="Untitled", description="Title of the source")
    source: HttpUrl = Field(..., description="The canonical URL of the text")
    date: str | None = Field(default=None, description="Date article was posted")
    hostname: str | None = Field(default=None, description="The base domain of a website")


class ChunkItem(BaseModel):
    title: str | None = Field(default="Untitled", description="Title of the source")
    text: str = Field(..., min_length=1, description="Extracted clean text from the source")
    source: HttpUrl = Field(..., description="The canonical URL of the text")
    hostname: str | None = Field(default=None, description="The base domain of a website")
    date: str | None = Field(default=None, description="Date article was posted")
    chunk_index: int = Field(..., description="Index of the chunk")
    token_count: int = Field(..., description="Token count of the index")


class DatabaseSettings(BaseSettings):
    host: str = "localhost"
    port: int = 5432
    dbname: str
    user: str
    password: str

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        env_prefix="DB_", 
        extra="ignore"
        )

SQL_SOURCES_TABLE = """
CREATE TABLE IF NOT EXISTS sources (
    id bigserial PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT NOT NULL UNIQUE,
    hostname TEXT,
    date TEXT
    )
"""

SQL_CHUNKS_TABLE = """
CREATE TABLE IF NOT EXISTS chunks (
    id bigserial PRIMARY KEY,
    source_id BIGINT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    embedding vector(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
"""

LIMIT = 5

WIKI_LINKS = [
    "https://en.wikipedia.org/wiki/Outer_space",
    "https://en.wikipedia.org/wiki/Artificial_intelligence",
    "https://www.python.org/doc/",
    "https://news.ycombinator.com/news",
]


def get_header(url: str) -> dict[str, str]:
    if "wikipedia.org" in url:
        return {
            "User-Agent": "CoolBot/1.0 (https://example.org/coolbot/; coolbot@example.org)"
        }
    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            " (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }

async def fetch_data(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    semaphore: asyncio.Semaphore,
    retries: int = 3,
) -> httpx.Response | None:
    """Fetches a URL with concurrency control and 429 rate-limit backoff handling."""
    async with semaphore:
        for attempt in range(retries):
            try:
                response = await client.get(url, headers=headers, timeout=10.0)
                if response.status_code == 429:
                    wait_time = 2 ** (attempt + 1)
                    logger.warning(
                        f"Rate limited (429) on {url}. Retrying in {wait_time}s..."
                    )
                    await asyncio.sleep(wait_time)
                    continue
                return response
            except httpx.RequestError as e:
                if attempt == retries - 1:
                    logger.error(f"Network request failed for {url}: {e}")
                    return None
                await asyncio.sleep(1)
        return None


async def site_checker(
    client: httpx.AsyncClient, mul_links: ValidLink
) -> tuple[httpx.AsyncClient, list[str]]:
    """Checks robots.txt policies concurrently and filters permitted links."""
    splits = [urlsplit(str(link)) for link in mul_links.links]
    domain_roots = {f"{split.scheme}://{split.netloc}/robots.txt" for split in splits}

    semaphore = asyncio.Semaphore(LIMIT)
    tasks = [
        fetch_data(client, root_url, get_header(root_url), semaphore)
        for root_url in domain_roots
    ]

    responses = await asyncio.gather(*tasks, return_exceptions=True)
    valid_links = []

    for robots_url, item in zip(domain_roots, responses):
        if isinstance(item, Exception) or item is None or item.status_code != 200:
            logger.warning(f"Skipping robots.txt retrieval for {robots_url}")
            continue

        try:
            rp = Protego.parse(item.text)
            base_domain = robots_url.replace("/robots.txt", "")

            domain_links = [
                str(link)
                for link in mul_links.links
                if str(link).startswith(base_domain)
            ]

            for link in domain_links:
                path = urlsplit(link).path or "/"
                if rp.can_fetch(path, "CoolBot"):
                    valid_links.append(link)
                else:
                    logger.info(f"Blocked by robots.txt: {link}")
        except Exception as e:
            logger.error(f"Error parsing robots.txt for {robots_url}: {e}")

    return client, valid_links

def _extract_single_page(html: str, fallback_url: str) -> dict[str, Any] | None:
    extracted_json = extract(html, output_format="json", with_metadata=True)
    if not extracted_json:
        return None
    data: dict[str, Any] = json.loads(extracted_json)
    if not data.get("source"):
        data["source"] = fallback_url
    if not data.get("hostname"):
        data["hostname"] = urlsplit(str(data["source"])).hostname
    return data

async def web_page_retriever(
    client: httpx.AsyncClient, valid_links: list[str]
) -> list[dict[str, Any]]:
    """Downloads permitted webpages and extracts clean text metadata using Trafilatura."""
    semaphore = asyncio.Semaphore(LIMIT)
    tasks = [fetch_data(client, url, get_header(url), semaphore) for url in valid_links]

    responses = await asyncio.gather(*tasks, return_exceptions=True)
    extract_tasks = []

    for site in responses:
        if isinstance(site, Exception) or site is None or site.status_code != 200:
            continue
        extract_tasks.append(
            asyncio.to_thread(_extract_single_page, site.text, str(site.url))
        )

    if not extract_tasks:
        return []

    results = await asyncio.gather(*extract_tasks, return_exceptions=True)
    extracted_contents: list[dict[str, Any]] = []

    for item in results:
        if isinstance(item, Exception):
            logger.error(f"Error extracting content from webpage: {item}")
            continue
        if item is not None:
            extracted_contents.append(item)

    return extracted_contents


def validator(content: list[dict[str, Any]]) -> list[Structure]:
    """Validates raw dictionaries against the Pydantic Structure model."""
    validated_links = []
    if content and isinstance(content, list):
        for site in content:
            try:
                website = Structure.model_validate(site)
                validated_links.append(website)
            except ValidationError as e:
                title_val = site.get("title", "Untitled")
                source_val = site.get("source", "Unknown")
                logger.error(f"Validation failed for '{title_val}' ({source_val}): {e}")
                continue

    return validated_links

def chunking(
    validated_sites: list[Structure], chunk_size: int = 400, chunk_overlap: int = 50
) -> tuple[list[ChunkItem], dict[str, list[str]]]:
    """Chunks validated text using token lengths and maps them by source URL."""
    tokeniser = model.tokenizer

    def count_tokens(text: str) -> int:
        return len(tokeniser.encode(text, add_special_tokens=False))

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=count_tokens,
        is_separator_regex=False,
    )  

    rows = []
    chunked_count = {}
    for info in validated_sites:
        chunks = text_splitter.split_text(info.text)
        chunked_count[str(info.source)] = chunks

        for index, indiv_chunk in enumerate(chunks):
            try:
                row = ChunkItem(
                    title=info.title, 
                    text=indiv_chunk, 
                    source=info.source, 
                    hostname=info.hostname, 
                    date=info.date, 
                    chunk_index=index, 
                    token_count=count_tokens(indiv_chunk),
                )
            except (ValidationError) as e:
                logger.critical(f"Chunking row validation error: {e}")
                continue
            except Exception as e:
                logger.critical(f"Error occurred during chunking {e}")
                continue

            rows.append(row)
        
    return rows, chunked_count

def get_db_config() -> DatabaseSettings:
    return DatabaseSettings()

def embedding(text: list[str], batch_size: int) -> npt.NDArray[np.float32]:
    return cast(
        npt.NDArray[np.float32],
        model.encode(text, batch_size=batch_size, normalize_embeddings=True),
    )

async def seed_data(conn: psycopg.AsyncConnection[Any], rows: list[ChunkItem], batch_size: int = 16) -> None:
    if not rows:
        return

    texts = [row.text for row in rows]
    vectors = await asyncio.to_thread(embedding, texts, batch_size)

    unique_sources = {}
    for row in rows:
        url_str = str(row.source)
        if url_str not in unique_sources:
            unique_sources[url_str] = (row.title, url_str, row.hostname, row.date)

    url_to_source_id = {}
    async with conn.transaction(), conn.cursor() as cur:
        for url_str, src_tuple in unique_sources.items():
            await cur.execute(
                """
                INSERT INTO sources (title, source, hostname, date)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (source) DO UPDATE
                    SET title = EXCLUDED.title,
                        hostname = COALESCE(EXCLUDED.hostname, sources.hostname),
                        date = COALESCE(EXCLUDED.date, sources.date)
                RETURNING id;
                """,
                src_tuple,
            )
            fetched = await cur.fetchone()
            if fetched:
                url_to_source_id[url_str] = fetched[0]

        chunk_list = [
        ( 
            url_to_source_id[str(row.source)],
            row.text, 
            row.chunk_index, 
            row.token_count,
            vector,
        )
        for row, vector in zip(rows, vectors, strict=True)
        if str(row.source) in url_to_source_id
    ]

        unique_source_ids = set(url_to_source_id.values())
        if unique_source_ids:
            await cur.execute(
                "DELETE FROM chunks WHERE source_id = ANY(%s);",
                (list(unique_source_ids),),
            )

        await cur.executemany(
            """
            INSERT INTO chunks (source_id, text, chunk_index, token_count, embedding)
            VALUES (%s, %s, %s, %s, %s)
            """,
            chunk_list,
        )

def write_chunk_stats(path: str, summary: dict[str, int]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

async def main() -> None:
    try:
        multi_links = ValidLink(links=WIKI_LINKS)
    except ValidationError as e:
        logger.critical(f"Initial link validation error: {e}")
        sys.exit(1)

    logger.info("Initializing asynchronous HTTP client session...")
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        same_client, valid_links = await site_checker(client, multi_links)
        logger.info(f"Found {len(valid_links)} permitted links after robots.txt check.")

        if not valid_links:
            logger.warning("No valid links to crawl. Exiting pipeline.")
            return

        content = await web_page_retriever(same_client, valid_links)

    logger.info("Running Pydantic validation on extracted content...")
    validated = validator(content)

    if not validated:
        logger.warning("No valid documents after schema validation. Exiting pipeline.")
        return

    db_config = get_db_config()
    async with await psycopg.AsyncConnection.connect(
        **db_config.model_dump(include={"host", "dbname", "user", "password", "port"}),
    ) as conn:

        async with conn.transaction(), conn.cursor() as cur:
            await cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            await cur.execute(SQL_SOURCES_TABLE)
            await cur.execute(SQL_CHUNKS_TABLE)
            await cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_source_id
            ON chunks (source_id);
            """)
            await cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_sources_hostname
            ON sources (hostname);
            """)
            await cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
            ON chunks
            USING hnsw (embedding vector_cosine_ops);
            """)

        await register_vector_async(conn)

        logger.info("Chunking validated documents...")

        rows, chunked_data = chunking(validated)

        logger.info("Adding data to database...")

        await seed_data(conn, rows)

    chunk_summary = {}
    total_all_chunks = 0

    logger.info("Pipeline execution complete. Summary of chunks generated:")
    for url, chunks in chunked_data.items():
        chunk_count = len(chunks)
        chunk_summary[str(url)] = chunk_count
        total_all_chunks += chunk_count
        logger.info(f" -> URL: {url} | Total Chunks: {chunk_count}")

    logger.info(f"Grand Total Chunks Across All Sites: {total_all_chunks}")

    output_filename = "chunk_stats.json"

    await asyncio.to_thread(write_chunk_stats, output_filename, chunk_summary)

    logger.info(
        f"Successfully saved chunk statistics to local file: '{output_filename}'"
    )


if __name__ == "__main__":
    asyncio.run(main())

