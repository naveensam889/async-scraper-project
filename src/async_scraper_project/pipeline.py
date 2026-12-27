import asyncio
import logging
import sys

import httpx
import psycopg
from pgvector.psycopg import register_vector_async
from pydantic import ValidationError

from .chunking import chunking
from .config import SQL_CHUNKS_TABLE, SQL_SOURCES_TABLE, WIKI_LINKS, get_db_config
from .models import ValidLink
from .scraper import site_checker, validator, web_page_retriever
from .storage import seed_data, write_chunk_stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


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
            await cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_source_id
                ON chunks (source_id);
                """
            )
            await cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sources_hostname
                ON sources (hostname);
                """
            )
            await cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                ON chunks
                USING hnsw (embedding vector_cosine_ops);
                """
            )

        await register_vector_async(conn)

        logger.info("Chunking validated documents...")
        rows, chunked_data = chunking(validated)

        logger.info("Adding data to database...")
        await seed_data(conn, rows)

    chunk_summary: dict[str, int] = {}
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


def cli_main() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    cli_main()
