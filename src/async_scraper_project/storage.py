import asyncio
import json
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import psycopg

from .chunking import get_embedding_model
from .models import ChunkItem


def embedding(text: list[str], batch_size: int) -> npt.NDArray[np.float32]:
    model = get_embedding_model()
    return cast(
        npt.NDArray[np.float32],
        model.encode(text, batch_size=batch_size, normalize_embeddings=True),
    )


async def seed_data(
    conn: psycopg.AsyncConnection[Any], rows: list[ChunkItem], batch_size: int = 16
) -> None:
    if not rows:
        return

    texts = [row.text for row in rows]
    vectors = await asyncio.to_thread(embedding, texts, batch_size)

    unique_sources: dict[str, tuple[str | None, str, str | None, str | None]] = {}
    for row in rows:
        url_str = str(row.source)
        if url_str not in unique_sources:
            unique_sources[url_str] = (row.title, url_str, row.hostname, row.date)

    url_to_source_id: dict[str, int] = {}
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
