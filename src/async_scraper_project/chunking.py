import logging
from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError
from sentence_transformers import SentenceTransformer

from .models import ChunkItem, Structure

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def chunking(
    validated_sites: list[Structure], chunk_size: int = 400, chunk_overlap: int = 50
) -> tuple[list[ChunkItem], dict[str, list[str]]]:
    """Chunks validated text using token lengths and maps them by source URL."""
    model = get_embedding_model()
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
    chunked_count: dict[str, list[str]] = {}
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
            except ValidationError as e:
                logger.critical(f"Chunking row validation error: {e}")
                continue
            except (ValueError, TypeError) as e:
                logger.critical(f"Error occurred during chunking {e}")
                continue

            rows.append(row)

    return rows, chunked_count
