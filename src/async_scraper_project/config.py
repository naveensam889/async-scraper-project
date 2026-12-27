from pydantic_settings import BaseSettings, SettingsConfigDict

LIMIT = 5

WIKI_LINKS = [
    "https://en.wikipedia.org/wiki/Outer_space",
    "https://en.wikipedia.org/wiki/Artificial_intelligence",
    "https://www.python.org/doc/",
    "https://news.ycombinator.com/news",
]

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
        extra="ignore",
    )


def get_db_config() -> DatabaseSettings:
    return DatabaseSettings()
