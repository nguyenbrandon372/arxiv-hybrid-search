"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _default_database_url() -> str:
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB", "app")
    user = os.getenv("POSTGRES_USER", "postgres")
    password = os.getenv("POSTGRES_PASSWORD", "change_me")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the arXiv -> pgvector ETL pipeline."""

    database_url: str
    raw_data_dir: Path = Path("data/raw")
    sql_dir: Path = Path("sql")
    arxiv_base_url: str = "https://export.arxiv.org/api/query"
    arxiv_rate_limit_seconds: float = 3.0
    arxiv_timeout_seconds: float = 30.0
    arxiv_max_retries: int = 3
    arxiv_user_agent: str = "pgvector-app/0.1 (+https://github.com/local/pgvector-app)"
    chunk_size: int = 800
    chunk_overlap: int = 150
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    embedding_batch_size: int = 32
    db_batch_size: int = 100
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    ollama_num_ctx: int = 4096
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    nli_threshold: float = 0.30

    @classmethod
    def from_env(cls, env_file: Path | str | None = ".env") -> Settings:
        """Load settings from optional .env file and process environment."""
        if env_file is not None:
            load_dotenv(env_file, override=False)

        return cls(
            database_url=os.getenv("DATABASE_URL") or _default_database_url(),
            raw_data_dir=Path(os.getenv("RAW_DATA_DIR", "data/raw")),
            sql_dir=Path(os.getenv("SQL_DIR", "sql")),
            arxiv_base_url=os.getenv("ARXIV_BASE_URL", "https://export.arxiv.org/api/query"),
            arxiv_rate_limit_seconds=float(os.getenv("ARXIV_RATE_LIMIT_SECONDS", "3.0")),
            arxiv_timeout_seconds=float(os.getenv("ARXIV_TIMEOUT_SECONDS", "30.0")),
            arxiv_max_retries=int(os.getenv("ARXIV_MAX_RETRIES", "3")),
            arxiv_user_agent=os.getenv(
                "ARXIV_USER_AGENT",
                "pgvector-app/0.1 (+https://github.com/local/pgvector-app)",
            ),
            chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "384")),
            embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "32")),
            db_batch_size=int(os.getenv("DB_BATCH_SIZE", "100")),
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
            ollama_num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "4096")),
            nli_model=os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small"),
            nli_threshold=float(os.getenv("NLI_THRESHOLD", "0.30")),
        )
