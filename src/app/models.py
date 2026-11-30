"""Shared domain models for the ETL pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class RawPaper:
    """Normalized metadata for a paper extracted from arXiv."""

    source_id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    published_at: datetime | None = None
    updated_at: datetime | None = None
    url: str | None = None
    pdf_url: str | None = None
    source: str = "arxiv"
    source_version: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize paper record into a JSON-compatible dictionary."""
        return {
            "source": self.source,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "title": self.title,
            "abstract": self.abstract,
            "authors": self.authors,
            "categories": self.categories,
            "published_at": self.published_at.isoformat() if self.published_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "url": self.url,
            "pdf_url": self.pdf_url,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class ChunkRecord:
    """A text chunk ready for embedding and persistence."""

    chunk_index: int
    content: str
    content_hash: str
    char_start: int
    char_end: int
    token_count: int
    embedding: list[float] | None = None


@dataclass(slots=True)
class TransformedDocument:
    """Cleaned, hashed, and chunked representation of a paper."""

    paper: RawPaper
    cleaned_title: str
    cleaned_abstract: str
    content: str
    content_hash: str
    chunks: list[ChunkRecord]


@dataclass(slots=True)
class IngestionStats:
    """Summary statistics logged for each ingestion run."""

    run_id: int
    source: str
    query: str
    status: str
    embedding_model: str
    docs_fetched: int = 0
    docs_inserted: int = 0
    docs_updated: int = 0
    docs_skipped: int = 0
    chunks_written: int = 0
    raw_cache_path: str | None = None
    error_message: str | None = None
