"""Load stage: transactional batched UPSERT/COPY into PostgreSQL and run stats logging."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from app.models import ChunkRecord, IngestionStats, TransformedDocument

_UPSERT_DOCUMENT_SQL = """
INSERT INTO documents (
    source,
    source_id,
    title,
    abstract,
    authors,
    categories,
    published_at,
    updated_at,
    url,
    pdf_url,
    content,
    content_hash,
    metadata,
    ingested_at
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
ON CONFLICT (source, source_id) DO UPDATE SET
    title = EXCLUDED.title,
    abstract = EXCLUDED.abstract,
    authors = EXCLUDED.authors,
    categories = EXCLUDED.categories,
    published_at = EXCLUDED.published_at,
    updated_at = EXCLUDED.updated_at,
    url = EXCLUDED.url,
    pdf_url = EXCLUDED.pdf_url,
    content = EXCLUDED.content,
    content_hash = EXCLUDED.content_hash,
    metadata = EXCLUDED.metadata,
    ingested_at = NOW()
WHERE documents.content_hash IS DISTINCT FROM EXCLUDED.content_hash
RETURNING id, (xmax = 0) AS inserted
"""

_COPY_CHUNKS_SQL = """
COPY chunks (
    document_id,
    chunk_index,
    content,
    content_hash,
    char_start,
    char_end,
    token_count,
    embedding
) FROM STDIN
"""


@dataclass(slots=True)
class LoadResult:
    """Counters returned by transactional batch loading."""

    docs_inserted: int = 0
    docs_updated: int = 0
    docs_skipped: int = 0
    chunks_written: int = 0


def format_pgvector(vector: Sequence[float], *, expected_dim: int = 384) -> str:
    """Format a float vector into PostgreSQL pgvector text literal '[v1,v2,...]'."""
    if len(vector) != expected_dim:
        raise ValueError(f"Expected vector of dimension {expected_dim}, got {len(vector)}")
    values: list[str] = []
    for value in vector:
        num = float(value)
        if not math.isfinite(num):
            raise ValueError(f"Vector contains non-finite value: {value}")
        values.append(f"{num:.8g}")
    return "[" + ",".join(values) + "]"


def fetch_existing_hashes(
    conn: psycopg.Connection,
    *,
    source: str,
    source_ids: Sequence[str],
) -> dict[str, str]:
    """Fetch existing SHA-256 content hashes for candidate source_ids."""
    if not source_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT source_id, content_hash
            FROM documents
            WHERE source = %s AND source_id = ANY(%s)
            """,
            (source, list(set(source_ids))),
        )
        return {row[0]: row[1].strip() for row in cur.fetchall()}


def start_ingestion_run(
    conn: psycopg.Connection,
    *,
    source: str,
    query: str,
    embedding_model: str,
    raw_cache_path: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> int:
    """Insert a new 'running' row in ingestion_runs and commit immediately."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO ingestion_runs (
                source, query, status, embedding_model, raw_cache_path, metadata
            )
            VALUES (%s, %s, 'running', %s, %s, %s)
            RETURNING id
            """,
            (source, query, embedding_model, raw_cache_path, Jsonb(metadata or {})),
        )
        row = cur.fetchone()
        if row is None:
            raise RuntimeError("Failed to create ingestion_runs row")
        return int(row[0])


def finish_ingestion_run(conn: psycopg.Connection, stats: IngestionStats) -> None:
    """Persist final run status, counters, and optional error message."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            UPDATE ingestion_runs
            SET status = %s,
                finished_at = NOW(),
                docs_fetched = %s,
                docs_inserted = %s,
                docs_updated = %s,
                docs_skipped = %s,
                chunks_written = %s,
                raw_cache_path = COALESCE(%s, raw_cache_path),
                error_message = %s
            WHERE id = %s
            """,
            (
                stats.status,
                stats.docs_fetched,
                stats.docs_inserted,
                stats.docs_updated,
                stats.docs_skipped,
                stats.chunks_written,
                stats.raw_cache_path,
                stats.error_message,
                stats.run_id,
            ),
        )


def load_documents(
    conn: psycopg.Connection,
    documents: Sequence[TransformedDocument],
    *,
    batch_size: int = 100,
    embedding_dim: int = 384,
) -> LoadResult:
    """Transactionally UPSERT documents and bulk COPY chunks in batches.

    Each batch executes atomically:
    1. UPSERT documents (skipping rows whose SHA-256 content_hash is unchanged).
    2. Delete stale chunks for updated documents.
    3. Bulk COPY new/replacement chunks (PostgreSQL populates `tsv` automatically).
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    result = LoadResult()
    if not documents:
        return result

    for start in range(0, len(documents), batch_size):
        batch = documents[start : start + batch_size]
        with conn.transaction(), conn.cursor() as cur:
            updated_doc_ids: list[int] = []
            chunk_rows: list[tuple[int, ChunkRecord]] = []

            for doc in batch:
                paper = doc.paper
                cur.execute(
                    _UPSERT_DOCUMENT_SQL,
                    (
                        paper.source,
                        paper.source_id,
                        doc.cleaned_title,
                        doc.cleaned_abstract,
                        paper.authors,
                        paper.categories,
                        paper.published_at,
                        paper.updated_at,
                        paper.url,
                        paper.pdf_url,
                        doc.content,
                        doc.content_hash,
                        Jsonb(paper.metadata),
                    ),
                )
                row = cur.fetchone()
                if row is None:
                    result.docs_skipped += 1
                    continue

                document_id = int(row[0])
                was_inserted = bool(row[1])
                if was_inserted:
                    result.docs_inserted += 1
                else:
                    result.docs_updated += 1
                    updated_doc_ids.append(document_id)

                for chunk in doc.chunks:
                    if chunk.embedding is None:
                        raise ValueError(
                            f"Chunk {chunk.chunk_index} for {paper.source_id} is missing embedding"
                        )
                    chunk_rows.append((document_id, chunk))

            if updated_doc_ids:
                cur.execute(
                    "DELETE FROM chunks WHERE document_id = ANY(%s)",
                    (updated_doc_ids,),
                )

            if chunk_rows:
                with cur.copy(_COPY_CHUNKS_SQL) as copy:
                    for document_id, chunk in chunk_rows:
                        assert chunk.embedding is not None
                        copy.write_row(
                            (
                                document_id,
                                chunk.chunk_index,
                                chunk.content,
                                chunk.content_hash,
                                chunk.char_start,
                                chunk.char_end,
                                chunk.token_count,
                                format_pgvector(
                                    chunk.embedding,
                                    expected_dim=embedding_dim,
                                ),
                            )
                        )
                result.chunks_written += len(chunk_rows)

    return result
