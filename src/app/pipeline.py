"""End-to-end ETL pipeline orchestrating Extract -> Transform -> Embed -> Load."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import Settings
from app.db import apply_migrations, get_connection
from app.embed import Embedder, SentenceTransformerEmbedder, embed_documents
from app.extract import ArxivExtractor, load_papers_from_cache
from app.load import (
    fetch_existing_hashes,
    finish_ingestion_run,
    load_documents,
    start_ingestion_run,
)
from app.models import IngestionStats
from app.transform import deduplicate_documents, transform_paper


def run_ingestion(
    settings: Settings,
    *,
    query: str = "cat:cs.AI OR cat:cs.CL OR cat:cs.LG",
    max_results: int = 25,
    start: int = 0,
    page_size: int = 50,
    cache_dir: Path | None = None,
    save_cache: bool = True,
    ensure_migrations: bool = True,
    extractor: ArxivExtractor | None = None,
    embedder: Embedder | None = None,
) -> IngestionStats:
    """Execute the full arXiv ETL pipeline and record stats in ingestion_runs."""
    if ensure_migrations:
        apply_migrations(settings.database_url, settings.sql_dir)

    active_embedder: Embedder = embedder or SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        dimension=settings.embedding_dim,
    )

    run_metadata: dict[str, Any] = {
        "max_results": max_results,
        "start": start,
        "page_size": page_size,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_batch_size": settings.embedding_batch_size,
        "db_batch_size": settings.db_batch_size,
        "offline_cache_replay": cache_dir is not None,
    }

    with get_connection(settings.database_url) as conn:
        run_id = start_ingestion_run(
            conn,
            source="arxiv",
            query=query,
            embedding_model=active_embedder.model_name,
            raw_cache_path=str(cache_dir) if cache_dir else None,
            metadata=run_metadata,
        )
        stats = IngestionStats(
            run_id=run_id,
            source="arxiv",
            query=query,
            status="running",
            embedding_model=active_embedder.model_name,
            raw_cache_path=str(cache_dir) if cache_dir else None,
        )

        try:
            # 1. Extract
            if cache_dir is not None:
                papers = load_papers_from_cache(cache_dir)
                resolved_cache_path: str | None = str(cache_dir)
            else:
                active_extractor = extractor or ArxivExtractor(
                    base_url=settings.arxiv_base_url,
                    raw_data_dir=settings.raw_data_dir,
                    rate_limit_seconds=settings.arxiv_rate_limit_seconds,
                    timeout_seconds=settings.arxiv_timeout_seconds,
                    max_retries=settings.arxiv_max_retries,
                    user_agent=settings.arxiv_user_agent,
                )
                extract_result = active_extractor.fetch(
                    search_query=query,
                    max_results=max_results,
                    start=start,
                    page_size=page_size,
                    save_cache=save_cache,
                )
                papers = extract_result.papers
                resolved_cache_path = (
                    str(extract_result.cache_dir) if extract_result.cache_dir else None
                )

            stats.docs_fetched = len(papers)
            stats.raw_cache_path = resolved_cache_path

            # 2. Transform + SHA-256 skip-if-unchanged deduplication
            transformed = [
                transform_paper(
                    paper,
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                )
                for paper in papers
            ]
            existing_hashes = fetch_existing_hashes(
                conn,
                source="arxiv",
                source_ids=[doc.paper.source_id for doc in transformed],
            )
            deduped = deduplicate_documents(transformed, existing_hashes)

            # 3. Embed only new or changed documents in batches
            if deduped.changed:
                embed_documents(
                    deduped.changed,
                    active_embedder,
                    batch_size=settings.embedding_batch_size,
                )

            # 4. Transactional batched Load (UPSERT documents + COPY chunks)
            load_result = load_documents(
                conn,
                deduped.changed,
                batch_size=settings.db_batch_size,
                embedding_dim=active_embedder.dimension,
            )

            stats.docs_inserted = load_result.docs_inserted
            stats.docs_updated = load_result.docs_updated
            stats.docs_skipped = len(deduped.skipped) + load_result.docs_skipped
            stats.chunks_written = load_result.chunks_written
            stats.status = "succeeded"
            finish_ingestion_run(conn, stats)
            return stats
        except Exception as exc:
            stats.status = "failed"
            stats.error_message = f"{type(exc).__name__}: {exc}"
            finish_ingestion_run(conn, stats)
            raise
