"""FastAPI HTTP service exposing hybrid search, document inspection, and ingestion run logs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.config import Settings
from app.db import get_connection
from app.embed import Embedder
from app.search import HybridSearcher, SearchFilters, SearchMode


class HealthResponse(BaseModel):
    status: Literal["ok"]
    database: Literal["connected"]
    pgvector_enabled: bool
    documents_count: int
    chunks_count: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural-language or keyword search query.")
    mode: SearchMode = Field("hybrid", description="Retrieval mode: fts, vector, or hybrid.")
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int = Field(50, ge=1, le=200)
    rrf_k: int = Field(20, ge=1, le=1000)
    vec_weight: float = Field(1.0, ge=0.0)
    fts_weight: float = Field(1.5, ge=0.0)
    ef_search: int = Field(64, ge=1, le=1000)
    categories: list[str] | None = Field(
        default=None,
        description="Optional arXiv categories filter (e.g. ['cs.IR', 'cs.DB']).",
    )
    published_after: datetime | None = None
    published_before: datetime | None = None
    source: str | None = "arxiv"
    source_id_prefix: str | None = None
    dedupe_docs: bool = True
    fts_fallback: bool = True


class SearchHitResponse(BaseModel):
    chunk_id: int
    document_id: int
    source_id: str
    title: str
    categories: list[str]
    published_at: datetime | None
    url: str | None
    chunk_index: int
    content: str
    snippet: str
    score: float
    fts_rank: int | None = None
    fts_score: float | None = None
    vec_rank: int | None = None
    vec_score: float | None = None


class SearchAPIResponse(BaseModel):
    query: str
    mode: SearchMode
    dedupe_docs: bool
    latency_ms: float
    result_count: int
    results: list[SearchHitResponse]


class ChunkDetailResponse(BaseModel):
    id: int
    chunk_index: int
    content: str
    char_start: int
    char_end: int
    token_count: int


class DocumentDetailResponse(BaseModel):
    id: int
    source: str
    source_id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    published_at: datetime | None
    updated_at: datetime | None
    url: str | None
    pdf_url: str | None
    content_hash: str
    metadata: dict[str, Any]
    chunks: list[ChunkDetailResponse]


class IngestionRunResponse(BaseModel):
    id: int
    source: str
    query: str
    status: str
    started_at: datetime
    finished_at: datetime | None
    docs_fetched: int
    docs_inserted: int
    docs_updated: int
    docs_skipped: int
    chunks_written: int
    embedding_model: str
    raw_cache_path: str | None
    error_message: str | None


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    resolved_settings = settings or Settings.from_env()
    shared_searcher = HybridSearcher.from_settings(resolved_settings, embedder=embedder)

    api = FastAPI(
        title="pgvector arXiv Hybrid Search API",
        version="0.1.0",
        description=(
            "Hybrid lexical (PostgreSQL weighted tsvector) + semantic (pgvector HNSW) "
            "search over ingested arXiv CS papers."
        ),
    )

    @api.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        try:
            with get_connection(resolved_settings.database_url) as conn, conn.cursor() as cur:
                cur.execute("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
                pgvector_enabled = bool(cur.fetchone()[0])  # type: ignore[index]
                cur.execute("SELECT count(*) FROM documents")
                docs_count = int(cur.fetchone()[0])  # type: ignore[index]
                cur.execute("SELECT count(*) FROM chunks")
                chunks_count = int(cur.fetchone()[0])  # type: ignore[index]
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Database unavailable: {type(exc).__name__}",
            ) from exc

        return HealthResponse(
            status="ok",
            database="connected",
            pgvector_enabled=pgvector_enabled,
            documents_count=docs_count,
            chunks_count=chunks_count,
        )

    @api.post("/search", response_model=SearchAPIResponse, tags=["search"])
    def search(payload: SearchRequest) -> SearchAPIResponse:
        if not payload.query.strip():
            raise HTTPException(status_code=422, detail="Search query must not be blank.")

        active_searcher = (
            shared_searcher
            if payload.ef_search == shared_searcher.ef_search
            else HybridSearcher(
                resolved_settings.database_url,
                embedder=shared_searcher._embedder,
                embedding_model=resolved_settings.embedding_model,
                embedding_dim=shared_searcher.embedding_dim,
                ef_search=payload.ef_search,
            )
        )
        filters = SearchFilters(
            categories=tuple(payload.categories) if payload.categories else None,
            published_after=payload.published_after,
            published_before=payload.published_before,
            source=payload.source,
            source_id_prefix=payload.source_id_prefix,
        )
        response = active_searcher.search(
            payload.query,
            mode=payload.mode,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            rrf_k=payload.rrf_k,
            vec_weight=payload.vec_weight,
            fts_weight=payload.fts_weight,
            filters=filters,
            dedupe_docs=payload.dedupe_docs,
            fts_fallback=payload.fts_fallback,
        )
        return SearchAPIResponse(
            query=response.query,
            mode=response.mode,
            dedupe_docs=response.dedupe_docs,
            latency_ms=round(response.latency_ms, 2),
            result_count=len(response.results),
            results=[
                SearchHitResponse(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    source_id=r.source_id,
                    title=r.title,
                    categories=r.categories,
                    published_at=r.published_at,
                    url=r.url,
                    chunk_index=r.chunk_index,
                    content=r.content,
                    snippet=r.snippet,
                    score=round(r.score, 6),
                    fts_rank=r.fts_rank,
                    fts_score=round(r.fts_score, 6) if r.fts_score is not None else None,
                    vec_rank=r.vec_rank,
                    vec_score=round(r.vec_score, 6) if r.vec_score is not None else None,
                )
                for r in response.results
            ],
        )

    @api.get(
        "/documents/{source_id:path}",
        response_model=DocumentDetailResponse,
        tags=["documents"],
    )
    def get_document(
        source_id: str,
        source: str = Query("arxiv", description="Document source identifier."),
    ) -> DocumentDetailResponse:
        with get_connection(resolved_settings.database_url) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, source, source_id, title, abstract, authors, categories,
                       published_at, updated_at, url, pdf_url, content_hash, metadata
                FROM documents
                WHERE source = %s AND source_id = %s
                """,
                (source, source_id),
            )
            doc_row = cur.fetchone()
            if doc_row is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Document '{source_id}' not found for source '{source}'.",
                )

            cur.execute(
                """
                SELECT id, chunk_index, content, char_start, char_end, token_count
                FROM chunks
                WHERE document_id = %s
                ORDER BY chunk_index ASC
                """,
                (doc_row[0],),
            )
            chunk_rows = cur.fetchall()

        return DocumentDetailResponse(
            id=int(doc_row[0]),
            source=str(doc_row[1]),
            source_id=str(doc_row[2]),
            title=str(doc_row[3]),
            abstract=str(doc_row[4]),
            authors=list(doc_row[5] or []),
            categories=list(doc_row[6] or []),
            published_at=doc_row[7],
            updated_at=doc_row[8],
            url=doc_row[9],
            pdf_url=doc_row[10],
            content_hash=str(doc_row[11]).strip(),
            metadata=dict(doc_row[12] or {}),
            chunks=[
                ChunkDetailResponse(
                    id=int(c[0]),
                    chunk_index=int(c[1]),
                    content=str(c[2]),
                    char_start=int(c[3]),
                    char_end=int(c[4]),
                    token_count=int(c[5]),
                )
                for c in chunk_rows
            ],
        )

    @api.get(
        "/ingestion-runs",
        response_model=list[IngestionRunResponse],
        tags=["ingestion"],
    )
    def list_ingestion_runs(
        limit: int = Query(20, ge=1, le=100),
        status: Literal["running", "succeeded", "failed"] | None = Query(default=None),
    ) -> list[IngestionRunResponse]:
        with get_connection(resolved_settings.database_url) as conn, conn.cursor() as cur:
            if status is not None:
                cur.execute(
                    """
                    SELECT id, source, query, status, started_at, finished_at,
                           docs_fetched, docs_inserted, docs_updated, docs_skipped,
                           chunks_written, embedding_model, raw_cache_path, error_message
                    FROM ingestion_runs
                    WHERE status = %s
                    ORDER BY started_at DESC, id DESC
                    LIMIT %s
                    """,
                    (status, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT id, source, query, status, started_at, finished_at,
                           docs_fetched, docs_inserted, docs_updated, docs_skipped,
                           chunks_written, embedding_model, raw_cache_path, error_message
                    FROM ingestion_runs
                    ORDER BY started_at DESC, id DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            rows = cur.fetchall()

        return [
            IngestionRunResponse(
                id=int(r[0]),
                source=str(r[1]),
                query=str(r[2]),
                status=str(r[3]),
                started_at=r[4],
                finished_at=r[5],
                docs_fetched=int(r[6]),
                docs_inserted=int(r[7]),
                docs_updated=int(r[8]),
                docs_skipped=int(r[9]),
                chunks_written=int(r[10]),
                embedding_model=str(r[11]),
                raw_cache_path=r[12],
                error_message=r[13],
            )
            for r in rows
        ]

    return api


app = create_app()
