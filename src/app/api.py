"""FastAPI HTTP service exposing hybrid search, document inspection, and ingestion run logs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.config import Settings
from app.db import get_connection
from app.embed import Embedder
from app.extract import ArxivExtractor
from app.llm import LLM, OllamaLLM
from app.pipeline import run_ingestion
from app.rag import CitationStatus, DebertaNLI, NLIChecker, generate_grounded_answer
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


class IngestRequest(BaseModel):
    query: str = Field(
        default="cat:cs.AI OR cat:cs.CL OR cat:cs.LG OR cat:cs.IR OR cat:cs.DB",
        min_length=1,
        description="arXiv API search_query expression.",
    )
    max_results: int = Field(default=10, ge=1, le=100)
    start: int = Field(default=0, ge=0)
    page_size: int = Field(default=50, ge=1, le=100)
    save_cache: bool = True


class IngestResponse(BaseModel):
    run_id: int
    source: str
    query: str
    status: str
    embedding_model: str
    docs_fetched: int
    docs_inserted: int
    docs_updated: int
    docs_skipped: int
    chunks_written: int
    raw_cache_path: str | None
    error_message: str | None


class CategoryCount(BaseModel):
    category: str
    document_count: int


class CorpusStatsResponse(BaseModel):
    documents_count: int
    chunks_count: int
    avg_chunks_per_doc: float
    ingestion_runs_count: int
    categories: list[CategoryCount]
    latest_run: IngestionRunResponse | None


class AnswerRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Question to answer from retrieved papers.")
    k: int = Field(6, ge=1, le=20, description="Number of hybrid-retrieved source chunks.")
    strict: bool = Field(
        False,
        description="Drop sentences not verified as 'supported' and abstain if none remain.",
    )
    categories: list[str] | None = None
    source_id_prefix: str | None = None


class CheckedSentenceResponse(BaseModel):
    text: str
    citations: list[str]
    status: CitationStatus
    entail_p: float | None = None


class RagSourceResponse(BaseModel):
    id: str
    title: str
    arxiv_id: str
    url: str | None = None


class RagTimingsResponse(BaseModel):
    retrieve_ms: float
    gen_ms: float
    check_ms: float


class AnswerResponse(BaseModel):
    query: str
    abstained: bool
    answer: str
    sentences: list[CheckedSentenceResponse]
    sources: list[RagSourceResponse]
    timings: RagTimingsResponse
    prompt_tokens: int | None = None
    output_tokens: int | None = None


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    extractor: ArxivExtractor | None = None,
    llm: LLM | None = None,
    nli: NLIChecker | None = None,
    nli_threshold: float | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    resolved_settings = settings or Settings.from_env()
    shared_searcher = HybridSearcher.from_settings(resolved_settings, embedder=embedder)
    shared_llm: LLM = llm or OllamaLLM(
        model=resolved_settings.ollama_model,
        host=resolved_settings.ollama_host,
        num_ctx=resolved_settings.ollama_num_ctx,
    )
    shared_nli: NLIChecker = nli or DebertaNLI(model_name=resolved_settings.nli_model)
    resolved_nli_threshold = (
        resolved_settings.nli_threshold if nli_threshold is None else nli_threshold
    )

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

    @api.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
    def ingest(payload: IngestRequest) -> IngestResponse:
        cleaned_query = payload.query.strip()
        if not cleaned_query:
            raise HTTPException(status_code=422, detail="Ingest query must not be blank.")

        stats = run_ingestion(
            resolved_settings,
            query=cleaned_query,
            max_results=payload.max_results,
            start=payload.start,
            page_size=payload.page_size,
            save_cache=payload.save_cache,
            ensure_migrations=False,
            extractor=extractor,
            embedder=shared_searcher._get_embedder(),
        )
        return IngestResponse(
            run_id=stats.run_id,
            source=stats.source,
            query=stats.query,
            status=stats.status,
            embedding_model=stats.embedding_model,
            docs_fetched=stats.docs_fetched,
            docs_inserted=stats.docs_inserted,
            docs_updated=stats.docs_updated,
            docs_skipped=stats.docs_skipped,
            chunks_written=stats.chunks_written,
            raw_cache_path=stats.raw_cache_path,
            error_message=stats.error_message,
        )

    @api.get("/stats", response_model=CorpusStatsResponse, tags=["system"])
    def stats() -> CorpusStatsResponse:
        with get_connection(resolved_settings.database_url) as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM documents")
            docs_count = int(cur.fetchone()[0])  # type: ignore[index]
            cur.execute("SELECT count(*) FROM chunks")
            chunks_count = int(cur.fetchone()[0])  # type: ignore[index]
            cur.execute("SELECT count(*) FROM ingestion_runs")
            runs_count = int(cur.fetchone()[0])  # type: ignore[index]
            cur.execute(
                """
                SELECT cat, count(*) AS doc_count
                FROM documents, unnest(categories) AS cat
                GROUP BY cat
                ORDER BY doc_count DESC, cat ASC
                LIMIT 20
                """
            )
            cat_rows = cur.fetchall()
            cur.execute(
                """
                SELECT id, source, query, status, started_at, finished_at,
                       docs_fetched, docs_inserted, docs_updated, docs_skipped,
                       chunks_written, embedding_model, raw_cache_path, error_message
                FROM ingestion_runs
                ORDER BY started_at DESC, id DESC
                LIMIT 1
                """
            )
            latest_row = cur.fetchone()

        latest_run = (
            IngestionRunResponse(
                id=int(latest_row[0]),
                source=str(latest_row[1]),
                query=str(latest_row[2]),
                status=str(latest_row[3]),
                started_at=latest_row[4],
                finished_at=latest_row[5],
                docs_fetched=int(latest_row[6]),
                docs_inserted=int(latest_row[7]),
                docs_updated=int(latest_row[8]),
                docs_skipped=int(latest_row[9]),
                chunks_written=int(latest_row[10]),
                embedding_model=str(latest_row[11]),
                raw_cache_path=latest_row[12],
                error_message=latest_row[13],
            )
            if latest_row is not None
            else None
        )

        avg_chunks = round(chunks_count / docs_count, 2) if docs_count > 0 else 0.0
        return CorpusStatsResponse(
            documents_count=docs_count,
            chunks_count=chunks_count,
            avg_chunks_per_doc=avg_chunks,
            ingestion_runs_count=runs_count,
            categories=[
                CategoryCount(category=str(c[0]), document_count=int(c[1])) for c in cat_rows
            ],
            latest_run=latest_run,
        )

    @api.post("/answer", response_model=AnswerResponse, tags=["rag"])
    def answer(payload: AnswerRequest) -> AnswerResponse:
        if not payload.query.strip():
            raise HTTPException(status_code=422, detail="Query must not be blank.")

        filters = SearchFilters(
            categories=tuple(payload.categories) if payload.categories else None,
            source="arxiv",
            source_id_prefix=payload.source_id_prefix,
        )
        try:
            rag_resp = generate_grounded_answer(
                payload.query,
                searcher=shared_searcher,
                llm=shared_llm,
                nli=shared_nli,
                k=payload.k,
                strict=payload.strict,
                nli_threshold=resolved_nli_threshold,
                filters=filters,
            )
        except Exception as exc:
            import httpx

            if isinstance(exc, httpx.HTTPError):
                raise HTTPException(
                    status_code=503,
                    detail=f"LLM backend unavailable: {type(exc).__name__}",
                ) from exc
            raise

        return AnswerResponse(
            query=rag_resp.query,
            abstained=rag_resp.abstained,
            answer=rag_resp.answer,
            sentences=[
                CheckedSentenceResponse(
                    text=s.text,
                    citations=s.citations,
                    status=s.status,
                    entail_p=s.entail_p,
                )
                for s in rag_resp.sentences
            ],
            sources=[
                RagSourceResponse(
                    id=src.id,
                    title=src.title,
                    arxiv_id=src.arxiv_id,
                    url=src.url,
                )
                for src in rag_resp.sources
            ],
            timings=RagTimingsResponse(
                retrieve_ms=rag_resp.timings.retrieve_ms,
                gen_ms=rag_resp.timings.gen_ms,
                check_ms=rag_resp.timings.check_ms,
            ),
            prompt_tokens=rag_resp.prompt_tokens,
            output_tokens=rag_resp.output_tokens,
        )

    return api


app = create_app()
