"""Hybrid search combining PostgreSQL FTS (tsvector) and pgvector (HNSW) via RRF."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import psycopg
from psycopg import sql

from app.config import Settings
from app.db import get_connection
from app.embed import Embedder, SentenceTransformerEmbedder
from app.load import format_pgvector

SearchMode = Literal["fts", "vector", "hybrid"]

# PostgreSQL ts_rank / ts_rank_cd weights array {D, C, B, A}:
# Title carries weight 'A' (1.0) and chunk body carries weight 'B' (0.4).
_FTS_WEIGHTS = "{0.1, 0.2, 0.4, 1.0}"
_HEADLINE_OPTS = "MaxWords=35, MinWords=15, StartSel=<<, StopSel=>>"


@dataclass(frozen=True, slots=True)
class SearchFilters:
    """Optional metadata filters applied to candidate chunks."""

    categories: tuple[str, ...] | None = None
    published_after: datetime | None = None
    published_before: datetime | None = None
    source: str | None = "arxiv"
    source_id_prefix: str | None = None


@dataclass(slots=True)
class SearchResult:
    """A single ranked chunk (or best chunk per document when deduplicated)."""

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

    def to_dict(self) -> dict[str, Any]:
        """Serialize result into a JSON-compatible dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source_id": self.source_id,
            "title": self.title,
            "categories": self.categories,
            "published_at": self.published_at.isoformat() if self.published_at else None,
            "url": self.url,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "snippet": self.snippet,
            "score": round(self.score, 6),
            "fts_rank": self.fts_rank,
            "fts_score": round(self.fts_score, 6) if self.fts_score is not None else None,
            "vec_rank": self.vec_rank,
            "vec_score": round(self.vec_score, 6) if self.vec_score is not None else None,
        }


@dataclass(slots=True)
class SearchResponse:
    """Response container returned by HybridSearcher.search()."""

    query: str
    mode: SearchMode
    results: list[SearchResult]
    latency_ms: float
    dedupe_docs: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize response into a JSON-compatible dictionary."""
        return {
            "query": self.query,
            "mode": self.mode,
            "dedupe_docs": self.dedupe_docs,
            "latency_ms": round(self.latency_ms, 2),
            "result_count": len(self.results),
            "results": [r.to_dict() for r in self.results],
        }


def compute_rrf_score(
    vec_rank: int | None,
    fts_rank: int | None,
    *,
    k: int = 60,
    vec_weight: float = 1.0,
    fts_weight: float = 1.0,
) -> float:
    """Compute weighted Reciprocal Rank Fusion score for a candidate."""
    if k <= 0:
        raise ValueError("rrf_k must be positive")
    score = 0.0
    if vec_rank is not None:
        if vec_rank <= 0:
            raise ValueError("vec_rank must be >= 1")
        score += vec_weight / (k + vec_rank)
    if fts_rank is not None:
        if fts_rank <= 0:
            raise ValueError("fts_rank must be >= 1")
        score += fts_weight / (k + fts_rank)
    return score


def _build_filter_clause(filters: SearchFilters | None) -> tuple[str, list[Any]]:
    clauses: list[str] = ["TRUE"]
    params: list[Any] = []
    if filters is None:
        return " AND ".join(clauses), params

    if filters.source is not None:
        clauses.append("d.source = %s")
        params.append(filters.source)
    if filters.categories:
        clauses.append("d.categories && %s::text[]")
        params.append(list(filters.categories))
    if filters.published_after is not None:
        clauses.append("d.published_at >= %s")
        params.append(filters.published_after)
    if filters.published_before is not None:
        clauses.append("d.published_at <= %s")
        params.append(filters.published_before)
    if filters.source_id_prefix is not None:
        clauses.append("d.source_id LIKE %s")
        params.append(f"{filters.source_id_prefix}%")

    return " AND ".join(clauses), params


def _fallback_snippet(content: str, max_chars: int = 240) -> str:
    compact = " ".join(content.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def _rows_to_results(rows: Sequence[tuple[Any, ...]]) -> list[SearchResult]:
    results: list[SearchResult] = []
    for row in rows:
        (
            chunk_id,
            document_id,
            source_id,
            title,
            categories,
            published_at,
            url,
            chunk_index,
            content,
            snippet,
            score,
            fts_rank,
            fts_score,
            vec_rank,
            vec_score,
        ) = row
        results.append(
            SearchResult(
                chunk_id=int(chunk_id),
                document_id=int(document_id),
                source_id=str(source_id),
                title=str(title),
                categories=list(categories or []),
                published_at=published_at,
                url=url,
                chunk_index=int(chunk_index),
                content=str(content),
                snippet=str(snippet) if snippet else _fallback_snippet(str(content)),
                score=float(score),
                fts_rank=int(fts_rank) if fts_rank is not None else None,
                fts_score=float(fts_score) if fts_score is not None else None,
                vec_rank=int(vec_rank) if vec_rank is not None else None,
                vec_score=float(vec_score) if vec_score is not None else None,
            )
        )
    return results


def _build_fts_cte(where_sql: str, *, fts_fallback: bool) -> str:
    """Build reusable strict-AND + optional relaxed-OR FTS CTE over weighted `chunks.search_tsv`."""
    if not fts_fallback:
        return f"""
        q AS (
            SELECT
                websearch_to_tsquery('english', %s) AS strict_tsq,
                NULL::tsquery AS relaxed_tsq
        ),
        fts_candidates AS (
            SELECT
                c.id AS chunk_id,
                1 AS match_tier,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd('{_FTS_WEIGHTS}', c.search_tsv, q.strict_tsq, 1) DESC,
                             c.id ASC
                ) AS fts_rank,
                ts_rank_cd('{_FTS_WEIGHTS}', c.search_tsv, q.strict_tsq, 1)::double precision
                    AS fts_score
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            CROSS JOIN q
            WHERE {where_sql}
              AND c.search_tsv @@ q.strict_tsq
            ORDER BY fts_score DESC, c.id ASC
            LIMIT %s
        )
        """

    return f"""
    q AS (
        SELECT
            websearch_to_tsquery('english', %s) AS strict_tsq,
            NULLIF(
                regexp_replace(plainto_tsquery('english', %s)::text, '\\s*&\\s*', ' | ', 'g'),
                ''
            )::tsquery AS relaxed_tsq
    ),
    strict_fts AS (
        SELECT
            c.id AS chunk_id,
            1 AS match_tier,
            ts_rank_cd('{_FTS_WEIGHTS}', c.search_tsv, q.strict_tsq, 1)::double precision
                AS fts_score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN q
        WHERE {where_sql}
          AND c.search_tsv @@ q.strict_tsq
        ORDER BY fts_score DESC, c.id ASC
        LIMIT %s
    ),
    relaxed_fts AS (
        SELECT
            c.id AS chunk_id,
            2 AS match_tier,
            ts_rank('{_FTS_WEIGHTS}', c.search_tsv, q.relaxed_tsq, 1)::double precision
                AS fts_score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN q
        WHERE {where_sql}
          AND q.relaxed_tsq IS NOT NULL
          AND c.search_tsv @@ q.relaxed_tsq
          AND (SELECT count(*) FROM strict_fts) < %s
          AND NOT EXISTS (SELECT 1 FROM strict_fts s WHERE s.chunk_id = c.id)
        ORDER BY fts_score DESC, c.id ASC
        LIMIT %s
    ),
    fts_combined AS (
        SELECT chunk_id, match_tier, fts_score FROM strict_fts
        UNION ALL
        SELECT chunk_id, match_tier, fts_score FROM relaxed_fts
    ),
    fts_candidates AS (
        SELECT
            chunk_id,
            match_tier,
            ROW_NUMBER() OVER (
                ORDER BY match_tier ASC, fts_score DESC, chunk_id ASC
            ) AS fts_rank,
            fts_score
        FROM fts_combined
        ORDER BY match_tier ASC, fts_score DESC, chunk_id ASC
        LIMIT %s
    )
    """


class HybridSearcher:
    """Executes lexical (FTS), semantic (pgvector), and RRF hybrid search against PostgreSQL."""

    def __init__(
        self,
        database_url: str,
        *,
        embedder: Embedder | None = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim: int = 384,
        ef_search: int = 64,
    ) -> None:
        if not 1 <= ef_search <= 1000:
            raise ValueError("ef_search must be between 1 and 1000")
        self.database_url = database_url
        self._embedder: Embedder | None = embedder
        self._embedding_model = embedding_model
        self.embedding_dim = embedder.dimension if embedder is not None else embedding_dim
        self.ef_search = ef_search

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        ef_search: int = 64,
    ) -> HybridSearcher:
        """Instantiate a searcher from application Settings."""
        return cls(
            database_url=settings.database_url,
            embedder=embedder,
            embedding_model=settings.embedding_model,
            embedding_dim=settings.embedding_dim,
            ef_search=ef_search,
        )

    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = SentenceTransformerEmbedder(
                model_name=self._embedding_model,
                dimension=self.embedding_dim,
            )
        return self._embedder

    def _embed_query(self, query: str) -> str:
        vectors = self._get_embedder().embed_texts([query], batch_size=1)
        return format_pgvector(vectors[0], expected_dim=self.embedding_dim)

    def build_sql_and_params(
        self,
        query: str,
        *,
        mode: SearchMode,
        query_vector_literal: str = "",
        top_k: int = 10,
        candidate_k: int = 50,
        rrf_k: int = 60,
        vec_weight: float = 1.0,
        fts_weight: float = 1.0,
        filters: SearchFilters | None = None,
        dedupe_docs: bool = False,
        fts_fallback: bool = True,
        fts_min_candidates: int | None = None,
    ) -> tuple[str, list[Any]]:
        """Construct the parameterized SQL statement for execution or EXPLAIN profiling."""
        where_sql, filter_params = _build_filter_clause(filters)
        pool_size = max(candidate_k, top_k * 2) if dedupe_docs or mode == "hybrid" else top_k
        min_fts = fts_min_candidates if fts_min_candidates is not None else pool_size

        if mode == "fts":
            fts_cte = _build_fts_cte(where_sql, fts_fallback=fts_fallback)
            final_select = (
                """
                deduped AS (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY document_id
                               ORDER BY fts_rank ASC, chunk_id ASC
                           ) AS doc_row
                    FROM ranked
                )
                SELECT chunk_id, document_id, source_id, title, categories, published_at, url,
                       chunk_index, content, snippet, score, fts_rank, fts_score,
                       vec_rank, vec_score
                FROM deduped
                WHERE doc_row = 1
                ORDER BY fts_rank ASC, chunk_id ASC
                LIMIT %s
                """
                if dedupe_docs
                else """
                SELECT chunk_id, document_id, source_id, title, categories, published_at, url,
                       chunk_index, content, snippet, score, fts_rank, fts_score,
                       vec_rank, vec_score
                FROM ranked
                ORDER BY fts_rank ASC, chunk_id ASC
                LIMIT %s
                """
            )
            query_sql = f"""
            WITH {fts_cte},
            ranked AS (
                SELECT
                    c.id AS chunk_id,
                    d.id AS document_id,
                    d.source_id,
                    d.title,
                    d.categories,
                    d.published_at,
                    d.url,
                    c.chunk_index,
                    c.content,
                    ts_headline(
                        'english',
                        c.content,
                        CASE
                            WHEN f.match_tier = 1 THEN q.strict_tsq
                            ELSE COALESCE(q.relaxed_tsq, q.strict_tsq)
                        END,
                        '{_HEADLINE_OPTS}'
                    ) AS snippet,
                    f.fts_score AS score,
                    f.fts_rank,
                    f.fts_score,
                    NULL::bigint AS vec_rank,
                    NULL::double precision AS vec_score
                FROM fts_candidates f
                JOIN chunks c ON c.id = f.chunk_id
                JOIN documents d ON d.id = c.document_id
                CROSS JOIN q
            ),
            {final_select if dedupe_docs else "_passthrough AS (SELECT 1) " + final_select}
            """
            if fts_fallback:
                params: list[Any] = [
                    query,
                    query,
                    *filter_params,
                    pool_size,
                    *filter_params,
                    min_fts,
                    pool_size,
                    pool_size,
                    top_k,
                ]
            else:
                params = [query, *filter_params, pool_size, top_k]
            return query_sql, params

        if mode == "vector":
            fetch_limit = max(top_k, candidate_k) if dedupe_docs else top_k
            has_doc_filter = bool(filter_params)
            if has_doc_filter:
                vec_raw_sql = f"""
                SELECT
                    c.id AS chunk_id,
                    (1.0 - (c.embedding <=> %s::vector))::double precision AS vec_score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE {where_sql}
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """
            else:
                vec_raw_sql = """
                SELECT
                    c.id AS chunk_id,
                    (1.0 - (c.embedding <=> %s::vector))::double precision AS vec_score
                FROM chunks c
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """

            final_select = (
                """
                deduped AS (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY document_id
                               ORDER BY score DESC, chunk_id ASC
                           ) AS doc_row
                    FROM ranked
                )
                SELECT chunk_id, document_id, source_id, title, categories, published_at, url,
                       chunk_index, content, snippet, score, fts_rank, fts_score,
                       vec_rank, vec_score
                FROM deduped
                WHERE doc_row = 1
                ORDER BY score DESC, chunk_id ASC
                LIMIT %s
                """
                if dedupe_docs
                else """
                SELECT chunk_id, document_id, source_id, title, categories, published_at, url,
                       chunk_index, content, snippet, score, fts_rank, fts_score,
                       vec_rank, vec_score
                FROM ranked
                ORDER BY score DESC, chunk_id ASC
                LIMIT %s
                """
            )
            query_sql = f"""
            WITH vec_raw AS (
                {vec_raw_sql}
            ),
            ranked AS (
                SELECT
                    c.id AS chunk_id,
                    d.id AS document_id,
                    d.source_id,
                    d.title,
                    d.categories,
                    d.published_at,
                    d.url,
                    c.chunk_index,
                    c.content,
                    NULL::text AS snippet,
                    v.vec_score AS score,
                    NULL::bigint AS fts_rank,
                    NULL::double precision AS fts_score,
                    ROW_NUMBER() OVER (ORDER BY v.vec_score DESC, c.id ASC) AS vec_rank,
                    v.vec_score
                FROM vec_raw v
                JOIN chunks c ON c.id = v.chunk_id
                JOIN documents d ON d.id = c.document_id
            ),
            {final_select if dedupe_docs else "_passthrough AS (SELECT 1) " + final_select}
            """
            params = [
                query_vector_literal,
                *filter_params,
                query_vector_literal,
                fetch_limit,
                top_k,
            ]
            return query_sql, params

        # Hybrid RRF mode
        fts_cte = _build_fts_cte(where_sql, fts_fallback=fts_fallback)
        has_doc_filter = bool(filter_params)
        if has_doc_filter:
            vec_raw_sql = f"""
            SELECT
                c.id AS chunk_id,
                (1.0 - (c.embedding <=> %s::vector))::double precision AS vec_score
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """
        else:
            vec_raw_sql = """
            SELECT
                c.id AS chunk_id,
                (1.0 - (c.embedding <=> %s::vector))::double precision AS vec_score
            FROM chunks c
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """

        final_cte = (
            """
            deduped AS (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY document_id
                           ORDER BY score DESC, chunk_id ASC
                       ) AS doc_row
                FROM enriched
            )
            SELECT chunk_id, document_id, source_id, title, categories, published_at, url,
                   chunk_index, content, snippet, score, fts_rank, fts_score, vec_rank, vec_score
            FROM deduped
            WHERE doc_row = 1
            ORDER BY score DESC, chunk_id ASC
            LIMIT %s
            """
            if dedupe_docs
            else """
            SELECT chunk_id, document_id, source_id, title, categories, published_at, url,
                   chunk_index, content, snippet, score, fts_rank, fts_score, vec_rank, vec_score
            FROM enriched
            ORDER BY score DESC, chunk_id ASC
            LIMIT %s
            """
        )

        query_sql = f"""
        WITH {fts_cte},
        vec_raw AS (
            {vec_raw_sql}
        ),
        vec_candidates AS (
            SELECT
                chunk_id,
                ROW_NUMBER() OVER (ORDER BY vec_score DESC, chunk_id ASC) AS vec_rank,
                vec_score
            FROM vec_raw
        ),
        fused AS (
            SELECT
                COALESCE(v.chunk_id, f.chunk_id) AS chunk_id,
                (
                    COALESCE(%s::double precision / (%s + v.vec_rank), 0.0) +
                    COALESCE(%s::double precision / (%s + f.fts_rank), 0.0)
                ) AS score,
                f.match_tier,
                f.fts_rank,
                f.fts_score,
                v.vec_rank,
                v.vec_score
            FROM vec_candidates v
            FULL OUTER JOIN fts_candidates f ON v.chunk_id = f.chunk_id
        ),
        enriched AS (
            SELECT
                c.id AS chunk_id,
                d.id AS document_id,
                d.source_id,
                d.title,
                d.categories,
                d.published_at,
                d.url,
                c.chunk_index,
                c.content,
                CASE
                    WHEN f.fts_rank IS NOT NULL THEN ts_headline(
                        'english',
                        c.content,
                        CASE
                            WHEN f.match_tier = 1 THEN q.strict_tsq
                            ELSE COALESCE(q.relaxed_tsq, q.strict_tsq)
                        END,
                        '{_HEADLINE_OPTS}'
                    )
                    ELSE NULL
                END AS snippet,
                f.score,
                f.fts_rank,
                f.fts_score,
                f.vec_rank,
                f.vec_score
            FROM fused f
            JOIN chunks c ON c.id = f.chunk_id
            JOIN documents d ON d.id = c.document_id
            CROSS JOIN q
        ),
        {final_cte if dedupe_docs else "_passthrough AS (SELECT 1) " + final_cte}
        """

        fts_params: list[Any] = (
            [
                query,
                query,
                *filter_params,
                pool_size,
                *filter_params,
                min_fts,
                pool_size,
                pool_size,
            ]
            if fts_fallback
            else [query, *filter_params, pool_size]
        )
        params = [
            *fts_params,
            query_vector_literal,
            *filter_params,
            query_vector_literal,
            pool_size,
            vec_weight,
            rrf_k,
            fts_weight,
            rrf_k,
            top_k,
        ]
        return query_sql, params

    def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int = 10,
        candidate_k: int = 50,
        rrf_k: int = 60,
        vec_weight: float = 1.0,
        fts_weight: float = 1.0,
        filters: SearchFilters | None = None,
        dedupe_docs: bool = False,
        fts_fallback: bool = True,
        fts_min_candidates: int | None = None,
        query_vector_literal: str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> SearchResponse:
        """Run a search query in fts, vector, or hybrid (RRF) mode."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        if mode not in ("fts", "vector", "hybrid"):
            raise ValueError(f"Unsupported search mode: {mode}")

        started = time.perf_counter()
        resolved_vec = (
            query_vector_literal
            if query_vector_literal is not None
            else (self._embed_query(cleaned_query) if mode in ("vector", "hybrid") else "")
        )
        query_sql, params = self.build_sql_and_params(
            cleaned_query,
            mode=mode,
            query_vector_literal=resolved_vec,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            vec_weight=vec_weight,
            fts_weight=fts_weight,
            filters=filters,
            dedupe_docs=dedupe_docs,
            fts_fallback=fts_fallback,
            fts_min_candidates=fts_min_candidates,
        )

        owns_conn = conn is None
        active_conn = conn or get_connection(self.database_url)
        try:
            with active_conn.transaction(), active_conn.cursor() as cur:
                if mode in ("vector", "hybrid"):
                    cur.execute(
                        sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(self.ef_search))
                    )
                cur.execute(query_sql, params)
                results = _rows_to_results(cur.fetchall())
        finally:
            if owns_conn:
                active_conn.close()

        latency_ms = (time.perf_counter() - started) * 1000.0
        return SearchResponse(
            query=cleaned_query,
            mode=mode,
            results=results,
            latency_ms=latency_ms,
            dedupe_docs=dedupe_docs,
        )

    def explain_query(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int = 10,
        candidate_k: int = 50,
        rrf_k: int = 60,
        vec_weight: float = 1.0,
        fts_weight: float = 1.0,
        filters: SearchFilters | None = None,
        dedupe_docs: bool = True,
        fts_fallback: bool = True,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any]:
        """Run EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) for a search query."""
        cleaned_query = query.strip()
        query_vector_literal = (
            self._embed_query(cleaned_query) if mode in ("vector", "hybrid") else ""
        )
        query_sql, params = self.build_sql_and_params(
            cleaned_query,
            mode=mode,
            query_vector_literal=query_vector_literal,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            vec_weight=vec_weight,
            fts_weight=fts_weight,
            filters=filters,
            dedupe_docs=dedupe_docs,
            fts_fallback=fts_fallback,
        )
        explain_sql = f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {query_sql}"

        owns_conn = conn is None
        active_conn = conn or get_connection(self.database_url)
        try:
            with active_conn.transaction(), active_conn.cursor() as cur:
                if mode in ("vector", "hybrid"):
                    cur.execute(
                        sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(self.ef_search))
                    )
                cur.execute(explain_sql, params)
                row = cur.fetchone()
                if row is None:
                    raise RuntimeError("EXPLAIN returned no output")
                plan_list = row[0]
                return dict(plan_list[0])
        finally:
            if owns_conn:
                active_conn.close()
