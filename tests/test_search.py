"""Unit and PostgreSQL integration tests for FTS, vector, and RRF hybrid search."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

import pytest

from app.config import Settings
from app.db import apply_migrations, get_connection
from app.embed import embed_documents
from app.load import load_documents
from app.models import RawPaper
from app.search import HybridSearcher, SearchFilters, compute_rrf_score
from app.transform import transform_paper

SEARCH_TEST_PREFIX = "test.search."


class KeywordBasisEmbedder:
    """Deterministic 384-dim embedder placing orthogonal signals on known basis axes."""

    model_name = "test/keyword-basis-384"
    dimension = 384

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * self.dimension
            if any(w in lower for w in ("neural", "dense", "semantic", "embedding", "pgvector")):
                vec[0] = 1.0
            if any(w in lower for w in ("bm25", "lexical", "tsvector", "sparse")):
                vec[1] = 1.0
            if any(w in lower for w in ("graph", "gnn", "pagerank")):
                vec[2] = 1.0
            if not any(vec[:3]):
                vec[3] = 1.0
            norm = sum(x * x for x in vec) ** 0.5
            vectors.append([x / norm for x in vec])
        return vectors


def test_compute_rrf_score_matches_formula() -> None:
    assert compute_rrf_score(1, 1, k=60) == pytest.approx(2.0 / 61.0)
    assert compute_rrf_score(1, None, k=60, vec_weight=1.5) == pytest.approx(1.5 / 61.0)
    assert compute_rrf_score(None, 2, k=60, fts_weight=0.5) == pytest.approx(0.5 / 62.0)


def test_search_validates_inputs() -> None:
    searcher = HybridSearcher("postgresql://unused", embedder=KeywordBasisEmbedder())
    with pytest.raises(ValueError, match="must not be empty"):
        searcher.search("   ")
    with pytest.raises(ValueError, match="top_k must be positive"):
        searcher.search("test", top_k=0)
    with pytest.raises(ValueError, match="Unsupported search mode"):
        searcher.search("test", mode="invalid")  # type: ignore[arg-type]


def test_fts_vector_hybrid_filters_and_dedupe_integration() -> None:
    settings = Settings.from_env()
    apply_migrations(settings.database_url, settings.sql_dir)
    embedder = KeywordBasisEmbedder()

    papers = [
        RawPaper(
            source_id=f"{SEARCH_TEST_PREFIX}both",
            title="Hybrid Dense Semantic and Lexical Retrieval",
            abstract=(
                "We combine pgvector dense semantic embeddings with PostgreSQL tsvector "
                "lexical retrieval for robust hybrid search across computer science papers."
            ),
            authors=["Alice"],
            categories=["cs.IR", "cs.DB"],
            published_at=datetime(2025, 6, 1, tzinfo=UTC),
            url="http://arxiv.org/abs/test.search.both",
        ),
        RawPaper(
            source_id=f"{SEARCH_TEST_PREFIX}lex_only",
            title="Exact Term Matching in Inverted Indexes",
            abstract=(
                "QuasipolynomialBM25Tokenizer improves exact keyword lookup in inverted indexes "
                "using sparse lexical scoring."
            ),
            authors=["Bob"],
            categories=["cs.IR"],
            published_at=datetime(2024, 3, 1, tzinfo=UTC),
            url="http://arxiv.org/abs/test.search.lex_only",
        ),
        RawPaper(
            source_id=f"{SEARCH_TEST_PREFIX}multi_chunk",
            title="Graph Topology and PageRank",
            abstract=" ".join(
                f"Graph message passing layer {i} accelerates PageRank propagation."
                for i in range(30)
            ),
            authors=["Carol"],
            categories=["cs.LG"],
            published_at=datetime(2026, 2, 1, tzinfo=UTC),
            url="http://arxiv.org/abs/test.search.multi_chunk",
        ),
    ]

    docs = [transform_paper(p, chunk_size=260, chunk_overlap=50) for p in papers]
    assert len(docs[2].chunks) >= 2
    embed_documents(docs, embedder, batch_size=8)

    with get_connection(settings.database_url) as conn:
        try:
            load_documents(conn, docs, batch_size=10, embedding_dim=384)
            searcher = HybridSearcher(settings.database_url, embedder=embedder)
            base_filter = SearchFilters(source="arxiv", source_id_prefix=SEARCH_TEST_PREFIX)

            # 1. FTS finds exact unique lexical token.
            fts_resp = searcher.search(
                "QuasipolynomialBM25Tokenizer",
                mode="fts",
                top_k=5,
                filters=base_filter,
                conn=conn,
            )
            assert len(fts_resp.results) == 1
            assert fts_resp.results[0].source_id == f"{SEARCH_TEST_PREFIX}lex_only"
            assert "<<" in fts_resp.results[0].snippet

            # 2. Vector mode finds graph paper via axis[2] even with a synonym query.
            vec_resp = searcher.search(
                "gnn",
                mode="vector",
                top_k=5,
                filters=base_filter,
                dedupe_docs=True,
                conn=conn,
            )
            assert vec_resp.results[0].source_id == f"{SEARCH_TEST_PREFIX}multi_chunk"
            assert vec_resp.results[0].vec_score == pytest.approx(1.0, abs=1e-4)

            # 3. Hybrid RRF ranks the document matching BOTH vector + FTS first.
            hybrid_resp = searcher.search(
                "pgvector semantic lexical",
                mode="hybrid",
                top_k=5,
                rrf_k=60,
                filters=base_filter,
                dedupe_docs=True,
                conn=conn,
            )
            assert hybrid_resp.results[0].source_id == f"{SEARCH_TEST_PREFIX}both"
            assert hybrid_resp.results[0].vec_rank is not None
            assert hybrid_resp.results[0].fts_rank is not None
            expected = compute_rrf_score(
                hybrid_resp.results[0].vec_rank,
                hybrid_resp.results[0].fts_rank,
                k=60,
            )
            assert hybrid_resp.results[0].score == pytest.approx(expected, rel=1e-5)

            # 4. Category + date filter restricts to cs.LG after 2025-12-01.
            filtered_resp = searcher.search(
                "graph pagerank",
                mode="hybrid",
                top_k=10,
                filters=SearchFilters(
                    source="arxiv",
                    source_id_prefix=SEARCH_TEST_PREFIX,
                    categories=("cs.LG",),
                    published_after=datetime(2025, 12, 1, tzinfo=UTC),
                ),
                dedupe_docs=False,
                conn=conn,
            )
            assert len(filtered_resp.results) >= 2
            assert all(
                r.source_id == f"{SEARCH_TEST_PREFIX}multi_chunk" for r in filtered_resp.results
            )

            # 5. Document-level deduplication collapses multi-chunk paper to 1 result.
            deduped_resp = searcher.search(
                "graph pagerank",
                mode="hybrid",
                top_k=10,
                filters=SearchFilters(
                    source="arxiv",
                    source_id_prefix=SEARCH_TEST_PREFIX,
                    categories=("cs.LG",),
                ),
                dedupe_docs=True,
                conn=conn,
            )
            assert len(deduped_resp.results) == 1
            assert deduped_resp.results[0].source_id == f"{SEARCH_TEST_PREFIX}multi_chunk"
        finally:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM documents WHERE source = 'arxiv' AND source_id LIKE %s",
                    (f"{SEARCH_TEST_PREFIX}%",),
                )


def test_fts_title_weight_and_relaxed_or_fallback() -> None:
    settings = Settings.from_env()
    apply_migrations(settings.database_url, settings.sql_dir)
    embedder = KeywordBasisEmbedder()
    prefix = f"{SEARCH_TEST_PREFIX}fts."

    papers = [
        RawPaper(
            source_id=f"{prefix}title_hit",
            title="ZephyrIndex: Adaptive Quantized Vector Storage",
            abstract="This work studies adaptive storage layouts for large embeddings.",
            authors=["Alice"],
            categories=["cs.DB"],
            published_at=datetime(2026, 1, 1, tzinfo=UTC),
        ),
        RawPaper(
            source_id=f"{prefix}body_hit",
            title="Survey of Relational Query Optimizers",
            abstract=(
                "Traditional optimizers contrast with systems like ZephyrIndex when handling "
                "high-dimensional vector columns in relational storage."
            ),
            authors=["Bob"],
            categories=["cs.DB"],
            published_at=datetime(2026, 1, 2, tzinfo=UTC),
        ),
    ]
    docs = [transform_paper(p, chunk_size=500, chunk_overlap=50) for p in papers]
    embed_documents(docs, embedder, batch_size=4)

    with get_connection(settings.database_url) as conn:
        try:
            load_documents(conn, docs, batch_size=10, embedding_dim=384)
            searcher = HybridSearcher(settings.database_url, embedder=embedder)
            flt = SearchFilters(source="arxiv", source_id_prefix=prefix)

            # 1. Title weight ('A') must outrank body-only match ('B') on exact term.
            title_resp = searcher.search("ZephyrIndex", mode="fts", top_k=5, filters=flt, conn=conn)
            assert [r.source_id for r in title_resp.results] == [
                f"{prefix}title_hit",
                f"{prefix}body_hit",
            ]
            assert title_resp.results[0].score > title_resp.results[1].score

            # 2. Strict AND fails when one term is absent, while relaxed OR fallback rescues it.
            strict_only = searcher.search(
                "ZephyrIndex nonexistentterm",
                mode="fts",
                top_k=5,
                filters=flt,
                fts_fallback=False,
                conn=conn,
            )
            assert strict_only.results == []

            relaxed = searcher.search(
                "ZephyrIndex nonexistentterm",
                mode="fts",
                top_k=5,
                filters=flt,
                fts_fallback=True,
                conn=conn,
            )
            assert len(relaxed.results) == 2
            assert relaxed.results[0].source_id == f"{prefix}title_hit"
        finally:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM documents WHERE source = 'arxiv' AND source_id LIKE %s",
                    (f"{prefix}%",),
                )
