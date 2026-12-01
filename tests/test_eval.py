"""Unit tests for IR evaluation metrics, dataset loading, and evaluation runner."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from app.eval_metrics import (
    EvalQuery,
    evaluate_mode,
    extract_plan_summary,
    format_markdown_report,
    hit_rate_at_k,
    load_eval_queries,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from app.search import SearchFilters, SearchMode, SearchResponse, SearchResult


def test_binary_ir_metrics_exact_values() -> None:
    retrieved = ["d1", "d2", "d3", "d4", "d5"]
    relevant = {"d2": 1, "d4": 1}

    assert hit_rate_at_k(retrieved, relevant, k=1) == 0.0
    assert hit_rate_at_k(retrieved, relevant, k=2) == 1.0
    assert recall_at_k(retrieved, relevant, k=2) == 0.5
    assert recall_at_k(retrieved, relevant, k=5) == 1.0
    assert mrr_at_k(retrieved, relevant, k=5) == pytest.approx(0.5)

    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(5))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert ndcg_at_k(retrieved, relevant, k=5) == pytest.approx(expected_dcg / expected_idcg)


def test_graded_ndcg_and_duplicate_deduplication() -> None:
    # Duplicate d2 should not be double-counted.
    retrieved = ["d2", "d2", "d1"]
    relevant = {"d1": 2, "d2": 1}

    assert recall_at_k(retrieved, relevant, k=2) == 1.0
    actual_dcg = ((2**1 - 1) / math.log2(2)) + ((2**2 - 1) / math.log2(3))
    ideal_dcg = ((2**2 - 1) / math.log2(2)) + ((2**1 - 1) / math.log2(3))
    assert ndcg_at_k(retrieved, relevant, k=2) == pytest.approx(actual_dcg / ideal_dcg)


def test_percentile_interpolation() -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 0.0) == pytest.approx(10.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 100.0) == pytest.approx(40.0)


def test_load_eval_queries_supports_list_and_dict(tmp_path: Path) -> None:
    jsonl = tmp_path / "queries.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps({"query_id": "q1", "query": "hybrid search", "relevant": ["a", "b"]}),
                json.dumps(
                    {"query_id": "q2", "query": "vector index", "relevant": {"c": 2, "d": 1}}
                ),
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_eval_queries(jsonl)
    assert len(loaded) == 2
    assert loaded[0] == EvalQuery(query_id="q1", query="hybrid search", relevant={"a": 1, "b": 1})
    assert loaded[1] == EvalQuery(query_id="q2", query="vector index", relevant={"c": 2, "d": 1})


class _StubSearcher:
    def __init__(self, ranking_by_query: dict[str, list[str]]) -> None:
        self.ranking_by_query = ranking_by_query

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
    ) -> SearchResponse:
        ids = self.ranking_by_query.get(query, [])[:top_k]
        results = [
            SearchResult(
                chunk_id=i,
                document_id=i,
                source_id=doc_id,
                title=doc_id,
                categories=["cs.IR"],
                published_at=None,
                url=None,
                chunk_index=0,
                content=doc_id,
                snippet=doc_id,
                score=1.0 / (i + 1),
            )
            for i, doc_id in enumerate(ids, start=1)
        ]
        return SearchResponse(
            query=query,
            mode=mode,
            results=results,
            latency_ms=12.5,
            dedupe_docs=dedupe_docs,
        )


def test_evaluate_mode_and_markdown_report() -> None:
    queries = [
        EvalQuery("q1", "query one", {"p1": 1}),
        EvalQuery("q2", "query two", {"p2": 1}),
    ]
    searcher = _StubSearcher({"query one": ["p1", "p3"], "query two": ["p4", "p2"]})
    report = evaluate_mode(searcher, queries, mode="hybrid", ks=(1, 5))

    assert report.metrics["recall@1"] == pytest.approx(0.5)
    assert report.metrics["recall@5"] == pytest.approx(1.0)
    assert report.metrics["mrr@5"] == pytest.approx(0.75)
    assert report.latency_p50_ms == pytest.approx(12.5)

    md = format_markdown_report(
        [report],
        ks=(1, 5),
        corpus_docs=30,
        corpus_chunks=100,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )
    assert "| `hybrid` |" in md
    assert "Recall@5" in md


def test_extract_plan_summary_parses_indexes_and_buffers() -> None:
    sample_explain = {
        "Planning Time": 1.25,
        "Execution Time": 4.75,
        "Plan": {
            "Node Type": "Limit",
            "Shared Hit Blocks": 42,
            "Shared Read Blocks": 2,
            "Plans": [
                {
                    "Node Type": "Index Scan",
                    "Index Name": "idx_chunks_embedding_hnsw",
                    "Relation Name": "chunks",
                },
                {
                    "Node Type": "Bitmap Index Scan",
                    "Index Name": "idx_chunks_search_tsv",
                    "Relation Name": "chunks",
                },
            ],
        },
    }
    summary = extract_plan_summary(sample_explain)
    assert summary["planning_time_ms"] == 1.25
    assert summary["execution_time_ms"] == 4.75
    assert summary["shared_hit_blocks"] == 42
    assert summary["shared_read_blocks"] == 2
    assert "Index Scan(idx_chunks_embedding_hnsw)" in summary["indexes_used"]
    assert "Bitmap Index Scan(idx_chunks_search_tsv)" in summary["indexes_used"]
    assert summary["seq_scans"] == []
