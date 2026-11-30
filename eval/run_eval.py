"""Benchmark runner comparing FTS, pgvector, and RRF hybrid retrieval modes."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from app.config import Settings
from app.db import get_connection
from app.eval_metrics import (
    ModeEvalReport,
    evaluate_mode,
    format_markdown_report,
    load_eval_queries,
)
from app.search import HybridSearcher, SearchMode


def _get_corpus_counts(database_url: str) -> tuple[int, int]:
    with get_connection(database_url) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM documents")
        docs = int(cur.fetchone()[0])  # type: ignore[index]
        cur.execute("SELECT count(*) FROM chunks")
        chunks = int(cur.fetchone()[0])  # type: ignore[index]
        return docs, chunks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate FTS, vector, and hybrid retrieval on a benchmark query set."
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("eval/queries.jsonl"),
        help="Path to JSONL evaluation queries (default: eval/queries.jsonl).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("fts", "vector", "hybrid"),
        default=["fts", "vector", "hybrid"],
        help="Retrieval modes to evaluate.",
    )
    parser.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=[5, 10],
        help="Cutoff values K for Recall@K, MRR@K, nDCG@K, Hit@K (default: 5 10).",
    )
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--vec-weight", type=float, default=1.0)
    parser.add_argument("--fts-weight", type=float, default=1.0)
    parser.add_argument("--ef-search", type=int, default=64)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval/results"),
        help="Directory to save latest.json and latest.md reports.",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    queries = load_eval_queries(args.queries)
    corpus_docs, corpus_chunks = _get_corpus_counts(settings.database_url)
    searcher = HybridSearcher.from_settings(settings, ef_search=args.ef_search)

    # Warm up embedding model once so cold startup doesn't skew per-query latency p50/p95.
    if any(m in ("vector", "hybrid") for m in args.modes):
        searcher._get_embedder().embed_texts(["warmup query"], batch_size=1)

    reports: list[ModeEvalReport] = []
    for raw_mode in args.modes:
        mode: SearchMode = raw_mode
        report = evaluate_mode(
            searcher,
            queries,
            mode=mode,
            ks=args.ks,
            candidate_k=args.candidate_k,
            rrf_k=args.rrf_k,
            vec_weight=args.vec_weight,
            fts_weight=args.fts_weight,
        )
        reports.append(report)

    markdown = format_markdown_report(
        reports,
        ks=args.ks,
        corpus_docs=corpus_docs,
        corpus_chunks=corpus_chunks,
        embedding_model=settings.embedding_model,
    )
    print(markdown)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "queries_path": str(args.queries),
        "corpus": {"documents": corpus_docs, "chunks": corpus_chunks},
        "config": {
            "ks": args.ks,
            "candidate_k": args.candidate_k,
            "rrf_k": args.rrf_k,
            "vec_weight": args.vec_weight,
            "fts_weight": args.fts_weight,
            "ef_search": args.ef_search,
            "embedding_model": settings.embedding_model,
        },
        "reports": [r.to_dict() for r in reports],
    }
    (args.output_dir / "latest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (args.output_dir / "latest.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
