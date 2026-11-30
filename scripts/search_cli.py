"""CLI for running lexical (FTS), semantic (pgvector), and RRF hybrid search."""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from app.config import Settings
from app.search import HybridSearcher, SearchFilters


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search ingested arXiv chunks via FTS, pgvector, or RRF hybrid search."
    )
    parser.add_argument("query", help="Natural-language or keyword search query.")
    parser.add_argument(
        "--mode",
        choices=("hybrid", "vector", "fts"),
        default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return.")
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=50,
        help="Candidate pool size per retriever before RRF / doc deduplication.",
    )
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF smoothing constant k.")
    parser.add_argument("--vec-weight", type=float, default=1.0, help="Vector RRF weight.")
    parser.add_argument("--fts-weight", type=float, default=1.0, help="FTS RRF weight.")
    parser.add_argument("--ef-search", type=int, default=64, help="pgvector HNSW ef_search.")
    parser.add_argument(
        "--category",
        action="append",
        dest="categories",
        default=None,
        help="Filter by arXiv category (repeatable, e.g. --category cs.IR --category cs.AI).",
    )
    parser.add_argument(
        "--published-after",
        default=None,
        help="Filter papers published on/after ISO timestamp or date (e.g. 2025-01-01).",
    )
    parser.add_argument(
        "--published-before",
        default=None,
        help="Filter papers published on/before ISO timestamp or date.",
    )
    parser.add_argument(
        "--dedupe-docs",
        action="store_true",
        help="Return at most one best-scoring chunk per paper.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args()

    settings = Settings.from_env()
    searcher = HybridSearcher.from_settings(settings, ef_search=args.ef_search)
    filters = SearchFilters(
        categories=tuple(args.categories) if args.categories else None,
        published_after=_parse_iso_dt(args.published_after),
        published_before=_parse_iso_dt(args.published_before),
    )

    response = searcher.search(
        args.query,
        mode=args.mode,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
        vec_weight=args.vec_weight,
        fts_weight=args.fts_weight,
        filters=filters,
        dedupe_docs=args.dedupe_docs,
    )

    if args.as_json:
        print(json.dumps(response.to_dict(), indent=2, ensure_ascii=False))
        return

    print(
        f"[{response.mode.upper()}] {len(response.results)} results in "
        f"{response.latency_ms:.1f} ms for: {response.query!r}\n"
    )
    if not response.results:
        print("No matching results.")
        return

    for idx, hit in enumerate(response.results, start=1):
        rank_bits: list[str] = []
        if hit.vec_rank is not None:
            rank_bits.append(f"vec=#{hit.vec_rank}({hit.vec_score:.3f})")
        if hit.fts_rank is not None:
            rank_bits.append(f"fts=#{hit.fts_rank}({hit.fts_score:.3f})")
        rank_info = f" [{', '.join(rank_bits)}]" if rank_bits else ""
        cats = ", ".join(hit.categories)
        print(f"{idx}. [{hit.source_id}] {hit.title}")
        print(f"   score={hit.score:.5f}{rank_info} | chunk={hit.chunk_index} | cats={cats}")
        print(f"   {hit.snippet}")
        if hit.url:
            print(f"   {hit.url}")
        print()


if __name__ == "__main__":
    main()
