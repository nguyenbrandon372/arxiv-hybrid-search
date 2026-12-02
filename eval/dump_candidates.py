"""Dump top-20 hybrid search candidates for all benchmark queries once for offline rerank eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import Settings
from app.eval_metrics import load_eval_queries
from app.search import HybridSearcher


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cache top-20 hybrid search candidates for offline reranker evaluation."
    )
    parser.add_argument("--queries", type=Path, default=Path("eval/queries.jsonl"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/results/candidates_top20.json"),
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--ef-search", type=int, default=64)
    parser.add_argument("--rrf-k", type=int, default=20)
    parser.add_argument("--vec-weight", type=float, default=1.0)
    parser.add_argument("--fts-weight", type=float, default=1.5)
    args = parser.parse_args()

    settings = Settings.from_env()
    queries = load_eval_queries(args.queries)
    searcher = HybridSearcher.from_settings(settings, ef_search=args.ef_search)

    # Verify that top-10 of a k=20 hybrid call matches a standalone k=10 hybrid call.
    for sample_q in queries[:5]:
        r10 = searcher.search(
            sample_q.query,
            mode="hybrid",
            top_k=10,
            candidate_k=args.candidate_k,
            rrf_k=args.rrf_k,
            vec_weight=args.vec_weight,
            fts_weight=args.fts_weight,
            dedupe_docs=True,
        )
        r20 = searcher.search(
            sample_q.query,
            mode="hybrid",
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            rrf_k=args.rrf_k,
            vec_weight=args.vec_weight,
            fts_weight=args.fts_weight,
            dedupe_docs=True,
        )
        ids10 = [h.source_id for h in r10.results]
        ids20_prefix = [h.source_id for h in r20.results[:10]]
        if ids10 != ids20_prefix:
            raise RuntimeError(
                f"Pool mismatch on {sample_q.query_id}: top-10 != top-20[:10] "
                f"({ids10} vs {ids20_prefix})"
            )
    print("Verified: top-10 standalone matches top-20[:10] identically on 5/5 probe queries.")

    dumped = []
    for item in queries:
        resp = searcher.search(
            item.query,
            mode="hybrid",
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            rrf_k=args.rrf_k,
            vec_weight=args.vec_weight,
            fts_weight=args.fts_weight,
            dedupe_docs=True,
        )
        dumped.append(
            {
                "id": item.query_id,
                "type": item.category or "other",
                "query": item.query,
                "qrels": item.relevant,
                "candidates": [
                    {
                        "doc_id": h.source_id,
                        "title": h.title,
                        "text": h.content,
                        "score": h.score,
                        "vec_rank": h.vec_rank,
                        "fts_rank": h.fts_rank,
                    }
                    for h in resp.results
                ],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dumped, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Dumped {len(dumped)} queries (top-{args.top_k}) to {args.output}")


if __name__ == "__main__":
    main()
