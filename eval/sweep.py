"""Hyperparameter sweep (rrf_k, weights, hnsw.ef_search) and EXPLAIN (ANALYZE, BUFFERS) profiler."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import Settings
from app.db import get_connection
from app.embed import Embedder, SentenceTransformerEmbedder
from app.eval_metrics import evaluate_mode, extract_plan_summary, load_eval_queries
from app.search import HybridSearcher, SearchMode


class _CachingEmbedder:
    """Caches query embeddings across grid points so RRF tuning sweeps stay fast."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self.model_name = inner.model_name
        self.dimension = inner.dimension
        self._cache: dict[str, list[float]] = {}

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            vecs = self._inner.embed_texts(missing, batch_size=batch_size)
            for text, vec in zip(missing, vecs, strict=True):
                self._cache[text] = vec
        return [self._cache[t] for t in texts]


def _category_breakdown(
    report_dict: dict[str, Any],
    cat_by_qid: dict[str, str],
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for detail in report_dict["details"]:
        grouped[cat_by_qid.get(detail["query_id"], "other")].append(detail["metrics"])

    summary: dict[str, dict[str, float]] = {}
    for cat in sorted(grouped):
        rows = grouped[cat]
        n = len(rows)
        summary[cat] = {
            "count": float(n),
            "recall@5": round(sum(r["recall@5"] for r in rows) / n, 4),
            "mrr@5": round(sum(r["mrr@5"] for r in rows) / n, 4),
            "ndcg@5": round(sum(r["ndcg@5"] for r in rows) / n, 4),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RRF/ef_search hyperparameter sweeps and EXPLAIN (ANALYZE, BUFFERS)."
    )
    parser.add_argument("--queries", type=Path, default=Path("eval/queries.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--candidate-k", type=int, default=50)
    args = parser.parse_args()

    settings = Settings.from_env()
    queries = load_eval_queries(args.queries)
    cat_by_qid = {q.query_id: (q.category or "other") for q in queries}

    raw_embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        dimension=settings.embedding_dim,
    )
    # Warm up model once so latency measurements exclude cold load overhead.
    raw_embedder.embed_texts(["warmup query"], batch_size=1)
    cached_embedder = _CachingEmbedder(raw_embedder)

    # 1. Sweep hnsw.ef_search (uncached real end-to-end latency for vector & hybrid).
    ef_values = [16, 40, 64, 128, 200]
    ef_results: list[dict[str, Any]] = []
    for ef in ef_values:
        searcher = HybridSearcher.from_settings(settings, embedder=raw_embedder, ef_search=ef)
        for mode in ("vector", "hybrid"):
            mode_typed: SearchMode = mode
            rep = evaluate_mode(
                searcher,
                queries,
                mode=mode_typed,
                ks=(5, 10),
                candidate_k=args.candidate_k,
                rrf_k=60,
                vec_weight=1.0,
                fts_weight=1.0,
            )
            ef_results.append(
                {
                    "mode": mode,
                    "ef_search": ef,
                    "metrics": {k: round(v, 4) for k, v in rep.metrics.items()},
                    "p50_ms": round(rep.latency_p50_ms, 2),
                    "p95_ms": round(rep.latency_p95_ms, 2),
                }
            )

    # Pick the lowest ef_search achieving maximum hybrid nDCG@5 (then vector Recall@5).
    hybrid_ef_rows = [r for r in ef_results if r["mode"] == "hybrid"]
    vec_by_ef = {r["ef_search"]: r for r in ef_results if r["mode"] == "vector"}
    best_ef = max(
        hybrid_ef_rows,
        key=lambda r: (
            r["metrics"]["ndcg@5"],
            vec_by_ef[r["ef_search"]]["metrics"]["recall@5"],
            -r["ef_search"],
        ),
    )["ef_search"]

    # 2. Grid sweep over rrf_k x (vec_weight, fts_weight) at best_ef using cached embeddings.
    rrf_ks = [10, 20, 40, 60, 100]
    weight_pairs = [(1.0, 1.0), (1.5, 1.0), (1.0, 1.5), (2.0, 1.0), (1.0, 2.0)]
    rrf_results: list[dict[str, Any]] = []
    grid_searcher = HybridSearcher.from_settings(
        settings,
        embedder=cached_embedder,
        ef_search=best_ef,
    )

    for rrf_k in rrf_ks:
        for vec_w, fts_w in weight_pairs:
            rep = evaluate_mode(
                grid_searcher,
                queries,
                mode="hybrid",
                ks=(5, 10),
                candidate_k=args.candidate_k,
                rrf_k=rrf_k,
                vec_weight=vec_w,
                fts_weight=fts_w,
            )
            rrf_results.append(
                {
                    "rrf_k": rrf_k,
                    "vec_weight": vec_w,
                    "fts_weight": fts_w,
                    "metrics": {k: round(v, 4) for k, v in rep.metrics.items()},
                    "db_p50_ms": round(rep.latency_p50_ms, 2),
                    "db_p95_ms": round(rep.latency_p95_ms, 2),
                }
            )

    rrf_results.sort(
        key=lambda r: (
            r["metrics"]["ndcg@5"],
            r["metrics"]["mrr@5"],
            r["metrics"]["recall@5"],
            r["metrics"]["recall@10"],
        ),
        reverse=True,
    )
    best_rrf = rrf_results[0]

    # 3. Re-evaluate best (ef_search, RRF) configuration with uncached real end-to-end latency.
    best_searcher = HybridSearcher.from_settings(settings, embedder=raw_embedder, ef_search=best_ef)
    tuned_reports: dict[str, dict[str, Any]] = {}
    category_tables: dict[str, dict[str, dict[str, float]]] = {}
    for mode in ("fts", "vector", "hybrid"):
        mode_typed = mode
        rep = evaluate_mode(
            best_searcher,
            queries,
            mode=mode_typed,
            ks=(5, 10),
            candidate_k=args.candidate_k,
            rrf_k=best_rrf["rrf_k"],
            vec_weight=best_rrf["vec_weight"],
            fts_weight=best_rrf["fts_weight"],
        )
        rep_dict = rep.to_dict()
        tuned_reports[mode] = rep_dict
        category_tables[mode] = _category_breakdown(rep_dict, cat_by_qid)

    # 4. EXPLAIN (ANALYZE, BUFFERS) profiling on representative queries.
    probe_queries = [
        ("acronym", "REWEAVE"),
        ("semantic", "preventing cyberattacks with real-time neural activation monitoring"),
        (
            "multi_doc",
            "vector database indexing HNSW dynamic hybrid dense sparse and multi-vector retrieval",
        ),
    ]
    explain_rows: list[dict[str, Any]] = []
    with get_connection(settings.database_url) as conn:
        for label, probe_query in probe_queries:
            for mode in ("fts", "vector", "hybrid"):
                mode_typed = mode
                plan_json = best_searcher.explain_query(
                    probe_query,
                    mode=mode_typed,
                    top_k=10,
                    candidate_k=args.candidate_k,
                    rrf_k=best_rrf["rrf_k"],
                    vec_weight=best_rrf["vec_weight"],
                    fts_weight=best_rrf["fts_weight"],
                    dedupe_docs=True,
                    conn=conn,
                )
                summary = extract_plan_summary(plan_json)
                explain_rows.append(
                    {
                        "probe": label,
                        "query": probe_query,
                        "mode": mode,
                        **summary,
                    }
                )

    # Render Markdown summary
    md_lines = [
        "# Hyperparameter Sweep & EXPLAIN (ANALYZE, BUFFERS) Report",
        "",
        f"- **Generated:** {datetime.now(UTC).isoformat()}",
        f"- **Queries:** {len(queries)} (`{args.queries}`)",
        f"- **Best tuned config:** `ef_search={best_ef}`, `rrf_k={best_rrf['rrf_k']}`, "
        f"`vec_weight={best_rrf['vec_weight']}`, `fts_weight={best_rrf['fts_weight']}`",
        "",
        "## 1. `hnsw.ef_search` Sweep (Uncached End-to-End Latency)",
        "",
        "| Mode | `ef_search` | Recall@5 | MRR@5 | nDCG@5 | Recall@10 | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ef_results:
        m = row["metrics"]
        md_lines.append(
            f"| `{row['mode']}` | {row['ef_search']} | {m['recall@5']:.4f} | "
            f"{m['mrr@5']:.4f} | {m['ndcg@5']:.4f} | {m['recall@10']:.4f} | "
            f"{row['p50_ms']:.1f} | {row['p95_ms']:.1f} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Top 10 RRF Configurations (`rrf_k` x `vec_weight` / `fts_weight`)",
            "",
            "| `rrf_k` | `vec_w` | `fts_w` | Recall@5 | MRR@5 | nDCG@5 | Recall@10 | nDCG@10 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rrf_results[:10]:
        m = row["metrics"]
        md_lines.append(
            f"| {row['rrf_k']} | {row['vec_weight']:.1f} | {row['fts_weight']:.1f} | "
            f"{m['recall@5']:.4f} | {m['mrr@5']:.4f} | {m['ndcg@5']:.4f} | "
            f"{m['recall@10']:.4f} | {m['ndcg@10']:.4f} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Tuned End-to-End Benchmark (Uncached Latency)",
            "",
            "| Mode | Recall@5 | MRR@5 | nDCG@5 | Recall@10 | MRR@10 | nDCG@10 "
            "| p50 (ms) | p95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mode in ("fts", "vector", "hybrid"):
        r = tuned_reports[mode]
        m = r["metrics"]
        lat = r["latency_ms"]
        md_lines.append(
            f"| `{mode}` | {m['recall@5']:.4f} | {m['mrr@5']:.4f} | {m['ndcg@5']:.4f} | "
            f"{m['recall@10']:.4f} | {m['mrr@10']:.4f} | {m['ndcg@10']:.4f} | "
            f"{lat['p50']:.1f} | {lat['p95']:.1f} |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Per-Category Breakdown (Tuned, `@5`)",
            "",
            "| Category | n | `fts` R@5 / nDCG@5 | `vector` R@5 / nDCG@5 | `hybrid` R@5 / nDCG@5 |",
            "| --- | ---: | --- | --- | --- |",
        ]
    )
    for cat in sorted(category_tables["hybrid"]):
        n = int(category_tables["hybrid"][cat]["count"])
        f_c = category_tables["fts"][cat]
        v_c = category_tables["vector"][cat]
        h_c = category_tables["hybrid"][cat]
        md_lines.append(
            f"| `{cat}` | {n} | {f_c['recall@5']:.4f} / {f_c['ndcg@5']:.4f} | "
            f"{v_c['recall@5']:.4f} / {v_c['ndcg@5']:.4f} | "
            f"{h_c['recall@5']:.4f} / {h_c['ndcg@5']:.4f} |"
        )

    md_lines.extend(
        [
            "",
            "## 5. `EXPLAIN (ANALYZE, BUFFERS)` Index Usage & DB Execution Time",
            "",
            "| Probe | Mode | Plan (ms) | Exec (ms) | Shared Hit | Shared Read "
            "| Indexes Used | Seq Scans |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in explain_rows:
        idxs = ", ".join(row["indexes_used"]) or "—"
        seqs = ", ".join(row["seq_scans"]) or "—"
        md_lines.append(
            f"| `{row['probe']}` | `{row['mode']}` | {row['planning_time_ms']:.2f} | "
            f"{row['execution_time_ms']:.2f} | {row['shared_hit_blocks']} | "
            f"{row['shared_read_blocks']} | {idxs} | {seqs} |"
        )

    md_text = "\n".join(md_lines) + "\n"
    print(md_text)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sweep_latest.md").write_text(md_text, encoding="utf-8")
    (args.output_dir / "sweep_latest.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "best_ef_search": best_ef,
                "best_rrf": best_rrf,
                "ef_search_sweep": ef_results,
                "rrf_grid": rrf_results,
                "tuned_reports": tuned_reports,
                "category_breakdown": category_tables,
                "explain": explain_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
