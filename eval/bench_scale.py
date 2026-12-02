"""CLI entrypoint for the synthetic 50k-vector pgvector HNSW scale benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.bench_scale import run_benchmark
from app.config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run synthetic 50k-vector pgvector HNSW ef_search scale benchmark."
    )
    parser.add_argument("--num-vectors", type=int, default=50_000)
    parser.add_argument("--num-queries", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--ef-values",
        nargs="+",
        type=int,
        default=[16, 32, 64, 128, 200, 256],
    )
    parser.add_argument(
        "--distribution",
        choices=("clustered", "uniform"),
        default="clustered",
    )
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-table", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("eval/results"))
    args = parser.parse_args()

    settings = Settings.from_env()
    run_benchmark(
        settings,
        num_vectors=args.num_vectors,
        num_queries=args.num_queries,
        top_k=args.top_k,
        ef_values=args.ef_values,
        distribution=args.distribution,
        hnsw_m=args.hnsw_m,
        ef_construction=args.ef_construction,
        seed=args.seed,
        keep_table=args.keep_table,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
