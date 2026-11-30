"""CLI entry point for the arXiv CS -> PostgreSQL/pgvector ETL pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from app.config import Settings
from app.pipeline import run_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract arXiv CS papers, chunk & embed with MiniLM, and load into pgvector."
    )
    parser.add_argument(
        "--query",
        default="cat:cs.AI OR cat:cs.CL OR cat:cs.LG",
        help="arXiv API search_query (default: 'cat:cs.AI OR cat:cs.CL OR cat:cs.LG').",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=25,
        help="Maximum number of papers to fetch (default: 25).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Starting offset for arXiv API pagination (default: 0).",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=50,
        help="Number of entries requested per arXiv API page (default: 50).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Replay papers from an existing data/raw/<snapshot> directory instead of live API.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable saving raw XML/JSONL cache under data/raw/.",
    )
    parser.add_argument(
        "--skip-migrations",
        action="store_true",
        help="Skip automatic SQL migration check before ingestion.",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    stats = run_ingestion(
        settings,
        query=args.query,
        max_results=args.max_results,
        start=args.start,
        page_size=args.page_size,
        cache_dir=args.cache_dir,
        save_cache=not args.no_cache,
        ensure_migrations=not args.skip_migrations,
    )
    print(json.dumps(asdict(stats), indent=2))


if __name__ == "__main__":
    main()
