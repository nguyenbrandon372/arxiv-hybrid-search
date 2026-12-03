"""Idempotent demo seeder: loads data/demo_seed/papers.jsonl only when documents table is empty."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

from app.config import Settings
from app.db import apply_migrations, get_connection
from app.embed import SentenceTransformerEmbedder, embed_documents
from app.load import load_documents
from app.models import RawPaper
from app.transform import transform_paper

DEFAULT_SEED_PATH = Path("data/demo_seed/papers.jsonl")


def seed_demo_if_empty(seed_path: Path = DEFAULT_SEED_PATH) -> int:
    """Apply migrations and seed the 25 showcase papers if the database is empty."""
    settings = Settings.from_env()
    apply_migrations(settings.database_url, settings.sql_dir)

    with get_connection(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM documents")
            existing = int(cur.fetchone()[0])  # type: ignore[index]
        if existing > 0:
            print(f"Database already has {existing} document(s); skipping demo seed.", flush=True)
            return 0

        if not seed_path.exists():
            print(f"Seed file not found at {seed_path}; skipping demo seed.", flush=True)
            return 0

        papers: list[RawPaper] = []
        for line in seed_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            papers.append(
                RawPaper(
                    source_id=str(row["source_id"]),
                    title=str(row["title"]),
                    abstract=str(row["abstract"]),
                    authors=list(row.get("authors") or []),
                    categories=list(row.get("categories") or []),
                    published_at=(
                        datetime.fromisoformat(row["published_at"])
                        if row.get("published_at")
                        else None
                    ),
                    updated_at=(
                        datetime.fromisoformat(row["updated_at"]) if row.get("updated_at") else None
                    ),
                    url=row.get("url"),
                    pdf_url=row.get("pdf_url"),
                )
            )

        docs = [
            transform_paper(
                p,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            for p in papers
        ]
        embedder = SentenceTransformerEmbedder(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dim,
        )
        embed_documents(docs, embedder, batch_size=settings.embedding_batch_size)
        load_documents(
            conn,
            docs,
            batch_size=settings.db_batch_size,
            embedding_dim=settings.embedding_dim,
        )
        print(f"Seeded {len(docs)} showcase arXiv papers from {seed_path}.", flush=True)
        return len(docs)


if __name__ == "__main__":
    seed_demo_if_empty()
    sys.exit(0)
