"""Integration tests verifying SQL migrations, Load UPSERT/COPY, deduplication, and run stats."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.db import apply_migrations, get_connection
from app.extract import ArxivExtractor
from app.pipeline import run_ingestion

TEST_PREFIX = "test.integration."


class DeterministicEmbedder:
    """Fast deterministic 384-dim embedder for PostgreSQL integration tests."""

    model_name = "test/deterministic-384"
    dimension = 384

    def __init__(self) -> None:
        self.calls: int = 0
        self.embedded_count: int = 0

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        self.calls += 1
        self.embedded_count += len(texts)
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(self.dimension)]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors


def _make_atom_xml(abstract_one: str, abstract_two: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/{TEST_PREFIX}0001v1</id>
    <updated>2026-01-10T10:00:00Z</updated>
    <published>2026-01-01T10:00:00Z</published>
    <title>Test Paper One on Vector Indexing</title>
    <summary>{abstract_one}</summary>
    <author><name>Alice Researcher</name></author>
    <link href="http://arxiv.org/abs/{TEST_PREFIX}0001v1" rel="alternate"/>
    <link title="pdf" href="http://arxiv.org/pdf/{TEST_PREFIX}0001v1" rel="related"/>
    <category term="cs.DB"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/{TEST_PREFIX}0002v1</id>
    <updated>2026-01-11T10:00:00Z</updated>
    <published>2026-01-02T10:00:00Z</published>
    <title>Test Paper Two on Full Text Search</title>
    <summary>{abstract_two}</summary>
    <author><name>Bob Engineer</name></author>
    <link href="http://arxiv.org/abs/{TEST_PREFIX}0002v1" rel="alternate"/>
    <category term="cs.IR"/>
  </entry>
</feed>
"""


def _cleanup_test_rows(database_url: str, run_ids: list[int]) -> None:
    with get_connection(database_url) as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute(
            "DELETE FROM documents WHERE source = 'arxiv' AND source_id LIKE %s",
            (f"{TEST_PREFIX}%",),
        )
        if run_ids:
            cur.execute("DELETE FROM ingestion_runs WHERE id = ANY(%s)", (run_ids,))


def test_end_to_end_load_dedup_and_hybrid_search(tmp_path: Path) -> None:
    settings = Settings.from_env()
    apply_migrations(settings.database_url, settings.sql_dir)
    # Re-running migrations must be a no-op.
    assert apply_migrations(settings.database_url, settings.sql_dir) == []

    run_ids: list[int] = []
    try:
        xml_v1 = _make_atom_xml(
            "PostgreSQL pgvector enables fast HNSW approximate nearest neighbor retrieval. " * 6,
            "BM25 and PostgreSQL tsvector full text search complement dense embeddings. " * 6,
        )

        def make_extractor(xml_payload: str) -> ArxivExtractor:
            client = httpx.Client(
                transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=xml_payload))
            )
            return ArxivExtractor(
                raw_data_dir=tmp_path / "raw",
                rate_limit_seconds=0.0,
                client=client,
            )

        # Run 1: Insert 2 new papers.
        embedder_1 = DeterministicEmbedder()
        stats_1 = run_ingestion(
            settings,
            query="cat:cs.DB",
            max_results=2,
            extractor=make_extractor(xml_v1),
            embedder=embedder_1,
            ensure_migrations=False,
        )
        run_ids.append(stats_1.run_id)
        assert stats_1.status == "succeeded"
        assert stats_1.docs_fetched == 2
        assert stats_1.docs_inserted == 2
        assert stats_1.docs_updated == 0
        assert stats_1.docs_skipped == 0
        assert stats_1.chunks_written >= 2
        assert embedder_1.calls == 1

        # Verify tsvector + vector(384) search work directly in PostgreSQL.
        with get_connection(settings.database_url) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.source_id, c.tsv @@ plainto_tsquery('english', 'pgvector HNSW')
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.source_id = %s
                LIMIT 1
                """,
                (f"{TEST_PREFIX}0001",),
            )
            row = cur.fetchone()
            assert row is not None
            assert row[1] is True

            query_vec = embedder_1.embed_texts(["pgvector HNSW retrieval"])[0]
            cur.execute(
                """
                SELECT d.source_id, (c.embedding <=> %s::vector) AS distance
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.source_id LIKE %s
                ORDER BY distance ASC
                LIMIT 1
                """,
                (query_vec, f"{TEST_PREFIX}%"),
            )
            nn_row = cur.fetchone()
            assert nn_row is not None
            assert 0.0 <= float(nn_row[1]) <= 2.0

        # Run 2: Identical papers -> skip-if-unchanged skips BOTH embedding and DB writes!
        embedder_2 = DeterministicEmbedder()
        stats_2 = run_ingestion(
            settings,
            query="cat:cs.DB",
            max_results=2,
            extractor=make_extractor(xml_v1),
            embedder=embedder_2,
            ensure_migrations=False,
        )
        run_ids.append(stats_2.run_id)
        assert stats_2.status == "succeeded"
        assert stats_2.docs_inserted == 0
        assert stats_2.docs_updated == 0
        assert stats_2.docs_skipped == 2
        assert stats_2.chunks_written == 0
        assert embedder_2.calls == 0

        # Run 3: Paper 1 changes -> updated + chunks replaced; Paper 2 still skipped.
        xml_v2 = _make_atom_xml(
            "Updated abstract introducing quantized HNSW indexes in PostgreSQL.",
            "BM25 and PostgreSQL tsvector full text search complement dense embeddings. " * 6,
        )
        embedder_3 = DeterministicEmbedder()
        stats_3 = run_ingestion(
            settings,
            query="cat:cs.DB",
            max_results=2,
            extractor=make_extractor(xml_v2),
            embedder=embedder_3,
            ensure_migrations=False,
        )
        run_ids.append(stats_3.run_id)
        assert stats_3.status == "succeeded"
        assert stats_3.docs_inserted == 0
        assert stats_3.docs_updated == 1
        assert stats_3.docs_skipped == 1
        assert stats_3.chunks_written == 1
        assert embedder_3.calls == 1

        # Verify ingestion_runs logged all 3 runs accurately.
        with get_connection(settings.database_url) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT status, docs_inserted, docs_updated, docs_skipped
                FROM ingestion_runs
                WHERE id = ANY(%s)
                ORDER BY id ASC
                """,
                (run_ids,),
            )
            rows = cur.fetchall()
            assert rows == [
                ("succeeded", 2, 0, 0),
                ("succeeded", 0, 0, 2),
                ("succeeded", 0, 1, 1),
            ]
    finally:
        _cleanup_test_rows(settings.database_url, run_ids)


def test_failed_ingestion_logs_error_in_ingestion_runs(tmp_path: Path) -> None:
    settings = Settings.from_env()
    apply_migrations(settings.database_url, settings.sql_dir)

    client = httpx.Client(
        transport=httpx.MockTransport(lambda _req: httpx.Response(500, text="Server Error"))
    )
    extractor = ArxivExtractor(
        raw_data_dir=tmp_path / "raw",
        rate_limit_seconds=0.0,
        max_retries=0,
        client=client,
    )

    with pytest.raises(httpx.HTTPStatusError):
        run_ingestion(
            settings,
            query="cat:cs.FAIL_TEST",
            max_results=1,
            extractor=extractor,
            embedder=DeterministicEmbedder(),
            ensure_migrations=False,
        )

    with get_connection(settings.database_url) as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, status, error_message
            FROM ingestion_runs
            WHERE query = 'cat:cs.FAIL_TEST'
            ORDER BY id DESC
            LIMIT 1
            """
        )
        row = cur.fetchone()
        assert row is not None
        assert row[1] == "failed"
        assert "HTTPStatusError" in (row[2] or "")
        cur.execute("DELETE FROM ingestion_runs WHERE id = %s", (row[0],))
