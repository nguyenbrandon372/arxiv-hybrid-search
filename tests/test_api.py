"""Integration tests for the FastAPI HTTP service."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.db import apply_migrations, get_connection
from app.embed import embed_documents
from app.load import load_documents
from app.models import RawPaper
from app.transform import transform_paper

API_TEST_PREFIX = "test.api."


class _FixedEmbedder:
    model_name = "test/api-fixed-384"
    dimension = 384

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            if "quantum" in text.lower():
                vec[0] = 1.0
            else:
                vec[1] = 1.0
            vectors.append(vec)
        return vectors


def test_api_health_search_document_and_runs() -> None:
    settings = Settings.from_env()
    apply_migrations(settings.database_url, settings.sql_dir)
    embedder = _FixedEmbedder()
    client = TestClient(create_app(settings, embedder=embedder))

    paper = RawPaper(
        source_id=f"{API_TEST_PREFIX}0001",
        title="QuantumVec: Fast Hybrid Vector Retrieval",
        abstract="QuantumVec accelerates hybrid retrieval with pgvector and weighted tsvector.",
        authors=["Ada Lovelace"],
        categories=["cs.DB", "cs.IR"],
        published_at=datetime(2026, 5, 1, tzinfo=UTC),
        url="https://arxiv.org/abs/test.api.0001",
    )
    doc = transform_paper(paper, chunk_size=500, chunk_overlap=50)
    embed_documents([doc], embedder, batch_size=2)

    with get_connection(settings.database_url) as conn:
        try:
            load_documents(conn, [doc], batch_size=10, embedding_dim=384)

            # 1. Health endpoint
            health_res = client.get("/health")
            assert health_res.status_code == 200
            health_body = health_res.json()
            assert health_body["status"] == "ok"
            assert health_body["pgvector_enabled"] is True
            assert health_body["documents_count"] >= 1
            assert health_body["chunks_count"] >= 1

            # 2. Hybrid search endpoint
            search_res = client.post(
                "/search",
                json={
                    "query": "QuantumVec",
                    "mode": "hybrid",
                    "top_k": 5,
                    "source_id_prefix": API_TEST_PREFIX,
                    "categories": ["cs.DB"],
                },
            )
            assert search_res.status_code == 200
            search_body = search_res.json()
            assert search_body["mode"] == "hybrid"
            assert search_body["result_count"] == 1
            assert search_body["results"][0]["source_id"] == f"{API_TEST_PREFIX}0001"
            assert search_body["results"][0]["fts_rank"] == 1

            # 3. Blank query rejected with 422
            bad_res = client.post("/search", json={"query": "   "})
            assert bad_res.status_code == 422

            # 4. Document detail endpoint (200 and 404)
            doc_res = client.get(f"/documents/{API_TEST_PREFIX}0001")
            assert doc_res.status_code == 200
            doc_body = doc_res.json()
            assert doc_body["title"] == "QuantumVec: Fast Hybrid Vector Retrieval"
            assert len(doc_body["chunks"]) == 1

            missing_res = client.get("/documents/nonexistent.99999")
            assert missing_res.status_code == 404

            # 5. Ingestion runs endpoint
            runs_res = client.get("/ingestion-runs", params={"limit": 5})
            assert runs_res.status_code == 200
            assert isinstance(runs_res.json(), list)
        finally:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM documents WHERE source = 'arxiv' AND source_id LIKE %s",
                    (f"{API_TEST_PREFIX}%",),
                )
