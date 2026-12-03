"""Unit, endpoint, and optional Ollama integration tests for grounded RAG."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.db import apply_migrations, get_connection
from app.embed import embed_documents
from app.llm import FakeLLM, OllamaLLM, is_ollama_reachable
from app.load import load_documents
from app.models import RawPaper
from app.rag import (
    SYSTEM_PROMPT,
    FakeNLI,
    RagSource,
    answer_schema,
    build_user_prompt,
    check_citations,
    select_evidence_window,
)
from app.transform import transform_paper

RAG_TEST_PREFIX = "test.rag."


class _FixedEmbedder:
    model_name = "test/rag-fixed-384"
    dimension = 384

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            if "lattice" in text.lower():
                vec[0] = 1.0
            else:
                vec[1] = 1.0
            vectors.append(vec)
        return vectors


def test_answer_schema_restricts_citation_ids() -> None:
    schema = answer_schema(3)
    enum = schema["properties"]["sentences"]["items"]["properties"]["citations"]["items"]["enum"]
    assert enum == ["S1", "S2", "S3"]
    with pytest.raises(ValueError):
        answer_schema(0)


def test_build_user_prompt_formats_numbered_sources() -> None:
    sources = [
        RagSource(id="S1", title="Paper One", arxiv_id="2611.00001", content="Chunk body one."),
        RagSource(id="S2", title="Paper Two", arxiv_id="2611.00002", content="Chunk body two."),
    ]
    prompt = build_user_prompt("What does Paper One do?", sources)
    assert "[S1] Paper One (arXiv:2611.00001)\nChunk body one." in prompt
    assert "[S2] Paper Two (arXiv:2611.00002)\nChunk body two." in prompt
    assert "Query: What does Paper One do?" in prompt


def test_check_citations_classifies_all_four_statuses() -> None:
    sources = {
        "S1": "LatticeDB uses compressed HNSW graphs to cut memory by 40%.",
        "S2": "Experiments run on 10M vectors with 98% recall@10.",
    }
    answer = {
        "abstained": False,
        "sentences": [
            {"text": "LatticeDB reduces memory usage by 40%.", "citations": ["S1"]},
            {"text": "It achieves 98% recall on 10M vectors.", "citations": ["S1", "S2"]},
            {"text": "LatticeDB supports SQL joins across GPUs.", "citations": ["S1"]},
            {"text": "This claim has no citation at all.", "citations": []},
            {"text": "This claim cites a nonexistent source.", "citations": ["S9"]},
        ],
    }

    def _fake_score(premise: str, hypothesis: str) -> float:
        if "40%" in premise and "40%" in hypothesis:
            return 0.92
        if "98%" in premise and "98%" in hypothesis:
            return 0.87
        return 0.11

    nli = FakeNLI(_fake_score)
    checked = check_citations(answer, sources, nli, thr=0.5)

    assert [c.status for c in checked] == [
        "supported",
        "supported",
        "unsupported",
        "uncited",
        "invalid",
    ]
    assert checked[0].entail_p == pytest.approx(0.92)
    # Multi-citation sentence takes max entailment across S1 (0.11) and S2 (0.87).
    assert checked[1].entail_p == pytest.approx(0.87)
    assert checked[2].entail_p == pytest.approx(0.11)
    assert checked[3].entail_p is None
    assert checked[4].entail_p is None


def test_window_selection_and_joined_multicite_scoring() -> None:
    long_chunk = (
        "Background sentence about unrelated history. "
        "Another introductory remark on database hardware. "
        "VecDBLens identifies true performance drivers across indexing and execution. "
        "Concluding note on open-source release."
    )
    win = select_evidence_window(
        long_chunk,
        "VecDBLens identifies performance drivers across indexing and execution.",
    )
    assert "VecDBLens identifies true performance drivers" in win
    assert len(win) < len(long_chunk)

    # Multi-citation sentence requires combining facts from S1 and S2 together.
    sources = {
        "S1": "REWEAVE rewires bottom-layer HNSW edges online.",
        "S2": "The abc index accelerates exact learned sparse retrieval on CPUs.",
    }
    answer = {
        "abstained": False,
        "sentences": [
            {
                "text": (
                    "REWEAVE rewires HNSW edges while abc accelerates learned sparse retrieval."
                ),
                "citations": ["S1", "S2"],
            }
        ],
    }
    nli = FakeNLI(lambda p, _h: 0.91 if ("REWEAVE" in p and "abc index" in p) else 0.05)
    checked = check_citations(answer, sources, nli, thr=0.25)
    assert checked[0].status == "supported"
    assert checked[0].entail_p == pytest.approx(0.91)


def test_ollama_llm_warns_when_prompt_approaches_num_ctx(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["keep_alive"] == "30m"
        assert body["options"]["num_ctx"] == 4096
        assert body["options"]["temperature"] == 0
        assert body["options"]["seed"] == 42
        return httpx.Response(
            200,
            json={
                "message": {"content": json.dumps({"abstained": True, "sentences": []})},
                "prompt_eval_count": 3900,
                "eval_count": 12,
                "total_duration": 250_000_000,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        llm = OllamaLLM(num_ctx=4096, client=client)
        with caplog.at_level(logging.WARNING, logger="app.llm"):
            res = llm.generate(SYSTEM_PROMPT, "prompt", answer_schema(2))
        assert res["data"] == {"abstained": True, "sentences": []}
        assert res["prompt_tokens"] == 3900
        assert res["output_tokens"] == 12
        assert res["gen_ms"] == pytest.approx(250.0)
        assert any("close to or exceeds num_ctx" in rec.message for rec in caplog.records)
    finally:
        client.close()


def test_answer_endpoint_response_shape_strict_and_abstention() -> None:
    settings = Settings.from_env()
    apply_migrations(settings.database_url, settings.sql_dir)
    embedder = _FixedEmbedder()

    paper = RawPaper(
        source_id=f"{RAG_TEST_PREFIX}0001",
        title="LatticeDB: Compressed Graph Indexing for pgvector",
        abstract=(
            "LatticeDB introduces quantized HNSW edges that reduce memory footprint by 40% "
            "while maintaining 98% recall@10."
        ),
        authors=["Alan Turing"],
        categories=["cs.DB", "cs.IR"],
        published_at=datetime(2026, 7, 1, tzinfo=UTC),
        url="https://arxiv.org/abs/test.rag.0001",
    )
    doc = transform_paper(paper, chunk_size=500, chunk_overlap=50)
    embed_documents([doc], embedder, batch_size=2)

    mixed_llm = FakeLLM(
        {
            "abstained": False,
            "sentences": [
                {
                    "text": "LatticeDB cuts memory footprint by 40% via quantized HNSW edges.",
                    "citations": ["S1"],
                },
                {
                    "text": "LatticeDB also compiles queries to custom FPGA bitstreams.",
                    "citations": ["S1"],
                },
            ],
        }
    )
    mixed_nli = FakeNLI(lambda _p, h: 0.94 if "40%" in h else 0.08)

    with get_connection(settings.database_url) as conn:
        try:
            load_documents(conn, [doc], batch_size=10, embedding_dim=384)

            # 1. Non-strict mode returns both supported and unsupported sentences with statuses.
            client = TestClient(
                create_app(
                    settings,
                    embedder=embedder,
                    llm=mixed_llm,
                    nli=mixed_nli,
                    nli_threshold=0.5,
                )
            )
            res = client.post(
                "/answer",
                json={
                    "query": "How does LatticeDB save memory?",
                    "k": 6,
                    "strict": False,
                    "source_id_prefix": RAG_TEST_PREFIX,
                },
            )
            assert res.status_code == 200
            body = res.json()
            assert body["abstained"] is False
            assert len(body["sentences"]) == 2
            assert [s["status"] for s in body["sentences"]] == ["supported", "unsupported"]
            assert body["sentences"][0]["entail_p"] == pytest.approx(0.94)
            assert body["sentences"][1]["entail_p"] == pytest.approx(0.08)
            assert body["sources"][0]["id"] == "S1"
            assert body["sources"][0]["arxiv_id"] == f"{RAG_TEST_PREFIX}0001"
            assert set(body["timings"].keys()) == {"retrieve_ms", "gen_ms", "check_ms"}

            # 2. strict=True drops the unsupported sentence and retains only the supported one.
            strict_res = client.post(
                "/answer",
                json={
                    "query": "How does LatticeDB save memory?",
                    "k": 6,
                    "strict": True,
                    "source_id_prefix": RAG_TEST_PREFIX,
                },
            )
            assert strict_res.status_code == 200
            strict_body = strict_res.json()
            assert strict_body["abstained"] is False
            assert len(strict_body["sentences"]) == 1
            assert strict_body["sentences"][0]["status"] == "supported"
            assert "FPGA" not in strict_body["answer"]

            # 3. strict=True abstains completely if every sentence is unsupported.
            all_bad_client = TestClient(
                create_app(
                    settings,
                    embedder=embedder,
                    llm=mixed_llm,
                    nli=FakeNLI(0.05),
                    nli_threshold=0.5,
                )
            )
            drop_all_res = all_bad_client.post(
                "/answer",
                json={
                    "query": "How does LatticeDB save memory?",
                    "k": 6,
                    "strict": True,
                    "source_id_prefix": RAG_TEST_PREFIX,
                },
            )
            assert drop_all_res.status_code == 200
            drop_all_body = drop_all_res.json()
            assert drop_all_body["abstained"] is True
            assert drop_all_body["answer"] == ""
            assert drop_all_body["sentences"] == []

            # 4. Model-initiated abstention passes straight through without calling NLI.
            abstain_nli = FakeNLI(0.99)
            abstain_client = TestClient(
                create_app(
                    settings,
                    embedder=embedder,
                    llm=FakeLLM({"abstained": True, "sentences": []}),
                    nli=abstain_nli,
                )
            )
            abstain_res = abstain_client.post(
                "/answer",
                json={
                    "query": "What is the recipe for sourdough bread?",
                    "k": 6,
                    "strict": False,
                    "source_id_prefix": RAG_TEST_PREFIX,
                },
            )
            assert abstain_res.status_code == 200
            abstain_body = abstain_res.json()
            assert abstain_body["abstained"] is True
            assert abstain_body["answer"] == ""
            assert abstain_body["sentences"] == []
            assert abstain_nli.calls == []
        finally:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM documents WHERE source = 'arxiv' AND source_id LIKE %s",
                    (f"{RAG_TEST_PREFIX}%",),
                )


def test_ollama_live_structured_generation_optional() -> None:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    if not is_ollama_reachable(host):
        pytest.skip(f"Ollama server not reachable at {host}")

    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
    tags = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=5.0).json()
    available = {m.get("name", "") for m in tags.get("models", [])}
    if model not in available:
        pytest.skip(f"Ollama model '{model}' not pulled on {host}")

    llm = OllamaLLM(model=model, host=host, num_ctx=4096)
    sources = [
        RagSource(
            id="S1",
            title="Test Paper",
            arxiv_id="2611.99999",
            content="AlphaIndex accelerates cosine search by 3x using quantized routing tables.",
        )
    ]
    res = llm.generate(
        SYSTEM_PROMPT,
        build_user_prompt("How much speedup does AlphaIndex report?", sources),
        answer_schema(1),
    )
    data = res["data"]
    assert isinstance(data["abstained"], bool)
    assert isinstance(data["sentences"], list)
    if not data["abstained"]:
        assert any("S1" in s["citations"] for s in data["sentences"])


def test_unanswerable_and_calibration_datasets_and_sweep() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    unans_path = root / "eval" / "unanswerable.jsonl"
    calib_path = root / "eval" / "nli_calibration.jsonl"

    unans = [
        json.loads(line)
        for line in unans_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(unans) == 20
    assert sum(1 for u in unans if u["category"] == "near_miss") == 10
    assert sum(1 for u in unans if u["category"] == "off_topic") == 10
    assert all(u["answerable"] is False for u in unans)

    calib = [
        json.loads(line)
        for line in calib_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(calib) == 32
    assert sum(1 for c in calib if c["label"] == 1) == 16
    assert sum(1 for c in calib if c["label"] == 0) == 16

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "calibrate_nli", root / "eval" / "calibrate_nli.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Separable synthetic probabilities: positives >= 0.72, negatives <= 0.35.
    labels = [1, 1, 1, 0, 0, 0]
    probs = [0.95, 0.81, 0.72, 0.35, 0.12, 0.04]
    sweep = mod.sweep_thresholds(labels, probs)
    rec = sweep["recommended"]
    assert rec["f1"] == pytest.approx(1.0)
    assert rec["precision"] == pytest.approx(1.0)
    assert rec["recall"] == pytest.approx(1.0)
    assert 0.40 <= rec["threshold"] <= 0.70
