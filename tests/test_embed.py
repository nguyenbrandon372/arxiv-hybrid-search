"""Unit tests for batched embedding generation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from app.embed import SentenceTransformerEmbedder, embed_documents
from app.models import RawPaper
from app.transform import transform_paper


class _StubSentenceTransformer:
    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.batch_sizes: list[int] = []

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        self.batch_sizes.append(len(sentences))
        rows = np.full((len(sentences), self.dim), 0.1, dtype=np.float32)
        return rows


def test_sentence_transformer_embedder_batches_requests() -> None:
    embedder = SentenceTransformerEmbedder(dimension=384)
    stub = _StubSentenceTransformer(dim=384)
    embedder._model = stub

    texts = [f"text {i}" for i in range(7)]
    vectors = embedder.embed_texts(texts, batch_size=3)

    assert len(vectors) == 7
    assert all(len(v) == 384 for v in vectors)
    assert stub.batch_sizes == [3, 3, 1]


def test_embed_documents_populates_all_chunks() -> None:
    embedder = SentenceTransformerEmbedder(dimension=384)
    embedder._model = _StubSentenceTransformer(dim=384)

    paper = RawPaper(
        source_id="2401.99999",
        title="Batched Embeddings",
        abstract=" ".join(f"Token {i} in abstract." for i in range(40)),
        authors=["Test Author"],
        categories=["cs.AI"],
    )
    doc = transform_paper(paper, chunk_size=120, chunk_overlap=30)
    count = embed_documents([doc], embedder, batch_size=2)

    assert count == len(doc.chunks)
    assert all(chunk.embedding is not None and len(chunk.embedding) == 384 for chunk in doc.chunks)


def test_embedder_rejects_wrong_dimension() -> None:
    embedder = SentenceTransformerEmbedder(dimension=384)
    embedder._model = _StubSentenceTransformer(dim=128)

    with pytest.raises(ValueError, match="Expected 384-dim"):
        embedder.embed_texts(["hello"], batch_size=2)
