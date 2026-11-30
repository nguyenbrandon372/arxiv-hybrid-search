"""Embed stage: batched embedding generation using sentence-transformers/all-MiniLM-L6-v2."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from app.models import ChunkRecord, TransformedDocument

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384


class Embedder(Protocol):
    """Protocol for batched text embedding providers."""

    model_name: str
    dimension: int

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        """Return one embedding vector per input text."""
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading SentenceTransformers embedder for batched vector generation."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        dimension: int = DEFAULT_EMBEDDING_DIM,
        device: str | None = None,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        """Encode texts in batches and return normalized float vectors."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not texts:
            return []

        model = self._get_model()
        text_list = list(texts)
        vectors: list[list[float]] = []

        for start in range(0, len(text_list), batch_size):
            batch = text_list[start : start + batch_size]
            encoded = model.encode(
                batch,
                batch_size=len(batch),
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for row in encoded:
                vec = [float(x) for x in row.tolist()]
                if len(vec) != self.dimension:
                    raise ValueError(
                        f"Expected {self.dimension}-dim embedding from {self.model_name}, "
                        f"got {len(vec)}"
                    )
                vectors.append(vec)

        return vectors


def embed_documents(
    documents: Sequence[TransformedDocument],
    embedder: Embedder,
    *,
    batch_size: int = 32,
) -> int:
    """Populate chunk embeddings across documents in a single batched pass."""
    chunks: list[ChunkRecord] = [chunk for doc in documents for chunk in doc.chunks]
    if not chunks:
        return 0

    vectors = embedder.embed_texts([chunk.content for chunk in chunks], batch_size=batch_size)
    if len(vectors) != len(chunks):
        raise ValueError(f"Embedder returned {len(vectors)} vectors for {len(chunks)} chunks")

    for chunk, vector in zip(chunks, vectors, strict=True):
        if len(vector) != embedder.dimension:
            raise ValueError(f"Expected {embedder.dimension}-dim vector, got {len(vector)}")
        chunk.embedding = vector

    return len(chunks)
