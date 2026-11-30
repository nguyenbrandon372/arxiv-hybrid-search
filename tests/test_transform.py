"""Unit tests for the Transform stage (cleaning, overlapping chunking, SHA-256 dedup)."""

from __future__ import annotations

from app.models import RawPaper
from app.transform import (
    chunk_text,
    clean_text,
    deduplicate_documents,
    sha256_hex,
    transform_paper,
)


def test_clean_text_normalizes_whitespace_and_hyphenation() -> None:
    raw = "  Intro-\nduction\x00 to\t\tVector   Search.\nNext line.\n\n\nSecond   paragraph.  "
    cleaned = clean_text(raw)
    assert cleaned == "Introduction to Vector Search. Next line.\n\nSecond paragraph."


def test_chunk_text_creates_overlapping_chunks_with_valid_offsets() -> None:
    sentences = [f"Sentence number {i} discusses retrieval systems." for i in range(20)]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=50)

    assert len(chunks) > 2
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert text[chunk.char_start : chunk.char_end] == chunk.content
        assert chunk.content_hash == sha256_hex(chunk.content)
        assert chunk.token_count == len(chunk.content.split())

    # Adjacent chunks must overlap in character offsets.
    for prev, curr in zip(chunks, chunks[1:], strict=False):
        assert curr.char_start < prev.char_end
        assert curr.char_start > prev.char_start


def test_deduplicate_documents_classifies_insert_update_skip() -> None:
    p1 = RawPaper("2401.00001", "Title A", "Abstract A", ["Alice"], ["cs.AI"])
    p2 = RawPaper("2401.00002", "Title B", "Abstract B updated", ["Bob"], ["cs.CL"])
    p3 = RawPaper("2401.00003", "Title C", "Abstract C", ["Carol"], ["cs.LG"])

    docs = [transform_paper(p) for p in (p1, p2, p3)]
    existing_hashes = {
        "2401.00001": docs[0].content_hash,  # unchanged -> skip
        "2401.00002": "0" * 64,  # changed -> update
    }

    deduped = deduplicate_documents(docs, existing_hashes)
    assert [d.paper.source_id for d in deduped.skipped] == ["2401.00001"]
    assert [d.paper.source_id for d in deduped.to_update] == ["2401.00002"]
    assert [d.paper.source_id for d in deduped.to_insert] == ["2401.00003"]
    assert len(deduped.changed) == 2
