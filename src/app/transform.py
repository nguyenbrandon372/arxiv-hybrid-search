"""Transform stage: text cleaning, overlapping chunking, and SHA-256 deduplication."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.models import ChunkRecord, RawPaper, TransformedDocument

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_LINEBREAK_RE = re.compile(r"(?<=\w)-\s*\n\s*(?=\w)")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_INLINE_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")


def clean_text(text: str) -> str:
    """Normalize unicode, join hyphenated line wraps, and collapse noisy whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _HYPHEN_LINEBREAK_RE.sub("", normalized)

    lines = [_INLINE_WHITESPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    # arXiv titles and abstracts commonly wrap single lines at ~70 chars; preserve blank-line
    # paragraph breaks while joining single line wraps into fluent sentences.
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))

    cleaned = "\n\n".join(paragraphs)
    return _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()


def sha256_hex(text: str) -> str:
    """Compute a deterministic lowercase SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """Find a clean chunk end position near max_end preferring sentence/word boundaries."""
    if max_end >= len(text):
        return len(text)

    window = text[start:max_end]
    min_pos = len(window) // 2

    # 1. Prefer paragraph or sentence boundary in the second half of the window.
    for sep in ("\n\n", ". ", "! ", "? ", "; "):
        idx = window.rfind(sep, min_pos)
        if idx != -1:
            return start + idx + len(sep.rstrip())

    # 2. Fall back to whitespace boundary so words aren't split mid-token.
    ws_idx = window.rfind(" ", min_pos)
    if ws_idx != -1:
        return start + ws_idx

    # 3. Hard split if a single unbroken token spans the window.
    return max_end


def chunk_text(
    text: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[ChunkRecord]:
    """Split text into overlapping chunks with exact character offsets and SHA-256 hashes."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[ChunkRecord] = []
    text_len = len(cleaned)
    start = 0
    chunk_index = 0

    while start < text_len:
        # Advance past leading whitespace so char_start points to chunk content.
        while start < text_len and cleaned[start].isspace():
            start += 1
        if start >= text_len:
            break

        max_end = min(start + chunk_size, text_len)
        end = _find_split_end(cleaned, start, max_end)

        # Trim trailing whitespace for clean content and accurate char_end.
        while end > start and cleaned[end - 1].isspace():
            end -= 1
        if end <= start:
            end = min(start + chunk_size, text_len)

        chunk_content = cleaned[start:end]
        chunks.append(
            ChunkRecord(
                chunk_index=chunk_index,
                content=chunk_content,
                content_hash=sha256_hex(chunk_content),
                char_start=start,
                char_end=end,
                token_count=len(chunk_content.split()),
            )
        )
        chunk_index += 1

        if end >= text_len:
            break

        # Move forward with overlap, snapping to a word boundary when possible.
        next_start = max(end - chunk_overlap, start + 1)
        if next_start > start and next_start < text_len and not cleaned[next_start - 1].isspace():
            ws_after = cleaned.find(" ", next_start, end)
            if ws_after != -1:
                next_start = ws_after + 1
        start = next_start

    return chunks


def transform_paper(
    paper: RawPaper,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> TransformedDocument:
    """Clean, hash, and chunk a RawPaper into a TransformedDocument."""
    cleaned_title = clean_text(paper.title)
    cleaned_abstract = clean_text(paper.abstract)
    canonical_content = (
        f"{cleaned_title}\n\n{cleaned_abstract}".strip() if cleaned_abstract else cleaned_title
    )
    content_hash = sha256_hex(canonical_content)
    chunks = chunk_text(
        canonical_content,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return TransformedDocument(
        paper=paper,
        cleaned_title=cleaned_title,
        cleaned_abstract=cleaned_abstract,
        content=canonical_content,
        content_hash=content_hash,
        chunks=chunks,
    )


@dataclass(slots=True)
class DeduplicationResult:
    """Partitioned documents after comparing SHA-256 content hashes against existing DB state."""

    to_insert: list[TransformedDocument]
    to_update: list[TransformedDocument]
    skipped: list[TransformedDocument]

    @property
    def changed(self) -> list[TransformedDocument]:
        """Documents requiring embedding and persistence."""
        return [*self.to_insert, *self.to_update]


def deduplicate_documents(
    documents: Sequence[TransformedDocument],
    existing_hashes: Mapping[str, str],
) -> DeduplicationResult:
    """Deduplicate within the current batch and skip documents unchanged in PostgreSQL."""
    # Deduplicate intra-batch by source_id while preserving order (latest wins).
    unique_by_id: dict[str, TransformedDocument] = {}
    for doc in documents:
        unique_by_id[doc.paper.source_id] = doc

    to_insert: list[TransformedDocument] = []
    to_update: list[TransformedDocument] = []
    skipped: list[TransformedDocument] = []

    for source_id, doc in unique_by_id.items():
        previous_hash = existing_hashes.get(source_id)
        if previous_hash is None:
            to_insert.append(doc)
        elif previous_hash == doc.content_hash:
            skipped.append(doc)
        else:
            to_update.append(doc)

    return DeduplicationResult(
        to_insert=to_insert,
        to_update=to_update,
        skipped=skipped,
    )
