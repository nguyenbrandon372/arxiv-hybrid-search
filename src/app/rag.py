"""Grounded RAG prompt builder, NLI citation verifier, and answer orchestration."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from app.llm import LLM
from app.search import HybridSearcher, SearchFilters, SearchResult

CitationStatus = Literal["supported", "unsupported", "uncited", "invalid"]

SYSTEM_PROMPT = (
    "You synthesize answers about arXiv papers using ONLY the numbered sources provided. "
    "The user query may be a question or a research topic. "
    "If one or more sources discuss the query, write 2 to 4 concise, factual sentences "
    "(one sentence per element in the sentences array) summarizing what those sources state, "
    "and list the supporting source ID(s) in each sentence's citations array. "
    "Keep each sentence faithful to a single source's claims and NEVER write [S1] or (S1) "
    "markers inside the text field. Set abstained=true with an empty sentences list ONLY when "
    "none of the sources discuss the asked system, method, or topic. Never use outside knowledge."
)

_INLINE_CITE_RE = re.compile(
    r"(?:,\s*(?:as\s+(?:described|stated|noted|reported)\s+in\s+)?)?"
    r"(?:\[\s*S\d+(?:\s*,\s*S\d+)*\s*\]|\(\s*S\d+(?:\s*,\s*S\d+)*\s*\))",
    flags=re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")

DEFAULT_NLI_THRESHOLD = 0.30


@dataclass(frozen=True)
class RagSource:
    """Retrieved source chunk exposed in a grounded RAG response."""

    id: str
    title: str
    arxiv_id: str
    content: str
    chunk_index: int = 0
    url: str | None = None


@dataclass(frozen=True)
class CheckedSentence:
    """Single generated sentence annotated with citation verification outcome."""

    text: str
    citations: list[str]
    status: CitationStatus
    entail_p: float | None


@dataclass(frozen=True)
class RagTimings:
    """Stage-level latency breakdown in milliseconds."""

    retrieve_ms: float
    gen_ms: float
    check_ms: float


@dataclass(frozen=True)
class RagResponse:
    """Complete verified RAG answer payload."""

    query: str
    abstained: bool
    answer: str
    sentences: list[CheckedSentence]
    sources: list[RagSource]
    timings: RagTimings
    prompt_tokens: int | None = None
    output_tokens: int | None = None


def answer_schema(k: int) -> dict[str, Any]:
    """Build a per-request JSON schema restricting citations to S1..Sk."""
    if k < 1:
        raise ValueError("k must be >= 1 to build answer_schema.")
    # Order ``sentences`` before ``abstained`` so constrained decoding commits to
    # evidence before deciding whether to abstain (avoids premature abstention).
    return {
        "type": "object",
        "required": ["sentences", "abstained"],
        "properties": {
            "sentences": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["text", "citations"],
                    "properties": {
                        "text": {"type": "string"},
                        "citations": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": [f"S{i}" for i in range(1, k + 1)],
                            },
                        },
                    },
                },
            },
            "abstained": {"type": "boolean"},
        },
    }


def build_rag_sources(results: Sequence[SearchResult]) -> list[RagSource]:
    """Convert retrieved search hits into numbered RagSource objects S1..Sk."""
    return [
        RagSource(
            id=f"S{idx}",
            title=hit.title,
            arxiv_id=hit.source_id,
            content=hit.content,
            chunk_index=hit.chunk_index,
            url=hit.url,
        )
        for idx, hit in enumerate(results, start=1)
    ]


def build_user_prompt(query: str, sources: Sequence[RagSource]) -> str:
    """Format numbered arXiv source chunks and the user query for grounded QA."""
    blocks = [f"[{src.id}] {src.title} (arXiv:{src.arxiv_id})\n{src.content}" for src in sources]
    joined = "\n\n".join(blocks)
    return f"Sources:\n\n{joined}\n\nQuery: {query.strip()}"


class NLIChecker(Protocol):
    """Protocol for premise-hypothesis entailment probability scoring."""

    def entail(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return entailment probabilities in [0, 1] for each (premise, hypothesis) pair."""
        ...


class DebertaNLI:
    """Cross-encoder NLI entailment scorer with dynamic entailment label resolution."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        *,
        max_length: int = 512,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device
        self._model: Any = None
        self._entail_idx: int | None = None

    def _ensure_loaded(self) -> tuple[Any, int]:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            kwargs: dict[str, Any] = {"max_length": self.max_length}
            if self.device is not None:
                kwargs["device"] = self.device
            model = CrossEncoder(self.model_name, **kwargs)
            id2label = model.model.config.id2label
            entail_idx = next(
                int(i) for i, label in id2label.items() if str(label).lower() == "entailment"
            )
            self._model = model
            self._entail_idx = entail_idx
        assert self._entail_idx is not None
        return self._model, self._entail_idx

    def entail(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Score entailment probabilities for (premise, hypothesis) pairs."""
        if not pairs:
            return []
        import torch

        model, entail_idx = self._ensure_loaded()
        with torch.inference_mode():
            probs = model.predict(
                list(pairs),
                batch_size=self.batch_size,
                apply_softmax=True,
                show_progress_bar=False,
            )
        return [float(row[entail_idx]) for row in probs]


class FakeNLI:
    """Deterministic NLI stub for offline unit and endpoint tests."""

    def __init__(
        self,
        scores: float | dict[tuple[str, str], float] | Callable[[str, str], float],
        *,
        default: float = 0.0,
    ) -> None:
        self._scores = scores
        self._default = default
        self.calls: list[list[tuple[str, str]]] = []

    def entail(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        pair_list = list(pairs)
        self.calls.append(pair_list)
        if isinstance(self._scores, (int, float)):
            return [float(self._scores) for _ in pair_list]
        if callable(self._scores):
            return [float(self._scores(p, h)) for p, h in pair_list]
        return [float(self._scores.get((p, h), self._default)) for p, h in pair_list]


def _strip_inline_citations(text: str) -> str:
    """Strip inline [S1] / (S1) tags before NLI scoring so citation syntax doesn't skew scores."""
    cleaned = _INLINE_CITE_RE.sub("", text)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def select_evidence_window(source_text: str, hypothesis: str) -> str:
    """Pick the highest-overlap 1- or 2-sentence window from a cited chunk for NLI scoring.

    Short sources (<= 2 sentences) are returned unchanged so short chunks and unit-test fixtures
    pass through verbatim while long academic abstracts avoid MNLI premise dilution.
    """
    collapsed = " ".join(source_text.split())
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(collapsed) if s.strip()]
    if len(sentences) <= 2:
        return source_text

    candidates: list[str] = list(sentences)
    for idx in range(len(sentences) - 1):
        candidates.append(f"{sentences[idx]} {sentences[idx + 1]}")

    hyp_tokens = set(_TOKEN_RE.findall(hypothesis.lower()))
    if not hyp_tokens:
        return candidates[0]

    best_window = candidates[0]
    best_score = -1.0
    for cand in candidates:
        cand_tokens = set(_TOKEN_RE.findall(cand.lower()))
        overlap = len(hyp_tokens & cand_tokens) / len(hyp_tokens)
        if overlap > best_score:
            best_score = overlap
            best_window = cand
    return best_window


def check_citations(
    answer: dict[str, Any],
    sources: dict[str, str],
    nli: NLIChecker,
    *,
    thr: float = DEFAULT_NLI_THRESHOLD,
) -> list[CheckedSentence]:
    """Verify every sentence's citations against cited source chunks using windowed NLI.

    Each cited chunk is narrowed to its best-matching 1-2 sentence window to prevent
    long-premise dilution, and multi-citation sentences are additionally scored against
    the cited windows joined together.
    """
    raw_sentences = list(answer.get("sentences") or [])
    if not raw_sentences:
        return []

    # Collect valid (premise, hypothesis) pairs for a single batched NLI forward pass.
    valid_spans: dict[int, tuple[int, int]] = {}
    batched_pairs: list[tuple[str, str]] = []
    pre_status: dict[int, CitationStatus] = {}

    for idx, sent in enumerate(raw_sentences):
        text = str(sent.get("text", "")).strip()
        cites = [str(c) for c in (sent.get("citations") or [])]
        if not cites:
            pre_status[idx] = "uncited"
        elif any(c not in sources for c in cites):
            pre_status[idx] = "invalid"
        else:
            start = len(batched_pairs)
            hyp = _strip_inline_citations(text) or text
            windows: list[str] = []
            for c in cites:
                full_src = sources[c]
                win = select_evidence_window(full_src, hyp)
                windows.append(win)
                batched_pairs.append((win, hyp))
                if win != full_src:
                    batched_pairs.append((full_src, hyp))
            if len(windows) > 1:
                batched_pairs.append((" ".join(windows), hyp))
            valid_spans[idx] = (start, len(batched_pairs))

    probs = nli.entail(batched_pairs) if batched_pairs else []

    checked: list[CheckedSentence] = []
    for idx, sent in enumerate(raw_sentences):
        text = str(sent.get("text", "")).strip()
        cites = [str(c) for c in (sent.get("citations") or [])]
        if idx in pre_status:
            checked.append(
                CheckedSentence(
                    text=text,
                    citations=cites,
                    status=pre_status[idx],
                    entail_p=None,
                )
            )
        else:
            start, end = valid_spans[idx]
            p = max(probs[start:end])
            status: CitationStatus = "supported" if p >= thr else "unsupported"
            checked.append(
                CheckedSentence(
                    text=text,
                    citations=cites,
                    status=status,
                    entail_p=round(float(p), 6),
                )
            )
    return checked


def format_checked_answer(
    sentences: Sequence[CheckedSentence],
    *,
    abstained: bool,
    strict: bool = False,
) -> tuple[bool, str, list[CheckedSentence]]:
    """Apply optional strict filtering and assemble the final answer text."""
    if abstained:
        return True, "", []

    kept = [s for s in sentences if s.status == "supported"] if strict else list(sentences)
    if not kept:
        return True, "", []

    rendered = " ".join(
        f"{s.text} [{', '.join(s.citations)}]" if s.citations else s.text for s in kept
    )
    return False, rendered, kept


def generate_grounded_answer(
    query: str,
    *,
    searcher: HybridSearcher,
    llm: LLM,
    nli: NLIChecker,
    k: int = 6,
    strict: bool = False,
    nli_threshold: float = DEFAULT_NLI_THRESHOLD,
    rrf_k: int = 20,
    vec_weight: float = 1.0,
    fts_weight: float = 1.5,
    dedupe_docs: bool = True,
    filters: SearchFilters | None = None,
) -> RagResponse:
    """Run hybrid retrieval -> structured LLM generation -> NLI citation verification."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query must not be blank.")

    t_ret = time.perf_counter()
    search_resp = searcher.search(
        cleaned,
        mode="hybrid",
        top_k=k,
        rrf_k=rrf_k,
        vec_weight=vec_weight,
        fts_weight=fts_weight,
        filters=filters,
        dedupe_docs=dedupe_docs,
    )
    retrieve_ms = (time.perf_counter() - t_ret) * 1000.0
    sources = build_rag_sources(search_resp.results)

    if not sources:
        return RagResponse(
            query=cleaned,
            abstained=True,
            answer="",
            sentences=[],
            sources=[],
            timings=RagTimings(retrieve_ms=retrieve_ms, gen_ms=0.0, check_ms=0.0),
        )

    user_prompt = build_user_prompt(cleaned, sources)
    schema = answer_schema(len(sources))

    t_gen = time.perf_counter()
    llm_resp = llm.generate(SYSTEM_PROMPT, user_prompt, schema)
    wall_gen_ms = (time.perf_counter() - t_gen) * 1000.0
    gen_ms = float(llm_resp.get("gen_ms") or wall_gen_ms)

    raw_data = dict(llm_resp.get("data") or {})
    raw_abstained = bool(raw_data.get("abstained", False))

    source_text_map = {
        src.id: (
            src.content if src.content.startswith(src.title) else f"{src.title}\n{src.content}"
        )
        for src in sources
    }
    t_chk = time.perf_counter()
    checked = (
        [] if raw_abstained else check_citations(raw_data, source_text_map, nli, thr=nli_threshold)
    )
    check_ms = (time.perf_counter() - t_chk) * 1000.0

    final_abstained, answer_text, final_sentences = format_checked_answer(
        checked,
        abstained=raw_abstained,
        strict=strict,
    )

    return RagResponse(
        query=cleaned,
        abstained=final_abstained,
        answer=answer_text,
        sentences=final_sentences,
        sources=sources,
        timings=RagTimings(
            retrieve_ms=round(retrieve_ms, 2),
            gen_ms=round(gen_ms, 2),
            check_ms=round(check_ms, 2),
        ),
        prompt_tokens=llm_resp.get("prompt_tokens"),
        output_tokens=llm_resp.get("output_tokens"),
    )
