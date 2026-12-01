"""Information retrieval evaluation metrics and side-by-side mode benchmarking."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from app.search import SearchFilters, SearchMode, SearchResponse


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """Single benchmark query with ground-truth relevant document source_ids."""

    query_id: str
    query: str
    relevant: dict[str, int]
    category: str | None = None
    notes: str | None = None


class SearcherProtocol(Protocol):
    """Minimal protocol required by evaluate_mode for easy unit testing."""

    def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int = 10,
        candidate_k: int = 50,
        rrf_k: int = 60,
        vec_weight: float = 1.0,
        fts_weight: float = 1.0,
        filters: SearchFilters | None = None,
        dedupe_docs: bool = False,
    ) -> SearchResponse: ...


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def hit_rate_at_k(retrieved: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Return 1.0 if at least one relevant doc appears in top-k unique retrieved docs."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = _dedupe_preserve_order(retrieved)[:k]
    return 1.0 if any(relevant.get(doc_id, 0) > 0 for doc_id in top) else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Fraction of all positive relevant documents retrieved within top-k."""
    if k <= 0:
        raise ValueError("k must be positive")
    positives = {doc_id for doc_id, grade in relevant.items() if grade > 0}
    if not positives:
        return 0.0
    top = _dedupe_preserve_order(retrieved)[:k]
    hits = sum(1 for doc_id in top if doc_id in positives)
    return hits / len(positives)


def mrr_at_k(retrieved: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Reciprocal rank of the first relevant document within top-k (0.0 if absent)."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = _dedupe_preserve_order(retrieved)[:k]
    for rank, doc_id in enumerate(top, start=1):
        if relevant.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k using (2^rel - 1) / log2(rank + 1)."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = _dedupe_preserve_order(retrieved)[:k]

    def _dcg(grades: Sequence[int]) -> float:
        total = 0.0
        for rank, rel in enumerate(grades, start=1):
            if rel > 0:
                total += ((2**rel) - 1) / math.log2(rank + 1)
        return total

    actual_grades = [max(0, relevant.get(doc_id, 0)) for doc_id in top]
    ideal_grades = sorted((g for g in relevant.values() if g > 0), reverse=True)[:k]
    ideal_dcg = _dcg(ideal_grades)
    if ideal_dcg == 0.0:
        return 0.0
    return _dcg(actual_grades) / ideal_dcg


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolated percentile p in [0, 100]."""
    if not 0.0 <= p <= 100.0:
        raise ValueError("percentile p must be in [0, 100]")
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def load_eval_queries(path: Path) -> list[EvalQuery]:
    """Load evaluation queries from a JSONL file.

    Each JSON object supports `relevant` as either a list of `source_id` strings
    (binary relevance = 1) or a dict of `{source_id: grade}`.
    """
    queries: list[EvalQuery] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        record = json.loads(line)
        raw_rel = record.get("relevant")
        if isinstance(raw_rel, list):
            relevant = {str(doc_id): 1 for doc_id in raw_rel}
        elif isinstance(raw_rel, dict):
            relevant = {str(doc_id): int(grade) for doc_id, grade in raw_rel.items()}
        else:
            raise ValueError(f"Line {line_no}: 'relevant' must be a list or dict")

        if not relevant:
            raise ValueError(f"Line {line_no}: 'relevant' must not be empty")

        queries.append(
            EvalQuery(
                query_id=str(record.get("query_id") or f"q{line_no:02d}"),
                query=str(record["query"]),
                relevant=relevant,
                category=record.get("category"),
                notes=record.get("notes"),
            )
        )
    return queries


@dataclass(slots=True)
class QueryEvalDetail:
    """Per-query metrics and top retrieved document IDs for inspection."""

    query_id: str
    query: str
    retrieved_ids: list[str]
    relevant: dict[str, int]
    latency_ms: float
    metrics: dict[str, float]


@dataclass(slots=True)
class ModeEvalReport:
    """Aggregated evaluation summary for one retrieval mode."""

    mode: SearchMode
    query_count: int
    metrics: dict[str, float]
    latency_p50_ms: float
    latency_p95_ms: float
    latency_mean_ms: float
    details: list[QueryEvalDetail] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "mode": self.mode,
            "query_count": self.query_count,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "latency_ms": {
                "mean": round(self.latency_mean_ms, 2),
                "p50": round(self.latency_p50_ms, 2),
                "p95": round(self.latency_p95_ms, 2),
            },
            "details": [
                {
                    "query_id": d.query_id,
                    "query": d.query,
                    "retrieved_ids": d.retrieved_ids,
                    "relevant": d.relevant,
                    "latency_ms": round(d.latency_ms, 2),
                    "metrics": {k: round(v, 4) for k, v in d.metrics.items()},
                }
                for d in self.details
            ],
        }


def evaluate_mode(
    searcher: SearcherProtocol,
    queries: Sequence[EvalQuery],
    *,
    mode: SearchMode,
    ks: Sequence[int] = (5, 10),
    candidate_k: int = 50,
    rrf_k: int = 60,
    vec_weight: float = 1.0,
    fts_weight: float = 1.0,
    filters: SearchFilters | None = None,
) -> ModeEvalReport:
    """Evaluate a retrieval mode over all benchmark queries using doc-deduped ranking."""
    if not queries:
        raise ValueError("queries must not be empty")
    if not ks:
        raise ValueError("ks must not be empty")

    max_k = max(ks)
    metric_totals: dict[str, float] = {}
    for k in ks:
        metric_totals[f"hit@{k}"] = 0.0
        metric_totals[f"recall@{k}"] = 0.0
        metric_totals[f"mrr@{k}"] = 0.0
        metric_totals[f"ndcg@{k}"] = 0.0

    latencies: list[float] = []
    details: list[QueryEvalDetail] = []

    for item in queries:
        response = searcher.search(
            item.query,
            mode=mode,
            top_k=max_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            vec_weight=vec_weight,
            fts_weight=fts_weight,
            filters=filters,
            dedupe_docs=True,
        )
        retrieved_ids = [hit.source_id for hit in response.results]
        latencies.append(response.latency_ms)

        q_metrics: dict[str, float] = {}
        for k in ks:
            q_metrics[f"hit@{k}"] = hit_rate_at_k(retrieved_ids, item.relevant, k)
            q_metrics[f"recall@{k}"] = recall_at_k(retrieved_ids, item.relevant, k)
            q_metrics[f"mrr@{k}"] = mrr_at_k(retrieved_ids, item.relevant, k)
            q_metrics[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, item.relevant, k)
            for name in (f"hit@{k}", f"recall@{k}", f"mrr@{k}", f"ndcg@{k}"):
                metric_totals[name] += q_metrics[name]

        details.append(
            QueryEvalDetail(
                query_id=item.query_id,
                query=item.query,
                retrieved_ids=retrieved_ids,
                relevant=item.relevant,
                latency_ms=response.latency_ms,
                metrics=q_metrics,
            )
        )

    n = len(queries)
    averaged = {name: total / n for name, total in metric_totals.items()}
    return ModeEvalReport(
        mode=mode,
        query_count=n,
        metrics=averaged,
        latency_p50_ms=percentile(latencies, 50.0),
        latency_p95_ms=percentile(latencies, 95.0),
        latency_mean_ms=sum(latencies) / n,
        details=details,
    )


def format_markdown_report(
    reports: Sequence[ModeEvalReport],
    *,
    ks: Sequence[int],
    corpus_docs: int,
    corpus_chunks: int,
    embedding_model: str,
) -> str:
    """Render a Markdown comparison report across retrieval modes."""
    metric_cols: list[str] = []
    for k in ks:
        metric_cols.extend([f"Recall@{k}", f"MRR@{k}", f"nDCG@{k}", f"Hit@{k}"])

    headers = ["Mode", *metric_cols, "p50 (ms)", "p95 (ms)"]
    lines = [
        "# Retrieval Evaluation Report",
        "",
        f"- **Corpus:** {corpus_docs} documents / {corpus_chunks} chunks",
        f"- **Queries:** {reports[0].query_count if reports else 0}",
        f"- **Embedding model:** `{embedding_model}`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for rep in reports:
        cells = [f"`{rep.mode}`"]
        for k in ks:
            cells.extend(
                [
                    f"{rep.metrics[f'recall@{k}']:.4f}",
                    f"{rep.metrics[f'mrr@{k}']:.4f}",
                    f"{rep.metrics[f'ndcg@{k}']:.4f}",
                    f"{rep.metrics[f'hit@{k}']:.4f}",
                ]
            )
        cells.extend([f"{rep.latency_p50_ms:.1f}", f"{rep.latency_p95_ms:.1f}"])
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def extract_plan_summary(explain_json: Mapping[str, Any]) -> dict[str, Any]:
    """Extract execution time, buffer counts, and scan/index nodes from EXPLAIN JSON."""
    indexes_used: list[str] = []
    seq_scans: list[str] = []

    def _walk(node: Mapping[str, Any]) -> None:
        node_type = str(node.get("Node Type", ""))
        index_name = node.get("Index Name")
        relation = node.get("Relation Name")
        if index_name:
            indexes_used.append(f"{node_type}({index_name})")
        elif node_type == "Seq Scan" and relation:
            seq_scans.append(str(relation))
        for child in node.get("Plans", []):
            if isinstance(child, Mapping):
                _walk(child)

    root = explain_json.get("Plan", {})
    if isinstance(root, Mapping):
        _walk(root)

    return {
        "planning_time_ms": round(float(explain_json.get("Planning Time", 0.0)), 3),
        "execution_time_ms": round(float(explain_json.get("Execution Time", 0.0)), 3),
        "shared_hit_blocks": int(root.get("Shared Hit Blocks", 0))
        if isinstance(root, Mapping)
        else 0,
        "shared_read_blocks": int(root.get("Shared Read Blocks", 0))
        if isinstance(root, Mapping)
        else 0,
        "indexes_used": sorted(set(indexes_used)),
        "seq_scans": sorted(set(seq_scans)),
    }
