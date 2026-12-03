"""Cached RAG generation runner and NLI citation-verification evaluator."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.config import Settings
from app.eval_metrics import EvalQuery, load_eval_queries, percentile
from app.llm import OllamaLLM
from app.rag import (
    SYSTEM_PROMPT,
    DebertaNLI,
    RagSource,
    answer_schema,
    build_rag_sources,
    build_user_prompt,
    check_citations,
    format_checked_answer,
)
from app.search import HybridSearcher


def load_unanswerable_queries(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def load_cached_generations(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    cached: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            cached[str(rec["query_id"])] = rec
    return cached


def run_generation_pass(
    *,
    queries_path: Path,
    unanswerable_path: Path,
    cache_path: Path,
    model: str,
    host: str,
    num_ctx: int,
    k: int,
    ef_search: int,
    rrf_k: int,
    vec_weight: float,
    fts_weight: float,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks and generate cached Ollama answers for all queries."""
    settings = Settings.from_env()
    searcher = HybridSearcher.from_settings(settings, ef_search=ef_search)
    llm = OllamaLLM(model=model, host=host, num_ctx=num_ctx)

    eval_queries = load_eval_queries(queries_path)
    unans_queries = load_unanswerable_queries(unanswerable_path)

    all_items: list[dict[str, Any]] = [
        {
            "query_id": q.query_id,
            "query": q.query,
            "category": q.category or "other",
            "answerable": True,
            "relevant": dict(q.relevant),
        }
        for q in eval_queries
    ] + [
        {
            "query_id": str(u["id"]),
            "query": str(u["query"]),
            "category": str(u.get("category", "unanswerable")),
            "answerable": False,
            "relevant": {},
        }
        for u in unans_queries
    ]

    if limit is not None:
        all_items = all_items[:limit]

    cached = load_cached_generations(cache_path)
    pending = [item for item in all_items if item["query_id"] not in cached]
    print(
        f"Total queries: {len(all_items)} | Cached: {len(cached)} | Pending: {len(pending)}",
        flush=True,
    )

    if pending:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        warm_ms = llm.warmup()
        print(f"Ollama warmup ({model}, num_ctx={num_ctx}): {warm_ms:.0f} ms", flush=True)

        t_start = time.perf_counter()
        with cache_path.open("a", encoding="utf-8") as out_fh:
            for idx, item in enumerate(pending, start=1):
                t_ret = time.perf_counter()
                search_resp = searcher.search(
                    item["query"],
                    mode="hybrid",
                    top_k=k,
                    rrf_k=rrf_k,
                    vec_weight=vec_weight,
                    fts_weight=fts_weight,
                    dedupe_docs=True,
                )
                retrieve_ms = (time.perf_counter() - t_ret) * 1000.0
                sources: list[RagSource] = build_rag_sources(search_resp.results)
                user_prompt = build_user_prompt(item["query"], sources)
                schema = answer_schema(len(sources))

                t_gen = time.perf_counter()
                llm_resp = llm.generate(SYSTEM_PROMPT, user_prompt, schema)
                wall_gen_ms = (time.perf_counter() - t_gen) * 1000.0
                gen_ms = float(llm_resp.get("gen_ms") or wall_gen_ms)

                record = {
                    "query_id": item["query_id"],
                    "query": item["query"],
                    "category": item["category"],
                    "answerable": item["answerable"],
                    "relevant": item["relevant"],
                    "model": model,
                    "num_ctx": num_ctx,
                    "k": k,
                    "retrieve_ms": round(retrieve_ms, 2),
                    "gen_ms": round(gen_ms, 2),
                    "prompt_tokens": llm_resp.get("prompt_tokens"),
                    "output_tokens": llm_resp.get("output_tokens"),
                    "sources": [
                        {
                            "id": s.id,
                            "title": s.title,
                            "arxiv_id": s.arxiv_id,
                            "content": s.content,
                            "chunk_index": s.chunk_index,
                            "url": s.url,
                        }
                        for s in sources
                    ],
                    "generation": llm_resp["data"],
                }
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_fh.flush()
                cached[item["query_id"]] = record

                if idx % 10 == 0 or idx == len(pending):
                    elapsed = time.perf_counter() - t_start
                    rate = idx / elapsed if elapsed > 0 else 0.0
                    eta = (len(pending) - idx) / rate if rate > 0 else 0.0
                    print(
                        f"  [{idx}/{len(pending)}] {item['query_id']} ({item['category']}) "
                        f"gen={gen_ms:.0f}ms tok={llm_resp.get('prompt_tokens')}/"
                        f"{llm_resp.get('output_tokens')} "
                        f"abstained={llm_resp['data'].get('abstained')} "
                        f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
                        flush=True,
                    )

    return [cached[item["query_id"]] for item in all_items if item["query_id"] in cached]


def _aggregate_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}

    total_sents = sum(r["total_sentences"] for r in rows)
    supported_sents = sum(r["supported_sentences"] for r in rows)
    unsupported_sents = sum(r["unsupported_sentences"] for r in rows)
    uncited_sents = sum(r["uncited_sentences"] for r in rows)
    invalid_sents = sum(r["invalid_sentences"] for r in rows)

    total_cited_chunks = sum(r["cited_chunks_total"] for r in rows)
    relevant_cited_chunks = sum(r["cited_chunks_relevant"] for r in rows)

    recall_values = [r["citation_recall"] for r in rows if r["citation_recall"] is not None]
    abstained_raw = sum(1 for r in rows if r["raw_abstained"])
    abstained_strict = sum(1 for r in rows if r["strict_abstained"])

    retrieve_times = [float(r["retrieve_ms"]) for r in rows]
    gen_times = [float(r["gen_ms"]) for r in rows]
    check_times = [float(r["check_ms"]) for r in rows]
    checked_only_times = [float(r["check_ms"]) for r in rows if not r["raw_abstained"]]

    is_unanswerable_group = all(not r["answerable"] for r in rows)
    is_answerable_group = all(r["answerable"] for r in rows)

    summary: dict[str, Any] = {
        "n": n,
        "total_sentences": total_sents,
        "supported_sentences": supported_sents,
        "unsupported_sentences": unsupported_sents,
        "uncited_sentences": uncited_sents,
        "invalid_sentences": invalid_sents,
        "support_rate": round(supported_sents / total_sents, 4) if total_sents > 0 else None,
        "citation_precision": (
            round(relevant_cited_chunks / total_cited_chunks, 4)
            if (total_cited_chunks > 0 and is_answerable_group)
            else None
        ),
        "citation_recall": (
            round(sum(recall_values) / len(recall_values), 4)
            if (recall_values and is_answerable_group)
            else None
        ),
        "abstained_raw_count": abstained_raw,
        "abstained_raw_rate": round(abstained_raw / n, 4),
        "abstained_strict_count": abstained_strict,
        "abstained_strict_rate": round(abstained_strict / n, 4),
        "retrieve_p50_ms": round(percentile(retrieve_times, 50), 2),
        "retrieve_p95_ms": round(percentile(retrieve_times, 95), 2),
        "gen_p50_ms": round(percentile(gen_times, 50), 2),
        "gen_p95_ms": round(percentile(gen_times, 95), 2),
        "check_p50_ms": round(percentile(check_times, 50), 2),
        "check_p95_ms": round(percentile(check_times, 95), 2),
        "check_non_abstained_n": len(checked_only_times),
        "check_non_abstained_p50_ms": (
            round(percentile(checked_only_times, 50), 2) if checked_only_times else 0.0
        ),
        "check_non_abstained_p95_ms": (
            round(percentile(checked_only_times, 95), 2) if checked_only_times else 0.0
        ),
    }
    if is_unanswerable_group:
        summary["abstention_accuracy_raw"] = round(abstained_raw / n, 4)
        summary["abstention_accuracy_strict"] = round(abstained_strict / n, 4)
    elif is_answerable_group:
        summary["false_abstention_rate_raw"] = round(abstained_raw / n, 4)
        summary["false_abstention_rate_strict"] = round(abstained_strict / n, 4)
    return summary


def evaluate_cached_generations(
    records: list[dict[str, Any]],
    *,
    nli_model_name: str,
    threshold: float,
    queries_path: Path,
) -> dict[str, Any]:
    """Run NLI citation verification over cached generations and compute all metrics."""
    # Refresh relevance labels from eval/queries.jsonl in case labels were updated.
    eval_by_id: dict[str, EvalQuery] = {q.query_id: q for q in load_eval_queries(queries_path)}
    nli = DebertaNLI(model_name=nli_model_name)
    # Warm up NLI once so check_ms reflects steady-state inference.
    nli.entail([("Warmup source text.", "Warmup sentence.")])

    per_query: list[dict[str, Any]] = []
    for rec in records:
        qid = str(rec["query_id"])
        answerable = bool(rec["answerable"])
        relevant = (
            dict(eval_by_id[qid].relevant)
            if (answerable and qid in eval_by_id)
            else dict(rec.get("relevant") or {})
        )
        sources = list(rec["sources"])
        src_text_map = {
            s["id"]: (
                s["content"]
                if str(s["content"]).startswith(str(s["title"]))
                else f"{s['title']}\n{s['content']}"
            )
            for s in sources
        }
        src_arxiv_map = {s["id"]: str(s["arxiv_id"]) for s in sources}

        gen = dict(rec["generation"])
        raw_abstained = bool(gen.get("abstained", False))

        t_chk = time.perf_counter()
        checked = [] if raw_abstained else check_citations(gen, src_text_map, nli, thr=threshold)
        check_ms = (time.perf_counter() - t_chk) * 1000.0

        strict_abstained, _, _ = format_checked_answer(
            checked,
            abstained=raw_abstained,
            strict=True,
        )

        # Unique cited source IDs per query for citation precision & recall.
        cited_chunk_ids = [c for s in checked for c in s.citations if c in src_arxiv_map]
        cited_rel_chunks = sum(1 for cid in cited_chunk_ids if src_arxiv_map[cid] in relevant)

        rel_in_topk = {
            src_arxiv_map[sid] for sid in src_arxiv_map if src_arxiv_map[sid] in relevant
        }
        cited_rel_papers = {
            src_arxiv_map[cid] for cid in cited_chunk_ids if src_arxiv_map[cid] in relevant
        }
        citation_recall = (
            len(cited_rel_papers) / len(rel_in_topk)
            if (answerable and len(rel_in_topk) > 0)
            else None
        )

        per_query.append(
            {
                "query_id": qid,
                "category": rec["category"],
                "answerable": answerable,
                "raw_abstained": raw_abstained,
                "strict_abstained": strict_abstained,
                "total_sentences": len(checked),
                "supported_sentences": sum(1 for s in checked if s.status == "supported"),
                "unsupported_sentences": sum(1 for s in checked if s.status == "unsupported"),
                "uncited_sentences": sum(1 for s in checked if s.status == "uncited"),
                "invalid_sentences": sum(1 for s in checked if s.status == "invalid"),
                "cited_chunks_total": len(cited_chunk_ids),
                "cited_chunks_relevant": cited_rel_chunks,
                "relevant_in_topk": len(rel_in_topk),
                "relevant_papers_cited": len(cited_rel_papers),
                "citation_recall": citation_recall,
                "retrieve_ms": rec["retrieve_ms"],
                "gen_ms": rec["gen_ms"],
                "check_ms": round(check_ms, 2),
                "prompt_tokens": rec.get("prompt_tokens"),
                "output_tokens": rec.get("output_tokens"),
                "sentences": [
                    {
                        "text": s.text,
                        "citations": s.citations,
                        "status": s.status,
                        "entail_p": s.entail_p,
                    }
                    for s in checked
                ],
            }
        )

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_query:
        by_cat[str(row["category"])].append(row)

    answerable_rows = [r for r in per_query if r["answerable"]]
    unanswerable_rows = [r for r in per_query if not r["answerable"]]
    multidoc_rows = [r for r in answerable_rows if r["category"] in {"multi_doc", "hard_multi_doc"}]

    ordered_groups: list[tuple[str, list[dict[str, Any]]]] = [
        ("acronym", by_cat.get("acronym", [])),
        ("lexical", by_cat.get("lexical", [])),
        ("hybrid", by_cat.get("hybrid", [])),
        ("semantic", by_cat.get("semantic", [])),
        ("hard_nl", by_cat.get("hard_nl", [])),
        ("hard_cross_domain", by_cat.get("hard_cross_domain", [])),
        ("hard_disambig", by_cat.get("hard_disambig", [])),
        ("multi_doc", by_cat.get("multi_doc", [])),
        ("hard_multi_doc", by_cat.get("hard_multi_doc", [])),
        ("multi_doc_combined", multidoc_rows),
        ("all_answerable", answerable_rows),
        ("near_miss", by_cat.get("near_miss", [])),
        ("off_topic", by_cat.get("off_topic", [])),
        ("all_unanswerable", unanswerable_rows),
        ("all_queries", per_query),
    ]

    groups = {name: _aggregate_group(rows) for name, rows in ordered_groups if rows}
    max_prompt_tokens = max(
        (int(r["prompt_tokens"]) for r in per_query if r.get("prompt_tokens") is not None),
        default=0,
    )
    return {
        "config": {
            "model": records[0]["model"] if records else None,
            "num_ctx": records[0]["num_ctx"] if records else None,
            "k": records[0]["k"] if records else None,
            "nli_model": nli_model_name,
            "nli_threshold": threshold,
            "max_prompt_tokens": max_prompt_tokens,
        },
        "groups": groups,
        "per_query": per_query,
    }


def render_markdown_table(report: dict[str, Any]) -> str:
    cfg = report["config"]
    groups = report["groups"]

    def _fmt(val: float | None) -> str:
        return f"{val:.4f}" if val is not None else "—"

    lines = [
        "# Grounded RAG Evaluation Report",
        "",
        (
            f"- **Model:** `{cfg['model']}` (`num_ctx={cfg['num_ctx']}`, "
            f"`k={cfg['k']}`, max prompt tokens `{cfg['max_prompt_tokens']}`)"
        ),
        (
            f"- **NLI Verifier:** `{cfg['nli_model']}` "
            f"(calibrated threshold `thr={cfg['nli_threshold']}`)"
        ),
        "",
        "## Quality & Abstention by Query Type",
        "",
        (
            "| Query Type | n | Support Rate | Citation Prec | Citation Rec "
            "| Abstain (raw) | Abstain (strict) |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, stats in groups.items():
        if name == "all_queries":
            continue
        label = (
            f"**{name}**"
            if name in {"multi_doc_combined", "all_answerable", "all_unanswerable"}
            else f"`{name}`"
        )
        raw_abs = f"{stats['abstained_raw_count']}/{stats['n']} ({stats['abstained_raw_rate']:.1%})"
        strict_abs = (
            f"{stats['abstained_strict_count']}/{stats['n']} ({stats['abstained_strict_rate']:.1%})"
        )
        lines.append(
            f"| {label} | {stats['n']} | {_fmt(stats['support_rate'])} | "
            f"{_fmt(stats['citation_precision'])} | {_fmt(stats['citation_recall'])} | "
            f"{raw_abs} | {strict_abs} |"
        )

    all_q = groups.get("all_queries", {})
    ret_p50, ret_p95 = all_q.get("retrieve_p50_ms", 0), all_q.get("retrieve_p95_ms", 0)
    gen_p50, gen_p95 = all_q.get("gen_p50_ms", 0), all_q.get("gen_p95_ms", 0)
    chk_p50, chk_p95 = all_q.get("check_p50_ms", 0), all_q.get("check_p95_ms", 0)
    chk_na_n = all_q.get("check_non_abstained_n", 0)
    chk_na_p50 = all_q.get("check_non_abstained_p50_ms", 0)
    chk_na_p95 = all_q.get("check_non_abstained_p95_ms", 0)
    lines.extend(
        [
            "",
            "## Stage Latency Breakdown (ms)",
            "",
            "| Stage | p50 (ms) | p95 (ms) |",
            "| :--- | ---: | ---: |",
            f"| Retrieval (`hybrid`, `k={cfg['k']}`) | {ret_p50:.2f} | {ret_p95:.2f} |",
            f"| Generation (`{cfg['model']}`) | {gen_p50:.2f} | {gen_p95:.2f} |",
            f"| NLI Check — all (`n={all_q.get('n', 0)}`) | {chk_p50:.2f} | {chk_p95:.2f} |",
            f"| NLI Check — non-abstained (`n={chk_na_n}`) | {chk_na_p50:.2f} | {chk_na_p95:.2f} |",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cached grounded RAG evaluation.")
    parser.add_argument("--queries", type=Path, default=Path("eval/queries.jsonl"))
    parser.add_argument("--unanswerable", type=Path, default=Path("eval/unanswerable.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("eval/rag_generations.jsonl"))
    parser.add_argument("--out-json", type=Path, default=Path("eval/rag_eval_latest.json"))
    parser.add_argument("--out-md", type=Path, default=Path("eval/rag_eval_latest.md"))
    parser.add_argument("--model", type=str, default="qwen2.5:7b-instruct")
    parser.add_argument("--host", type=str, default="http://localhost:11434")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--ef-search", type=int, default=64)
    parser.add_argument("--rrf-k", type=int, default=20)
    parser.add_argument("--vec-weight", type=float, default=1.0)
    parser.add_argument("--fts-weight", type=float, default=1.5)
    parser.add_argument("--nli-model", type=str, default="cross-encoder/nli-deberta-v3-small")
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.skip_generate:
        cached = load_cached_generations(args.cache)
        records = list(cached.values())
        if args.limit is not None:
            records = records[: args.limit]
    else:
        records = run_generation_pass(
            queries_path=args.queries,
            unanswerable_path=args.unanswerable,
            cache_path=args.cache,
            model=args.model,
            host=args.host,
            num_ctx=args.num_ctx,
            k=args.k,
            ef_search=args.ef_search,
            rrf_k=args.rrf_k,
            vec_weight=args.vec_weight,
            fts_weight=args.fts_weight,
            limit=args.limit,
        )

    if not records:
        print("No cached generations found.", file=sys.stderr)
        return 1

    report = evaluate_cached_generations(
        records,
        nli_model_name=args.nli_model,
        threshold=args.threshold,
        queries_path=args.queries,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown_table(report)
    args.out_md.write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
