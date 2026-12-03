"""Run untouched retrieval + grounded RAG evaluation on the 20-query held-out set."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from app.config import Settings
from app.eval_metrics import ndcg_at_k, percentile, recall_at_k
from app.llm import OllamaLLM
from app.rag import (
    DEFAULT_NLI_THRESHOLD,
    DebertaNLI,
    generate_grounded_answer,
)
from app.search import HybridSearcher


def main() -> int:
    heldout_path = Path("eval/heldout_20.jsonl")
    out_path = Path("eval/results/heldout_20_latest.json")
    rows = [
        json.loads(line)
        for line in heldout_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    settings = Settings.from_env()
    searcher = HybridSearcher.from_settings(settings, ef_search=64)
    llm = OllamaLLM(
        model=settings.ollama_model,
        host=settings.ollama_host,
        num_ctx=settings.ollama_num_ctx,
    )
    nli = DebertaNLI(model_name=settings.nli_model)
    llm.warmup()
    nli.entail([("Warmup.", "Warmup.")])

    # 1. Retrieval evaluation on the 10 answerable held-out queries
    ans_rows = [r for r in rows if r["answerable"]]
    retrieval_summary: dict[str, Any] = {}
    for mode in ("fts", "vector", "hybrid"):
        ndcgs, recs, lats = [], [], []
        for r in ans_rows:
            t0 = time.perf_counter()
            resp = searcher.search(
                r["query"],
                mode=mode,
                top_k=5,
                rrf_k=20,
                vec_weight=1.0,
                fts_weight=1.5,
                dedupe_docs=True,
            )
            lats.append((time.perf_counter() - t0) * 1000.0)
            ranked = [h.source_id for h in resp.results]
            ndcgs.append(ndcg_at_k(ranked, r["relevant"], k=5))
            recs.append(recall_at_k(ranked, r["relevant"], k=5))
        retrieval_summary[mode] = {
            "n": len(ans_rows),
            "recall_at_5": round(sum(recs) / len(recs), 4),
            "ndcg_at_5": round(sum(ndcgs) / len(ndcgs), 4),
            "p50_ms": round(percentile(lats, 50), 2),
            "p95_ms": round(percentile(lats, 95), 2),
        }

    # 2. Grounded RAG evaluation across all 20 held-out queries (10 answerable + 10 unanswerable)
    rag_rows: list[dict[str, Any]] = []
    for r in rows:
        resp = generate_grounded_answer(
            r["query"],
            searcher=searcher,
            llm=llm,
            nli=nli,
            k=6,
            strict=False,
            nli_threshold=DEFAULT_NLI_THRESHOLD,
        )
        src_arxiv = {s.id: s.arxiv_id for s in resp.sources}
        cited = [c for s in resp.sentences for c in s.citations if c in src_arxiv]
        rel = dict(r["relevant"])
        cited_rel = sum(1 for c in cited if src_arxiv[c] in rel)
        rel_in_topk = {src_arxiv[sid] for sid in src_arxiv if src_arxiv[sid] in rel}
        cited_rel_papers = {src_arxiv[c] for c in cited if src_arxiv[c] in rel}

        sup = sum(1 for s in resp.sentences if s.status == "supported")
        strict_abstained = resp.abstained or (sup == 0)

        rag_rows.append(
            {
                "id": r["id"],
                "category": r["category"],
                "answerable": r["answerable"],
                "raw_abstained": resp.abstained,
                "strict_abstained": strict_abstained,
                "total_sentences": len(resp.sentences),
                "supported_sentences": sup,
                "cited_chunks_total": len(cited),
                "cited_chunks_relevant": cited_rel,
                "citation_recall": (
                    len(cited_rel_papers) / len(rel_in_topk)
                    if (r["answerable"] and rel_in_topk)
                    else None
                ),
                "retrieve_ms": resp.timings.retrieve_ms,
                "gen_ms": resp.timings.gen_ms,
                "check_ms": resp.timings.check_ms,
                "sentences": [
                    {
                        "text": s.text,
                        "citations": s.citations,
                        "status": s.status,
                        "entail_p": s.entail_p,
                    }
                    for s in resp.sentences
                ],
            }
        )

    ans_rag = [r for r in rag_rows if r["answerable"]]
    unans_rag = [r for r in rag_rows if not r["answerable"]]
    tot_sents = sum(r["total_sentences"] for r in ans_rag)
    sup_sents = sum(r["supported_sentences"] for r in ans_rag)
    tot_cites = sum(r["cited_chunks_total"] for r in ans_rag)
    rel_cites = sum(r["cited_chunks_relevant"] for r in ans_rag)
    rec_vals = [r["citation_recall"] for r in ans_rag if r["citation_recall"] is not None]
    non_abs_chk = [r["check_ms"] for r in rag_rows if not r["raw_abstained"]]

    rag_summary = {
        "n_answerable": len(ans_rag),
        "n_unanswerable": len(unans_rag),
        "nli_threshold": DEFAULT_NLI_THRESHOLD,
        "support_rate": round(sup_sents / tot_sents, 4) if tot_sents else None,
        "citation_precision": round(rel_cites / tot_cites, 4) if tot_cites else None,
        "citation_recall": round(sum(rec_vals) / len(rec_vals), 4) if rec_vals else None,
        "false_abstention_raw": f"{sum(r['raw_abstained'] for r in ans_rag)}/{len(ans_rag)}",
        "false_abstention_strict": f"{sum(r['strict_abstained'] for r in ans_rag)}/{len(ans_rag)}",
        "unanswerable_abstention_raw": (
            f"{sum(r['raw_abstained'] for r in unans_rag)}/{len(unans_rag)}"
        ),
        "unanswerable_abstention_strict": (
            f"{sum(r['strict_abstained'] for r in unans_rag)}/{len(unans_rag)}"
        ),
        "retrieve_p50_ms": round(percentile([r["retrieve_ms"] for r in rag_rows], 50), 2),
        "gen_p50_ms": round(percentile([r["gen_ms"] for r in rag_rows], 50), 2),
        "check_non_abstained_p50_ms": (
            round(percentile(non_abs_chk, 50), 2) if non_abs_chk else 0.0
        ),
    }

    report = {
        "retrieval": retrieval_summary,
        "rag": rag_summary,
        "per_query": rag_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== HELD-OUT RETRIEVAL (n=10 unseen papers) ===")
    for mode, stats in retrieval_summary.items():
        print(
            f"  {mode:7s}: R@5={stats['recall_at_5']:.4f} "
            f"nDCG@5={stats['ndcg_at_5']:.4f} p50={stats['p50_ms']:.1f}ms"
        )
    print("\n=== HELD-OUT GROUNDED RAG (10 answerable + 10 unanswerable) ===")
    for k, v in rag_summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
