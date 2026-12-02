"""Offline reranker evaluation across pool sizes (10, 20) and blend weights alpha."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import CrossEncoder

from app.eval_metrics import ndcg_at_k

K = 5
POOLS = (10, 20)
ALPHAS = (1.0, 0.7, 0.5, 0.3)
MULTI = {"multi_doc", "hard_multi_doc"}


def _physical_cores() -> int:
    try:
        import psutil

        count = psutil.cpu_count(logical=False)
        if count:
            return int(count)
    except ImportError:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def minmax(xs: Sequence[float]) -> list[float]:
    if not xs:
        return []
    lo, hi = min(xs), max(xs)
    return [0.5] * len(xs) if hi == lo else [(x - lo) / (hi - lo) for x in xs]


def rerank(cands: Sequence[dict[str, Any]], ce_scores: Sequence[float], alpha: float) -> list[str]:
    """Blend min-max normalized cross-encoder and hybrid scores (alpha=1.0 -> pure CE)."""
    norm_ce = minmax(ce_scores)
    norm_hyb = minmax([float(c["score"]) for c in cands])
    blended = [alpha * c + (1.0 - alpha) * h for c, h in zip(norm_ce, norm_hyb, strict=True)]
    order = sorted(range(len(cands)), key=lambda i: -blended[i])
    return [str(cands[i]["doc_id"]) for i in order]


def oracle(cands: Sequence[dict[str, Any]], qrels: dict[str, int]) -> list[str]:
    return sorted((str(c["doc_id"]) for c in cands), key=lambda d: -qrels.get(d, 0))


def boot_ci(deltas: Sequence[float], *, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    m = len(deltas)
    means = sorted(sum(rng.choice(deltas) for _ in range(m)) / m for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline CrossEncoder reranking evaluation.")
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("eval/results/candidates_top20.json"),
    )
    parser.add_argument(
        "--model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/results/rerank_eval_latest.json"),
    )
    args = parser.parse_args()

    threads = _physical_cores()
    torch.set_num_threads(threads)
    print(f"Using CrossEncoder={args.model} max_length={args.max_length} threads={threads}")

    ce = CrossEncoder(args.model, max_length=args.max_length, device="cpu")
    data: list[dict[str, Any]] = json.loads(args.candidates.read_text(encoding="utf-8"))

    with torch.inference_mode():
        for q in data:
            pairs = [(q["query"], c["text"]) for c in q["candidates"][: max(POOLS)]]
            q["ce"] = ce.predict(
                pairs,
                batch_size=args.batch_size,
                show_progress_bar=False,
            ).tolist()

    rows: list[dict[str, Any]] = []
    for q in data:
        qr: dict[str, int] = q["qrels"]
        base = ndcg_at_k([c["doc_id"] for c in q["candidates"]], qr, K)
        for n in POOLS:
            cands, ces = q["candidates"][:n], q["ce"][:n]
            orc = ndcg_at_k(oracle(cands, qr), qr, K)
            for a in ALPHAS:
                rows.append(
                    {
                        "qid": q["id"],
                        "type": q["type"],
                        "cfg": f"top{n}_a{a}",
                        "base": base,
                        "new": ndcg_at_k(rerank(cands, ces, a), qr, K),
                        "oracle": orc,
                    }
                )

    # Sanity check against baseline_150_hard.json (ALL=0.9419, oracle10=+0.0368, oracle20=+0.0514)
    all_t10 = [r for r in rows if r["cfg"] == "top10_a1.0"]
    all_t20 = [r for r in rows if r["cfg"] == "top20_a1.0"]
    base_mean = statistics.mean(r["base"] for r in all_t10)
    orc10_delta = statistics.mean(r["oracle"] - r["base"] for r in all_t10)
    orc20_delta = statistics.mean(r["oracle"] - r["base"] for r in all_t20)
    print(
        f"SANITY CHECK: base_ALL={base_mean:.4f} (expect 0.9419), "
        f"oracle10_delta={orc10_delta:+.4f} (expect +0.0368), "
        f"oracle20_delta={orc20_delta:+.4f} (expect +0.0514)"
    )

    summary_out: dict[str, Any] = {
        "model": args.model,
        "max_length": args.max_length,
        "threads": threads,
        "sanity_check": {
            "base_all": round(base_mean, 4),
            "oracle10_delta": round(orc10_delta, 4),
            "oracle20_delta": round(orc20_delta, 4),
        },
        "configs": {},
        "comparisons": {},
    }

    def report(cfg: str) -> None:
        sel = [r for r in rows if r["cfg"] == cfg]
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sel:
            grouped[r["type"]].append(r)
            grouped["ALL"].append(r)
            if r["type"] in MULTI:
                grouped["MULTI(combined)"].append(r)

        print(
            f"\n== {cfg} ==\n"
            f"{'type':18}{'n':>4}{'base':>8}{'rerank':>8}{'Δ':>9}{'oracleΔ':>9}"
            f"{'capture':>9}{'W/L/T':>10}  95% CI Δ"
        )
        ordered_types = [
            *sorted(t for t in grouped if t not in ("MULTI(combined)", "ALL")),
            "MULTI(combined)",
            "ALL",
        ]
        cfg_dict: dict[str, Any] = {}
        for t in ordered_types:
            rs = grouped[t]
            d = [r["new"] - r["base"] for r in rs]
            md = statistics.mean(d)
            od = statistics.mean(r["oracle"] - r["base"] for r in rs)
            w = sum(x > 1e-9 for x in d)
            loss = sum(x < -1e-9 for x in d)
            ties = len(rs) - w - loss
            lo, hi = boot_ci(d)
            cap = f"{md / od:.0%}" if od > 1e-9 else "—"
            base_t = statistics.mean(r["base"] for r in rs)
            new_t = statistics.mean(r["new"] for r in rs)
            print(
                f"{t:18}{len(rs):>4}{base_t:8.4f}{new_t:8.4f}{md:+9.4f}{od:+9.4f}"
                f"{cap:>9}{f'{w}/{loss}/{ties}':>10}  [{lo:+.4f}, {hi:+.4f}]"
            )
            cfg_dict[t] = {
                "n": len(rs),
                "base": round(base_t, 4),
                "rerank": round(new_t, 4),
                "delta": round(md, 4),
                "oracle_delta": round(od, 4),
                "w": w,
                "l": loss,
                "t": ties,
                "ci95": [round(lo, 4), round(hi, 4)],
            }
        broken = sum(r["base"] >= 0.9999 and r["new"] < 0.9999 for r in sel)
        print(f"already-perfect queries broken: {broken}")
        cfg_dict["already_perfect_broken"] = broken
        summary_out["configs"][cfg] = cfg_dict

    def compare(a_cfg: str, b_cfg: str) -> None:
        a_map = {r["qid"]: r["new"] for r in rows if r["cfg"] == a_cfg}
        b_map = {r["qid"]: r["new"] for r in rows if r["cfg"] == b_cfg}
        d = [b_map[q] - a_map[q] for q in a_map]
        md = statistics.mean(d)
        lo, hi = boot_ci(d)
        print(f"\n{b_cfg} minus {a_cfg}: Δ={md:+.4f}  CI=[{lo:+.4f}, {hi:+.4f}]")
        summary_out["comparisons"][f"{b_cfg}_minus_{a_cfg}"] = {
            "delta": round(md, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }

    for n in POOLS:
        for a in ALPHAS:
            report(f"top{n}_a{a}")
    for a in ALPHAS:
        compare(f"top10_a{a}", f"top20_a{a}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
