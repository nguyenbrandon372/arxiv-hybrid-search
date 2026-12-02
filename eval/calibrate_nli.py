"""Calibrate the NLI entailment threshold on hand-labeled (chunk, sentence) pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.rag import DebertaNLI, NLIChecker


def load_calibration_pairs(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def sweep_thresholds(
    labels: list[int],
    probs: list[float],
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate precision, recall, F1, and accuracy across candidate NLI thresholds."""
    if thresholds is None:
        thresholds = [round(0.10 + 0.05 * i, 2) for i in range(18)]

    grid: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for thr in thresholds:
        tp = sum(1 for y, p in zip(labels, probs, strict=True) if y == 1 and p >= thr)
        fp = sum(1 for y, p in zip(labels, probs, strict=True) if y == 0 and p >= thr)
        tn = sum(1 for y, p in zip(labels, probs, strict=True) if y == 0 and p < thr)
        fn = sum(1 for y, p in zip(labels, probs, strict=True) if y == 1 and p < thr)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / len(labels) if labels else 0.0

        row = {
            "threshold": thr,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "accuracy": round(acc, 4),
        }
        grid.append(row)
        # Prefer highest F1, breaking ties by higher precision then proximity to 0.5.
        if best is None or (row["f1"], row["precision"], -abs(thr - 0.5)) > (
            best["f1"],
            best["precision"],
            -abs(best["threshold"] - 0.5),
        ):
            best = row

    return {"recommended": best, "grid": grid}


def calibrate(
    pairs_path: Path,
    *,
    nli: NLIChecker | None = None,
    model_name: str = "cross-encoder/nli-deberta-v3-small",
) -> dict[str, Any]:
    rows = load_calibration_pairs(pairs_path)
    checker = nli or DebertaNLI(model_name=model_name)
    pairs = [(str(r["premise"]), str(r["hypothesis"])) for r in rows]
    labels = [int(r["label"]) for r in rows]
    probs = checker.entail(pairs)

    result = sweep_thresholds(labels, probs)
    return {
        "model": model_name,
        "num_pairs": len(rows),
        "num_supported": sum(labels),
        "num_unsupported": len(labels) - sum(labels),
        **result,
        "scored_pairs": [
            {
                "id": r["id"],
                "arxiv_id": r["arxiv_id"],
                "label": int(r["label"]),
                "entail_p": round(float(p), 6),
                "note": r.get("note", ""),
            }
            for r, p in zip(rows, probs, strict=True)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate NLI citation threshold.")
    parser.add_argument("--pairs", type=Path, default=Path("eval/nli_calibration.jsonl"))
    parser.add_argument("--model", type=str, default="cross-encoder/nli-deberta-v3-small")
    parser.add_argument(
        "--out", type=Path, default=Path("eval/results/nli_calibration_latest.json")
    )
    args = parser.parse_args(argv)

    report = calibrate(args.pairs, model_name=args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    rec = report["recommended"]
    print(f"Calibrated {report['model']} on {report['num_pairs']} pairs:")
    print(
        f"Recommended threshold: {rec['threshold']} "
        f"(F1={rec['f1']:.4f}, Prec={rec['precision']:.4f}, Rec={rec['recall']:.4f}, "
        f"Acc={rec['accuracy']:.4f}, TP={rec['tp']} FP={rec['fp']} TN={rec['tn']} FN={rec['fn']})"
    )
    print("\n| thr | TP | FP | TN | FN | Prec | Rec | F1 | Acc |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in report["grid"]:
        print(
            f"| {row['threshold']:.2f} | {row['tp']} | {row['fp']} | {row['tn']} | {row['fn']} "
            f"| {row['precision']:.4f} | {row['recall']:.4f} "
            f"| {row['f1']:.4f} | {row['accuracy']:.4f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
