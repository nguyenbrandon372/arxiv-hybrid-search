"""Unit tests for the synthetic 50k HNSW scale benchmark helpers and SVG chart generator."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from app.bench_scale import (
    compute_ann_recall,
    compute_exact_topk,
    generate_synthetic_vectors,
    render_recall_latency_svg,
)


def test_generate_synthetic_vectors_normalized_and_reproducible() -> None:
    c1, q1 = generate_synthetic_vectors(
        200, 10, dim=384, distribution="clustered", num_clusters=20, seed=7
    )
    c2, q2 = generate_synthetic_vectors(
        200, 10, dim=384, distribution="clustered", num_clusters=20, seed=7
    )

    assert c1.shape == (200, 384)
    assert q1.shape == (10, 384)
    assert np.allclose(c1, c2)
    assert np.allclose(q1, q2)
    assert np.allclose(np.linalg.norm(c1, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(q1, axis=1), 1.0, atol=1e-5)
    # Clustered top-1 cosine similarities should resemble real semantic embeddings (~0.5-0.9).
    top1_sims = (q1 @ c1.T).max(axis=1)
    assert 0.45 < float(top1_sims.mean()) < 0.90


def test_compute_exact_topk_and_ann_recall() -> None:
    corpus = np.eye(5, dtype=np.float32)
    queries = np.array([[1, 0, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=np.float32)
    exact = compute_exact_topk(corpus, queries, k=2)

    assert exact[0, 0] == 1
    assert exact[1, 0] == 3
    assert compute_ann_recall([[1, 2], [3, 4]], exact, k=1) == pytest.approx(1.0)
    assert compute_ann_recall([[5, 4], [3, 4]], exact, k=1) == pytest.approx(0.5)


def test_render_recall_latency_svg_produces_valid_xml() -> None:
    rows = [
        {"ef_search": 16, "recall@10": 0.82, "p50_ms": 1.2, "p95_ms": 2.0},
        {"ef_search": 64, "recall@10": 0.94, "p50_ms": 2.8, "p95_ms": 4.1},
        {"ef_search": 256, "recall@10": 0.99, "p50_ms": 7.4, "p95_ms": 9.8},
    ]
    svg = render_recall_latency_svg(
        rows,
        num_vectors=50_000,
        dim=384,
        hnsw_m=16,
        ef_construction=64,
        seqscan_p50_ms=65.0,
    )
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "ef=16" in svg
    assert "ef=64" in svg
    assert "ef=256" in svg
    assert "65.0 ms" in svg
