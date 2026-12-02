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
    top1_sims = (q1 @ c1.T).max(axis=1)
    assert 0.45 < float(top1_sims.mean()) < 0.90


def test_compute_exact_topk_and_monotonic_ann_recall() -> None:
    corpus = np.eye(10, dtype=np.float32)
    queries = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    exact = compute_exact_topk(corpus, queries, k=10)

    assert exact[0, 0] == 1
    assert exact[1, 0] == 3

    retrieved = [
        [1, 2, 9, 8, 7, 3, 4, 5, 6, 10],
        [3, 10, 9, 8, 7, 1, 2, 4, 5, 6],
    ]
    r5 = compute_ann_recall(retrieved, exact, k=5, gt_k=5)
    r10 = compute_ann_recall(retrieved, exact, k=10, gt_k=5)
    assert r10 >= r5
    assert r10 == pytest.approx(1.0)


def test_render_recall_latency_svg_produces_valid_xml() -> None:
    rows = [
        {
            "ef_search": 16,
            "recall@5": 0.91,
            "recall@10": 0.96,
            "knn10@10": 0.90,
            "db_p50_ms": 0.25,
            "db_p95_ms": 0.40,
            "client_p50_ms": 1.45,
        },
        {
            "ef_search": 64,
            "recall@5": 0.98,
            "recall@10": 0.99,
            "knn10@10": 0.98,
            "db_p50_ms": 0.35,
            "db_p95_ms": 0.55,
            "client_p50_ms": 1.52,
        },
        {
            "ef_search": 256,
            "recall@5": 1.00,
            "recall@10": 1.00,
            "knn10@10": 1.00,
            "db_p50_ms": 0.85,
            "db_p95_ms": 1.15,
            "client_p50_ms": 1.72,
        },
    ]
    svg = render_recall_latency_svg(
        rows,
        num_vectors=50_000,
        dim=384,
        hnsw_m=16,
        ef_construction=64,
        seqscan_db_p50_ms=17.5,
    )
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "ef=16" in svg
    assert "ef=64" in svg
    assert "ef=256" in svg
    assert "17.50 ms" in svg
