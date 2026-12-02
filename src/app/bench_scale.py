"""Synthetic 50k-chunk HNSW scale benchmark helpers, runner, and SVG chart renderer."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from psycopg import sql

from app.config import Settings
from app.db import get_connection
from app.eval_metrics import extract_plan_summary, percentile
from app.load import format_pgvector

Distribution = Literal["clustered", "uniform"]
BENCH_TABLE = "bench_chunks_50k"
BENCH_INDEX = "idx_bench_chunks_50k_hnsw"


def generate_synthetic_vectors(
    num_vectors: int,
    num_queries: int,
    *,
    dim: int = 384,
    distribution: Distribution = "clustered",
    num_clusters: int = 200,
    cluster_noise: float = 0.75,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic L2-normalized float32 corpus and query matrices.

    For `clustered`, per-coordinate noise scales as `cluster_noise / sqrt(dim)` so the
    perturbation L2 norm stays O(cluster_noise) relative to unit centroids. Because 200
    well-separated isotropic clusters are cleaner than real anisotropic/hubby sentence
    embeddings, recall on this synthetic distribution represents an upper bound.
    """
    rng = np.random.default_rng(seed)
    if distribution == "uniform":
        corpus = rng.standard_normal((num_vectors, dim), dtype=np.float32)
        queries = rng.standard_normal((num_queries, dim), dtype=np.float32)
    else:
        centroids = rng.standard_normal((num_clusters, dim), dtype=np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        coord_std = cluster_noise / float(np.sqrt(dim))

        c_assign = rng.integers(0, num_clusters, size=num_vectors)
        corpus = centroids[c_assign] + rng.normal(0.0, coord_std, size=(num_vectors, dim)).astype(
            np.float32
        )

        q_assign = rng.integers(0, num_clusters, size=num_queries)
        queries = centroids[q_assign] + rng.normal(0.0, coord_std, size=(num_queries, dim)).astype(
            np.float32
        )

    corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return corpus.astype(np.float32), queries.astype(np.float32)


def compute_exact_topk(corpus: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Return 1-indexed exact top-k cosine neighbor IDs for every query (shape: [Q, k])."""
    sims = queries @ corpus.T
    part_idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    part_sims = np.take_along_axis(sims, part_idx, axis=1)
    order = np.argsort(-part_sims, axis=1)
    top_idx = np.take_along_axis(part_idx, order, axis=1)
    return (top_idx + 1).astype(np.int64)


def compute_ann_recall(
    retrieved_lists: Sequence[Sequence[int]],
    exact_topk: np.ndarray,
    *,
    k: int,
    gt_k: int | None = None,
) -> float:
    """Mean fraction of the exact top-`gt_k` neighbors recovered inside ANN top-`k`.

    Holding `gt_k` fixed (e.g. `gt_k=5`) guarantees strict monotonicity across cutoffs:
    `Recall@10 >= Recall@5` because ANN top-10 is a superset of ANN top-5. Setting
    `gt_k=k` yields standard `k-NN@k` exact overlap.
    """
    if len(retrieved_lists) != len(exact_topk):
        raise ValueError("Mismatched query counts between retrieved_lists and exact_topk")
    if len(retrieved_lists) == 0:
        return 0.0
    target_k = k if gt_k is None else gt_k
    if target_k <= 0 or k <= 0:
        raise ValueError("k and gt_k must be positive")
    if target_k > exact_topk.shape[1]:
        raise ValueError(f"gt_k={target_k} exceeds exact_topk width {exact_topk.shape[1]}")

    total = 0.0
    for retrieved, truth in zip(retrieved_lists, exact_topk, strict=True):
        truth_set = {int(x) for x in truth[:target_k]}
        hits = sum(1 for doc_id in retrieved[:k] if int(doc_id) in truth_set)
        total += hits / target_k
    return total / len(retrieved_lists)


def render_recall_latency_svg(
    rows: Sequence[dict[str, Any]],
    *,
    num_vectors: int,
    dim: int,
    hnsw_m: int,
    ef_construction: int,
    seqscan_db_p50_ms: float | None = None,
) -> str:
    """Render a two-panel SVG: Recall@5/10 & 10-NN@10 (left) and DB Exec Latency (right)."""
    width, height = 880, 420
    top_y, bot_y = 82, 344
    plot_h = bot_y - top_y
    left_x0, left_x1 = 68, 414
    right_x0, right_x1 = 496, 846
    left_w = left_x1 - left_x0
    right_w = right_x1 - right_x0

    efs = [int(r["ef_search"]) for r in rows]
    rec5 = [float(r["recall@5"]) for r in rows]
    rec10 = [float(r["recall@10"]) for r in rows]
    knn10 = [float(r["knn10@10"]) for r in rows]
    db_p50 = [float(r["db_p50_ms"]) for r in rows]
    db_p95 = [float(r["db_p95_ms"]) for r in rows]
    client_p50 = [float(r["client_p50_ms"]) for r in rows]

    def px(idx: int, x0: float, w: float) -> float:
        if len(rows) <= 1:
            return x0 + w / 2.0
        return x0 + (idx / (len(rows) - 1)) * w

    rec_min = max(0.0, round((min(*rec5, *rec10, *knn10) - 0.04) * 20) / 20.0)
    rec_max = 1.01

    def sy_rec(val: float) -> float:
        return bot_y - ((val - rec_min) / (rec_max - rec_min)) * plot_h

    lat_max = max(*db_p95, *client_p50, 1.0) * 1.22

    def sy_lat(val: float) -> float:
        return bot_y - (val / lat_max) * plot_h

    subtitle = (
        f"{num_vectors:,} x {dim}-d synthetic clustered upper bound | "
        f"HNSW (m={hnsw_m}, ef_construction={ef_construction})"
        + (f" | Exact Seq Scan DB p50: {seqscan_db_p50_ms:.2f} ms" if seqscan_db_p50_ms else "")
    )
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Arial, sans-serif">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        '  <text x="32" y="30" font-size="17" font-weight="700" fill="#111827">'
        "pgvector 50k HNSW Upper-Bound Scale Benchmark (ef_search 16 to 256)</text>",
        f'  <text x="32" y="50" font-size="12" fill="#4b5563">{subtitle}</text>',
        f'  <text x="{(left_x0 + left_x1) / 2:.1f}" y="70" text-anchor="middle" '
        'font-size="13" font-weight="600" fill="#1f2937">'
        "Monotonic Recall@5 / Recall@10 (of Exact@5)</text>",
        f'  <text x="{(right_x0 + right_x1) / 2:.1f}" y="70" text-anchor="middle" '
        'font-size="13" font-weight="600" fill="#1f2937">'
        "PostgreSQL Server DB Exec Latency (ms)</text>",
    ]

    for i in range(6):
        yv_r = rec_min + (1.0 - rec_min) * (i / 5)
        yp_r = sy_rec(yv_r)
        svg.append(
            f'  <line x1="{left_x0}" y1="{yp_r:.1f}" x2="{left_x1}" y2="{yp_r:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        svg.append(
            f'  <text x="{left_x0 - 8}" y="{yp_r + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#4b5563">{yv_r:.2f}</text>'
        )

        yv_l = lat_max * (i / 5)
        yp_l = sy_lat(yv_l)
        svg.append(
            f'  <line x1="{right_x0}" y1="{yp_l:.1f}" x2="{right_x1}" y2="{yp_l:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        svg.append(
            f'  <text x="{right_x0 - 8}" y="{yp_l + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#4b5563">{yv_l:.2f}</text>'
        )

    for x0, x1 in ((left_x0, left_x1), (right_x0, right_x1)):
        svg.append(
            f'  <line x1="{x0}" y1="{top_y}" x2="{x0}" y2="{bot_y}" '
            'stroke="#374151" stroke-width="1.5"/>'
        )
        svg.append(
            f'  <line x1="{x0}" y1="{bot_y}" x2="{x1}" y2="{bot_y}" '
            'stroke="#374151" stroke-width="1.5"/>'
        )

    for idx, ef in enumerate(efs):
        xl = px(idx, left_x0, left_w)
        xr = px(idx, right_x0, right_w)
        svg.append(
            f'  <text x="{xl:.1f}" y="{bot_y + 18}" text-anchor="middle" '
            f'font-size="11" fill="#374151">ef={ef}</text>'
        )
        svg.append(
            f'  <text x="{xr:.1f}" y="{bot_y + 18}" text-anchor="middle" '
            f'font-size="11" fill="#374151">ef={ef}</text>'
        )

    # Left panel: Recall@10 (solid green), Recall@5 (solid teal), 10-NN@10 (dashed slate)
    r10_pts = " ".join(f"{px(i, left_x0, left_w):.1f},{sy_rec(v):.1f}" for i, v in enumerate(rec10))
    r5_pts = " ".join(f"{px(i, left_x0, left_w):.1f},{sy_rec(v):.1f}" for i, v in enumerate(rec5))
    k10_pts = " ".join(f"{px(i, left_x0, left_w):.1f},{sy_rec(v):.1f}" for i, v in enumerate(knn10))
    svg.append(
        f'  <polyline fill="none" stroke="#64748b" stroke-width="1.8" '
        f'stroke-dasharray="5,3" points="{k10_pts}"/>'
    )
    svg.append(f'  <polyline fill="none" stroke="#0284c7" stroke-width="2.2" points="{r5_pts}"/>')
    svg.append(f'  <polyline fill="none" stroke="#16a34a" stroke-width="2.5" points="{r10_pts}"/>')
    for i in range(len(rows)):
        cx = px(i, left_x0, left_w)
        svg.append(f'  <circle cx="{cx:.1f}" cy="{sy_rec(rec10[i]):.1f}" r="4.2" fill="#16a34a"/>')
        svg.append(f'  <circle cx="{cx:.1f}" cy="{sy_rec(rec5[i]):.1f}" r="3.6" fill="#0284c7"/>')
        svg.append(f'  <circle cx="{cx:.1f}" cy="{sy_rec(knn10[i]):.1f}" r="3" fill="#64748b"/>')

    # Right panel: DB Exec p95 (dashed purple), DB Exec p50 (solid purple), Client p50 (dashed gray)
    db95_pts = " ".join(
        f"{px(i, right_x0, right_w):.1f},{sy_lat(v):.1f}" for i, v in enumerate(db_p95)
    )
    db50_pts = " ".join(
        f"{px(i, right_x0, right_w):.1f},{sy_lat(v):.1f}" for i, v in enumerate(db_p50)
    )
    cl50_pts = " ".join(
        f"{px(i, right_x0, right_w):.1f},{sy_lat(v):.1f}" for i, v in enumerate(client_p50)
    )
    svg.append(
        f'  <polyline fill="none" stroke="#9ca3af" stroke-width="1.8" '
        f'stroke-dasharray="4,4" points="{cl50_pts}"/>'
    )
    svg.append(
        f'  <polyline fill="none" stroke="#d97706" stroke-width="2" '
        f'stroke-dasharray="6,4" points="{db95_pts}"/>'
    )
    svg.append(f'  <polyline fill="none" stroke="#7c3aed" stroke-width="2.5" points="{db50_pts}"/>')
    for i in range(len(rows)):
        cx = px(i, right_x0, right_w)
        svg.append(f'  <circle cx="{cx:.1f}" cy="{sy_lat(db_p50[i]):.1f}" r="4.2" fill="#7c3aed"/>')
        svg.append(f'  <circle cx="{cx:.1f}" cy="{sy_lat(db_p95[i]):.1f}" r="3.5" fill="#d97706"/>')
        svg.append(
            f'  <text x="{cx:.1f}" y="{sy_lat(db_p50[i]) - 9:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="600" fill="#5b21b6">{db_p50[i]:.2f}</text>'
        )

    svg.extend(
        [
            # Left legend
            '  <line x1="68" y1="392" x2="90" y2="392" stroke="#16a34a" stroke-width="2.5"/>',
            '  <text x="95" y="396" font-size="11" fill="#374151">Recall@10 (of top-5)</text>',
            '  <line x1="214" y1="392" x2="236" y2="392" stroke="#0284c7" stroke-width="2.2"/>',
            '  <text x="241" y="396" font-size="11" fill="#374151">Recall@5</text>',
            '  <line x1="306" y1="392" x2="328" y2="392" stroke="#64748b" stroke-width="1.8" '
            'stroke-dasharray="5,3"/>',
            '  <text x="333" y="396" font-size="11" fill="#374151">10-NN@10</text>',
            # Right legend
            '  <line x1="496" y1="392" x2="518" y2="392" stroke="#7c3aed" stroke-width="2.5"/>',
            '  <text x="523" y="396" font-size="11" fill="#374151">DB Exec p50</text>',
            '  <line x1="606" y1="392" x2="628" y2="392" stroke="#d97706" stroke-width="2" '
            'stroke-dasharray="6,4"/>',
            '  <text x="633" y="396" font-size="11" fill="#374151">DB Exec p95</text>',
            '  <line x1="718" y1="392" x2="740" y2="392" stroke="#9ca3af" stroke-width="1.8" '
            'stroke-dasharray="4,4"/>',
            '  <text x="745" y="396" font-size="11" fill="#374151">Client p50 (UX)</text>',
            "</svg>",
        ]
    )
    return "\n".join(svg) + "\n"


def run_benchmark(
    settings: Settings,
    *,
    num_vectors: int = 50_000,
    num_queries: int = 100,
    top_k: int = 10,
    ef_values: Sequence[int] = (16, 32, 64, 128, 200, 256),
    distribution: Distribution = "clustered",
    hnsw_m: int = 16,
    ef_construction: int = 64,
    seed: int = 42,
    keep_table: bool = False,
    output_dir: Path = Path("eval/results"),
) -> dict[str, Any]:
    """Execute the full synthetic HNSW scale benchmark against PostgreSQL."""
    dim = settings.embedding_dim
    print(f"Generating {num_vectors:,} x {dim}-d {distribution} vectors + {num_queries} queries...")
    corpus, queries = generate_synthetic_vectors(
        num_vectors,
        num_queries,
        dim=dim,
        distribution=distribution,
        seed=seed,
    )
    exact_topk = compute_exact_topk(corpus, queries, k=top_k)
    query_literals = [format_pgvector(q.tolist(), expected_dim=dim) for q in queries]

    with get_connection(settings.database_url) as conn:
        try:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(BENCH_TABLE)))
                cur.execute(
                    sql.SQL(
                        "CREATE TABLE {} (id BIGSERIAL PRIMARY KEY, embedding VECTOR({}) NOT NULL)"
                    ).format(sql.Identifier(BENCH_TABLE), sql.Literal(dim))
                )

            t_load_start = time.perf_counter()
            with conn.transaction(), conn.cursor() as cur:
                copy_sql = sql.SQL("COPY {} (embedding) FROM STDIN WITH (FORMAT BINARY)").format(
                    sql.Identifier(BENCH_TABLE)
                )
                with cur.copy(copy_sql) as copy:
                    copy.set_types(["vector"])
                    for row_vec in corpus:
                        copy.write_row((row_vec,))
            load_sec = time.perf_counter() - t_load_start
            print(f"Loaded {num_vectors:,} rows via binary COPY in {load_sec:.2f}s")

            t_idx_start = time.perf_counter()
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL maintenance_work_mem = '256MB'")
                cur.execute("SET LOCAL max_parallel_maintenance_workers = 0")
                cur.execute(
                    sql.SQL(
                        "CREATE INDEX {} ON {} USING hnsw (embedding vector_cosine_ops) "
                        "WITH (m = {}, ef_construction = {})"
                    ).format(
                        sql.Identifier(BENCH_INDEX),
                        sql.Identifier(BENCH_TABLE),
                        sql.Literal(hnsw_m),
                        sql.Literal(ef_construction),
                    )
                )
            index_build_sec = time.perf_counter() - t_idx_start

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(BENCH_TABLE)))
                cur.execute(
                    "SELECT pg_size_pretty(pg_relation_size(%s)), "
                    "pg_size_pretty(pg_relation_size(%s))",
                    (BENCH_TABLE, BENCH_INDEX),
                )
                table_size, index_size = cur.fetchone()  # type: ignore[misc]
            print(
                f"Built HNSW index in {index_build_sec:.2f}s "
                f"(table={table_size}, index={index_size})"
            )

            query_sql = sql.SQL(
                "SELECT id FROM {} ORDER BY embedding <=> %s::vector LIMIT %s"
            ).format(sql.Identifier(BENCH_TABLE))
            explain_sql = sql.SQL(
                "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
                "SELECT id FROM {} ORDER BY embedding <=> %s::vector LIMIT %s"
            ).format(sql.Identifier(BENCH_TABLE))

            # Exact PostgreSQL Seq Scan baseline (client UX + server DB exec across 20 queries).
            seq_client_ms: list[float] = []
            seq_db_ms: list[float] = []
            seq_hits: list[int] = []
            seq_sample_count = min(20, num_queries)

            for q_lit in query_literals[:seq_sample_count]:
                t0 = time.perf_counter()
                with conn.transaction(), conn.cursor() as cur:
                    cur.execute("SET LOCAL enable_indexscan = off")
                    cur.execute("SET LOCAL enable_bitmapscan = off")
                    cur.execute(query_sql, (q_lit, top_k))
                    cur.fetchall()
                seq_client_ms.append((time.perf_counter() - t0) * 1000.0)

                with conn.transaction(), conn.cursor() as cur:
                    cur.execute("SET LOCAL enable_indexscan = off")
                    cur.execute("SET LOCAL enable_bitmapscan = off")
                    cur.execute(explain_sql, (q_lit, top_k))
                    plan = extract_plan_summary(cur.fetchone()[0][0])  # type: ignore[index]
                seq_db_ms.append(float(plan["execution_time_ms"]))
                seq_hits.append(int(plan["shared_hit_blocks"]))

            seq_db_p50 = percentile(seq_db_ms, 50.0)
            seq_db_p95 = percentile(seq_db_ms, 95.0)
            seq_client_p50 = percentile(seq_client_ms, 50.0)
            seq_client_p95 = percentile(seq_client_ms, 95.0)
            seq_hits_p50 = int(round(percentile([float(x) for x in seq_hits], 50.0)))
            print(
                f"Exact Seq Scan baseline (n={seq_sample_count}): "
                f"DB exec p50={seq_db_p50:.2f}ms (p95={seq_db_p95:.2f}ms), "
                f"client p50={seq_client_p50:.2f}ms"
            )

            sweep_rows: list[dict[str, Any]] = []
            for ef in ef_values:
                for q_lit in query_literals[:5]:
                    with conn.transaction(), conn.cursor() as cur:
                        cur.execute(
                            sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(ef))
                        )
                        cur.execute(query_sql, (q_lit, top_k))
                        cur.fetchall()

                client_latencies: list[float] = []
                retrieved_all: list[list[int]] = []
                for q_lit in query_literals:
                    t0 = time.perf_counter()
                    with conn.transaction(), conn.cursor() as cur:
                        cur.execute(
                            sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(ef))
                        )
                        cur.execute(query_sql, (q_lit, top_k))
                        ids = [int(r[0]) for r in cur.fetchall()]
                    client_latencies.append((time.perf_counter() - t0) * 1000.0)
                    retrieved_all.append(ids)

                # Measure pure PostgreSQL server-side DB exec latency & buffers across all queries.
                db_latencies: list[float] = []
                buffer_hits: list[int] = []
                indexes_seen: set[str] = set()
                seq_scans_seen: set[str] = set()
                for q_lit in query_literals:
                    with conn.transaction(), conn.cursor() as cur:
                        cur.execute(
                            sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(ef))
                        )
                        cur.execute(explain_sql, (q_lit, top_k))
                        plan = extract_plan_summary(cur.fetchone()[0][0])  # type: ignore[index]
                    db_latencies.append(float(plan["execution_time_ms"]))
                    buffer_hits.append(int(plan["shared_hit_blocks"]))
                    indexes_seen.update(plan["indexes_used"])
                    seq_scans_seen.update(plan["seq_scans"])

                # Fixed Exact@5 ground truth guarantees Recall@10 >= Recall@5 monotonically.
                rec5 = compute_ann_recall(retrieved_all, exact_topk, k=5, gt_k=5)
                rec10_of_5 = compute_ann_recall(retrieved_all, exact_topk, k=10, gt_k=5)
                knn10_at_10 = compute_ann_recall(retrieved_all, exact_topk, k=10, gt_k=10)
                assert rec10_of_5 >= rec5 - 1e-12

                db_p50 = percentile(db_latencies, 50.0)
                db_p95 = percentile(db_latencies, 95.0)
                cl_p50 = percentile(client_latencies, 50.0)
                cl_p95 = percentile(client_latencies, 95.0)
                hits_p50 = int(round(percentile([float(x) for x in buffer_hits], 50.0)))
                db_speedup = seq_db_p50 / db_p50 if db_p50 > 0 else 0.0

                row = {
                    "ef_search": ef,
                    "recall@5": round(rec5, 4),
                    "recall@10": round(rec10_of_5, 4),
                    "knn10@10": round(knn10_at_10, 4),
                    "db_p50_ms": round(db_p50, 3),
                    "db_p95_ms": round(db_p95, 3),
                    "db_speedup_vs_seqscan": round(db_speedup, 1),
                    "client_p50_ms": round(cl_p50, 2),
                    "client_p95_ms": round(cl_p95, 2),
                    "shared_hits_p50": hits_p50,
                    "indexes_used": sorted(indexes_seen),
                    "seq_scans": sorted(seq_scans_seen),
                }
                sweep_rows.append(row)
                print(
                    f"  ef={ef:3d}: Recall@5={rec5:.4f} Recall@10={rec10_of_5:.4f} "
                    f"10-NN@10={knn10_at_10:.4f} | DB p50={db_p50:.2f}ms p95={db_p95:.2f}ms "
                    f"({db_speedup:.1f}x DB speedup) | client p50={cl_p50:.2f}ms | "
                    f"hits_p50={hits_p50} idx={sorted(indexes_seen)}"
                )
        finally:
            if not keep_table:
                with conn.transaction(), conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(BENCH_TABLE))
                    )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "note": (
            "Synthetic upper bound: 200 well-separated isotropic clusters are cleaner than "
            "real anisotropic/hubby sentence embeddings."
        ),
        "config": {
            "num_vectors": num_vectors,
            "num_queries": num_queries,
            "dim": dim,
            "top_k": top_k,
            "gt_k_for_recall": 5,
            "distribution": distribution,
            "hnsw_m": hnsw_m,
            "ef_construction": ef_construction,
            "seed": seed,
        },
        "build": {
            "copy_load_seconds": round(load_sec, 2),
            "hnsw_build_seconds": round(index_build_sec, 2),
            "table_size": str(table_size),
            "index_size": str(index_size),
        },
        "seqscan_baseline": {
            "queries_measured": seq_sample_count,
            "db_p50_ms": round(seq_db_p50, 3),
            "db_p95_ms": round(seq_db_p95, 3),
            "client_p50_ms": round(seq_client_p50, 2),
            "client_p95_ms": round(seq_client_p95, 2),
            "shared_hits_p50": seq_hits_p50,
        },
        "ef_sweep": sweep_rows,
    }

    md_lines = [
        f"# Synthetic {num_vectors:,}-Chunk HNSW Upper-Bound Scale Benchmark",
        "",
        "> **Upper-bound caveat:** 200 well-separated centroids with isotropic noise is cleaner "
        "than real sentence embeddings (`all-MiniLM-L6-v2` exhibits anisotropy and hubness), "
        "so recall on this synthetic distribution represents an upper bound.",
        "",
        f"- **Vectors:** {num_vectors:,} x {dim}-d "
        f"(`{distribution}`, `seed={seed}`, L2-normalized)",
        f"- **Queries:** {num_queries} (exact ground truth via NumPy cosine similarity)",
        "- **Metric definitions:** `Recall@5` and `Recall@10` share the fixed `Exact@5` "
        "ground-truth set (guaranteeing `Recall@10 >= Recall@5`); `10-NN@10` reports exact "
        "top-10 overlap (`|ANN@10 ∩ Exact@10| / 10`).",
        f"- **Index:** `hnsw (embedding vector_cosine_ops)` with `m={hnsw_m}`, "
        f"`ef_construction={ef_construction}`",
        f"- **Load & Build:** binary `COPY` in **{load_sec:.2f}s**, "
        f"HNSW build in **{index_build_sec:.2f}s** (table `{table_size}`, index `{index_size}`)",
        f"- **Exact PostgreSQL Seq Scan baseline (n={seq_sample_count}):** "
        f"DB Exec p50 **{seq_db_p50:.2f} ms** (p95 **{seq_db_p95:.2f} ms**, "
        f"`shared_hits_p50={seq_hits_p50}`), client UX p50 **{seq_client_p50:.2f} ms**",
        "",
        "![50k HNSW Recall and DB Exec Latency](scale_50k_recall_latency.svg)",
        "",
        "| `ef_search` | Recall@5 | Recall@10 | 10-NN@10 | DB Exec p50 (ms) | DB Exec p95 (ms) "
        "| DB Speedup vs. Seq Scan | Client p50 (ms, UX) | Shared Hits (p50) | Index Used |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in sweep_rows:
        idx_str = ", ".join(r["indexes_used"]) or "NONE"
        md_lines.append(
            f"| {r['ef_search']} | {r['recall@5']:.4f} | {r['recall@10']:.4f} | "
            f"{r['knn10@10']:.4f} | {r['db_p50_ms']:.2f} | {r['db_p95_ms']:.2f} | "
            f"{r['db_speedup_vs_seqscan']:.1f}x | {r['client_p50_ms']:.2f} | "
            f"{r['shared_hits_p50']} | `{idx_str}` |"
        )
    md_text = "\n".join(md_lines) + "\n"

    svg_text = render_recall_latency_svg(
        sweep_rows,
        num_vectors=num_vectors,
        dim=dim,
        hnsw_m=hnsw_m,
        ef_construction=ef_construction,
        seqscan_db_p50_ms=seq_db_p50,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scale_50k_latest.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    (output_dir / "scale_50k_latest.md").write_text(md_text, encoding="utf-8")
    (output_dir / "scale_50k_recall_latency.svg").write_text(svg_text, encoding="utf-8")
    print("\n" + md_text)
    return payload
