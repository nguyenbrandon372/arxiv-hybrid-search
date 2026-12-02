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
    perturbation L2 norm stays O(cluster_noise) relative to unit centroids (matching realistic
    intra-topic cosine similarities ~0.60-0.75 for 384-d sentence embeddings).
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
    k: int,
) -> float:
    """Mean Recall@k of ANN ID lists against exact top-k neighbor IDs."""
    if len(retrieved_lists) != len(exact_topk):
        raise ValueError("Mismatched query counts between retrieved_lists and exact_topk")
    if len(retrieved_lists) == 0:
        return 0.0

    total = 0.0
    for retrieved, truth in zip(retrieved_lists, exact_topk, strict=True):
        truth_set = {int(x) for x in truth[:k]}
        hits = sum(1 for doc_id in retrieved[:k] if int(doc_id) in truth_set)
        total += hits / k
    return total / len(retrieved_lists)


def render_recall_latency_svg(
    rows: Sequence[dict[str, Any]],
    *,
    num_vectors: int,
    dim: int,
    hnsw_m: int,
    ef_construction: int,
    seqscan_p50_ms: float | None = None,
) -> str:
    """Render a clean two-panel SVG chart: Recall@10 and Latency across ef_search."""
    width, height = 880, 410
    top_y, bot_y = 78, 344
    plot_h = bot_y - top_y
    left_x0, left_x1 = 68, 412
    right_x0, right_x1 = 492, 846
    left_w = left_x1 - left_x0
    right_w = right_x1 - right_x0

    efs = [int(r["ef_search"]) for r in rows]
    rec10 = [float(r["recall@10"]) for r in rows]
    p50_vals = [float(r["p50_ms"]) for r in rows]
    p95_vals = [float(r["p95_ms"]) for r in rows]
    exec_vals = [
        float(r["explain"]["execution_time_ms"])
        if isinstance(r.get("explain"), dict) and "execution_time_ms" in r["explain"]
        else float(r["p50_ms"])
        for r in rows
    ]

    def px(idx: int, x0: float, w: float) -> float:
        if len(rows) <= 1:
            return x0 + w / 2.0
        return x0 + (idx / (len(rows) - 1)) * w

    rec_min = max(0.0, round((min(rec10) - 0.04) * 20) / 20.0)
    rec_max = 1.01

    def sy_rec(val: float) -> float:
        return bot_y - ((val - rec_min) / (rec_max - rec_min)) * plot_h

    lat_max = max(*p95_vals, *p50_vals, *exec_vals, 1.0) * 1.25

    def sy_lat(val: float) -> float:
        return bot_y - (val / lat_max) * plot_h

    subtitle = (
        f"{num_vectors:,} x {dim}-d clustered unit vectors | "
        f"HNSW (m={hnsw_m}, ef_construction={ef_construction})"
        + (f" | Exact Seq Scan p50: {seqscan_p50_ms:.1f} ms" if seqscan_p50_ms else "")
    )
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Arial, sans-serif">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        '  <text x="32" y="30" font-size="17" font-weight="700" fill="#111827">'
        "pgvector 50k HNSW Scale Benchmark (ef_search 16 to 256)</text>",
        f'  <text x="32" y="50" font-size="12" fill="#4b5563">{subtitle}</text>',
        f'  <text x="{(left_x0 + left_x1) / 2:.1f}" y="68" text-anchor="middle" '
        'font-size="13" font-weight="600" fill="#1f2937">ANN Recall@10 vs. ef_search</text>',
        f'  <text x="{(right_x0 + right_x1) / 2:.1f}" y="68" text-anchor="middle" '
        'font-size="13" font-weight="600" fill="#1f2937">HNSW Query Latency (ms) vs. ef_search'
        "</text>",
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
            f'font-size="11" fill="#4b5563">{yv_l:.1f}</text>'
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

    rec_pts = " ".join(f"{px(i, left_x0, left_w):.1f},{sy_rec(v):.1f}" for i, v in enumerate(rec10))
    svg.append(f'  <polyline fill="none" stroke="#16a34a" stroke-width="2.5" points="{rec_pts}"/>')
    for i, val in enumerate(rec10):
        cx, cy = px(i, left_x0, left_w), sy_rec(val)
        svg.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#16a34a"/>')
        y_lbl = cy + 16 if val > 0.99 else cy - 9
        svg.append(
            f'  <text x="{cx:.1f}" y="{y_lbl:.1f}" text-anchor="middle" '
            f'font-size="10.5" font-weight="600" fill="#166534">{val:.3f}</text>'
        )

    p95_pts = " ".join(
        f"{px(i, right_x0, right_w):.1f},{sy_lat(v):.1f}" for i, v in enumerate(p95_vals)
    )
    p50_pts = " ".join(
        f"{px(i, right_x0, right_w):.1f},{sy_lat(v):.1f}" for i, v in enumerate(p50_vals)
    )
    ex_pts = " ".join(
        f"{px(i, right_x0, right_w):.1f},{sy_lat(v):.1f}" for i, v in enumerate(exec_vals)
    )
    svg.append(
        f'  <polyline fill="none" stroke="#d97706" stroke-width="2" '
        f'stroke-dasharray="6,4" points="{p95_pts}"/>'
    )
    svg.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{p50_pts}"/>')
    svg.append(f'  <polyline fill="none" stroke="#7c3aed" stroke-width="2" points="{ex_pts}"/>')
    for i in range(len(rows)):
        cx = px(i, right_x0, right_w)
        svg.append(
            f'  <circle cx="{cx:.1f}" cy="{sy_lat(p95_vals[i]):.1f}" r="3.5" fill="#d97706"/>'
        )
        svg.append(f'  <circle cx="{cx:.1f}" cy="{sy_lat(p50_vals[i]):.1f}" r="4" fill="#2563eb"/>')
        svg.append(
            f'  <circle cx="{cx:.1f}" cy="{sy_lat(exec_vals[i]):.1f}" r="3.5" fill="#7c3aed"/>'
        )

    svg.extend(
        [
            '  <line x1="494" y1="388" x2="518" y2="388" stroke="#d97706" stroke-width="2" '
            'stroke-dasharray="5,3"/>',
            '  <text x="524" y="392" font-size="11" fill="#374151">Client p95</text>',
            '  <line x1="600" y1="388" x2="624" y2="388" stroke="#2563eb" stroke-width="2.5"/>',
            '  <text x="630" y="392" font-size="11" fill="#374151">Client p50</text>',
            '  <line x1="704" y1="388" x2="728" y2="388" stroke="#7c3aed" stroke-width="2"/>',
            '  <text x="734" y="392" font-size="11" fill="#374151">EXPLAIN DB Exec</text>',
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

            seq_latencies: list[float] = []
            seq_sample_count = min(20, num_queries)
            query_sql = sql.SQL(
                "SELECT id FROM {} ORDER BY embedding <=> %s::vector LIMIT %s"
            ).format(sql.Identifier(BENCH_TABLE))

            for q_lit in query_literals[:seq_sample_count]:
                t0 = time.perf_counter()
                with conn.transaction(), conn.cursor() as cur:
                    cur.execute("SET LOCAL enable_indexscan = off")
                    cur.execute("SET LOCAL enable_bitmapscan = off")
                    cur.execute(query_sql, (q_lit, top_k))
                    cur.fetchall()
                seq_latencies.append((time.perf_counter() - t0) * 1000.0)

            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL enable_indexscan = off")
                cur.execute("SET LOCAL enable_bitmapscan = off")
                cur.execute(
                    sql.SQL(
                        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
                        "SELECT id FROM {} ORDER BY embedding <=> %s::vector LIMIT %s"
                    ).format(sql.Identifier(BENCH_TABLE)),
                    (query_literals[0], top_k),
                )
                seq_explain = extract_plan_summary(cur.fetchone()[0][0])  # type: ignore[index]

            seq_p50 = percentile(seq_latencies, 50.0)
            seq_p95 = percentile(seq_latencies, 95.0)
            print(
                f"Exact Seq Scan baseline (n={seq_sample_count}): "
                f"p50={seq_p50:.2f}ms, p95={seq_p95:.2f}ms"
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

                latencies: list[float] = []
                retrieved_all: list[list[int]] = []
                for q_lit in query_literals:
                    t0 = time.perf_counter()
                    with conn.transaction(), conn.cursor() as cur:
                        cur.execute(
                            sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(ef))
                        )
                        cur.execute(query_sql, (q_lit, top_k))
                        ids = [int(r[0]) for r in cur.fetchall()]
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                    retrieved_all.append(ids)

                with conn.transaction(), conn.cursor() as cur:
                    cur.execute(sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(ef)))
                    cur.execute(
                        sql.SQL(
                            "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
                            "SELECT id FROM {} ORDER BY embedding <=> %s::vector LIMIT %s"
                        ).format(sql.Identifier(BENCH_TABLE)),
                        (query_literals[0], top_k),
                    )
                    plan_summary = extract_plan_summary(cur.fetchone()[0][0])  # type: ignore[index]

                rec5 = compute_ann_recall(retrieved_all, exact_topk, k=5)
                rec10 = compute_ann_recall(retrieved_all, exact_topk, k=top_k)
                p50 = percentile(latencies, 50.0)
                p95 = percentile(latencies, 95.0)
                mean_ms = sum(latencies) / len(latencies)
                speedup = seq_p50 / p50 if p50 > 0 else 0.0

                row = {
                    "ef_search": ef,
                    "recall@5": round(rec5, 4),
                    "recall@10": round(rec10, 4),
                    "p50_ms": round(p50, 2),
                    "p95_ms": round(p95, 2),
                    "mean_ms": round(mean_ms, 2),
                    "speedup_vs_seqscan": round(speedup, 2),
                    "explain": plan_summary,
                }
                sweep_rows.append(row)
                print(
                    f"  ef_search={ef:3d}: Recall@10={rec10:.4f} Recall@5={rec5:.4f} "
                    f"p50={p50:.2f}ms p95={p95:.2f}ms ({speedup:.1f}x vs seqscan) "
                    f"indexes={plan_summary['indexes_used']}"
                )
        finally:
            if not keep_table:
                with conn.transaction(), conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(BENCH_TABLE))
                    )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "num_vectors": num_vectors,
            "num_queries": num_queries,
            "dim": dim,
            "top_k": top_k,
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
            "p50_ms": round(seq_p50, 2),
            "p95_ms": round(seq_p95, 2),
            "explain": seq_explain,
        },
        "ef_sweep": sweep_rows,
    }

    md_lines = [
        f"# Synthetic {num_vectors:,}-Chunk HNSW Scale Benchmark",
        "",
        f"- **Vectors:** {num_vectors:,} x {dim}-d "
        f"(`{distribution}`, `seed={seed}`, L2-normalized)",
        f"- **Queries:** {num_queries} (exact ground truth via NumPy cosine similarity)",
        f"- **Index:** `hnsw (embedding vector_cosine_ops)` with `m={hnsw_m}`, "
        f"`ef_construction={ef_construction}`",
        f"- **Load & Build:** binary `COPY` in **{load_sec:.2f}s**, "
        f"HNSW build in **{index_build_sec:.2f}s** (table `{table_size}`, index `{index_size}`)",
        f"- **Exact PostgreSQL Seq Scan baseline:** p50 **{seq_p50:.2f} ms**, "
        f"p95 **{seq_p95:.2f} ms** (`shared_hit={seq_explain['shared_hit_blocks']}`)",
        "",
        "![Recall@10 vs. Latency](scale_50k_recall_latency.svg)",
        "",
        "| `ef_search` | Recall@5 | Recall@10 | p50 (ms) | p95 (ms) | Speedup vs. Seq Scan "
        "| EXPLAIN Exec (ms) | Shared Hits | Index Used |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in sweep_rows:
        ex = r["explain"]
        idx_str = ", ".join(ex["indexes_used"]) or "NONE"
        md_lines.append(
            f"| {r['ef_search']} | {r['recall@5']:.4f} | {r['recall@10']:.4f} | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['speedup_vs_seqscan']:.1f}x | "
            f"{ex['execution_time_ms']:.2f} | {ex['shared_hit_blocks']} | `{idx_str}` |"
        )
    md_text = "\n".join(md_lines) + "\n"

    svg_text = render_recall_latency_svg(
        sweep_rows,
        num_vectors=num_vectors,
        dim=dim,
        hnsw_m=hnsw_m,
        ef_construction=ef_construction,
        seqscan_p50_ms=seq_p50,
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
