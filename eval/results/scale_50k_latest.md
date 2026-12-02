# Synthetic 50,000-Chunk HNSW Upper-Bound Scale Benchmark

> **Upper-bound caveat:** 200 well-separated centroids with isotropic noise is cleaner than real sentence embeddings (`all-MiniLM-L6-v2` exhibits anisotropy and hubness), so recall on this synthetic distribution represents an upper bound.

- **Vectors:** 50,000 x 384-d (`clustered`, `seed=42`, L2-normalized)
- **Queries:** 100 (exact ground truth via NumPy cosine similarity)
- **Metric definitions:** `Recall@5` and `Recall@10` share the fixed `Exact@5` ground-truth set (guaranteeing `Recall@10 >= Recall@5`); `10-NN@10` reports exact top-10 overlap (`|ANN@10 ∩ Exact@10| / 10`).
- **Index:** `hnsw (embedding vector_cosine_ops)` with `m=16`, `ef_construction=64`
- **Load & Build:** binary `COPY` in **0.33s**, HNSW build in **8.46s** (table `79 MB`, index `98 MB`)
- **Exact PostgreSQL Seq Scan baseline (n=20):** DB Exec p50 **18.67 ms** (p95 **19.23 ms**, `shared_hits_p50=2718`), client UX p50 **18.40 ms**

![50k HNSW Recall and DB Exec Latency](scale_50k_recall_latency.svg)

| `ef_search` | Recall@5 | Recall@10 | 10-NN@10 | DB Exec p50 (ms) | DB Exec p95 (ms) | DB Speedup vs. Seq Scan | Client p50 (ms, UX) | Shared Hits (p50) | Index Used |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 16 | 0.9200 | 0.9200 | 0.9090 | 0.25 | 0.34 | 75.6x | 1.52 | 342 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 32 | 0.9680 | 0.9680 | 0.9670 | 0.28 | 0.43 | 65.4x | 1.47 | 402 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 64 | 0.9880 | 0.9880 | 0.9890 | 0.35 | 0.52 | 53.0x | 1.51 | 478 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 128 | 1.0000 | 1.0000 | 1.0000 | 0.41 | 0.61 | 45.4x | 1.60 | 602 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 200 | 1.0000 | 1.0000 | 1.0000 | 0.54 | 0.73 | 34.5x | 1.68 | 744 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 256 | 1.0000 | 1.0000 | 1.0000 | 0.62 | 0.89 | 29.8x | 2.09 | 971 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
