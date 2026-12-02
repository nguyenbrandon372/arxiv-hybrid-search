# Synthetic 50,000-Chunk HNSW Scale Benchmark

- **Vectors:** 50,000 x 384-d (`clustered`, `seed=42`, L2-normalized)
- **Queries:** 100 (exact ground truth via NumPy cosine similarity)
- **Index:** `hnsw (embedding vector_cosine_ops)` with `m=16`, `ef_construction=64`
- **Load & Build:** binary `COPY` in **0.33s**, HNSW build in **8.23s** (table `79 MB`, index `98 MB`)
- **Exact PostgreSQL Seq Scan baseline:** p50 **18.65 ms**, p95 **19.27 ms** (`shared_hit=2726`)

![Recall@10 vs. Latency](scale_50k_recall_latency.svg)

| `ef_search` | Recall@5 | Recall@10 | p50 (ms) | p95 (ms) | Speedup vs. Seq Scan | EXPLAIN Exec (ms) | Shared Hits | Index Used |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 16 | 0.9180 | 0.9070 | 1.47 | 1.72 | 12.7x | 0.29 | 328 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 32 | 0.9780 | 0.9770 | 1.45 | 1.87 | 12.9x | 0.23 | 378 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 64 | 0.9880 | 0.9890 | 1.52 | 2.08 | 12.3x | 0.28 | 445 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 128 | 1.0000 | 1.0000 | 1.47 | 1.83 | 12.7x | 0.37 | 569 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 200 | 1.0000 | 1.0000 | 1.52 | 1.91 | 12.3x | 0.47 | 726 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 256 | 1.0000 | 1.0000 | 1.72 | 2.20 | 10.8x | 0.86 | 1432 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
