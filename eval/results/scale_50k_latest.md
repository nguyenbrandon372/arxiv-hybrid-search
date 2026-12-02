# Synthetic 50,000-Chunk HNSW Upper-Bound Scale Benchmark

> **Upper-bound caveat:** 200 well-separated centroids with isotropic noise is cleaner than real sentence embeddings (`all-MiniLM-L6-v2` exhibits anisotropy and hubness), so recall on this synthetic distribution represents an upper bound.

- **Vectors:** 50,000 x 384-d (`clustered`, `seed=42`, L2-normalized)
- **Queries:** 100 (exact ground truth via NumPy cosine similarity)
- **Metric definitions:** `5-NN@5` (`|ANN@5 ∩ Exact@5| / 5`) and `10-NN@10` (`|ANN@10 ∩ Exact@10| / 10`). Because pgvector HNSW re-sorts all visited candidates by exact cosine distance, any visited `Exact@5` neighbor is guaranteed to rank in positions 1–5, making `Recall@10` of `Exact@5` identically equal to `5-NN@5`.
- **Index:** `hnsw (embedding vector_cosine_ops)` with `m=16`, `ef_construction=64`
- **Load & Build:** binary `COPY` in **0.25s**, HNSW build in **8.03s** (table `79 MB`, index `98 MB`)
- **Exact PostgreSQL Seq Scan baseline (same n=100 queries):** DB Exec p50 **18.83 ms** (p95 **19.98 ms**, `shared_hits_p50=4495`), client UX p50 **17.81 ms**

![50k HNSW Recall and DB Exec Latency](scale_50k_recall_latency.svg)

| `ef_search` | 5-NN@5 | 10-NN@10 | DB Exec p50 (ms) | DB Exec p95 (ms) | DB Speedup vs. Seq Scan | Client p50 (ms, UX) | Shared Hits (p50) | Index Used |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 16 | 0.9460 | 0.9380 | 0.20 | 0.30 | 96.1x | 1.74 | 336 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 32 | 0.9880 | 0.9870 | 0.22 | 0.31 | 84.3x | 1.33 | 404 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 64 | 0.9980 | 0.9990 | 0.34 | 0.48 | 56.1x | 1.36 | 478 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 128 | 1.0000 | 1.0000 | 0.36 | 0.53 | 52.0x | 1.56 | 600 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 200 | 1.0000 | 1.0000 | 0.45 | 0.64 | 42.0x | 1.68 | 738 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 256 | 1.0000 | 1.0000 | 0.58 | 0.83 | 32.5x | 1.71 | 966 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
