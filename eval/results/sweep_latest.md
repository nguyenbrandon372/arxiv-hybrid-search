# Hyperparameter Sweep & EXPLAIN (ANALYZE, BUFFERS) Report

- **Generated:** 2026-12-01T11:55:44.511385+00:00
- **Queries:** 40 (`eval\queries.jsonl`)
- **Best tuned config:** `ef_search=128`, `rrf_k=20`, `vec_weight=2.0`, `fts_weight=1.0`

## 1. `hnsw.ef_search` Sweep (Uncached End-to-End Latency)

| Mode | `ef_search` | Recall@5 | MRR@5 | nDCG@5 | Recall@10 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector` | 16 | 0.8388 | 0.8508 | 0.8105 | 0.9146 | 45.1 | 59.2 |
| `hybrid` | 16 | 0.9687 | 0.9500 | 0.9451 | 0.9917 | 59.7 | 68.7 |
| `vector` | 40 | 0.8721 | 0.8592 | 0.8289 | 0.9479 | 45.8 | 59.5 |
| `hybrid` | 40 | 0.9771 | 0.9500 | 0.9506 | 0.9771 | 61.9 | 75.0 |
| `vector` | 64 | 0.8721 | 0.8592 | 0.8289 | 0.9479 | 48.7 | 61.2 |
| `hybrid` | 64 | 0.9771 | 0.9500 | 0.9506 | 0.9771 | 60.1 | 69.4 |
| `vector` | 128 | 0.8971 | 0.8842 | 0.8539 | 0.9729 | 60.9 | 73.5 |
| `hybrid` | 128 | 0.9771 | 0.9625 | 0.9599 | 0.9771 | 65.8 | 88.8 |
| `vector` | 200 | 0.8971 | 0.8842 | 0.8539 | 0.9729 | 56.4 | 69.0 |
| `hybrid` | 200 | 0.9771 | 0.9625 | 0.9599 | 0.9771 | 64.0 | 88.3 |

## 2. Top 10 RRF Configurations (`rrf_k` x `vec_weight` / `fts_weight`)

| `rrf_k` | `vec_w` | `fts_w` | Recall@5 | MRR@5 | nDCG@5 | Recall@10 | nDCG@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 2.0 | 1.0 | 0.9771 | 0.9750 | 0.9671 | 0.9917 | 0.9716 |
| 10 | 2.0 | 1.0 | 0.9771 | 0.9750 | 0.9663 | 0.9917 | 0.9714 |
| 40 | 2.0 | 1.0 | 0.9771 | 0.9750 | 0.9663 | 0.9771 | 0.9663 |
| 60 | 2.0 | 1.0 | 0.9771 | 0.9750 | 0.9663 | 0.9771 | 0.9663 |
| 100 | 2.0 | 1.0 | 0.9771 | 0.9750 | 0.9663 | 0.9771 | 0.9663 |
| 20 | 1.0 | 1.5 | 0.9771 | 0.9625 | 0.9619 | 0.9771 | 0.9619 |
| 40 | 1.0 | 1.5 | 0.9771 | 0.9625 | 0.9614 | 0.9771 | 0.9614 |
| 10 | 1.0 | 1.5 | 0.9771 | 0.9625 | 0.9612 | 0.9771 | 0.9612 |
| 100 | 1.0 | 1.0 | 0.9771 | 0.9625 | 0.9609 | 0.9771 | 0.9609 |
| 40 | 1.0 | 1.0 | 0.9771 | 0.9625 | 0.9599 | 0.9771 | 0.9599 |

## 3. Tuned End-to-End Benchmark (Uncached Latency)

| Mode | Recall@5 | MRR@5 | nDCG@5 | Recall@10 | MRR@10 | nDCG@10 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fts` | 0.9346 | 0.9521 | 0.9230 | 0.9687 | 0.9521 | 0.9401 | 29.9 | 43.5 |
| `vector` | 0.8971 | 0.8842 | 0.8539 | 0.9729 | 0.8877 | 0.8863 | 59.9 | 70.4 |
| `hybrid` | 0.9771 | 0.9750 | 0.9671 | 0.9917 | 0.9750 | 0.9716 | 70.4 | 83.6 |

## 4. Per-Category Breakdown (Tuned, `@5`)

| Category | n | `fts` R@5 / nDCG@5 | `vector` R@5 / nDCG@5 | `hybrid` R@5 / nDCG@5 |
| --- | ---: | --- | --- | --- |
| `acronym` | 12 | 1.0000 / 1.0000 | 1.0000 / 0.8859 | 1.0000 / 1.0000 |
| `hybrid` | 3 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| `lexical` | 4 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| `multi_doc` | 9 | 0.7093 / 0.7544 | 0.6537 / 0.6821 | 0.8982 / 0.8538 |
| `semantic` | 12 | 1.0000 / 0.9276 | 0.9167 / 0.8656 | 1.0000 / 1.0000 |

## 5. `EXPLAIN (ANALYZE, BUFFERS)` Index Usage & DB Execution Time

| Probe | Mode | Plan (ms) | Exec (ms) | Shared Hit | Shared Read | Indexes Used | Seq Scans |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `acronym` | `fts` | 4.33 | 1.24 | 80 | 0 | Bitmap Index Scan(idx_chunks_search_tsv), Index Only Scan(documents_pkey), Index Scan(chunks_pkey), Index Scan(documents_pkey) | — |
| `acronym` | `vector` | 0.46 | 8.47 | 12574 | 0 | Index Scan(chunks_pkey), Index Scan(documents_pkey) | chunks |
| `acronym` | `hybrid` | 1.35 | 12.45 | 12606 | 0 | Bitmap Index Scan(idx_chunks_search_tsv), Index Only Scan(documents_pkey), Index Scan(chunks_pkey), Index Scan(documents_pkey) | chunks |
| `semantic` | `fts` | 1.11 | 11.16 | 4211 | 0 | Bitmap Index Scan(idx_chunks_search_tsv), Index Only Scan(documents_pkey), Index Scan(chunks_pkey), Index Scan(documents_pkey) | — |
| `semantic` | `vector` | 0.40 | 11.98 | 12574 | 0 | Index Scan(chunks_pkey), Index Scan(documents_pkey) | chunks |
| `semantic` | `hybrid` | 1.46 | 14.64 | 16767 | 0 | Bitmap Index Scan(idx_chunks_search_tsv), Index Only Scan(documents_pkey), Index Scan(chunks_pkey), Index Scan(documents_pkey) | chunks |
| `multi_doc` | `fts` | 0.98 | 11.14 | 5180 | 0 | Bitmap Index Scan(idx_chunks_search_tsv), Index Only Scan(documents_pkey), Index Scan(chunks_pkey), Index Scan(documents_pkey) | — |
| `multi_doc` | `vector` | 0.47 | 6.46 | 12574 | 0 | Index Scan(chunks_pkey), Index Scan(documents_pkey) | chunks |
| `multi_doc` | `hybrid` | 1.46 | 20.61 | 17610 | 0 | Bitmap Index Scan(idx_chunks_search_tsv), Index Only Scan(documents_pkey), Index Scan(chunks_pkey), Index Scan(documents_pkey) | chunks |
