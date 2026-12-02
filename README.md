# pgvector-app — arXiv CS ETL, Hybrid Search & Evaluation

End-to-end arXiv Computer Science ingestion pipeline, PostgreSQL hybrid search engine (`tsvector` + `pgvector` HNSW fused with Reciprocal Rank Fusion), FastAPI service, and IR evaluation harness.

## Architecture

```mermaid
flowchart LR
    A["arXiv Atom API"] -->|"Rate-limited fetch + cache"| B["Extract (data/raw/)"]
    B --> C["Transform (Clean, Chunk, SHA-256)"]
    C -->|"Skip unchanged docs"| D["Embed (all-MiniLM-L6-v2, 384d)"]
    D -->|"Transactional UPSERT + COPY"| E[("PostgreSQL 16 + pgvector")]
    E -->|"GIN search_tsv + HNSW embedding"| F["HybridSearcher (FTS / Vector / RRF)"]
    F --> G["CLI (scripts/search_cli.py)"]
    F --> H["FastAPI (/search, /ingest, /documents, /stats)"]
    F --> I["Eval & Sweep (Recall@K, MRR, nDCG, EXPLAIN)"]
```

## Key Features

- **Idempotent SQL Migrations (`sql/`):**
  - `001_init.sql` — Enables `vector`, creates `documents`, `chunks` (`tsv` generated `TSVECTOR` + `VECTOR(384)` HNSW index), and `ingestion_runs`.
  - `002_fts_weighted_tsv.sql` — Additive migration adding trigger-maintained `chunks.search_tsv` weighted with `setweight(title, 'A') || setweight(content, 'B')` and a dedicated GIN index (`idx_chunks_search_tsv`).
- **Incremental ETL (`src/app/extract.py`, `transform.py`, `embed.py`, `load.py`, `pipeline.py`):**
  - Polite arXiv API rate limiting (`3.0s`), retry/backoff on `429`/`5xx`, and raw XML + JSONL snapshots under `data/raw/` for offline replay.
  - Overlapping boundary-aware chunking and SHA-256 content hashing that skips both embedding and DB writes for unchanged papers.
  - Transactional batched `documents` `UPSERT`, atomic chunk replacement on updates, bulk PostgreSQL `COPY` into `chunks`, and audit logging in `ingestion_runs`.
- **Hybrid Retrieval (`src/app/search.py`):**
  - `fts` (title-weighted `search_tsv` with strict-`AND` + relaxed-`OR` fallback and `ts_headline` snippets), `vector` (HNSW cosine similarity with transaction-scoped `hnsw.ef_search`), and single-CTE `hybrid` Reciprocal Rank Fusion (`RRF`).
  - Metadata filtering (`categories`, `published_after`, `published_before`) and optional document-level deduplication.
- **Interfaces & Observability:**
  - Terminal CLI ([scripts/search_cli.py](scripts/search_cli.py)) and FastAPI HTTP service ([src/app/api.py](src/app/api.py)) with OpenAPI docs at `/docs`.
  - Reproducible IR evaluation ([eval/run_eval.py](eval/run_eval.py)) and hyperparameter + `EXPLAIN (ANALYZE, BUFFERS)` profiler ([eval/sweep.py](eval/sweep.py)).

---

## Quickstart

### Option A — Full Stack in Two Commands (Docker Compose)
Requires **Docker Desktop** and **Git**:

```powershell
Copy-Item .env.example .env
docker compose up -d --build
```

This starts PostgreSQL (`pgvector/pgvector:pg16`), automatically applies SQL migrations (`001_init.sql`, `002_fts_weighted_tsv.sql`), and launches the FastAPI service on **http://127.0.0.1:8000** (interactive Swagger docs at **http://127.0.0.1:8000/docs**).

### Option B — Local Python Environment (ETL, CLI, Eval & Dev)
Requires **Python 3.11+**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts/init_db.py
```

### Ingest arXiv CS Papers

```powershell
# Live fetch (rate-limited, cached to data/raw/)
python scripts/run_ingest.py --query "cat:cs.AI OR cat:cs.CL OR cat:cs.LG OR cat:cs.IR OR cat:cs.DB" --max-results 100 --page-size 100

# Offline replay from a cached snapshot (verifies skip-if-unchanged)
python scripts/run_ingest.py --cache-dir data/raw/<snapshot_dir>
```

### Search via CLI or FastAPI

```powershell
# CLI hybrid search
python scripts/search_cli.py "workload-adaptive HNSW vector indexes" --mode hybrid --top-k 5 --dedupe-docs

# Or run the API locally outside Docker
python scripts/run_api.py --host 127.0.0.1 --port 8000
```

Example HTTP requests:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/stats

curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "REWEAVE HNSW index", "mode": "hybrid", "top_k": 5, "dedupe_docs": true}'

curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"query": "cat:cs.IR", "max_results": 5}'

curl http://127.0.0.1:8000/documents/2611.16060
curl "http://127.0.0.1:8000/ingestion-runs?limit=10"
```

---

## Small-Corpus Baseline Evaluation (671 Docs / 1,908 Chunks)

> **Scale caveat:** The numbers below are a **small-corpus baseline** measured on **671 ingested arXiv CS papers (1,908 chunks)** across `cs.AI`, `cs.CL`, `cs.LG`, `cs.IR`, and `cs.DB` with 40 benchmark queries ([eval/queries.jsonl](eval/queries.jsonl), `sentence-transformers/all-MiniLM-L6-v2`, warm embedder, uncached per-query end-to-end latency). At ~1.9k chunks, HNSW behaves close to a linear scan (for example, PostgreSQL's cost estimator flips to `Seq Scan` at `ef_search=128`), so true ANN `ef_search` recall-vs-latency tradeoffs will only be fully exercised once the corpus scales to 50k–100k+ chunks.

### Progression Across Improvements

| Stage | Mode | Recall@5 | MRR@5 | nDCG@5 | Recall@10 | nDCG@10 | p50 (ms) | p95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`AND`-only FTS, `rrf_k=60`) | `fts` | 0.4396 | 0.4750 | 0.4499 | 0.4396 | 0.4499 | 27.7 | 35.4 |
| | `vector` | 0.8971 | 0.8842 | 0.8539 | 0.9729 | 0.8863 | 56.8 | 72.7 |
| | `hybrid` | 0.8971 | 0.9300 | 0.8881 | 0.9729 | 0.9205 | 53.0 | 72.7 |
| **+ Weighted `search_tsv` & `OR` Fallback** | `fts` | 0.9346 | 0.9521 | 0.9230 | 0.9687 | 0.9401 | 32.4 | 45.0 |
| | `hybrid` | 0.9771 | 0.9625 | 0.9599 | 0.9771 | 0.9599 | 65.3 | 79.3 |
| **+ HNSW Plan Fix & Tuned RRF** (`ef=128`, `k=20`, `2:1`) | `hybrid` | **0.9771** | **0.9750** | **0.9671** | **0.9917** | **0.9716** | 66.4 | 81.5 |

### Per-Category Breakdown (`@5`, Tuned)

| Category | n | `fts` R@5 / nDCG@5 | `vector` R@5 / nDCG@5 | `hybrid` R@5 / nDCG@5 |
| :--- | :---: | :---: | :---: | :---: |
| `acronym` | 12 | **1.0000 / 1.0000** | 1.0000 / 0.8859 | **1.0000 / 1.0000** |
| `lexical` | 4 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| `hybrid` | 3 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| `semantic` | 12 | 1.0000 / 0.9276 | 0.9167 / 0.8656 | **1.0000 / 1.0000** |
| `multi_doc` | 9 | 0.7093 / 0.7544 | 0.6537 / 0.6821 | **0.8982 / 0.8538** |

### Illustrative RRF Reconciliation Cases (Live `POST /search` API)

> **Note:** The 5 queries below are **illustrative hand-picked disagreement cases** from [eval/queries.jsonl](eval/queries.jsonl)—not a statistical significance test—showing qualitatively how RRF behaves when `fts` and `vector` rank the same target paper differently. Parameters (`ef_search=64`, `rrf_k=20`, `vec_weight=1.0`, `fts_weight=1.5`) were selected from the [eval/sweep.py](eval/sweep.py) grid over `rrf_k ∈ {10, 20, 40, 60, 100}` and `(vec_weight, fts_weight) ∈ {(1.0,1.0), (1.5,1.0), (1.0,1.5), (2.0,1.0), (1.0,2.0)}` (`1.0:1.5` won at `ef_search=64` where HNSW stays active; `2.0:1.0` won at `ef_search=128`).

| Query ID | Target Paper | Query | `fts` Rank | `vector` Rank | `hybrid` Rank | What RRF Did |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `q19` | `2611.29255` | `NoeVera` | **#1** | #3 | **#1** | Lexical precision rescues novel acronym |
| `q32` | `2611.26919` | `migrating search queries to a new embedding model without reindexing the whole corpus` | #3 | **#1** | **#1** | Dense semantic match rescues paraphrase |
| `q07` | `2611.37936` | `editing neural network parameters directly without gradient descent` | **#1** | #7 | **#1** | Preserves exact lexical hit despite dense drift |
| `q13` | `2611.37957` | `LLM agents delegating tool calls and navigating knowledge graphs` | #6 | #7 | **#4** | Consensus lift promotes doc into top-5 |
| `q15` | `2611.37867` | `online learning under stochastic requests abstention and conformal calibration` | >10 | **#1** | **#4** | Vector recall recovers FTS top-10 miss |

### Query-Plan Profiling (`EXPLAIN (ANALYZE, BUFFERS)`)
- On this 1,908-chunk corpus, isolating `vec_raw` to single-key `ORDER BY c.embedding <=> %s::vector LIMIT %s` eliminated `Seq Scan` on `chunks` at `ef_search=64`, engaging `Index Scan(idx_chunks_embedding_hnsw)` alongside `Bitmap Index Scan(idx_chunks_search_tsv)` and reducing `vector` DB execution time from **9–14 ms** (6,686 buffer hits) down to **1.1–2.5 ms** (1,235–1,693 buffer hits). At `ef_search=128`, PostgreSQL's planner still prefers `Seq Scan` at ~1.9k rows; see the 50k scale benchmark below for true HNSW scaling.

---

## Synthetic 50k-Chunk HNSW Scale Benchmark (`ef_search` 16 → 256)

To stress-test pgvector HNSW beyond the small 1,908-chunk arXiv corpus without polluting application tables, [eval/bench_scale.py](eval/bench_scale.py) creates an isolated `bench_chunks_50k` table, loads **50,000 × 384-d** clustered L2-normalized vectors (`200` random topic centroids, per-coordinate noise $0.75/\sqrt{384}$ yielding MiniLM-like intra-topic cosine similarities ~0.64, `seed=42`) via binary `COPY` (**0.33s**), builds `hnsw (embedding vector_cosine_ops)` (`m=16, ef_construction=64`, **8.23s**, table `79 MB`, index `98 MB`), and sweeps `hnsw.ef_search` across 100 queries against exact NumPy + PostgreSQL `Seq Scan` ground truth:

![50k HNSW Recall and Latency](eval/results/scale_50k_recall_latency.svg)

| `ef_search` | Recall@5 | Recall@10 | Client p50 (ms) | Client p95 (ms) | Speedup vs. Seq Scan (`18.65 ms`) | `EXPLAIN` DB Exec (ms) | Shared Hits | Index Used |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 16 | 0.9180 | 0.9070 | 1.47 | 1.72 | **12.7x** | 0.29 | 328 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 32 | 0.9780 | 0.9770 | 1.45 | 1.87 | **12.9x** | 0.23 | 378 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 64 | 0.9880 | 0.9890 | 1.52 | 2.08 | **12.3x** | 0.28 | 445 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 128 | **1.0000** | **1.0000** | 1.47 | 1.83 | **12.7x** | 0.37 | 569 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 200 | 1.0000 | 1.0000 | 1.52 | 1.91 | **12.3x** | 0.47 | 726 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 256 | 1.0000 | 1.0000 | 1.72 | 2.20 | **10.8x** | 0.86 | 1432 | `Index Scan(idx_bench_chunks_50k_hnsw)` |

Key takeaways at 50k chunks:
- PostgreSQL stays on `Index Scan(idx_bench_chunks_50k_hnsw)` across every `ef_search` from `16` through `256` (zero `Seq Scans`), delivering **11–13x** wall-clock speedup over exact `Seq Scan` (`18.65 ms` p50, `2,726` buffer hits) and **20–65x** faster pure DB execution (`0.23–0.86 ms`).
- `ef_search=64` achieves **0.9890 Recall@10** at `0.28 ms` DB exec (`445` buffer hits); `ef_search=128` reaches **1.0000 Recall@10** at `0.37 ms` DB exec (`569` buffer hits).
- `docker-compose.yml` sets `shm_size: 512m` on `db` so parallel PostgreSQL index builds do not hit Docker's default 64 MB `/dev/shm` ceiling.

Re-run all benchmarks anytime:

```powershell
python eval/run_eval.py --modes fts vector hybrid --ks 5 10
python eval/sweep.py
python eval/bench_scale.py --num-vectors 50000 --num-queries 100
```

---

## Development & Testing

```powershell
ruff check .
ruff format --check .
pytest -v
```

> **Note on `ingestion_runs` IDs in local dev:** Integration tests in `tests/` clean up their synthetic rows via `DELETE` against the configured `DATABASE_URL`. Because PostgreSQL `BIGSERIAL` sequences do not rewind on `DELETE`, local test runs create expected gaps in `ingestion_runs.id`. Point `DATABASE_URL` to a dedicated test database when running `pytest` against a shared or production instance.

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs Ruff lint/format checks, SQL migrations, and the full `pytest` suite against a live `pgvector/pgvector:pg16` service container on every push and pull request.

## Project Layout

```text
├── .github/workflows/ci.yml   # GitHub Actions CI with pgvector:pg16 service
├── Dockerfile                 # Lean CPU-PyTorch FastAPI container image
├── docker-compose.yml         # Full local stack: pgvector:pg16 + FastAPI api
├── sql/                       # Ordered idempotent SQL migrations (001, 002)
├── src/app/                   # Core ETL, search, eval metrics, and FastAPI app
├── scripts/                   # CLI entrypoints (init_db, run_ingest, search_cli, run_api)
├── eval/                      # Benchmark queries (queries.jsonl), runner, sweep & results
└── tests/                     # Unit + PostgreSQL/pgvector + FastAPI integration tests
```
