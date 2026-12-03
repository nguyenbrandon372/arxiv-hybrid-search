# pgvector-app — arXiv CS ETL, Hybrid Search & Grounded RAG

End-to-end arXiv Computer Science ingestion pipeline, PostgreSQL hybrid search engine (`tsvector` + `pgvector` HNSW fused with Reciprocal Rank Fusion), grounded local RAG service with sentence-level NLI citation verification, Streamlit comparison UI, and reproducible IR evaluation harness.

## Results at a Glance

| Metric | Measured Result | Scope / Evidence |
| :--- | :--- | :--- |
| **Hybrid Retrieval `nDCG@5`** | **0.9419** (150-query) · **1.0000** (10-query held-out) | 671 arXiv CS papers / 1,908 chunks (`rrf_k=20`, `1.0:1.5`, `ef_search=64`) |
| **50k HNSW ANN Speedup** | **56.1×** at 0.998 5-NN@5 (**52.0×** at 1.000) | Isolated 50k × 384-d synthetic upper-bound DB exec (`0.34 ms` vs `18.83 ms` Seq Scan) |
| **RAG Faithfulness / Support Rate** | **84.2% audited** (`4.0%` hallucinations, `n=177`) · **70.6%** NLI (`90.9%` held-out) | All 177 sentences hand-labeled ([nli_audit_83.jsonl](eval/nli_audit_83.jsonl), [nli_audit_supported_rest.jsonl](eval/nli_audit_supported_rest.jsonl)); windowed + multi-cite NLI @ `thr=0.30` |
| **Unanswerable Abstention** | **100.0%** (`20/20` eval + `10/10` held-out) · **3.3%** false abstention | `qwen2.5:7b-instruct` across 15 CS near-misses + 15 off-topic queries |
| **Stage p95 Latency** | **82 ms** retrieve · **2.65 s** generate · **275 ms** NLI check | Hybrid search (`k=6`), Ollama RTX 5060 GPU, DeBERTa-v3-small CPU (`n=170`) |

## Architecture

```mermaid
flowchart LR
    A["arXiv Atom API"] -->|"Rate-limited fetch + cache"| B["Extract (data/raw/)"]
    B --> C["Transform (Clean, Chunk, SHA-256)"]
    C -->|"Skip unchanged docs"| D["Embed (all-MiniLM-L6-v2, 384d)"]
    D -->|"Transactional UPSERT + COPY"| E[("PostgreSQL 16 + pgvector")]
    E -->|"GIN search_tsv + HNSW embedding"| F["HybridSearcher (FTS / Vector / RRF)"]
    F --> G["CLI (scripts/search_cli.py)"]
    F --> H["FastAPI (/search, /answer, /ingest, /documents, /stats)"]
    F --> I["Streamlit UI (app/streamlit_app.py)"]
    F --> J["Eval & Sweep (Recall@K, MRR, nDCG, RAG + NLI)"]
```

## Engineering Decisions & Negative Results

Every architectural choice was gated by an offline measurement before shipping:

- **Cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) — No-Ship:** Oracle ceiling analysis showed only `+0.0368` (`@10`) / `+0.0514` (`@20`) headroom on 150 queries. Paired 10,000-sample bootstrap tests showed pure reranking wasn't statistically significant (`CI [-0.0114, +0.0349]`), and the best 50/50 blend added **+106 ms p95 (+131%)** for only `+0.0039` on the target multi-doc subset.
- **ONNX int8 optimization — Ruled Out:** Paired `top-20 − top-10` rerank delta was **`-0.0001`** (`CI [-0.0076, +0.0062]`), proving wider candidate pools added zero quality gain.
- **`qwen2.5:3b-instruct` — Rejected:** Under Ollama JSON-schema constrained decoding, 3B emitted degenerate `abstained=false, sentences=[]` payloads on 3/3 probe queries; `qwen2.5:7b-instruct` followed the schema cleanly at ~47 tok/s in 8 GB VRAM.
- **RRF weights (`rrf_k=20`, `vec=1.0`, `fts=1.5`) — Kept:** Grid sweep across 150 queries showed shifting to `2.0:1.0` lifted `hard_cross_domain` to `1.0000` at the cost of dropping exact `acronym` `nDCG@5` from `1.0000` → `0.9167`.
- **Prepending the query to NLI hypotheses — Rejected:** On a 50/50 held-out real-sentence split, prepending the user query to hypotheses dropped held-out F1 from `0.686` → `0.554` and let 3/5 genuine hallucinations score `>0.90`; windowed + joined multi-citation premises lifted held-out F1 from `0.280` → **`0.686`** while catching 4/5 genuine hallucinations.
- **`strict=false` default on `POST /answer` — Kept:** `strict=True` drops sentences the NLI checker cannot verify. On held-out real sentences the checker catches ~73% of unsupported sentences (`TNR 0.727`, `n=11` negatives) but also rejects ~44% of correct ones, so strict mode abstains on 31% of answerable queries. It is opt-in and intended for high-precision use cases.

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
- **Grounded RAG & NLI Citation Verification (`src/app/llm.py`, `src/app/rag.py`):**
  - Local Ollama `/api/chat` client (`qwen2.5:7b-instruct`, explicit `num_ctx=4096`, `keep_alive="30m"`, `temperature=0`, `seed=42`, context-window warning, plus `FakeLLM` for offline tests).
  - Per-request JSON schema restricting citations to `S1..Sk`, followed by sentence-level entailment verification with `cross-encoder/nli-deberta-v3-small` (`supported` / `unsupported` / `uncited` / `invalid`) and optional `strict=true` filtering via `POST /answer`.
- **Interfaces & Observability:**
  - Terminal CLI ([scripts/search_cli.py](scripts/search_cli.py)), FastAPI HTTP service ([src/app/api.py](src/app/api.py)) with OpenAPI docs at `/docs`, and side-by-side Streamlit comparison UI ([app/streamlit_app.py](app/streamlit_app.py)).
  - Reproducible IR evaluation ([eval/run_eval.py](eval/run_eval.py)) and hyperparameter + `EXPLAIN (ANALYZE, BUFFERS)` profiler ([eval/sweep.py](eval/sweep.py)).

---

## Quickstart

### Option A — One-Command Full-Stack Demo (Docker Compose)
Requires **Docker Desktop** and **Git** (and optionally local [Ollama](https://ollama.com) with `ollama pull qwen2.5:7b-instruct` for the RAG Answer tab and `POST /answer`):

```powershell
Copy-Item .env.example .env
docker compose up -d --build
```

This single command starts:
1. **PostgreSQL 16 + pgvector (`db`):** Applies SQL migrations (`001_init.sql`, `002_fts_weighted_tsv.sql`) with `shm_size: 512m`.
2. **FastAPI service (`api`, http://127.0.0.1:8000/docs):** On an empty database, [scripts/seed_demo.py](scripts/seed_demo.py) automatically embeds and loads **25 showcase arXiv CS papers** from [data/demo_seed/papers.jsonl](data/demo_seed/papers.jsonl) (~2 s, offline, skipped automatically if the DB already has documents).
3. **Streamlit comparison & RAG UI (`ui`, http://127.0.0.1:8501):** Launches both the 3-column Search Comparison tab (with Eval Mode) and the Grounded Answer (RAG) tab.

> **Demo corpus note:** The compose demo seeds **25 showcase papers** for a fast offline start. Benchmark numbers in this README come from the full **671-paper corpus**.

Both containers configure `extra_hosts: ["host.docker.internal:host-gateway"]` (so Linux and Windows/macOS Docker hosts both resolve cleanly) and default to `OLLAMA_HOST=http://host.docker.internal:11434`. On the host, ensure Ollama listens on all interfaces (`OLLAMA_HOST=0.0.0.0:11434 ollama serve`) so container requests reach it.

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

curl -X POST http://127.0.0.1:8000/answer \
  -H "Content-Type: application/json" \
  -d '{"query": "How does REWEAVE improve HNSW indexes?", "k": 6, "strict": false}'

curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"query": "cat:cs.IR", "max_results": 5}'

curl http://127.0.0.1:8000/documents/2611.16060
curl "http://127.0.0.1:8000/ingestion-runs?limit=10"
```

---

## Demo (Streamlit Side-by-Side Comparison UI)

Compare **FTS**, **pgvector**, and **RRF Hybrid** live on the same query with tunable `k`, `ef_search`, `RRF k`, and weights. Each query is embedded once and reused for both Vector and Hybrid; queries matching [eval/queries.jsonl](eval/queries.jsonl) automatically activate **Eval Mode** (`✅` ground-truth badges and per-column `nDCG@5`), alongside per-column DB latency, `fts # · vec #` rank provenance, cross-column overlap pills, and `ts_headline` keyword highlights.

```powershell
pip install -e ".[ui]"
streamlit run app/streamlit_app.py
```

### 1. Acronym Query — FTS Wins (`q19`: `NoeVera`)
Exact novel acronym match: FTS and Hybrid rank the target paper `#1` (`nDCG@5 = 1.0000`), while dense Vector retrieval drops it to `#3` (`nDCG@5 = 0.5000`).

![Streamlit demo — Acronym query where FTS wins](docs/img/demo_acronym.png)

### 2. Semantic Query — Vector Wins (`q32`)
Conceptual paraphrase (*"migrating search queries to a new embedding model without reindexing the whole corpus"*): Vector and Hybrid rank the target paper `#1` (`nDCG@5 = 1.0000`, `fts #4 · vec #1`), while FTS drifts on keyword overlap (`nDCG@5 = 0.5000`).

![Streamlit demo — Semantic query where Vector wins](docs/img/demo_semantic.png)

### 3. Multi-Doc Query — Hybrid Beats Both (`q146`)
Multi-paper synthesis query (*"direct weight-space editing and debugging of neural networks by autonomous LLM agents without retraining or backpropagation"*): FTS (`0.7123`) and Vector (`0.6714`) each surface different relevant papers, while RRF Hybrid lifts all 3 ground-truth papers into `#1–#3` (`nDCG@5 = 1.0000`).

![Streamlit demo — Multi-doc query where Hybrid beats both FTS and Vector](docs/img/demo_multidoc.png)

### 4. Grounded Answer (RAG) Tab — Sentence-Level NLI Citation Verification (`q13`)
The **Answer (RAG)** tab synthesizes top-`k` hybrid chunks via local Ollama (`qwen2.5:7b-instruct`) with per-request `S1..Sk` schema constraints and verifies every sentence with `cross-encoder/nli-deberta-v3-small`, color-coding `Supported` (green) vs. `Unsupported` (red) alongside stage timings (`Retrieve` / `Generate` / `NLI Check`) and clickable arXiv sources.

![Streamlit demo — Grounded Answer RAG tab with NLI citation badges](docs/img/demo_rag_answer.png)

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

### Expanded 150-Query Pre-Reranker Baseline & Oracle Ceiling (671 Docs / 1,908 Chunks)

Expanded [eval/queries.jsonl](eval/queries.jsonl) to **150 queries** (`177` unique papers, **28.0%** Top-1 `fts`/`vector` disagreement = `42/150`, evaluated at `ef_search=64`, `rrf_k=20`, `vec_weight=1.0`, `fts_weight=1.5`; full report in [baseline_150_hard.md](eval/results/baseline_150_hard.md)). To measure the true reranker ceiling before wiring a cross-encoder, `Oracle@10` and `Oracle@20` sort each query's retrieved `hybrid` candidates by ground-truth relevance and recompute `nDCG@5`:

| Query Type | n | `fts` nDCG@5 | `vector` nDCG@5 | `hybrid` nDCG@5 | `Oracle@10` (Δ) | `Oracle@20` (Δ) | Improvable |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `acronym` | 12 | 1.0000 | 0.8026 | 1.0000 | 1.0000 (+0.0000) | 1.0000 (+0.0000) | 0 / 12 |
| `lexical` | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 (+0.0000) | 1.0000 (+0.0000) | 0 / 4 |
| `hybrid` | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 (+0.0000) | 1.0000 (+0.0000) | 0 / 3 |
| `semantic` | 12 | 0.9276 | 0.8656 | 0.9692 | 1.0000 (+0.0308) | 1.0000 (+0.0308) | 1 / 12 |
| `hard_nl` | 55 | 0.9075 | 0.9253 | 0.9435 | 0.9818 (+0.0383) | 1.0000 (+0.0565) | 5 / 55 |
| `hard_cross_domain` | 20 | 0.8446 | 1.0000 | 0.9815 | 1.0000 (+0.0185) | 1.0000 (+0.0185) | 1 / 20 |
| `hard_disambig` | 14 | 0.9022 | 0.9643 | 1.0000 | 1.0000 (+0.0000) | 1.0000 (+0.0000) | 0 / 14 |
| `multi_doc` | 9 | 0.7544 | 0.6821 | 0.8715 | 0.9566 (+0.0851) | 0.9897 (+0.1182) | 7 / 9 |
| `hard_multi_doc` | 21 | 0.7824 | 0.7567 | 0.8233 | 0.9145 (+0.0912) | 0.9568 (+0.1335) | 13 / 21 |
| **Multi-doc combined** | **30** | **0.7740** | **0.7343** | **0.8378** | **0.9271 (+0.0894)** | **0.9667 (+0.1289)** | **20 / 30** |
| **All queries** | **150** | **0.8852** | **0.8896** | **0.9419** | **0.9788 (+0.0368)** | **0.9933 (+0.0514)** | **27 / 150** |

*End-to-end latency (`n=150`): `fts` p50 `32.6 ms` (p95 `48.1 ms`), `vector` p50 `46.6 ms` (p95 `60.1 ms`), `hybrid` p50 `63.8 ms` (p95 `80.6 ms`).*

### Cross-Encoder Reranker Evaluation (`ms-marco-MiniLM-L-6-v2`) — Decision: **No-Ship**

Before wiring a second-stage reranker into the API, we ran a controlled offline experiment ([eval/dump_candidates.py](eval/dump_candidates.py), [eval/eval_rerank.py](eval/eval_rerank.py), [rerank_eval_latest.json](eval/results/rerank_eval_latest.json)) with a **150 ms rerank-only CPU budget** (`16` physical cores, `max_length=256`, `batch_size=32`, `torch.inference_mode()`, 50 timed iterations) and 10,000-sample paired bootstrap 95% CIs across `pool ∈ {10, 20}` and blend weight `α ∈ {1.0, 0.7, 0.5, 0.3}` (`α=1.0` pure cross-encoder, `<1.0` min-max blended with RRF score; note `α` was inspected on the same 150 queries, so clean values `1.0` and `0.5` were prioritized):

- **Tuned CPU Latency (50 iters, real ~600-char chunks):** `top-10` p50 **104.1 ms** / p95 **106.2 ms** (`10.41 ms/pair`, fits 150 ms rerank-only budget); `top-20` p50 **210.2 ms** / p95 **214.8 ms** (`10.51 ms/pair`, exceeds budget).
- **Offline Quality (`n=150` queries, exact sanity match `base=0.9419`, `oracle@10=+0.0368`, `oracle@20=+0.0514`):**

| Config | ALL nDCG@5 (Δ) | ALL 95% CI Δ | MULTI-DOC nDCG@5 (Δ) | MULTI 95% CI Δ | W / L / T (ALL) | Perfect Broken |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `top10_a1.0` (pure CE) | 0.9523 (+0.0104) | `[-0.0114, +0.0349]` | 0.8486 (+0.0108) | `[-0.0439, +0.0682]` | 15 / 11 / 124 | 3 |
| `top10_a0.5` (50/50 blend) | 0.9567 (+0.0148) | `[+0.0018, +0.0305]` | 0.8416 (+0.0039) | `[-0.0297, +0.0410]` | 10 / 8 / 132 | 2 |
| `top20_a1.0` (pure CE) | 0.9522 (+0.0103) | `[-0.0149, +0.0363]` | 0.8609 (+0.0231) | `[-0.0328, +0.0820]` | 17 / 9 / 124 | 3 |
| `top20_a0.5` (50/50 blend) | 0.9566 (+0.0147) | `[-0.0017, +0.0353]` | 0.8409 (+0.0032) | `[-0.0304, +0.0403]` | 10 / 9 / 131 | 3 |

- **Paired `top-20 minus top-10`:** `Δ = -0.0001` (`[-0.0076, +0.0062]` at `α=1.0`; `[-0.0075, +0.0072]` at `α=0.5`) — zero gain from expanding the pool to 20, ruling out ONNX int8 optimization.
- **Decision (No-Ship):** Pure cross-encoder (`α=1.0`) fails statistical significance (CI includes 0). The best clean blend (`top10_a0.5`) improves single-answer `hard_nl` (`+0.0249`, 3W/0L) and `semantic` (`+0.0308`), but adds **+106 ms p95 (+131% latency)** while delivering only **`+0.0039`** (`5W/8L/17T`, CI `[-0.0297, +0.0410]`) on the target multi-doc subset (`n=30`, well below our `+0.03` bar). A zero-latency RRF weight check on all 150 queries also confirmed our default `k=20, 1.0:1.5` remains the best Pareto balance (`0.9419` ALL, `0.8378` multi-doc, `1.0000` acronyms; shifting to `2.0:1.0` lifts `hard_cross_domain` to `1.0000` at the cost of `acronym` dropping to `0.9167`). We keep the serving path fast without a reranker and retain the eval scripts for testing domain-adapted rerankers later.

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

## Synthetic 50k-Chunk HNSW Upper-Bound Scale Benchmark (`ef_search` 16 → 256)

> **Upper-bound caveat:** 200 well-separated centroids with isotropic Gaussian noise is cleaner than real `all-MiniLM-L6-v2` embeddings (which exhibit anisotropy and hubness), so `1.0000` recall at `ef_search=128` represents a **synthetic upper bound** rather than a guaranteed real-corpus recall floor.

To stress-test pgvector HNSW beyond the small 1,908-chunk arXiv corpus without polluting application tables, [eval/bench_scale.py](eval/bench_scale.py) creates an isolated `bench_chunks_50k` table, loads **50,000 × 384-d** clustered L2-normalized vectors (`200` centroids, per-coordinate noise $0.75/\sqrt{384}$, `seed=42`) via binary `COPY` (**0.25s**), builds `hnsw (embedding vector_cosine_ops)` (`m=16, ef_construction=64`, **8.03s**, table `79 MB`, index `98 MB`), and sweeps `hnsw.ef_search` across **100 queries** against exact NumPy + PostgreSQL `Seq Scan` ground truth measured on the **exact same 100 queries** (`5-NN@5` and `10-NN@10` report exact top-5 and top-10 neighbor overlap; because pgvector HNSW re-sorts all visited candidates by exact cosine distance, any visited `Exact@5` neighbor is guaranteed to rank in positions 1–5, so `Recall@10` of `Exact@5` is mathematically identical to `5-NN@5`):

![50k HNSW Recall and DB Exec Latency](eval/results/scale_50k_recall_latency.svg)

| `ef_search` | 5-NN@5 | 10-NN@10 | DB Exec p50 (ms) | DB Exec p95 (ms) | DB Speedup vs. Seq Scan (`18.83 ms`, n=100) | Client p50 (ms, UX) | Shared Hits (p50) | Index Used |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 16 | 0.9460 | 0.9380 | 0.20 | 0.30 | **96.1x** | 1.74 | 336 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 32 | 0.9880 | 0.9870 | 0.22 | 0.31 | **84.3x** | 1.33 | 404 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 64 | 0.9980 | 0.9990 | 0.34 | 0.48 | **56.1x** | 1.36 | 478 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 128 | **1.0000** | **1.0000** | 0.36 | 0.53 | **52.0x** | 1.56 | 600 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 200 | 1.0000 | 1.0000 | 0.45 | 0.64 | **42.0x** | 1.68 | 738 | `Index Scan(idx_bench_chunks_50k_hnsw)` |
| 256 | 1.0000 | 1.0000 | 0.58 | 0.83 | **32.5x** | 1.71 | 966 | `Index Scan(idx_bench_chunks_50k_hnsw)` |

Key takeaways at 50k chunks:
- PostgreSQL stays on `Index Scan(idx_bench_chunks_50k_hnsw)` across every `ef_search` from `16` through `256` (zero `Seq Scans`).
- Pure PostgreSQL **DB Exec p50** scales cleanly from **0.20 ms** (`336` buffer hits, **96.1x** vs. `18.83 ms` exact `Seq Scan` on the same 100 queries) at `ef_search=16` to **0.58 ms** (`966` buffer hits, **32.5x**) at `ef_search=256`, whereas client p50 (~1.3–1.7 ms) reflects ~1.1 ms of fixed Python/TCP round-trip overhead.
- Both `docker-compose.yml` (`shm_size: 512m`) and `.github/workflows/ci.yml` (`--shm-size=512m`) increase `/dev/shm` above Docker's 64 MB default for large PostgreSQL index builds.

Re-run all benchmarks anytime:

```powershell
python eval/run_eval.py --modes fts vector hybrid --ks 5 10
python eval/sweep.py
python eval/bench_scale.py --num-vectors 50000 --num-queries 100
python eval/calibrate_nli.py
python eval/run_rag_eval.py --model qwen2.5:7b-instruct --threshold 0.30 --k 6
python eval/run_heldout.py
```

---

## Grounded RAG & NLI Citation Verification Evaluation (`POST /answer`)

### 1. Full 177-Sentence Manual Audit & Checker Ablation (50/50 Real-Sentence Split)
An initial whole-chunk NLI pass at `thr=0.50` reported `53.1%` support across all 177 generated sentences (`94` unflagged, `83` flagged). Hand-labeling **all 177 sentences** ([eval/nli_audit_83.jsonl](eval/nli_audit_83.jsonl) for the 83 flagged + [eval/nli_audit_supported_rest.jsonl](eval/nli_audit_supported_rest.jsonl) for the 94 unflagged) established ground-truth faithfulness:

- **Audited faithfulness: `84.2%` (`149/177` sentences, all hand-labeled); `4.0%` (`7/177`) genuine hallucinations** (plus `11.9%` / `21/177` mild query-echo or question-to-assertion overstatements). The automatic NLI support rate (`0.71`) understates quality, because a small NLI model scores many correct summarizing sentences as neutral.
- **Breakdown by initial NLI flag:** Among the `83` flagged sentences, `61/83` (`73.5%`) were checker false negatives (mostly MNLI premise dilution on 6-sentence abstracts and multi-source synthesis), `17/83` were partial, and `5/83` were genuine hallucinations. Auditing the `94` unflagged sentences found `88/94` (`93.6%`) supported, `4/94` partial, and `2/94` genuine misattributions missed by baseline NLI (`q06` CPU→NPU swap, `q122` crediting baseline RAPTOR with the paper's native chapter retriever).
- **Strict mode tradeoff:** `strict=True` drops sentences the NLI checker cannot verify. On held-out real sentences the checker catches ~73% of unsupported sentences (`TNR 0.727`, `n=11` negatives) but also rejects ~44% of correct ones, so strict mode abstains on `31.3%` of answerable queries. It is opt-in and intended for high-precision use cases.

We then evaluated checker improvements on a stratified **50/50 dev/test split of 108 real model sentences** (`86` supported, `22` partial/unsupported; synthetic 32-pair baseline also recorded in [nli_calibration_latest.json](eval/results/nli_calibration_latest.json)):

| Checker Strategy | Dev-Calibrated `thr` | Held-Out TEST F1 | Held-Out Prec | Held-Out Rec | Held-Out TNR | Genuine Hallucinations Caught |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_chunk` (whole chunk) | 0.50 | 0.280 | 1.000 | 0.163 | 1.000 | 5 / 5 |
| `joined_multicite` | 0.30 | 0.407 | 1.000 | 0.256 | 1.000 | 5 / 5 |
| `window_plus_query` (query prefix) | 0.95 | 0.554 | 0.818 | 0.419 | 0.636 | 4 / 5 (3 scored >0.90) |
| **`window_top1 + full_chunk + joined_multicite` (shipped)** | **0.30** | **0.686** | **0.889** | **0.558** | **0.727** | **4 / 5** |

### 2. 170-Query Cached RAG Benchmark (`150` Answerable + `20` Unanswerable)
Generations are cached in [eval/rag_generations.jsonl](eval/rag_generations.jsonl) (`qwen2.5:7b-instruct`, `num_ctx=4096`, `keep_alive="30m"`, max prompt `1,415` tokens; `150` queries from [eval/queries.jsonl](eval/queries.jsonl) + `20` unanswerable queries in [eval/unanswerable.jsonl](eval/unanswerable.jsonl)) and verified with the shipped windowed + multi-cite checker at `thr=0.30` ([rag_eval_latest.json](eval/rag_eval_latest.json)):

| Query Type | n | Support Rate | Citation Prec | Citation Rec | Abstain (raw) | Abstain (strict) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `acronym` | 12 | 0.9231 | 1.0000 | 1.0000 | 0/12 (0.0%) | 1/12 (8.3%) |
| `lexical` | 4 | 1.0000 | 1.0000 | 1.0000 | 0/4 (0.0%) | 0/4 (0.0%) |
| `hybrid` | 3 | 1.0000 | 1.0000 | 1.0000 | 0/3 (0.0%) | 0/3 (0.0%) |
| `semantic` | 12 | 0.6429 | 0.8000 | 1.0000 | 0/12 (0.0%) | 4/12 (33.3%) |
| `hard_nl` | 55 | 0.6667 | 0.9630 | 0.9623 | 3/55 (5.5%) | 21/55 (38.2%) |
| `hard_cross_domain` | 20 | 0.6316 | 1.0000 | 0.9500 | 1/20 (5.0%) | 8/20 (40.0%) |
| `hard_disambig` | 14 | 0.4667 | 1.0000 | 1.0000 | 0/14 (0.0%) | 7/14 (50.0%) |
| `multi_doc` | 9 | 0.7778 | 0.8571 | 0.7667 | 0/9 (0.0%) | 1/9 (11.1%) |
| `hard_multi_doc` | 21 | 0.7500 | 0.8667 | 0.7460 | 1/21 (4.8%) | 5/21 (23.8%) |
| **multi_doc_combined** | **30** | **0.7593** | **0.8636** | **0.7522** | **1/30 (3.3%)** | **6/30 (20.0%)** |
| **all_answerable** | **150** | **0.7062** | **0.9263** | **0.9295** | **5/150 (3.3%)** | **47/150 (31.3%)** |
| `near_miss` | 10 | — | — | — | **10/10 (100.0%)** | **10/10 (100.0%)** |
| `off_topic` | 10 | — | — | — | **10/10 (100.0%)** | **10/10 (100.0%)** |
| **all_unanswerable** | **20** | — | — | — | **20/20 (100.0%)** | **20/20 (100.0%)** |

**Stage Latency Breakdown (`n=170`, RTX 5060 GPU for Ollama, CPU for DeBERTa):**

| Stage | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: |
| Retrieval (`hybrid`, `k=6`) | 58.42 | 82.19 |
| Generation (`qwen2.5:7b-instruct`) | 1659.34 | 2646.41 |
| NLI Check — all queries (`n=170`) | 97.46 | 262.24 |
| NLI Check — non-abstained (`n=145`) | 101.81 | 274.58 |

### 3. Untouched 20-Query Held-Out Verification (`eval/heldout_20.jsonl`)
The 20-query held-out set (10 unseen corpus papers with zero overlap against `eval/queries.jsonl`, plus 10 fresh unanswerable queries: 5 CS near-misses + 5 off-topic) is a check that results did not come from tuning on the evaluation queries, not a broad generalization benchmark. The queries were written by the author, and `n` is small ([eval/run_heldout.py](eval/run_heldout.py), [heldout_20_latest.json](eval/results/heldout_20_latest.json)):

| Held-Out Metric | Result |
| :--- | :--- |
| Hybrid Retrieval (`n=10` unseen papers) | `Recall@5 = 1.0000`, `nDCG@5 = 1.0000`, `p50 = 72.3 ms` |
| RAG Support Rate (`thr=0.30`) | **0.9091** (`10/11` sentences supported) |
| Citation Precision / Citation Recall | **0.9091** / **1.0000** |
| False Abstention on Answerable (`raw` / `strict`) | **0/10 (0.0%)** / **0/10 (0.0%)** |
| Correct Abstention on Unanswerable (`raw` / `strict`) | **10/10 (100.0%)** / **10/10 (100.0%)** |
| Stage p50 Latency (`Retrieve` / `Generate` / `NLI Check`) | `66.3 ms` / `1206.2 ms` / `101.9 ms` |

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
├── Dockerfile                 # Lean CPU-PyTorch image powering FastAPI + Streamlit UI
├── docker-compose.yml         # One-command stack: pgvector:pg16 + auto-seed + API + UI
├── data/demo_seed/            # 25 offline showcase arXiv CS papers for fresh Compose boots
├── app/streamlit_app.py       # Side-by-side FTS/Vector/Hybrid + Grounded Answer (RAG) UI
├── docs/img/                  # Fixed-width Streamlit search & RAG demo screenshots
├── sql/                       # Ordered idempotent SQL migrations (001, 002)
├── src/app/                   # Core ETL, search, LLM/RAG+NLI, eval metrics & FastAPI app
├── scripts/                   # CLI entrypoints (init_db, seed_demo, run_ingest, search_cli, run_api)
├── eval/                      # Benchmark, unanswerable, held-out, 177-sentence audit & RAG cache
└── tests/                     # Unit, PostgreSQL/pgvector, FastAPI, RAG & Streamlit AppTest tests
```
