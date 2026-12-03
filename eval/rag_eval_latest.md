# Grounded RAG Evaluation Report

- **Model:** `qwen2.5:7b-instruct` (`num_ctx=4096`, `k=6`, max prompt tokens `1415`)
- **NLI Verifier:** `cross-encoder/nli-deberta-v3-small` (calibrated threshold `thr=0.5`)

## Quality & Abstention by Query Type

| Query Type | n | Support Rate | Citation Prec | Citation Rec | Abstain (raw) | Abstain (strict) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `acronym` | 12 | 0.8462 | 1.0000 | 1.0000 | 0/12 (0.0%) | 1/12 (8.3%) |
| `lexical` | 4 | 0.6000 | 1.0000 | 1.0000 | 0/4 (0.0%) | 1/4 (25.0%) |
| `hybrid` | 3 | 0.6667 | 1.0000 | 1.0000 | 0/3 (0.0%) | 1/3 (33.3%) |
| `semantic` | 12 | 0.5000 | 0.8000 | 1.0000 | 0/12 (0.0%) | 5/12 (41.7%) |
| `hard_nl` | 55 | 0.4815 | 0.9630 | 0.9623 | 3/55 (5.5%) | 30/55 (54.5%) |
| `hard_cross_domain` | 20 | 0.4737 | 1.0000 | 0.9500 | 1/20 (5.0%) | 11/20 (55.0%) |
| `hard_disambig` | 14 | 0.3333 | 1.0000 | 1.0000 | 0/14 (0.0%) | 9/14 (64.3%) |
| `multi_doc` | 9 | 0.6111 | 0.8571 | 0.7667 | 0/9 (0.0%) | 3/9 (33.3%) |
| `hard_multi_doc` | 21 | 0.5556 | 0.8667 | 0.7460 | 1/21 (4.8%) | 9/21 (42.9%) |
| **multi_doc_combined** | 30 | 0.5741 | 0.8636 | 0.7522 | 1/30 (3.3%) | 12/30 (40.0%) |
| **all_answerable** | 150 | 0.5311 | 0.9263 | 0.9295 | 5/150 (3.3%) | 70/150 (46.7%) |
| `near_miss` | 10 | — | — | — | 10/10 (100.0%) | 10/10 (100.0%) |
| `off_topic` | 10 | — | — | — | 10/10 (100.0%) | 10/10 (100.0%) |
| **all_unanswerable** | 20 | — | — | — | 20/20 (100.0%) | 20/20 (100.0%) |

## Stage Latency Breakdown (ms)

| Stage | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: |
| Retrieval (`hybrid`, `k=6`) | 58.42 | 82.19 |
| Generation (`qwen2.5:7b-instruct`) | 1659.34 | 2646.41 |
| NLI Check — all (`n=170`) | 60.81 | 134.31 |
| NLI Check — non-abstained (`n=145`) | 63.13 | 135.92 |
