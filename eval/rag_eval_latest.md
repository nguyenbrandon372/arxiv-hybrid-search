# Grounded RAG Evaluation Report

- **Model:** `qwen2.5:7b-instruct` (`num_ctx=4096`, `k=6`, max prompt tokens `1415`)
- **NLI Verifier:** `cross-encoder/nli-deberta-v3-small` (calibrated threshold `thr=0.3`)

## Quality & Abstention by Query Type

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
| **multi_doc_combined** | 30 | 0.7593 | 0.8636 | 0.7522 | 1/30 (3.3%) | 6/30 (20.0%) |
| **all_answerable** | 150 | 0.7062 | 0.9263 | 0.9295 | 5/150 (3.3%) | 47/150 (31.3%) |
| `near_miss` | 10 | — | — | — | 10/10 (100.0%) | 10/10 (100.0%) |
| `off_topic` | 10 | — | — | — | 10/10 (100.0%) | 10/10 (100.0%) |
| **all_unanswerable** | 20 | — | — | — | 20/20 (100.0%) | 20/20 (100.0%) |

## Stage Latency Breakdown (ms)

| Stage | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: |
| Retrieval (`hybrid`, `k=6`) | 58.42 | 82.19 |
| Generation (`qwen2.5:7b-instruct`) | 1659.34 | 2646.41 |
| NLI Check — all (`n=170`) | 97.46 | 262.24 |
| NLI Check — non-abstained (`n=145`) | 101.81 | 274.58 |
