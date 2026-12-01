# Retrieval Evaluation Report

- **Corpus:** 671 documents / 1908 chunks
- **Queries:** 40
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`

| Mode | Recall@5 | MRR@5 | nDCG@5 | Hit@5 | Recall@10 | MRR@10 | nDCG@10 | Hit@10 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fts` | 0.9346 | 0.9521 | 0.9230 | 1.0000 | 0.9687 | 0.9521 | 0.9401 | 1.0000 | 32.4 | 45.0 |
| `vector` | 0.8971 | 0.8842 | 0.8539 | 0.9750 | 0.9729 | 0.8877 | 0.8863 | 1.0000 | 61.4 | 71.0 |
| `hybrid` | 0.9771 | 0.9625 | 0.9599 | 1.0000 | 0.9771 | 0.9625 | 0.9599 | 1.0000 | 65.3 | 79.3 |
