# Retrieval Evaluation Report

- **Corpus:** 671 documents / 1908 chunks
- **Queries:** 40
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`

| Mode | Recall@5 | MRR@5 | nDCG@5 | Hit@5 | Recall@10 | MRR@10 | nDCG@10 | Hit@10 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fts` | 0.4396 | 0.4750 | 0.4499 | 0.4750 | 0.4396 | 0.4750 | 0.4499 | 0.4750 | 27.7 | 35.4 |
| `vector` | 0.8971 | 0.8842 | 0.8539 | 0.9750 | 0.9729 | 0.8877 | 0.8863 | 1.0000 | 56.8 | 72.7 |
| `hybrid` | 0.8971 | 0.9300 | 0.8881 | 0.9750 | 0.9729 | 0.9336 | 0.9205 | 1.0000 | 53.0 | 72.7 |
