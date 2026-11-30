# Retrieval Evaluation Report

- **Corpus:** 30 documents / 83 chunks
- **Queries:** 15
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`

| Mode | Recall@5 | MRR@5 | nDCG@5 | Hit@5 | Recall@10 | MRR@10 | nDCG@10 | Hit@10 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fts` | 0.3500 | 0.4000 | 0.3626 | 0.4000 | 0.3500 | 0.4000 | 0.3626 | 0.4000 | 30.0 | 42.0 |
| `vector` | 1.0000 | 1.0000 | 0.9972 | 1.0000 | 1.0000 | 1.0000 | 0.9972 | 1.0000 | 49.0 | 62.5 |
| `hybrid` | 1.0000 | 1.0000 | 0.9972 | 1.0000 | 1.0000 | 1.0000 | 0.9972 | 1.0000 | 54.2 | 62.0 |
