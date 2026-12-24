# Retrieval evaluation

- Generated: `2026-12-24T02:41:03+00:00`
- Questions scored: **30** (skipped 5 refusal questions with no gold doc)
- Best config by MRR: **dense_only**
- Index: 204 chunks · dim 384 · embeddings `sentence-transformers/all-MiniLM-L6-v2` (sentence_transformers) · ANN `faiss` · built in 0.652 s

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | P50 (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `dense_only` | 0.633 | 0.800 | 0.900 | 0.729 | 9.99 | 14.905 |
| `bm25_only` | 0.567 | 0.867 | 0.967 | 0.727 | 0.476 | 0.66 |
| `hybrid_rrf` | 0.533 | 0.867 | 0.933 | 0.704 | 10.526 | 14.577 |
| `hybrid_rrf_recency` | 0.567 | 0.833 | 0.933 | 0.703 | 10.535 | 11.83 |

The best config on this corpus was `dense_only`, not `hybrid_rrf_recency`.

