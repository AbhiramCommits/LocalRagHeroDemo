# Retrieval evaluation

- Generated: `2026-12-24T02:41:13+00:00`
- Questions scored: **30** (skipped 5 refusal questions with no gold doc)
- Best config by MRR: **dense_only**
- Index: 204 chunks · dim 384 · embeddings `sentence-transformers/all-MiniLM-L6-v2` (sentence_transformers) · ANN `faiss` · built in 0.159 s

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | P50 (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `dense_only` | 0.633 | 0.800 | 0.900 | 0.729 | 5.831 | 7.282 |
| `bm25_only` | 0.567 | 0.867 | 0.967 | 0.727 | 0.49 | 0.707 |
| `hybrid_rrf` | 0.533 | 0.867 | 0.933 | 0.704 | 6.22 | 6.471 |
| `hybrid_rrf_recency` | 0.567 | 0.833 | 0.933 | 0.703 | 6.227 | 6.473 |

The best config on this corpus was `dense_only`, not `hybrid_rrf_recency`.

