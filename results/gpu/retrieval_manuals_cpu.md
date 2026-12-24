# Retrieval evaluation

- Generated: `2026-12-24T02:41:23+00:00`
- Questions scored: **30** (skipped 5 refusal questions with no gold doc)
- Best config by MRR: **bm25_only**
- Index: 1163 chunks · dim 384 · embeddings `sentence-transformers/all-MiniLM-L6-v2` (sentence_transformers) · ANN `faiss` · built in 11.468 s

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | P50 (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `dense_only` | 0.633 | 0.900 | 0.933 | 0.747 | 10.697 | 14.023 |
| `bm25_only` | 0.867 | 0.967 | 0.967 | 0.906 | 3.85 | 6.119 |
| `hybrid_rrf` | 0.767 | 0.933 | 0.967 | 0.853 | 16.47 | 19.088 |
| `hybrid_rrf_recency` | 0.767 | 0.933 | 0.967 | 0.853 | 16.738 | 20.431 |

The best config on this corpus was `bm25_only`, not `hybrid_rrf_recency`.

