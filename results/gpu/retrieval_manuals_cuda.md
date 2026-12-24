# Retrieval evaluation

- Generated: `2026-12-24T02:41:34+00:00`
- Questions scored: **30** (skipped 5 refusal questions with no gold doc)
- Best config by MRR: **bm25_only**
- Index: 1163 chunks · dim 384 · embeddings `sentence-transformers/all-MiniLM-L6-v2` (sentence_transformers) · ANN `faiss` · built in 1.238 s

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | P50 (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `dense_only` | 0.633 | 0.900 | 0.933 | 0.747 | 4.947 | 7.09 |
| `bm25_only` | 0.867 | 0.967 | 0.967 | 0.906 | 2.702 | 5.045 |
| `hybrid_rrf` | 0.767 | 0.933 | 0.967 | 0.853 | 8.457 | 10.175 |
| `hybrid_rrf_recency` | 0.767 | 0.933 | 0.967 | 0.853 | 8.667 | 10.531 |

The best config on this corpus was `bm25_only`, not `hybrid_rrf_recency`.

