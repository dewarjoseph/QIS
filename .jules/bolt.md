
## 2025-02-23 - Vectorize Distance Matrix
**Learning:** Computing subgraph distance matrices using a nested loop and `np.ix_` is a major `O(N^2)` bottleneck.
**Action:** Use a boolean membership matrix and matrix multiplication (`M @ W @ M.T`) to aggregate subgraph edge weights simultaneously, dropping processing time from O(s) to O(ms). Use `np.triu` masks to mimic the original upper-triangle loop semantics efficiently.
