## 2024-05-30 - [Performance Optimization: Distance Matrix Computation]
**Learning:** Computing distance matrices between subgraphs using $O(N^2)$ nested Python loops combined with NumPy submatrix slicing (`np.ix_`) causes extreme latency in highly partitioned graphs.
**Action:** Replace loop-based iteration with a one-shot vectorized boolean mask matrix approach (`M @ W @ M.T`), reducing computation time drastically (e.g. 12s -> 1.4s for large graphs).
