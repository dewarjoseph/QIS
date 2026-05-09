## 2024-05-25 - Avoid O(N^2) Nested Python Loops for Subgraph Distances

**Learning:** Computing subgraph distance matrices using nested Python loops with NumPy advanced indexing (`w_between = w_matrix[np.ix_(c_i_indices, c_j_indices)]`) is a significant performance bottleneck due to the sheer overhead of Python looping and repeated `np.ix_` allocation when there are many committees.
**Action:** Replace nested loops by projecting the clusters onto a boolean mask matrix (`M`) and using vectorized matrix multiplication (`M @ W_abs @ M.T`) to compute block-level sums and counts in O(1) Python calls. This improves clustering speed significantly (up to 8x for many clusters).

## 2024-05-25 - Avoid `np.triu_indices` in hot loops
**Learning:** In the memory guidelines, we learned that `np.triu_indices` and `np.triu()` can create computational overhead and can fail in mocked testing environments where matrix support is removed. In hot agglomerative clustering loops, generating upper triangular mask using `np.arange(n).reshape(-1, 1) < np.arange(n)` combined with `np.where(mask, matrix, np.inf)` and `np.argmin()` is faster and more stable.
**Action:** Avoid `np.triu_indices` in agglomerative clustering loops, use broadcasting and `np.argmin` over masked submatrices.
