## 2025-05-02 - Matrix Optimization for Tree Construction
**Learning:** `np.triu()` and `np.triu_indices` can cause failures in environments with mocked dependencies where `matrix` support is removed or restricted due to legacy numpy usages inside the implementation.
**Action:** Always replace `np.triu()` and `np.triu_indices` with custom boolean masks `mask = np.arange(n).reshape(-1, 1) < np.arange(n)` combined with `np.where` or basic array indexing to remain completely memory safe and mock-resilient while maintaining high performance.
