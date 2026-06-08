## 2023-10-27 - Vectorized bmm and triu indices

**Learning:** Replacing `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` with `(rho.T @ rho) / rho.size(0)` optimizes memory allocation from O(B N^2) to O(N^2). Similarly, replacing `np.triu_indices` with a vectorized boolean mask (`np.where(np.arange(n).reshape(-1, 1) < np.arange(n), sub_matrix, np.inf)`) avoids unnecessary O(N^2) meshgrid allocation overhead.

**Action:** Whenever computing average outer products over batches or finding minimum upper-triangle values in loops, use these more memory-efficient and faster linear algebra equivalents to prevent memory bloat and computational overhead.
