## 2024-06-20 - Optimize Batched Outer Products
**Learning:** Batched outer products computed using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` are memory-intensive (O(B N^2)) and slow.
**Action:** Rewrite the operation as `(rho.T @ rho) / rho.size(0)` to compute the mean of outer products over a batch, optimizing memory allocation to O(N^2) and significantly improving performance.
