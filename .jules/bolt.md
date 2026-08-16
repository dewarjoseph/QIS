## 2026-08-16 - Replacing mean of batched outer product with matrix multiplication
**Learning:** Using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` to compute the mean of outer products over a batch dimension is computationally expensive and allocates unnecessary memory $O(B N^2)$.
**Action:** Rewrite the operation as `(rho.T @ rho) / batch_size` to optimize memory allocation to $O(N^2)$ and significantly improve speed.
