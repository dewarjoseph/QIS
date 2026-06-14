## 2025-05-15 - Optimize Batch Outer Products
**Learning:** Replacing `torch.bmm(x.unsqueeze(2), x.unsqueeze(1)).mean(0)` with `(x.T @ x) / x.size(0)` significantly reduces memory allocation and execution time for batched outer products.
**Action:** Use matrix multiplication directly instead of `bmm` for mean outer products across batch dimensions.
