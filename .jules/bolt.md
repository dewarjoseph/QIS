## 2026-03-01 - Optimize Batched Outer Products
**Learning:** Computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` allocates O(B N^2) memory, leading to memory overhead that scales with batch size.
**Action:** Rewrite the operation as `(rho.T @ rho) / rho.size(0)` to optimize memory allocation from O(B N^2) to O(N^2) by leveraging matrix multiplication.
