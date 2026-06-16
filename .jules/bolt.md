## 2024-10-24 - Batched Outer Product Simplification
**Learning:** When computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`, the memory allocation is O(B N^2), causing significant overhead.
**Action:** Rewrite the operation mathematically as `(rho.T @ rho) / rho.size(0)` to optimize memory allocation from O(B N^2) to O(N^2) and significantly speed up execution.
