## 2024-05-23 - [Optimize Batch Outer Product Memory Allocation]
**Learning:** Computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` causes an intermediate memory allocation of `O(B * N^2)`.
**Action:** Rewriting this operation as `(rho.T @ rho) / rho.size(0)` calculates the exact same result while completely bypassing the per-example matrix memory allocation, reducing complexity to `O(N^2)`.
