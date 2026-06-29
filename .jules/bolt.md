## 2024-06-29 - [Optimize outer product calculation in Hebbian update]
**Learning:** Computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` causes an expensive O(B N^2) memory allocation.
**Action:** Rewrite the operation as `(rho.T @ rho) / rho.size(0)` to optimize memory allocation to O(N^2) and significantly speed up execution.
