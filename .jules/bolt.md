## 2025-06-05 - Optimize Batched Outer Products in PyTorch
**Learning:** Using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` to calculate the mean of batched outer products allocates O(B N^2) memory and is computationally slow.
**Action:** Rewrite it as `(rho.T @ rho) / rho.size(0)` to reduce memory allocation to O(N^2) and significantly speed up the operation.
