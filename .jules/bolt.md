## 2025-06-11 - Optimize Batched Outer Product Mean
**Learning:** Computing the mean of outer products over a batch dimension `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` is slow and memory-intensive because it materializes all $B$ matrices of size $N \times N$.
**Action:** Rewrite the operation algebraically as `(rho.T @ rho) / rho.size(0)`, which reduces memory allocation from $O(B N^2)$ to $O(N^2)$ and is much faster.
