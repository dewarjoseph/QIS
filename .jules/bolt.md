## YYYY-MM-DD - Optimized Memory Allocation in Outer Products
**Learning:** In PyTorch, using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` across a batch dimension causes excessive memory allocation and scaling of $O(B N^2)$.
**Action:** Replaced batched inner computations with a mathematically equivalent dense vectorized operation `(rho.T @ rho) / rho.size(0)`, drastically reducing the memory complexity to $O(N^2)$ and cutting computational time.
