## 2024-05-14 - Optimize outer product with matmul over bmm
**Learning:** In PyTorch, computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`) is memory and compute intensive as it allocates O(B N^2) memory.
**Action:** Optimize memory allocation to O(N^2) and significantly speed up the operation by rewriting it as `(rho.T @ rho) / rho.size(0)`.
