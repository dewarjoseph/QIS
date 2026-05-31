## 2024-05-24 - Initial \n **Learning:** Placeholder \n **Action:** Placeholder

## 2024-05-24 - Batched Outer Product Memory Optimization
**Learning:** Computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`) is highly inefficient as it allocates a large O(B N^2) intermediate tensor. This is especially problematic in high-frequency training loops like Equilibrium Propagation.
**Action:** Always optimize batched outer product means to O(N^2) memory by rewriting the operation as matrix multiplication: `(rho.T @ rho) / rho.size(0)`.
