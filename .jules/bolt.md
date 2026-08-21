## 2025-02-23 - Batched Outer Product Memory Optimization
**Learning:** Computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` allocates O(B*N^2) memory and is extremely slow. This mathematically equates to `(rho.T @ rho) / batch_size`, which only requires O(N^2) allocation.
**Action:** Always replace `torch.bmm` + `.mean(0)` with `(rho.T @ rho) / rho.size(0)` when calculating average batched outer products to optimize memory allocation and speed.
