## 2025-06-09 - Optimize Batched Outer Products
**Learning:** In the energetic classifier training loop, computing the mean of batched outer products using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` is highly inefficient, taking ~12s for 100 iterations of (100, 1000) matrices due to large O(B N^2) memory allocations.
**Action:** When calculating the mean of batched outer products, rewrite it as `(rho.T @ rho) / rho.size(0)`. This reduces allocation to O(N^2) and significantly improves performance (e.g., from ~12s to ~0.2s for large matrices).
