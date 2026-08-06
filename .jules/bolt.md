## YYYY-MM-DD - Optimized batched outer products
**Learning:** Computing batched outer products with `torch.bmm().mean(0)` causes O(B N^2) memory allocation which is inefficient.
**Action:** Rewrite the mathematically equivalent operation as `(rho.T @ rho) / rho.size(0)` to reduce memory allocation to O(N^2).
