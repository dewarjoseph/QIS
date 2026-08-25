## YYYY-MM-DD - Batched Outer Product Optimization
**Learning:** In PyTorch, using `torch.bmm` for mean outer products over a batch dimension allocates intermediate O(B N^2) tensors. We can rewrite this mathematically equivalent operation as `(X.T @ X) / X.size(0)` to reduce allocations to O(N^2), significantly improving thermodynamic efficiency and execution speed.
**Action:** Always prefer `(X.T @ X) / B` over `torch.bmm` or explicit loops when calculating batch-averaged outer products in energetic neural networks.
