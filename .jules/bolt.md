## 2024-05-23 - Avoid O(B N^2) allocs in Batch Outer Products
**Learning:** Using `torch.bmm(x.unsqueeze(2), x.unsqueeze(1)).mean(0)` to compute the mean of batched outer products forces PyTorch to allocate a full `(B, N, N)` tensor before reduction, leading to massive memory spikes and slowdowns on large batches.
**Action:** Rewrite as `(x.T @ x) / x.size(0)` to keep memory footprint bounded to `O(N^2)` while mathematically computing the exact same mean outer product.
