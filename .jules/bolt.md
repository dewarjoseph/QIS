## YYYY-MM-DD - Optimizing Batch Outer Products
**Learning:** Computing the mean of batched outer products using `torch.bmm` is highly memory and compute intensive as it allocates O(B N^2) intermediate tensors before reduction.
**Action:** Replace `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` with mathematically equivalent `(rho.T @ rho) / rho.size(0)` to bypass per-sample outer product allocation.
