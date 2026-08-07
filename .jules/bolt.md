## YYYY-MM-DD - [Memory optimization for Outer Products in PyTorch]
**Learning:** Computing the mean of outer products over a batch dimension via `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` allocates O(B N^2) memory, which is inefficient.
**Action:** Rewrite the operation as `(rho.T @ rho) / rho.size(0)` to directly compute the batch-averaged outer product, optimizing memory allocation to O(N^2) and improving speed.
