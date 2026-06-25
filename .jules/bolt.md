## YYYY-MM-DD - Optimize PyTorch BMM Outer Product Memory
**Learning:** Computing the mean outer product across a batch using `torch.bmm` with `unsqueeze` allocates an O(B * N^2) intermediate tensor. For thermodynamic backprop, this is identical to a simple `(rho.T @ rho) / batch_size`, which is strictly O(N^2) in memory and significantly faster.
**Action:** When computing outer products averaged over a batch dimension, use `(X.T @ X) / X.size(0)` instead of `torch.bmm`.
