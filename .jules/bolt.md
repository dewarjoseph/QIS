## 2024-06-18 - Optimize outer products across batch dimension
**Learning:** Computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` generates intermediate tensors of size O(B N^2), causing a memory and performance bottleneck in PyTorch.
**Action:** Rewrite the operation as `(rho.T @ rho) / rho.size(0)` to directly accumulate the outer products, optimizing memory allocation to O(N^2) and improving performance.
