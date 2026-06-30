## 2026-06-30 - [Optimize batch outer product averaging]
**Learning:** Computing the mean of outer products over a batch dimension using `torch.bmm` creates a large $O(B N^2)$ intermediate tensor. This can be optimized to $O(N^2)$ memory by rewriting the operation as `(rho.T @ rho) / rho.size(0)`.
**Action:** When computing batched outer products, replace `torch.bmm(X.unsqueeze(2), X.unsqueeze(1)).mean(0)` with `(X.T @ X) / X.size(0)` to reduce memory allocations and improve execution speed.
