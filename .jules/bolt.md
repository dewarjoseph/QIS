## 2024-05-17 - [Optimize batched outer product memory allocation]
**Learning:** Computing outer products of batched state vectors via `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` causes massive intermediate O(B N^2) memory allocations.
**Action:** Instead, rewrite the mathematical equivalent as `(rho.T @ rho) / rho.size(0)`. This bypasses batched 3D tensor generation entirely, directly accumulating the covariance matrix with a highly optimized standard matrix multiplication, dropping memory to O(N^2) and significantly reducing computation latency.
