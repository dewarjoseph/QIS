## YYYY-MM-DD - Optimize batched tensor memory allocation
**Learning:** When computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`), it creates an intermediate tensor of size (B, N, N) which causes O(B N^2) memory allocation.
**Action:** Optimize memory allocation to O(N^2) by rewriting the operation as `(rho.T @ rho) / rho.size(0)`.
