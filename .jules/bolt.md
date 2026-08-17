## YYYY-MM-DD - Optimize Batched Outer Product Mean
**Learning:** Computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`) is memory inefficient (allocates O(B N^2)). Rewriting it as `(rho.T @ rho) / rho.size(0)` optimizes memory allocation to O(N^2) without altering the final mathematical result.
**Action:** Always prefer `(A.T @ A) / B` over batched `bmm` followed by mean when computing the average outer product across a batch dimension.
