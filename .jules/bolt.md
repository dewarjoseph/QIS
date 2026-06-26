## YYYY-MM-DD - Batched Matrix Multiplication Optimization

**Learning:** When computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`), allocating O(B N^2) memory and performing batched operations is highly inefficient.

**Action:** Rewrite the operation as `(rho.T @ rho) / rho.size(0)`, which optimizes memory allocation to O(N^2) and takes advantage of faster dense matrix multiplication operations.
