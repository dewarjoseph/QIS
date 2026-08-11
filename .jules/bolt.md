## YYYY-MM-DD - [Optimize Batched Outer Products]
**Learning:** Computing mean outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` creates large intermediate tensors O(B*N^2), which is inefficient for memory and compute.
**Action:** Replace `bmm` with matrix multiplication `(rho.T @ rho) / rho.size(0)` to reduce complexity to O(N^2) and eliminate intermediate allocation overhead.
