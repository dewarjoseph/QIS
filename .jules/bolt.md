## YYYY-MM-DD - Optimize Batched Outer Products with MatMul
**Learning:** When computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`), it creates massive intermediate tensors in memory (O(B N^2)), which acts as a major computational bottleneck, especially for high-frequency integration loops.
**Action:** Always rewrite this operation as a scaled matrix multiplication `(rho.T @ rho) / rho.size(0)` which is mathematically equivalent but reduces memory allocation complexity to O(N^2) and executes significantly faster.
