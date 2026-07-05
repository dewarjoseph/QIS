## YYYY-MM-DD - [Optimize Outer Product in Trainer]
**Learning:** When computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`), we can optimize memory allocation from O(B N^2) to O(N^2) and significantly speed up execution by rewriting the operation as `(rho.T @ rho) / batch_size`.
**Action:** Always look for opportunities to replace batched outer products with direct matrix multiplications.
