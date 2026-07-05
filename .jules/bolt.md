## YYYY-MM-DD - Optimize Batch Matrix Multiplication
**Learning:** When computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`), we can optimize memory allocation from O(B N^2) to O(N^2) by rewriting the operation as `(rho.T @ rho) / rho.size(0)`.
**Action:** Replaced `torch.bmm` with `(rho.T @ rho) / rho.shape[0]` in `dl/trainer.py` to accelerate `EnergeticClassifier.fit`.
