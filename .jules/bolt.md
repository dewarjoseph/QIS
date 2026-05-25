## 2025-02-14 - Optimize batched outer product computation in dl/trainer.py
**Learning:** When computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`, it allocates `O(B N^2)` memory. This is highly inefficient.
**Action:** Rewrote the operation as `(rho.T @ rho) / rho.size(0)` which mathematically computes the exact same result (mean outer product over the batch) but only requires `O(N^2)` memory since the batch dimension is reduced via matrix multiplication. This is a significant thermodynamic memory optimization.
