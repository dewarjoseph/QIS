## YYYY-MM-DD - [Optimize Memory in dl/trainer.py]
**Learning:** Using `torch.bmm` to compute the mean of outer products over a batch dimension incurs O(B N^2) memory allocation.
**Action:** Rewrite the operation as `(rho.T @ rho) / rho.size(0)` to optimize memory allocation to O(N^2).
