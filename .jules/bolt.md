## 2026-08-27 - Optimize outer product memory allocation
**Learning:** Using `torch.bmm` for outer products across a batch dimension scales memory allocation at O(B N^2), causing significant overhead in high-frequency integration loops.
**Action:** Replace `torch.bmm` with `(rho.T @ rho) / rho.size(0)` when computing the mean outer product matrix, reducing memory complexity to O(N^2) and significantly improving thermodynamic compute efficiency.
