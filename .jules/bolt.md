## YYYY-MM-DD - Optimize outer product calculation in PyTorch
**Learning:** In PyTorch high-frequency integration loops, computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` creates significant intermediate memory allocations, scaling as O(B N^2).
**Action:** Replace `torch.bmm` with `(rho.T @ rho) / rho.size(0)` to optimize memory allocation down to O(N^2) and significantly speed up calculations.
