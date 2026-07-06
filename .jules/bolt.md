## YYYY-MM-DD - [Optimize Batch Outer Products]
**Learning:** Computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` causes massive intermediate O(B N^2) memory allocations and is computationally slow.
**Action:** Replace it with the mathematically equivalent `(rho.T @ rho) / rho.size(0)` which is O(N^2) in memory and significantly faster.
