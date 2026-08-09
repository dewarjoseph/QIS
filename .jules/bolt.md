## YYYY-MM-DD - Optimized Memory Allocation in EnergeticClassifier
**Learning:** In PyTorch, computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` is memory-inefficient (O(B N^2)).
**Action:** Replace it with `(rho.T @ rho) / rho.size(0)` to optimize memory allocation to O(N^2), avoiding large intermediate tensor allocations.
