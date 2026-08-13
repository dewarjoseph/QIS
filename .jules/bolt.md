## YYYY-MM-DD - O(B N^2) to O(N^2) memory allocation optimization
**Learning:** Computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` creates a massive memory overhead of O(B N^2).
**Action:** Optimize this operation to O(N^2) by using `(rho.T @ rho) / rho.size(0)` to reduce computational heat and prevent intermediate tensor allocations.
