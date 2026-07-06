## YYYY-MM-DD - Memory Optimization for Outer Products
**Learning:** Batched operations like `torch.bmm` allocating O(B N^2) can become significant memory bottlenecks when computing outer products over batch dimensions.
**Action:** Replaced `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` with a mathematically equivalent, memory-efficient matrix multiplication `(rho.T @ rho) / rho.size(0)` reducing allocation to O(N^2).
