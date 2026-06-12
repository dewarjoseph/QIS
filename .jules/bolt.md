## 2024-05-24 - Batched Outer Product Optimization
**Learning:** In the Energetic Topology engine, computing batched outer products using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` creates a massive $O(B N^2)$ memory bottleneck.
**Action:** Replace it with a mathematically equivalent matrix multiplication `(rho.T @ rho) / rho.size(0)` which operates in $O(N^2)$ space and is significantly faster.
