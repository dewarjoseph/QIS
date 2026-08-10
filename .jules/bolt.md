## 2026-01-01 - Optimizing Batch Matrix Multiplication (bmm)
**Learning:** `torch.bmm(rho_c.unsqueeze(2), rho_c.unsqueeze(1)).mean(0)` scales as O(B * N^2) in memory and requires broadcasting. It is mathematically equivalent to computing the batch covariance matrix `(rho_c.T @ rho_c) / batch_size`.
**Action:** Replace batched outer products with direct matrix multiplication (`.T @ .`) and division by batch size, eliminating intermediate 3D tensors and significantly improving memory usage and performance during high-frequency integration steps.
