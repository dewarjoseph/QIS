## 2024-06-06 - Optimize batched outer product calculation
**Learning:** Using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` creates an intermediate tensor of size O(B * N^2), causing a memory and performance bottleneck in the training loop.
**Action:** Replace it with the mathematically equivalent `(rho.T @ rho) / rho.size(0)` which is O(N^2) in memory and significantly faster.
