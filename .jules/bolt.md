## YYYY-MM-DD - Optimize batched outer products in EnergeticClassifier
**Learning:** In PyTorch high-frequency integration loops, computing the mean of outer products over a batch dimension using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` is highly inefficient, taking O(B N^2) memory and scaling poorly.
**Action:** Replace `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` with `(rho.T @ rho) / rho.size(0)`. This avoids creating B individual NxN matrices, optimizing memory allocation from O(B N^2) to O(N^2) and executing ~18x faster.
