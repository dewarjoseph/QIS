## 2025-06-01 - Optimizing Batch Outer Products
**Learning:** PyTorch `torch.bmm(unsqueeze(2), unsqueeze(1)).mean(0)` causes massive temporary memory allocations and slow execution time by expanding `(B, N, 1)` and `(B, 1, N)` into a full `(B, N, N)` tensor before averaging.
**Action:** Replace `bmm` based batch average outer product with a simple `(X.T @ X) / X.size(0)` matrix multiplication which achieves the same mathematical result while optimizing memory from O(B N^2) to O(N^2) and improving speed significantly.
