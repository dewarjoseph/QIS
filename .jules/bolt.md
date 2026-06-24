## 2024-05-18 - Optimize batched outer product calculation
**Learning:** PyTorch batched outer products via `torch.bmm(x.unsqueeze(2), x.unsqueeze(1)).mean(0)` create unnecessary intermediate tensors of shape (Batch, N, N). When you only need the mean, this is equivalent to the matrix multiplication `(x.T @ x) / x.size(0)`.
**Action:** Replace `bmm.mean(0)` with `(x.T @ x) / x.size(0)` to save memory and reduce computational bottleneck.
