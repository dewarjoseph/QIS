## 2024-06-04 - Optimize batch outer product in PyTorch
**Learning:** `torch.bmm(X.unsqueeze(2), X.unsqueeze(1)).mean(0)` allocates O(B N^2) memory and is computationally slow. It can be algebraically simplified to a single matrix multiplication `(X.T @ X) / X.size(0)` reducing memory allocation to O(N^2) and significantly speeding up computation.
**Action:** Always look for algebraic simplifications like matrix multiplications before relying on `unsqueeze` and `bmm` followed by reductions over the batch dimension.
