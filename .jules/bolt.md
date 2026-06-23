## 2024-06-23 - Batched Matrix Multiplication Memory Allocation Overheads
**Learning:** In PyTorch high-frequency integration loops, using generic `batch_size` variables or `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` leads to dynamic memory allocations taking $O(B N^2)$ instead of $O(N^2)$.
**Action:** Replace `torch.bmm` over batched items to `(rho.T @ rho) / rho.size(0)` without sacrificing math accuracy to optimize the codebase, and verify correctness with `torch.allclose(..., atol=1e-5)` due to floating-point shifts.
