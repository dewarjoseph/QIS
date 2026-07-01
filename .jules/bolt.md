## YYYY-MM-DD - Optimizing Batched Outer Products
**Learning:** PyTorch's `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` allocates intermediate tensors of size O(B * N^2). This creates significant memory overhead and slows down training.
**Action:** Replace `torch.bmm(...).mean(0)` with `(rho.T @ rho) / rho.size(0)`. This reduces memory allocation to O(N^2) and noticeably speeds up the operation.
