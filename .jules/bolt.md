## 2025-02-25 - Optimize Outer Product Calculation
**Learning:** PyTorch `bmm` with `unsqueeze` creates large intermediate tensors of size O(B * N^2) for batch outer products. Matrix multiplication with transpose calculates the same result efficiently in O(N^2) memory footprint, significantly speeding up backprop equivalent operations.
**Action:** Replace `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` with `(rho.T @ rho) / batch_size` in gradient updates.
