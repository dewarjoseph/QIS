## 2024-06-02 - Batched Outer Product Optimization
**Learning:** When computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`), PyTorch allocates O(B N^2) memory which is a massive bottleneck in hot loops.
**Action:** Rewrite the operation algebraically as `(rho.T @ rho) / rho.size(0)` to directly compute the averaged matrix, reducing memory complexity to O(N^2) and vastly improving performance without sacrificing readability.
