## 2024-05-18 - [Optimize Batch Outer Products]
**Learning:** When computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`), intermediate tensor allocations (like unsqueezing and `bmm`) can lead to high memory usage, scaling at O(B N^2).
**Action:** Replace this operation with a batched matrix multiplication (`(rho.T @ rho) / rho.size(0)`), which reduces memory allocation to O(N^2) by avoiding unnecessary intermediate tensors and is typically faster on modern hardware.
