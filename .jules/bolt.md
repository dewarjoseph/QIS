## 2024-05-27 - Batch Outer Product Memory Optimization
**Learning:** Computing the mean of outer products over a batch dimension using `torch.bmm(x.unsqueeze(2), x.unsqueeze(1)).mean(0)` requires O(B * N^2) memory because it materializes the BxNxN tensor before averaging.
**Action:** Replace `bmm(...).mean(0)` with `(x.T @ x) / x.size(0)` to perform the batch aggregation intrinsically via matrix multiplication, reducing memory complexity to O(N^2).
