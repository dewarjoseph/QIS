## 2024-05-18 - Optimized Memory Allocation using `@` Operator vs `torch.bmm`
**Learning:** Computing the batch average outer product matrix using `torch.bmm(tensor.unsqueeze(2), tensor.unsqueeze(1)).mean(0)` generates an intermediate tensor of O(B N^2), causing significant memory spikes and cache thrashing when batch size (B) is large.
**Action:** Replace this pattern mathematically. Use `(tensor.T @ tensor) / tensor.size(0)` to reduce the operation to O(N^2) memory footprint using direct batched dot-products.
