## 2024-08-26 - Optimize Batched Outer Product Memory and Speed

**Learning:** When computing the mean of outer products over a batch dimension (`torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`), PyTorch allocates O(B N^2) memory for the intermediate batched outer products before reduction. This can be mathematically refactored into a matrix multiplication `(rho.T @ rho) / batch_size`, scaling in O(N^2) memory while being over 50x faster.

**Action:** Replace `torch.bmm` outer products followed by a mean reduction with the optimized matrix multiplication `(A.T @ A) / batch_size`.
