## YYYY-MM-DD - [Optimize Outer Product Mean]
**Learning:** PyTorch's `torch.bmm(v.unsqueeze(2), v.unsqueeze(1)).mean(0)` dynamically allocates $\mathcal{O}(B \times N^2)$ memory for the batch dimension which introduces massive overhead.
**Action:** Replace batched outer products followed by a mean over the batch with the mathematically equivalent outer matrix multiplication over the batch axis: `(v.T @ v) / v.size(0)`. This reduces memory allocation to $\mathcal{O}(N^2)$ and is computationally much faster due to BLAS.
