## 2024-05-18 - Optimize Outer Product Averaging
**Learning:** Computing outer products with batch dimension using `torch.bmm` (`torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`) is memory inefficient because it allocates a `(Batch, N, N)` tensor.
**Action:** Replace it with the mathematically equivalent operation `(rho.T @ rho) / batch_size`. This reduces intermediate tensor allocation to `O(N^2)` memory instead of `O(B*N^2)` and leverages highly optimized BLAS routines for matrix multiplication.
