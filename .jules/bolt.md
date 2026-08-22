## 2026-08-22 - Batched Outer Product Optimization
**Learning:** Computing mean outer products over a batch using `torch.bmm` involves creating a large BxNxN intermediate tensor, allocating O(B N^2) memory. By reframing this operation mathematically as a scaled matrix multiplication `(rho.T @ rho) / batch_size`, we avoid allocating the 3D tensor, reducing memory footprint to O(N^2) and accelerating the operation significantly.
**Action:** When computing batched outer products of 2D tensors, prefer the transposed matrix multiplication approach `(X.T @ X) / batch_size` over `torch.bmm`.
