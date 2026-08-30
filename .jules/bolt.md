## YYYY-MM-DD - Optimize Batched Outer Products in PyTorch
**Learning:** Using `torch.bmm` with `unsqueeze` for batched outer products allocates massive $O(B N^2)$ intermediate tensors, creating severe memory bottlenecks and slowing down computation compared to a direct mathematical equivalent.
**Action:** Always compute batched outer products mathematically via matrix multiplication `(X.T @ X) / batch_size` to optimize memory and speed by reducing allocations to $O(N^2)$.
