## YYYY-MM-DD - [Optimize outer products mean in contrastive Hebbian updates]
**Learning:** In PyTorch, computing the mean of batched outer products `torch.bmm(X.unsqueeze(2), X.unsqueeze(1)).mean(0)` generates an enormous intermediate tensor of size `(B, N, N)`. This causes excessive memory allocation and I/O bottlenecks in training loops where `B` and `N` are large.
**Action:** Rewrite the operation as mathematically equivalent matrix multiplication `(X.T @ X) / X.size(0)` to completely avoid the batched O(B N^2) intermediate allocation, reducing it to O(N^2).
