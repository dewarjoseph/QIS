## YYYY-MM-DD - Optimize Batched Outer Products in Trainer
**Learning:** Computing the mean of outer products over a batch dimension using `torch.bmm(x.unsqueeze(2), x.unsqueeze(1)).mean(0)` scales poorly in memory (O(B*N^2)). This causes unnecessary intermediate tensor allocation and restricts scalability.
**Action:** Replace this pattern with `(x.T @ x) / x.size(0)` which is mathematically equivalent but avoids the O(B*N^2) memory allocation by reducing to an O(N^2) operation.
