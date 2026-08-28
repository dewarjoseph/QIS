## YYYY-MM-DD - [Title]
## YYYY-MM-DD - Batched Outer Product Memory Optimization
**Learning:** Using `torch.bmm(x.unsqueeze(2), x.unsqueeze(1)).mean(0)` for batch-averaged outer products forces PyTorch to allocate an O(B N^2) intermediate tensor before reducing.
**Action:** Always replace this pattern with `(x.T @ x) / x.size(0)` which directly computes the batch-averaged outer product in O(N^2) memory footprint, drastically improving high-frequency training loops.
