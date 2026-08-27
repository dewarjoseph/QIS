## YYYY-MM-DD - Optimizing batch operations in VectorizedEnergeticEngine
**Learning:** In PyTorch, using `torch.bmm` for batched outer products (`torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`) scales terribly (O(B N^2) memory and compute). For large batches or continuous integrations, this introduces significant intermediate tensor allocation overhead.
**Action:** Replaced the batched outer product loop with an optimized matrix multiplication `(rho.T @ rho) / batch_size`, reducing intermediate memory allocations and dramatically improving performance (O(N^2)).
