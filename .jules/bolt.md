## 2025-02-12 - Optimize batched outer product memory allocation
**Learning:** Batched outer products with torch.bmm.mean(0) allocate O(B N^2) memory which is an inefficient pattern.
**Action:** Replace torch.bmm.mean(0) with (rho.T @ rho) / rho.size(0) to compute mean outer products with O(N^2) memory footprint.
