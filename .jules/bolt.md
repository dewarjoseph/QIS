## 2026-06-16 - Optimize batched outer product memory allocation
**Learning:** Computing outer products over a batch using `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` causes an unnecessary O(B N^2) memory allocation.
**Action:** Replace it with `(rho.T @ rho) / rho.size(0)` to directly compute the average in O(N^2) memory space.