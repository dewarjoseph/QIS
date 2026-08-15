## 2026-05-18 - Replaced batched outer products with direct matrix multiplication

**Learning:** The continuous thermodynamic engine previously relied on `torch.bmm` to compute the mean of outer products over the batch dimension, allocating O(B N^2) memory. This caused dynamic resizing penalties and wasted computational heat.
**Action:** Refactored the calculation to `(rho.T @ rho) / rho.size(0)`, drastically reducing intermediate allocations to O(N^2) and conforming to our thermodynamic efficiency directives.
