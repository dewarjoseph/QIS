## 2024-06-10 - O(B N^2) to O(N^2) memory reduction for outer products
**Learning:** When computing the mean of outer products over a batch dimension (e.g., `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)`), it unnecessarily allocates O(B N^2) memory which scales poorly with batch size and matrix dimensions.
**Action:** Rewrite the operation as `(rho.T @ rho) / rho.size(0)` to avoid O(B N^2) allocation and compute the average in O(N^2) memory.
