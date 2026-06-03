## 2024-05-19 - [Optimize Batched Tensor Products]
**Learning:** In PyTorch, allocating large intermediary tensors via operations like `torch.bmm(rho.unsqueeze(2), rho.unsqueeze(1)).mean(0)` creates massive computational overhead ($O(B \cdot N^2)$). We can leverage linear algebra to skip the intermediate volume.
**Action:** When computing the mean of outer products over a batch dimension, use the algebraic equivalent `(rho.T @ rho) / rho.size(0)` to reduce the operation's time/space complexity to $O(N^2)$.
