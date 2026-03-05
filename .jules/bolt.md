## 2024-05-18 - [Optimizing engine.py step() execution]
**Learning:** PyTorch operations like `torch.sum(torch.abs(self.W), dim=1)` inside the high-frequency `step()` loop are a small but notable overhead for performance when `W` doesn't change during the settling phase.
**Action:** Compute invariant properties like weight sums or net metabolic tax outside the `step()` loop when topology does not change (during `settle()`), or only apply the full calculation when `W` updates. But we need to verify if `W` changes during `settle()`. It explicitly says "Topology (W) is NOT evolved during settling."

## 2025-03-03 - [Optimize high-frequency loops with PyTorch in-place tensor operations]
**Learning:** In PyTorch, using standard arithmetic operators (`+`, `-`, `*`, `**`) creates new temporary tensors in memory, leading to allocation overhead. Within high-frequency loops like `VectorizedEnergeticEngine.step()`, replacing these with in-place operations (`.add_()`, `.sub_()`, `.mul_()`, `.pow_()`, `.clamp_()`) can reduce execution latency by orders of magnitude and reduce memory pressure.
**Action:** Always prefer in-place PyTorch tensor operations within the performance-critical inner loops of the physics engine, especially when the intermediate tensor values are no longer needed.

## 2024-03-04 - Fusing Tensor Operations
**Learning:** In highly iterated loops like `VectorizedEnergeticEngine.step()`, creating temporary tensors causes significant allocation overhead. I noticed multiple distinct calls to `tanh` for computing activation and derivative, along with new allocations in `.sub_(var1 * var2)` which caused implicit tensor creations.
**Action:** When working in tight PyTorch tensor update loops, always fuse logic by directly applying `.mul_()`, `.add_()`, and `.sub_()` on a pre-allocated or discarded tensor (like `net_input` instead of `errors`), and use `alpha` in `.sub_` for fused multiply-add without temporary tensor allocation.

## 2025-03-03 - [Optimize sparse subset updates using indexing in tight loops]
**Learning:** In PyTorch, constructing a full `(batch_size, N)` zero tensor to apply a small update (like a nudge force on a few output nodes) adds severe and unnecessary memory allocation overhead in high-frequency loops (e.g., `VectorizedEnergeticEngine.step()`).
**Action:** Use advanced indexing combined with in-place operations (`neg_dE[:, nudge_ids].add_(nudge_err, alpha=nudge_beta)`) to perform updates only on the necessary sparse subset without allocating an intermediate full-sized dense zero tensor.
