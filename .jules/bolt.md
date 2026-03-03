## 2024-05-18 - [Optimizing engine.py step() execution]
**Learning:** PyTorch operations like `torch.sum(torch.abs(self.W), dim=1)` inside the high-frequency `step()` loop are a small but notable overhead for performance when `W` doesn't change during the settling phase.
**Action:** Compute invariant properties like weight sums or net metabolic tax outside the `step()` loop when topology does not change (during `settle()`), or only apply the full calculation when `W` updates. But we need to verify if `W` changes during `settle()`. It explicitly says "Topology (W) is NOT evolved during settling."

## 2025-03-03 - [Optimize high-frequency loops with PyTorch in-place tensor operations]
**Learning:** In PyTorch, using standard arithmetic operators (`+`, `-`, `*`, `**`) creates new temporary tensors in memory, leading to allocation overhead. Within high-frequency loops like `VectorizedEnergeticEngine.step()`, replacing these with in-place operations (`.add_()`, `.sub_()`, `.mul_()`, `.pow_()`, `.clamp_()`) can reduce execution latency by orders of magnitude and reduce memory pressure.
**Action:** Always prefer in-place PyTorch tensor operations within the performance-critical inner loops of the physics engine, especially when the intermediate tensor values are no longer needed.
