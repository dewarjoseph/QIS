## 2024-05-24 - Pre-allocating noise and removing on-the-fly transposes
**Learning:** In PyTorch, calling `torch.randn_like` and `tensor.t()` inside a hot loop (like a continuous integration step) creates significant memory allocation overhead. Replacing `.t()` with `.matmul` (using vector-matrix instead of matrix-vector multiplication) and using a persistent tensor with `.normal_()` drastically speeds up the loop.
**Action:** Always pre-allocate noise buffers and avoid dynamic transposes in high-frequency integration loops in PyTorch.
