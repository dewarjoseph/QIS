## 2026-05-30 - Pre-allocating noise buffers
**Learning:** In PyTorch high-frequency integration loops (e.g. `step_inference`), dynamically allocating memory for noise with `torch.randn_like()` introduces a computational bottleneck. Even replacing it with `torch.empty_like().normal_()` allocates a new tensor.
**Action:** Always pre-allocate the noise buffer in the `__init__` (e.g., `self._noise_buffer = torch.empty(...)`) and reuse it with `.normal_()` within the continuous-time engine loops.
