## 2026-06-20 - Removed SciPy dependency for KL divergence
**Learning:** Removed heavy `scipy` dependency by explicitly computing Kullback-Leibler divergence with NumPy using normalized probabilities and boolean masking (`P > 0 & Q > 0`) to avoid NaNs.
**Action:** Apply manual KL divergence computations directly in NumPy rather than relying on external, slow-to-load modules.
