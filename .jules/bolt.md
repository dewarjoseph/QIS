## YYYY-MM-DD - Remove scipy and networkx dependencies
**Learning:** The `scipy` dependency can be avoided by manually computing the KL divergence using NumPy. `scipy.stats.entropy` normalizes inputs automatically, so manual normalization is required when replacing it.
**Action:** Explicitly normalize input arrays and use a boolean mask to prevent NaN errors when computing KL divergence without `scipy`. Avoid introducing massive external libraries for isolated functions to enforce digital sovereignty.
