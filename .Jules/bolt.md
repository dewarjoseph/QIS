## 2024-05-18 - Optimized `_build_ultrametric_tree` distance matrix extraction
**Learning:** In `core/agent.py` within `_build_ultrametric_tree`, `np.triu_indices` was creating large coordinate arrays iteratively in a `while` loop, which is a known computational bottleneck when clustering sub-graphs.
**Action:** Replaced `np.triu_indices` with a vectorized boolean mask approach (`np.where(np.arange(n).reshape(-1, 1) < np.arange(n), sub_matrix, np.inf)`) to extract the minimum distance matrix values, resulting in significantly faster performance without degrading readability.
