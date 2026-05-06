plan = """1. **Understand the problem**: The `_build_ultrametric_tree` function in `core/agent.py` calculates the minimum distance between clusters using `np.triu_indices` and array slicing `distances = sub_matrix[upper_indices]`. This operation creates large coordinate arrays at every step of the while loop, which is a known computational bottleneck (especially in Python). According to our memory, replacing `np.triu_indices` with a vectorized boolean mask approach using `np.where` will be much faster.

2. **Modify `core/agent.py`**:
   - Find the loop section inside `_build_ultrametric_tree`.
   - Replace the `np.triu_indices` logic with:
     ```python
        n = len(ids)
        if n <= 1:
            break

        mask = np.arange(n).reshape(-1, 1) < np.arange(n)
        masked_dist = np.where(mask, sub_matrix, np.inf)
        min_flat_idx = np.argmin(masked_dist)
        r, c = np.unravel_index(min_flat_idx, sub_matrix.shape)
        min_dist = masked_dist[r, c]

        if min_dist >= 1e9:
            break

        # Map back to original active IDs
        c1 = ids[r]
        c2 = ids[c]
     ```

3. **Complete pre-commit steps to ensure proper testing, verification, review, and reflection are done.**
4. **Submit the PR**."""
print(plan)
