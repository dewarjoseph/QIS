import time
import sys

def benchmark():
    try:
        import numpy as np
    except ImportError:
        print("Numpy not found. Cannot run benchmark.")
        return

    def original_find_min(active_ids, cluster_distances):
        min_dist = 1e10
        merge_pair = None
        for i_idx in range(len(active_ids)):
            for j_idx in range(i_idx + 1, len(active_ids)):
                c1 = active_ids[i_idx]
                c2 = active_ids[j_idx]
                if cluster_distances[c1, c2] < min_dist:
                    min_dist = cluster_distances[c1, c2]
                    merge_pair = (c1, c2)
        return min_dist, merge_pair

    def optimized_find_min(active_ids, cluster_distances):
        if not active_ids:
            return 1e10, None

        ids = np.array(active_ids)
        n_active = len(ids)
        # Extract sub-matrix of active distances
        sub_matrix = cluster_distances[np.ix_(ids, ids)]

        # Only check upper triangle (excluding diagonal) to find min
        # Use boolean mask to avoid allocating index arrays (faster than triu_indices)
        if n_active < 2:
            return 1e10, None

        mask = np.arange(n_active).reshape(-1, 1) < np.arange(n_active)
        masked_sub_matrix = np.where(mask, sub_matrix, np.inf)

        flat_min_idx = np.argmin(masked_sub_matrix)
        min_dist = masked_sub_matrix.flat[flat_min_idx]

        if min_dist >= 1e9: # Matching the threshold in the code
            return min_dist, None

        row_idx, col_idx = np.unravel_index(flat_min_idx, (n_active, n_active))

        return min_dist, (ids[row_idx], ids[col_idx])

    # Setup
    num_committees = 500
    active_clusters = {i: {} for i in range(num_committees)}
    cluster_distances = np.random.uniform(0.1, 10.0, size=(num_committees, num_committees))
    # Ensure symmetry
    cluster_distances = (cluster_distances + cluster_distances.T) / 2
    np.fill_diagonal(cluster_distances, 1e9)

    active_ids = list(active_clusters.keys())

    # Warmup
    original_find_min(active_ids, cluster_distances)
    optimized_find_min(active_ids, cluster_distances)

    # Benchmark Original
    start = time.time()
    for _ in range(100):
        original_find_min(active_ids, cluster_distances)
    end = time.time()
    original_time = (end - start) / 100
    print(f"Original nested loop avg time: {original_time:.6f}s")

    # Benchmark Optimized
    start = time.time()
    for _ in range(100):
        optimized_find_min(active_ids, cluster_distances)
    end = time.time()
    optimized_time = (end - start) / 100
    print(f"Optimized numpy approach avg time: {optimized_time:.6f}s")

    if original_time > 0:
        improvement = (original_time - optimized_time) / original_time * 100
        print(f"Improvement: {improvement:.2f}%")

if __name__ == "__main__":
    benchmark()
