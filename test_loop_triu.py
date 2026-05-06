import numpy as np
import time

def test_triu():
    n = 100
    sub_matrix = np.random.rand(n, n)
    sub_matrix += sub_matrix.T

    t0 = time.time()
    for _ in range(1000):
        upper_indices = np.triu_indices(n, k=1)
        distances = sub_matrix[upper_indices]
        min_idx = np.argmin(distances)
        _ = distances[min_idx]
    t1 = time.time()

    for _ in range(1000):
        mask = np.arange(n).reshape(-1, 1) < np.arange(n)
        masked_dist = np.where(mask, sub_matrix, np.inf)
        min_flat_idx = np.argmin(masked_dist)
        r, c = np.unravel_index(min_flat_idx, sub_matrix.shape)
        _ = masked_dist[r, c]
    t2 = time.time()

    print(f"Old np.triu_indices: {t1-t0:.4f}")
    print(f"New np.where mask: {t2-t1:.4f}")

test_triu()
