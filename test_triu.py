import numpy as np
import time

def old_way(ids, sub_matrix):
    upper_indices = np.triu_indices(len(ids), k=1)
    if upper_indices[0].size == 0:
        return None
    distances = sub_matrix[upper_indices]
    min_idx = np.argmin(distances)
    min_dist = distances[min_idx]
    r = upper_indices[0][min_idx]
    c = upper_indices[1][min_idx]
    return min_dist, r, c

def new_way(ids, sub_matrix):
    n = len(ids)
    if n <= 1:
        return None
    mask = np.arange(n).reshape(-1, 1) < np.arange(n)
    masked_dist = np.where(mask, sub_matrix, np.inf)
    min_flat_idx = np.argmin(masked_dist)
    r, c = np.unravel_index(min_flat_idx, sub_matrix.shape)
    min_dist = masked_dist[r, c]
    return min_dist, r, c

n = 50
ids = np.arange(n)
sub_matrix = np.random.rand(n, n)
sub_matrix += sub_matrix.T
sub_matrix[np.diag_indices_from(sub_matrix)] = 1e9

print(old_way(ids, sub_matrix))
print(new_way(ids, sub_matrix))

# Timing
t0 = time.time()
for _ in range(1000):
    old_way(ids, sub_matrix)
t1 = time.time()
for _ in range(1000):
    new_way(ids, sub_matrix)
t2 = time.time()
print(f"Old: {t1-t0:.4f}")
print(f"New: {t2-t1:.4f}")
