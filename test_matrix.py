import numpy as np
import time

num_committees = 1000
num_nodes = 5000
valid_committees = []
node_idx = 0
for i in range(num_committees):
    size = np.random.randint(2, 10)
    valid_committees.append(list(range(node_idx, min(node_idx + size, num_nodes))))
    node_idx += size
    if node_idx >= num_nodes:
        break

num_committees = len(valid_committees)
w_matrix = np.random.randn(num_nodes, num_nodes)
w_matrix[np.abs(w_matrix) < 1.5] = 0 # make sparse

# Method 1
start1 = time.time()
dist_matrix1 = np.full((num_committees, num_committees), 1e9)
for i in range(num_committees):
    c_i_indices = valid_committees[i]
    for j in range(i + 1, num_committees):
        c_j_indices = valid_committees[j]
        w_between = w_matrix[np.ix_(c_i_indices, c_j_indices)]
        non_zero_weights = w_between[np.abs(w_between) > 0]
        if len(non_zero_weights) > 0:
            mean_strength = np.mean(np.abs(non_zero_weights))
            if mean_strength > 0:
                dist = 1.0 / mean_strength
                dist_matrix1[i, j] = dist
                dist_matrix1[j, i] = dist
end1 = time.time()

# Method 2
start2 = time.time()
dist_matrix2 = np.full((num_committees, num_committees), 1e9)
if num_committees > 0:
    M = np.zeros((num_committees, w_matrix.shape[0]), dtype=np.float32)
    for i, c in enumerate(valid_committees):
        M[i, c] = 1.0

    w_abs = np.abs(w_matrix)
    sum_W = M @ w_abs @ M.T
    count_W = M @ (w_abs > 0).astype(np.float32) @ M.T

    mean_strength = np.divide(sum_W, count_W, out=np.zeros_like(sum_W), where=count_W > 0)

    upper_mask = np.triu(np.ones((num_committees, num_committees), dtype=bool), k=1)
    valid_mask = upper_mask & (mean_strength > 0) & (count_W > 0)

    dist_matrix2[valid_mask] = 1.0 / mean_strength[valid_mask]
    dist_matrix2.T[valid_mask] = 1.0 / mean_strength[valid_mask]
end2 = time.time()

print(f"Method 1: {end1 - start1:.4f}s")
print(f"Method 2: {end2 - start2:.4f}s")
print(f"Match: {np.allclose(dist_matrix1, dist_matrix2)}")
