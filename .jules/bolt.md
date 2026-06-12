## 2025-02-23 - Bolt: Removed Scipy from train_server.py
**Learning:** Heavy libraries like `scipy` can be replaced with direct manual numpy implementations for calculating information-theoretic metrics like KL Divergence (`stats.entropy`) to adhere to digital sovereignty goals and avoid container bloating.
**Action:** When KL Divergence is needed, calculate it using `P / np.sum(P)` normalization and a boolean mask `valid = (P > 0) & (Q > 0)` followed by `np.sum(P[valid] * np.log(P[valid] / Q[valid]))` manually.
