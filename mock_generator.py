import numpy as np
import json
import os

def generate_mock_data(n_nodes=100, embed_dim=256, n_clusters=4, filepath="latent_state.npz"):
    """
    Synthesizes a "Dark Matter" structural grammar of a quantum-thermodynamic network.
    Generates high-dimensional embeddings, adjacency matrix with wormholes, and thermodynamic signatures.
    """
    print(f"Generating synthetic Epistemological Data for {n_nodes} nodes...")

    # 1. Embeddings: Grouped into semantic clusters in 256D space
    embeddings = np.zeros((n_nodes, embed_dim))
    cluster_labels = np.zeros(n_nodes, dtype=int)

    nodes_per_cluster = n_nodes // n_clusters

    # Generate distinct centers for each cluster
    cluster_centers = np.random.randn(n_clusters, embed_dim) * 5.0

    for c in range(n_clusters):
        start_idx = c * nodes_per_cluster
        # Handle remainder for the last cluster
        end_idx = n_nodes if c == n_clusters - 1 else (c + 1) * nodes_per_cluster

        # Add gaussian noise around the cluster center
        noise = np.random.randn(end_idx - start_idx, embed_dim) * 1.5
        embeddings[start_idx:end_idx] = cluster_centers[c] + noise
        cluster_labels[start_idx:end_idx] = c

    # 2. Thermodynamic Signatures
    # Energy: High for some clusters (volatile/exploring), low for others (crystallized)
    energy_level = np.zeros(n_nodes)
    # Plasticity: How easily edges change
    plasticity = np.zeros(n_nodes)
    # Decoherence: How 'classical' vs 'quantum' a node is
    decoherence_rate = np.random.uniform(0.01, 0.5, n_nodes)

    for c in range(n_clusters):
        start_idx = c * nodes_per_cluster
        end_idx = n_nodes if c == n_clusters - 1 else (c + 1) * nodes_per_cluster

        if c == 0:
            # Cluster 0: Volatile, high energy, high plasticity
            energy_level[start_idx:end_idx] = np.random.uniform(0.8, 1.0, end_idx - start_idx)
            plasticity[start_idx:end_idx] = np.random.uniform(0.7, 1.0, end_idx - start_idx)
        elif c == 1:
            # Cluster 1: Crystallized, foundational
            energy_level[start_idx:end_idx] = np.random.uniform(0.0, 0.2, end_idx - start_idx)
            plasticity[start_idx:end_idx] = np.random.uniform(0.0, 0.1, end_idx - start_idx)
        else:
            # Other Clusters: Mixed state
            energy_level[start_idx:end_idx] = np.random.uniform(0.3, 0.7, end_idx - start_idx)
            plasticity[start_idx:end_idx] = np.random.uniform(0.2, 0.6, end_idx - start_idx)

    # 3. Adjacency Matrix (Topological Network Graph)
    adjacency = np.zeros((n_nodes, n_nodes))

    # Intra-cluster connections (dense)
    for c in range(n_clusters):
        start_idx = c * nodes_per_cluster
        end_idx = n_nodes if c == n_clusters - 1 else (c + 1) * nodes_per_cluster

        # Connect nodes within the same cluster with high probability
        sub_adj = np.random.rand(end_idx - start_idx, end_idx - start_idx) < 0.3
        np.fill_diagonal(sub_adj, 0)
        adjacency[start_idx:end_idx, start_idx:end_idx] = sub_adj * np.random.uniform(0.5, 1.0, (end_idx-start_idx, end_idx-start_idx))

    # Symmetrize dense connections
    adjacency = np.maximum(adjacency, adjacency.T)

    # 4. "Wormhole" connections (sparse, long-distance semantic leaps between different clusters)
    # Generate ~5% wormhole probability between nodes not in the same cluster
    mask_diff_clusters = cluster_labels[:, None] != cluster_labels[None, :]
    wormhole_mask = (np.random.rand(n_nodes, n_nodes) < 0.02) & mask_diff_clusters

    # Strong geometric weights for wormholes
    wormhole_weights = np.random.uniform(1.5, 2.5, (n_nodes, n_nodes))
    adjacency[wormhole_mask] = wormhole_weights[wormhole_mask]

    # Symmetrize final adjacency
    adjacency = np.maximum(adjacency, adjacency.T)

    # 5. Export to compressed NPZ
    np.savez_compressed(
        filepath,
        embeddings=embeddings,
        adjacency=adjacency,
        energy_level=energy_level,
        plasticity=plasticity,
        decoherence_rate=decoherence_rate,
        cluster_labels=cluster_labels
    )
    print(f"Successfully generated mock data artifact: {filepath}")

    # Also save a small JSON metadata for quick inspection
    meta = {
        "n_nodes": n_nodes,
        "embed_dim": embed_dim,
        "n_clusters": n_clusters,
        "wormhole_edges": int(np.sum(wormhole_mask) // 2)
    }
    with open("mock_metadata.json", "w") as f:
        json.dump(meta, f, indent=4)

if __name__ == "__main__":
    generate_mock_data()