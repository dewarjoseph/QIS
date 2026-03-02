import numpy as np
import torch
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def plot_network_topology(W: np.ndarray | torch.Tensor, internal_energy: np.ndarray | torch.Tensor, committees: list[list[int]], fisher_metric: np.ndarray | torch.Tensor | None = None, filename: str = "symbiogenesis_topology.png"):
    """
    Visualizes the physical matrix (W) using networkx and matplotlib.
    Nodes are colored based on internal_energy (Blue = Cold/Stable, Red = Hot/High-Error).
    Edges are drawn as thin, solid lines for standard edges and thick, dashed lines for strong λ-connections.
    Committees are highlighted with a bounding box.
    """
    if isinstance(W, torch.Tensor):
        W = W.cpu().numpy()
    if isinstance(internal_energy, torch.Tensor):
        internal_energy = internal_energy.cpu().numpy()

    # Average internal energy over batch if it has a batch dimension
    if internal_energy.ndim == 2:
        internal_energy = np.mean(internal_energy, axis=0)

    n_nodes = W.shape[0]
    G = nx.Graph()

    if isinstance(fisher_metric, torch.Tensor):
        fisher_metric = fisher_metric.cpu().numpy()

    # Add nodes with their internal energy and fisher metric as features
    for i in range(n_nodes):
        fm = fisher_metric[i] if fisher_metric is not None else 0.0
        G.add_node(i, energy=internal_energy[i], fisher_metric=fm)

    # Add edges based on the weight matrix W
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            weight = W[i, j]
            if abs(weight) > 0.0:  # Only add edges with non-zero weight
                G.add_edge(i, j, weight=weight)

    # Use spring layout based on edge weights
    # This will naturally pull highly resonant, distance-breaking wormholes into tight clusters
    pos = nx.spring_layout(G, weight='weight', seed=42)

    # Prepare figure
    fig, ax = plt.subplots(figsize=(12, 12))

    # Separate edges into standard and strong (λ-connections)
    standard_edges = []
    strong_edges = []
    for u, v, data in G.edges(data=True):
        if abs(data['weight']) >= 0.8:
            strong_edges.append((u, v))
        else:
            standard_edges.append((u, v))

    # Draw standard edges
    nx.draw_networkx_edges(G, pos, edgelist=standard_edges, width=1.0, alpha=0.5, style='solid', edge_color='gray', ax=ax)

    # Draw strong λ-connections
    nx.draw_networkx_edges(G, pos, edgelist=strong_edges, width=2.5, alpha=0.8, style='dashed', edge_color='black', ax=ax)

    # Node colors based on internal energy
    # We map energy to a colormap (Blue -> Red)
    node_energies = [G.nodes[i]['energy'] for i in G.nodes()]
    # Normalize energies for the colormap, assuming typical range is [0, 10] based on thermal cooling bounds
    # but we can just use the min and max observed to scale it better, or a fixed range.
    cmap = plt.cm.coolwarm
    vmin = 0.0
    vmax = max(0.1, np.max(node_energies)) # Avoid division by zero

    node_colors = [cmap((e - vmin) / (vmax - vmin)) for e in node_energies]

    # Scale node size by fisher metric (Curvature)
    base_size = 50
    node_sizes = []
    for i in range(n_nodes):
        fm = G.nodes[i]['fisher_metric']
        # Map fisher metric to a reasonable size multiplier
        size_mult = 1.0 + (fm * 100.0) # Arbitrary scaling factor, adjust as needed
        node_sizes.append(base_size * size_mult)

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, edgecolors='black', linewidths=1.0, ax=ax)

    # Highlight Committees with bounding boxes
    if committees:
        for i, committee in enumerate(committees):
            # Find bounding box for committee nodes
            xs = [pos[node][0] for node in committee]
            ys = [pos[node][1] for node in committee]

            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)

            # Add padding
            padding = 0.05
            width = (max_x - min_x) + 2 * padding
            height = (max_y - min_y) + 2 * padding

            # Select a color for the bounding box
            colors = ['#FFD700', '#FF69B4', '#00FFFF', '#32CD32', '#FF8C00']
            box_color = colors[i % len(colors)]

            # Create a Rectangle patch
            rect = patches.Rectangle(
                (min_x - padding, min_y - padding),
                width,
                height,
                linewidth=2,
                edgecolor=box_color,
                facecolor=box_color,
                alpha=0.2, # Semi-transparent fill
                zorder=0
            )
            ax.add_patch(rect)

            # Add a label near the bounding box
            ax.text(
                min_x - padding, max_y + padding + 0.02,
                f"Committee {i+1}",
                fontsize=10,
                color='black',
                weight='bold',
                bbox=dict(facecolor=box_color, alpha=0.5, edgecolor='none', boxstyle='round,pad=0.2')
            )

    plt.title("Agentic Thermodynamic Topology\n(Blue: Cold, Red: Hot | Size: Curvature/Fisher Info)", fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
