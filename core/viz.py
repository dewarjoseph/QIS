import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection

def fruchterman_reingold_layout(W: torch.Tensor, iterations: int = 50, optimal_distance: float = 0.1):
    """
    Pure PyTorch implementation of Fruchterman-Reingold force-directed layout.
    """
    N = W.shape[0]
    device = W.device

    # Random initial positions in [-1, 1]
    pos = torch.rand((N, 2), device=device) * 2 - 1.0

    # Pre-compute adjacency and edge weights
    W_abs = torch.abs(W)
    adj = (W_abs > 0.0).float()

    # Pre-compute constant factors and masks
    opt_dist_sq = optimal_distance ** 2
    # Self-repulsion mask: (N, N, 1) to avoid division by zero on diagonal and zeroing self-force
    self_repulsion_mask = (1 - torch.eye(N, device=device)).unsqueeze(-1)

    # Pre-compute attractive force base: (N, N, 1)
    # attractive_force = -diff * (dist^2 / optimal_distance / dist).unsqueeze(-1) * adj.unsqueeze(-1) * W_abs.unsqueeze(-1)
    # attractive_force = -diff * (dist / optimal_distance).unsqueeze(-1) * adj.unsqueeze(-1) * W_abs.unsqueeze(-1)
    # We can pre-combine adj and W_abs
    attractive_weights = (adj * W_abs).unsqueeze(-1)

    # Temperature (step size) cools down over time
    t = 1.0
    dt = t / iterations

    # Hoist unsqueezed versions of pos. Since pos is updated in-place, these views stay valid.
    pos_u1 = pos.unsqueeze(1) # (N, 1, 2)
    pos_u0 = pos.unsqueeze(0) # (1, N, 2)

    for _ in range(iterations):
        # Calculate pairwise differences and distances
        diff = pos_u1 - pos_u0  # (N, N, 2)
        dist = torch.norm(diff, dim=-1, keepdim=True)  # (N, N, 1)

        # Avoid division by zero
        dist.clamp_(min=1e-5)

        # Repulsive forces (Coulomb-like)
        # f_r = (optimal_distance^2 / dist) * (diff / dist) = diff * (optimal_distance^2 / dist^2)
        dist_sq = dist.square()
        repulsive_force = diff * (opt_dist_sq / dist_sq)
        # Diagonal is self-repulsion (set to 0)
        repulsive_force.mul_(self_repulsion_mask)
        force = torch.sum(repulsive_force, dim=1)  # (N, 2)

        # Attractive forces (Hooke-like along edges)
        # f_a = (dist^2 / optimal_distance) * (-diff / dist) = -diff * (dist / optimal_distance)
        attractive_force = diff.neg() * (dist / optimal_distance) * attractive_weights
        force.add_(torch.sum(attractive_force, dim=1))  # (N, 2)

        # Limit displacement by temperature and apply
        force_mag = torch.norm(force, dim=-1, keepdim=True)
        force_mag.clamp_(min=1e-5)
        displacement = force.mul_(torch.clamp(force_mag, max=t).div_(force_mag))

        # Update in-place to keep views valid
        pos.add_(displacement)

        # Cool down
        t -= dt

    return pos

def plot_network_topology(W: np.ndarray | torch.Tensor, internal_energy: np.ndarray | torch.Tensor, committees: list[list[int]], fisher_metric: np.ndarray | torch.Tensor | None = None, filename: str = "symbiogenesis_topology.png", epiphany_metrics: dict = None):
    """
    Visualizes the physical matrix (W) using a pure PyTorch force-directed layout.
    Nodes are colored based on internal_energy (Blue = Cold/Stable, Red = Hot/High-Error).
    Edges are drawn as thin, solid lines for standard edges and thick, dashed lines for strong λ-connections.
    Committees are highlighted with a bounding box.
    epiphany_metrics allows drawing HUD metadata for KL divergence and epochs.
    """
    if not isinstance(W, torch.Tensor):
        W = torch.tensor(W, dtype=torch.float32)
    if not isinstance(internal_energy, torch.Tensor):
        internal_energy = torch.tensor(internal_energy, dtype=torch.float32)
    if fisher_metric is not None and not isinstance(fisher_metric, torch.Tensor):
        fisher_metric = torch.tensor(fisher_metric, dtype=torch.float32)

    # Average internal energy over batch if it has a batch dimension
    if internal_energy.ndim == 2:
        internal_energy = internal_energy.mean(dim=0) if isinstance(internal_energy, torch.Tensor) else np.mean(internal_energy, axis=0)

    n_nodes = W.shape[0]

    # Compute layout on the same device as W (or fallback to CPU for small graphs)
    pos_tensor = fruchterman_reingold_layout(W)
    pos = pos_tensor.cpu().numpy()

    W_np = W.cpu().numpy()
    energy_np = internal_energy.cpu().numpy()
    fisher_np = fisher_metric.cpu().numpy() if fisher_metric is not None else np.zeros(n_nodes)

    # Prepare figure
    fig, ax = plt.subplots(figsize=(12, 12))

    # Separate edges into standard and strong (λ-connections) using vectorized operations
    # avoiding O(N^2) python loops
    row, col = np.triu_indices(n_nodes, k=1)
    weights = W_np[row, col]

    non_zero_mask = np.abs(weights) > 0.0
    valid_row = row[non_zero_mask]
    valid_col = col[non_zero_mask]
    valid_weights = weights[non_zero_mask]

    strong_mask = np.abs(valid_weights) >= 0.8
    std_mask = ~strong_mask

    # Pre-allocate segments array instead of python lists
    valid_segments = np.stack((pos[valid_row], pos[valid_col]), axis=1)

    strong_segments = valid_segments[strong_mask]
    standard_segments = valid_segments[std_mask]

    # Draw standard edges
    if len(standard_segments) > 0:
        lc_std = LineCollection(standard_segments, linewidths=1.0, alpha=0.5, linestyle='solid', colors='gray')
        ax.add_collection(lc_std)

    # Draw strong λ-connections
    if len(strong_segments) > 0:
        lc_str = LineCollection(strong_segments, linewidths=2.5, alpha=0.8, linestyle='dashed', colors='black')
        ax.add_collection(lc_str)

    # Node colors based on internal energy
    cmap = plt.cm.coolwarm
    vmin = 0.0
    vmax = max(0.1, np.max(energy_np)) # Avoid division by zero
    node_colors = [cmap((e - vmin) / (vmax - vmin)) for e in energy_np]

    # Scale node size by fisher metric (Curvature)
    base_size = 50
    node_sizes = base_size * (1.0 + (fisher_np * 100.0))

    # Draw nodes
    ax.scatter(pos[:, 0], pos[:, 1], s=node_sizes, c=node_colors, edgecolors='black', linewidths=1.0, zorder=3)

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

    # Epiphany Metrics HUD
    if epiphany_metrics:
        hud_text = f"Riemann Phase Epoch: {epiphany_metrics.get('epoch', 'N/A')}\n"
        hud_text += f"---\n"
        hud_text += f"KL Divergence (GUE): {epiphany_metrics.get('kl_gue', 1.0):.4f}\n"
        hud_text += f"KL Divergence (GOE): {epiphany_metrics.get('kl_goe', 1.0):.4f}\n"
        hud_text += f"Spacings: {epiphany_metrics.get('valid_eigenvalues', 0)}\n"
        hud_text += f"Pink Noise Scale: {epiphany_metrics.get('pink_noise', 'N/A')}\n"
        
        # Color HUD based on GUE transition (Red if GOE < GUE, Green if GUE < GOE)
        kl_gue = epiphany_metrics.get('kl_gue', 1.0)
        kl_goe = epiphany_metrics.get('kl_goe', 1.0)
        hud_color = '#d8f4d8' if kl_gue < kl_goe else '#f4d8d8'
        border_color = 'green' if kl_gue < kl_goe else 'darkred'

        ax.text(
            0.02, 0.98,
            hud_text,
            transform=ax.transAxes,
            fontsize=12,
            verticalalignment='top',
            color='black',
            weight='bold',
            bbox=dict(facecolor=hud_color, alpha=0.9, edgecolor=border_color, boxstyle='round,pad=0.5')
        )

    plt.title("Agentic Thermodynamic Topology\n(Blue: Cold, Red: Hot | Size: Curvature/Fisher Info)", fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
