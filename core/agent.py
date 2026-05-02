import numpy as np
import torch
import logging
import sys
import config
from core.engine import QuantumGlassEnergeticEngine

# Enforce UTF-8 encode on windows stdout pipes handling the background process
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _find_committees(W: torch.Tensor, internal_energy: torch.Tensor, cold_threshold=0.5, edge_threshold=0.4):
    """
    Identifies connected components (Committees) of nodes 
    connected by strong lambda-edges using GPU-resident Batched Label Propagation using batched label propagation on the GPU.
    """
    # 1. Masking Non-Cold Nodes
    # Using internal_energy[0] assuming batch_size=1 during active inference
    energy_1d = internal_energy[0] if internal_energy.dim() == 2 else internal_energy
    is_cold = energy_1d < cold_threshold

    cold_indices = torch.nonzero(is_cold, as_tuple=True)[0]

    if len(cold_indices) == 0:
        return []

    # 2. Adjacency Construction on the Cold Subgraph
    # Ensure symmetry and thresholding
    idx1 = cold_indices.unsqueeze(1)
    idx2 = cold_indices.unsqueeze(0)
    W_cold = W[idx1, idx2]

    adj_cold = (torch.abs(W_cold) > edge_threshold).float()
    adj_cold.fill_diagonal_(1.0)

    # 3. Label Propagation
    # Labels match the localized indices of the cold subgraph (0 to K-1)
    labels = torch.arange(len(cold_indices), device=W.device).float()

    # Pre-allocate temp tensor to avoid O(N^2) memory allocation on every iteration
    temp = torch.empty_like(adj_cold)

    # Run until convergence
    temp_adj_labels = torch.empty_like(adj_cold, dtype=labels.dtype)
    while True:
        # Multiply adj by labels. Labels broadcasts over the rows.
        # Done in-place into `temp` to avoid memory allocation latency
        torch.mul(adj_cold, labels, out=temp)
        new_labels = torch.max(temp, dim=1)[0]

        if torch.equal(labels, new_labels):
            break
        labels = new_labels

    # 4. Extract Committees
    unique_labels = torch.unique(labels)

    committees = []

    # We can bring the labels and indices to CPU *once*
    # to construct the final python lists for downstream formatting
    cold_indices_cpu = cold_indices.cpu().numpy()
    cold_labels_cpu = labels.cpu().numpy()
    unique_labels_cpu = unique_labels.cpu().numpy()

    for label in unique_labels_cpu:
        group_mask = (cold_labels_cpu == label)
        group_indices = cold_indices_cpu[group_mask].tolist()
        if len(group_indices) > 1:
            committees.append(group_indices)

    return committees


def _build_ultrametric_tree(valid_committees, committee_details, w_matrix):
    num_committees = len(valid_committees)
    if num_committees == 0:
        return []

    active_clusters = {i: committee_details[i] for i in range(num_committees)}
    dist_matrix = np.full((num_committees, num_committees), 1e9)

    if isinstance(w_matrix, torch.Tensor):
        w_matrix = w_matrix.cpu().numpy()

    N = w_matrix.shape[0]

    # Pre-allocate mask matrix
    M = np.zeros((num_committees, N), dtype=float)
    for i, indices in enumerate(valid_committees):
        M[i, indices] = 1.0

    abs_W = np.abs(w_matrix)
    mask_W = (abs_W > 0).astype(float)

    # Vectorized computation of sum and count of non-zero weights between all clusters
    sum_W = M @ abs_W @ M.T
    count_W = M @ mask_W @ M.T

    valid = count_W > 0
    mean_W = np.zeros_like(sum_W)
    mean_W[valid] = sum_W[valid] / count_W[valid]

    # We only care about the upper triangle to avoid double counting and match original logic
    n_committees = mean_W.shape[0]
    tri_mask = np.arange(n_committees).reshape(-1, 1) < np.arange(n_committees)
    upper_mean = np.zeros_like(mean_W)
    upper_mean[tri_mask] = mean_W[tri_mask]

    # Extract pairs with valid non-zero connections
    upper_mask = upper_mean > 0

    dist_matrix[upper_mask] = 1.0 / upper_mean[upper_mask]

    # Mirror symmetric distances to the lower triangle
    dist_matrix = np.where(upper_mask.T, dist_matrix.T, dist_matrix)

    cluster_distances = dist_matrix.copy()
    next_cluster_id = num_committees

    while len(active_clusters) > 1:
        active_ids = list(active_clusters.keys())

        n = len(active_ids)
        if n <= 1:
            break

        # Optimized Minimum Pairwise Distance Search
        # Using np.argmin over an appropriately masked cluster_distances slice
        # is computationally much cheaper than a Python nested for loop.
        ids = np.array(active_ids)
        sub_matrix = cluster_distances[np.ix_(ids, ids)]

        # Vectorized mask for upper triangle
        mask = np.arange(n).reshape(-1, 1) < np.arange(n)

        # Replace non-upper triangle with infinity
        masked_sub = np.where(mask, sub_matrix, np.inf)

        # Find minimum across the entire sub_matrix
        min_flat_idx = np.argmin(masked_sub)
        min_idx_2d = np.unravel_index(min_flat_idx, masked_sub.shape)
        min_dist = masked_sub[min_idx_2d]

        if min_dist >= 1e9:
            break

        # Map back to original active IDs
        c1 = ids[min_idx_2d[0]]
        c2 = ids[min_idx_2d[1]]

        new_id = next_cluster_id
        next_cluster_id += 1

        c1_node = active_clusters[c1]
        c2_node = active_clusters[c2]

        c1_depth = c1_node.get('depth', 0)
        c2_depth = c2_node.get('depth', 0)
        new_depth = max(c1_depth, c2_depth) + 1

        if new_depth == 1:
            level_name = "Committee"
        elif new_depth == 2:
            level_name = "Grand-Committee"
        else:
            level_name = f"Order-{new_depth} p-adic Ball"

        new_cluster = {
            'id': new_id,
            'name': f"{level_name}-{new_id - num_committees + 1}",
            'is_leaf': False,
            'depth': new_depth,
            'children': [c1_node, c2_node],
            'ultrametric_radius': min_dist
        }

        # Ultrametric distance update
        new_distances = np.full(next_cluster_id, 1e9)
        for cid in active_clusters:
            if cid != c1 and cid != c2:
                new_dist = max(cluster_distances[c1, cid], cluster_distances[c2, cid])
                new_distances[cid] = new_dist

        if next_cluster_id > cluster_distances.shape[0]:
            new_matrix = np.full((next_cluster_id + 10, next_cluster_id + 10), 1e9)
            new_matrix[:cluster_distances.shape[0], :cluster_distances.shape[1]] = cluster_distances
            cluster_distances = new_matrix

        for cid in active_clusters:
            if cid != c1 and cid != c2:
                cluster_distances[new_id, cid] = new_distances[cid]
                cluster_distances[cid, new_id] = new_distances[cid]

        del active_clusters[c1]
        del active_clusters[c2]
        active_clusters[new_id] = new_cluster

    return list(active_clusters.values())

def _format_ultrametric_tree(node, depth=0, is_last=True, prefix=""):
    lines = []
    connector = "└── " if is_last else "├── "

    if node.get('is_leaf', False):
        lines.append(f"{prefix}{connector}[Worker {node['name']}] Nodes: {list(node['nodes'])}")
        sub_prefix = prefix + ("    " if is_last else "│   ")
        lines.append(f"{sub_prefix}-> Semantic Mapping: {node['semantic_mapping']}")
    else:
        lines.append(f"{prefix}{connector}[{node['name']}] (Ultrametric Radius: {node['ultrametric_radius']:.4f})")
        sub_prefix = prefix + ("    " if is_last else "│   ")
        for i, child in enumerate(node['children']):
            lines.extend(_format_ultrametric_tree(child, depth + 1, i == len(node['children']) - 1, sub_prefix))
    return lines


class QISAgent:
    """
    Sovereign AI Agent operating over the Quantum Glass Energetic Engine.
    Handles data ingestion, boundary masking, continuous training, and symbiogenesis extraction.
    Targets the Non-Ergodic Extended (NEE) glass phase for stable topological memory formation.
    """
    def __init__(self, input_dim: int, output_dim: int = 0):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.engine = QuantumGlassEnergeticEngine(config.TOPOLOGY_SIZE, device=config.DEVICE)

        # Map physical input/output dimensions to specific node indices in the topology
        self.input_indices = torch.arange(0, input_dim, device=config.DEVICE)
        if output_dim > 0:
            self.output_indices = torch.arange(config.TOPOLOGY_SIZE - output_dim, config.TOPOLOGY_SIZE, device=config.DEVICE)
        else:
            self.output_indices = torch.tensor([], dtype=torch.long, device=config.DEVICE)

        self.latest_grammar = None

    def perceive_and_adapt(self, x_data: torch.Tensor | np.ndarray, y_data: torch.Tensor | np.ndarray = None):
        """
        Continuously streams data into the topology.
        If y_data is provided, it clamps the output nodes (Supervised Mode).
        If y_data is None, it runs in Unsupervised Generative Mode.
        """
        if not isinstance(x_data, torch.Tensor):
            x_tensor = torch.tensor(x_data, dtype=torch.float32, device=config.DEVICE)
        else:
            x_tensor = x_data.to(config.DEVICE)

        # Ensure 1D representation for engine injection
        if x_tensor.dim() == 2 and x_tensor.shape[0] == 1:
            x_tensor = x_tensor.squeeze(0)

        # Build boundary mask
        mask = torch.zeros(config.TOPOLOGY_SIZE, dtype=torch.bool, device=config.DEVICE)
        mask[self.input_indices] = True

        # Build boundary values
        inputs = torch.zeros(config.TOPOLOGY_SIZE, dtype=torch.float32, device=config.DEVICE)

        # Guard against mismatch dimension
        limit = min(len(self.input_indices), len(x_tensor))
        inputs[self.input_indices[:limit]] = x_tensor[:limit]

        # Clamp outputs if training
        if y_data is not None and len(self.output_indices) > 0:
            if not isinstance(y_data, torch.Tensor):
                y_tensor = torch.tensor(y_data, dtype=torch.float32, device=config.DEVICE)
            else:
                y_tensor = y_data.to(config.DEVICE)
            mask[self.output_indices] = True
            inputs[self.output_indices] = y_tensor

        # 1. Continuous Inference (Minimize Prediction Error)
        w_disorder = getattr(config, 'W_DISORDER', 10.0)
        for _ in range(config.INFERENCE_STEPS):
            heat = self.engine.step_inference(inputs, mask, dt=config.DT_INFERENCE, w_disorder=w_disorder)

        # 2. Thermodynamic Plasticity (Update Weights)
        plasticity_shift = self.engine.step_plasticity(lr=config.PLASTICITY_SCALE, decay=config.THERMAL_DECAY)

        # 3. Check for structural grammar collapse
        return self.check_symbiogenesis()

    def predict(self, x_data: np.ndarray):
        """
        Clamps inputs and allows the network to settle, reading the output nodes.
        """
        x_tensor = torch.tensor(x_data, dtype=torch.float32, device=config.DEVICE)

        mask = torch.zeros(config.TOPOLOGY_SIZE, dtype=torch.bool, device=config.DEVICE)
        mask[self.input_indices] = True

        inputs = torch.zeros(config.TOPOLOGY_SIZE, dtype=torch.float32, device=config.DEVICE)
        inputs[self.input_indices] = x_tensor

        # Settle the network
        for _ in range(config.INFERENCE_STEPS):
            self.engine.step_inference(inputs, mask, dt=config.DT_INFERENCE)

        # Read the output nodes
        outputs = self.engine.state[self.output_indices].detach().cpu().numpy()
        return outputs

    def check_symbiogenesis(self):
        # Symbiogenesis thresholds — configurable to target NEE glass phase
        # COLD_THRESHOLD maps to the Edwards-Anderson order parameter boundary
        COLD_THRESHOLD = getattr(config, 'COLD_THRESHOLD', 10.0)
        STRONG_EDGE_THRESHOLD = getattr(config, 'STRONG_EDGE_THRESHOLD', 0.05)
        VARIANCE_THRESHOLD = getattr(config, 'VARIANCE_THRESHOLD', 1.0)

        committees = _find_committees(
            self.engine.W,
            self.engine.error.abs(), # Heat is now defined as prediction error
            cold_threshold=COLD_THRESHOLD,
            edge_threshold=STRONG_EDGE_THRESHOLD
        )

        valid_committees = []
        committee_stats = []

        # We define state and internal_energy here mapped from the new Predictive engine
        rho_s = torch.tanh(self.engine.state)
        # Handle batch dim correctly to avoid tensor shape mismatch in var
        if rho_s.dim() == 1:
            rho_s = rho_s.unsqueeze(0)
            engine_state = self.engine.state.unsqueeze(0)
            engine_energy = self.engine.error.abs().unsqueeze(0)
        else:
            engine_state = self.engine.state
            engine_energy = self.engine.error.abs()

        for c_nodes in committees:
            c_indices = torch.tensor(c_nodes, dtype=torch.long, device=self.engine.device)
            if engine_state.dim() == 2:
                pre_activation_states = engine_state[:, c_indices]
                rho_c = rho_s[:, c_indices].mean(dim=0)
            else:
                pre_activation_states = engine_state[c_indices]
                rho_c = rho_s[c_indices]

            # Use unbiased=False (pop var) to avoid NaN on dim 0 size 1
            if pre_activation_states.shape[0] > 1:
                state_variance = torch.var(pre_activation_states, unbiased=False).item()
            else:
                # If only batch_size 1, calculate variance across the cluster nodes
                state_variance = torch.var(pre_activation_states[0], unbiased=False).item()

            if state_variance >= VARIANCE_THRESHOLD:
                continue

            if len(c_indices) < 2:
                continue

            W_tensor = self.engine.W
            if not isinstance(W_tensor, torch.Tensor):
                W_tensor = torch.tensor(W_tensor, dtype=torch.float32, device=self.engine.device)
            # Use advanced indexing instead of meshgrid to avoid large coordinate array allocation
            idx1 = c_indices.unsqueeze(1)
            idx2 = c_indices.unsqueeze(0)
            w_subgraph = W_tensor[idx1, idx2].to(dtype=rho_s.dtype)

            rho_c = rho_s[0, c_indices] if rho_s.dim() == 2 else rho_s[c_indices]

            # Avoid single item() calls in loop, compute total energy here
            energy_1d = engine_energy[0] if engine_energy.dim() == 2 else engine_energy

            structural_energy = 0.5 * torch.dot(rho_c, torch.matmul(w_subgraph, rho_c))
            internal_energy_sum = torch.sum(energy_1d[c_indices])

            # Retrieve values together to minimize syncs
            total_energy_conserved = (structural_energy + internal_energy_sum).item()

            c_indices_list = c_indices.tolist()
            valid_committees.append(c_indices_list)
            committee_stats.append({
                'nodes': set(c_indices_list),
                'variance': state_variance,
                'energy_conserved': total_energy_conserved
            })

        if not valid_committees:
            return None, None

        # Extract Grammar (Ground Truth)
        greek_alphabet = ['Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon', 'Zeta', 'Eta']
        committee_details = []

        for i, (c_indices, stats) in enumerate(zip(valid_committees, committee_stats)):
            name_idx = i % len(greek_alphabet)
            committee_name = f"{greek_alphabet[name_idx]}"

            input_drivers = []
            if getattr(self, 'input_indices', None) is not None:
                input_tensor = self.input_indices
                c_tensor = torch.tensor(c_indices, dtype=torch.long, device=self.engine.device)
                # Use advanced indexing instead of meshgrid
                idx_c = c_tensor.unsqueeze(1)
                idx_in = input_tensor.unsqueeze(0)
                w_to_inputs = self.engine.W[idx_c, idx_in]
                mean_w_to_inputs = torch.mean(w_to_inputs, dim=0)
                sorted_input_indices = torch.argsort(torch.abs(mean_w_to_inputs), descending=True)

                # Move top 3 values and indices to CPU at once to avoid sync loops
                top_k = min(3, len(sorted_input_indices))
                top_indices = sorted_input_indices[:top_k].cpu().numpy()
                top_w_vals = mean_w_to_inputs[top_indices].cpu().numpy()

                for idx, w_val in zip(top_indices, top_w_vals):
                    if abs(w_val) > 0.01:
                        original_input_node = self.input_indices[idx].item()
                        input_drivers.append(f"{original_input_node} (w={w_val:.2f})")

            semantic_mapping = f"Driven by Inputs {{{', '.join(input_drivers)}}}" if input_drivers else "Latent abstraction"
            
            committee_details.append({
                'name': committee_name,
                'nodes': stats['nodes'],
                'variance': stats['variance'],
                'energy': stats['energy_conserved'],
                'semantic_mapping': semantic_mapping,
                'is_leaf': True,
                'depth': 0
            })

        log_output = ["\n=== SYMBIOGENESIS EVENT: NEW NON-TRIVIAL GROUND TRUTH ==="]

        # Build pure non-Archimedean hierarchy bypassing Euclidean crowding
        forest = _build_ultrametric_tree(valid_committees, committee_details, self.engine.W)

        for root in forest:
            tree_lines = _format_ultrametric_tree(root, depth=0, is_last=True, prefix="")
            log_output.extend(tree_lines)

        log_output.append("=========================================================\n")
        
        extracted_text = "\n".join(log_output)
        try:
            # Safe print to avoid Windows powershell charmap codec exceptions
            sys.stdout.buffer.write((extracted_text + "\n").encode('utf-8'))
        except Exception:
            pass
        
        # We attach the extracted text dynamically to be caught by train_server.py
        self.latest_grammar = extracted_text 
        return valid_committees, extracted_text
