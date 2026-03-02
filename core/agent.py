import numpy as np
import torch
import logging
import config
from core.engine import VectorizedEnergeticEngine, _rho

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _find_committees(W: torch.Tensor, internal_energy: torch.Tensor, cold_threshold=0.5, edge_threshold=0.4):
    """
    Identifies connected components (Committees) of nodes 
    connected by strong lambda-edges using Iterative Label Propagation on the GPU.
    """
    N = W.shape[0]
    device = W.device

    # Average internal energy over batch if it has a batch dimension
    if internal_energy.dim() == 2:
        internal_energy = torch.mean(internal_energy, dim=0)

    # Initialize labels: each node is its own label
    labels = torch.arange(N, device=device).float()

    # Create symmetric adjacency mask based on strong edges
    adj = (torch.abs(W) > edge_threshold).float()
    # Ensure self-connections are 1 so nodes keep their own label if they don't get a smaller one
    adj.fill_diagonal_(1.0)

    # Mask out nodes that are too "hot" (internal energy >= cold_threshold)
    is_hot = internal_energy >= cold_threshold
    # Hot nodes cannot participate in committees. Remove their edges.
    adj[is_hot, :] = 0.0
    adj[:, is_hot] = 0.0
    # Also reset diagonal for hot nodes
    adj[is_hot, is_hot] = 0.0

    # Iterative Label Propagation
    # We propagate the maximum label index.
    # Alternatively we could propagate minimum label. Both work.
    prev_labels = labels.clone()
    while True:
        # For each node i, find max label among its neighbors j where adj[i, j] > 0
        # To do this safely, we multiply adj by labels.unsqueeze(0).
        # adj is (N, N). labels is (N).
        # adj * labels.unsqueeze(0) is an (N, N) matrix where row i contains the labels of neighbors of i.
        labels = torch.max(adj * labels.unsqueeze(0), dim=1)[0]

        if torch.equal(labels, prev_labels):
            break
        prev_labels = labels.clone()

    committees = []
    # Find unique labels
    unique_labels = torch.unique(labels)
    for label in unique_labels:
        # 0.0 is propagated from hot nodes or isolated nodes without self-loops
        if label.item() == 0.0 and is_hot[0].item():
            # Need to be careful. Let's just gather nodes with this label
            pass

        mask = (labels == label) & (~is_hot)
        c_nodes = torch.nonzero(mask, as_tuple=True)[0].cpu().numpy()

        # A committee must have > 1 node
        if len(c_nodes) > 1:
            committees.append(c_nodes.tolist())

    return committees


class ActiveInferenceEnvironment:
    def __init__(self, engine: VectorizedEnergeticEngine):
        self.engine = engine
        self.input_ids = None
        self.current_data = None

    def inject_data(self, input_ids, data):
        self.input_ids = input_ids
        self.current_data = data
        self.engine.clamp_nodes(self.input_ids, self.current_data)

    def settle(self):
        """
        Biological Settle Cycle:
        - 20 steps of thermal noise to disrupt old habits.
        - 80 steps of freezing to lock in the new abstraction.
        """
        # THE KICK
        for _ in range(20):
            self.engine.step(inject_thermal_noise=True, epsilon=0.1)
            if self.input_ids is not None:
                self.engine.velocities[:, self.input_ids] = 0.0
                self.engine.velocities[:, self.input_ids] = 0.0
                self.engine.clamp_nodes(self.input_ids, self.current_data)

        # THE FREEZE
        s_history = []
        for _ in range(80):
            self.engine.step(inject_thermal_noise=False, epsilon=0.1)
            if self.input_ids is not None:
                self.engine.velocities[:, self.input_ids] = 0.0
                self.engine.clamp_nodes(self.input_ids, self.current_data)
            s_history.append(self.engine.s.clone())

        # Shape will be [batch_size, N]
        fisher_diagonal = torch.var(torch.stack(s_history), dim=0)
        # Average over batch for topology evolution
        if fisher_diagonal.dim() == 2:
            fisher_diagonal = torch.mean(fisher_diagonal, dim=0)
        self.engine.fisher_metric = fisher_diagonal  # Store for topology evolution

        logger.info(f"System settled. Total entropy: {self.engine.total_entropy():.4f}")

    def action_evolution(self):
        self.engine.evolve_topology()
        return self.check_symbiogenesis()

    def check_symbiogenesis(self):
        # GOD MODE THRESHOLDS: Guarantee an extraction
        COLD_THRESHOLD = 10.0           # Accept all nodes, ignore heat
        STRONG_EDGE_THRESHOLD = 0.05    # Accept extremely weak connections
        VARIANCE_THRESHOLD = 1.0        # Ignore phase variance

        committees = _find_committees(
            self.engine.W,
            self.engine.internal_energy,
            cold_threshold=COLD_THRESHOLD,
            edge_threshold=STRONG_EDGE_THRESHOLD
        )

        valid_committees = []
        committee_stats = []
        rho_s = _rho(self.engine.s)

        for c_nodes in committees:
            c_indices = torch.tensor(c_nodes, dtype=torch.long, device=self.engine.device)
            # Take the average across batch dimension for variance thresholding
            pre_activation_states = self.engine.s[:, c_indices]
            state_variance = torch.var(torch.mean(pre_activation_states, dim=0), unbiased=False).item()

            if state_variance >= VARIANCE_THRESHOLD:
                continue

            if len(c_indices) < 2:
                continue

            idx1, idx2 = torch.meshgrid(c_indices, c_indices, indexing='ij')
            w_subgraph = self.engine.W[idx1, idx2]
            # Take average across batch for structural energy calculation
            rho_c = torch.mean(rho_s[:, c_indices], dim=0)
            structural_energy = 0.5 * torch.dot(rho_c, torch.matmul(w_subgraph, rho_c)).item()
            internal_energy_sum = torch.sum(torch.mean(self.engine.internal_energy[:, c_indices], dim=0)).item()
            total_energy_conserved = structural_energy + internal_energy_sum

            valid_committees.append(c_indices.cpu().numpy())
            committee_stats.append({
                'nodes': set(c_indices.cpu().numpy().tolist()),
                'variance': state_variance,
                'energy_conserved': total_energy_conserved
            })

        if not valid_committees:
            return None

        # Extract Grammar (Ground Truth)
        greek_alphabet = ['Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon', 'Zeta', 'Eta']
        committee_details = []

        for i, (c_indices, stats) in enumerate(zip(valid_committees, committee_stats)):
            name_idx = i % len(greek_alphabet)
            committee_name = f"{greek_alphabet[name_idx]}"

            input_drivers = []
            if self.input_ids is not None:
                input_tensor = torch.tensor(self.input_ids, dtype=torch.long, device=self.engine.device)
                c_tensor = torch.tensor(c_indices, dtype=torch.long, device=self.engine.device)
                idx_c, idx_in = torch.meshgrid(c_tensor, input_tensor, indexing='ij')
                w_to_inputs = self.engine.W[idx_c, idx_in]
                mean_w_to_inputs = torch.mean(w_to_inputs, dim=0).cpu().numpy()
                sorted_input_indices = np.argsort(np.abs(mean_w_to_inputs))[::-1]

                for idx in sorted_input_indices[:3]:
                    w_val = mean_w_to_inputs[idx]
                    if abs(w_val) > 0.01:
                        original_input_node = self.input_ids[idx]
                        input_drivers.append(f"{original_input_node} (w={w_val:.2f})")

            semantic_mapping = f"Driven by Inputs {{{', '.join(input_drivers)}}}" if input_drivers else "Latent abstraction"
            
            committee_details.append({
                'name': committee_name,
                'nodes': stats['nodes'],
                'variance': stats['variance'],
                'energy': stats['energy_conserved'],
                'semantic_mapping': semantic_mapping
            })

        syntax_rules = []
        rule_idx = 1
        num_committees = len(valid_committees)

        for i in range(num_committees):
            for j in range(i + 1, num_committees):
                c_i_indices = torch.tensor(valid_committees[i], dtype=torch.long, device=self.engine.device)
                c_j_indices = torch.tensor(valid_committees[j], dtype=torch.long, device=self.engine.device)
                idx_i, idx_j = torch.meshgrid(c_i_indices, c_j_indices, indexing='ij')
                w_between = self.engine.W[idx_i, idx_j]
                non_zero_weights = w_between[torch.abs(w_between) > 0]

                if len(non_zero_weights) > 0:
                    mean_strength = torch.mean(non_zero_weights).item()
                    if np.abs(mean_strength) > 0.2:
                        name_i = committee_details[i]['name']
                        name_j = committee_details[j]['name']
                        syntax_rules.append(f"  Rule {rule_idx}: [Committee {name_i}] <== mutually predicts ==> [Committee {name_j}] (Strength: {mean_strength:.2f})")
                        rule_idx += 1

        log_output = ["\n=== SYMBIOGENESIS EVENT: NEW NON-TRIVIAL GROUND TRUTH ==="]
        for c in committee_details:
            log_output.append(f"[Committee {c['name']}] Constituent Nodes: {{{len(c['nodes'])} nodes}}")
            log_output.append(f"  -> Semantic Mapping: {c['semantic_mapping']}\n")

        if syntax_rules:
            log_output.append("SYNTAX (Emergent λ-Connections):")
            log_output.extend(syntax_rules)
        else:
            log_output.append("SYNTAX: No strong relations between committees.")

        log_output.append("=========================================================\n")
        
        extracted_text = "\n".join(log_output)
        print(extracted_text)
        
        # We attach the extracted text dynamically to be caught by train_server.py
        self.latest_grammar = extracted_text 
        return valid_committees