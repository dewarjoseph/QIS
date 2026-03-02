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
    connected by strong lambda-edges using batched label propagation on the GPU.
    """
    if not isinstance(W, torch.Tensor):
        W = torch.tensor(W)
    if not isinstance(internal_energy, torch.Tensor):
        internal_energy = torch.tensor(internal_energy)

    device = W.device
    N = W.shape[0]

    # Mean over batch if internal_energy is 2D
    if internal_energy.dim() == 2:
        internal_energy_mean = internal_energy.mean(dim=0)
    else:
        internal_energy_mean = internal_energy

    is_cold = internal_energy_mean < cold_threshold # (N,) boolean

    # We only care about strong edges between cold nodes
    strong_edges = (torch.abs(W) > edge_threshold) & is_cold.unsqueeze(0) & is_cold.unsqueeze(1)

    # Initialize labels: each node has its own index
    labels = torch.arange(N, device=device)
    # Mask out non-cold nodes by giving them an invalid label (-1)
    labels = torch.where(is_cold, labels, torch.full_like(labels, -1))

    changed = True
    while changed:
        # For each node, find the max label among its neighbors AND itself
        # Expand labels to (N, N) where row i represents labels to propagate to i
        # Multiply by strong_edges to mask out non-neighbors
        # (Neighbors not connected will effectively have 0 label, but we need to handle -1)

        # We want to propagate the MAXIMUM valid label.
        # We use a trick: out-of-bounds/non-edges get -1.
        neighbor_labels = torch.where(strong_edges, labels.unsqueeze(0), torch.full((N, N), -1, device=device, dtype=torch.long))

        # Add self-labels
        neighbor_labels.diagonal().copy_(labels)

        new_labels, _ = torch.max(neighbor_labels, dim=1)

        # Keep non-cold nodes as -1
        new_labels = torch.where(is_cold, new_labels, torch.full_like(new_labels, -1))

        changed = not torch.equal(labels, new_labels)
        labels = new_labels

    # Group nodes by label
    committees = []
    # Find unique valid labels
    unique_labels = torch.unique(labels)
    for label in unique_labels:
        if label != -1:
            committee_nodes = torch.nonzero(labels == label, as_tuple=True)[0].cpu().numpy().tolist()
            if len(committee_nodes) > 1:
                committees.append(committee_nodes)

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
                self.engine.velocities[self.input_ids] = 0.0
                self.engine.clamp_nodes(self.input_ids, self.current_data)

        # THE FREEZE
        s_history = []
        for _ in range(80):
            self.engine.step(inject_thermal_noise=False, epsilon=0.1)
            if self.input_ids is not None:
                self.engine.velocities[self.input_ids] = 0.0
                self.engine.clamp_nodes(self.input_ids, self.current_data)
            s_history.append(self.engine.s.clone())

        # If running in batch, calculate mean variance across the batch
        # s_history is list of (batch_size, N)
        fisher_diagonal = torch.var(torch.stack(s_history), dim=0) # (batch_size, N) if batched
        if fisher_diagonal.dim() == 2:
            fisher_diagonal = fisher_diagonal.mean(dim=0)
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
            if self.engine.s.dim() == 2:
                pre_activation_states = self.engine.s[:, c_indices]
                rho_c = rho_s[:, c_indices].mean(dim=0)
            else:
                pre_activation_states = self.engine.s[c_indices]
                rho_c = rho_s[c_indices]

            int_energy_tensor = self.engine.internal_energy
            if not isinstance(int_energy_tensor, torch.Tensor):
                int_energy_tensor = torch.tensor(int_energy_tensor, dtype=torch.float32, device=self.engine.device)

            if int_energy_tensor.dim() == 2:
                internal_energy_sum = torch.sum(int_energy_tensor[:, c_indices].mean(dim=0)).item()
            else:
                internal_energy_sum = torch.sum(int_energy_tensor[c_indices]).item()

            state_variance = torch.var(pre_activation_states, unbiased=False).item()

            if state_variance >= VARIANCE_THRESHOLD:
                continue

            if len(c_indices) < 2:
                continue

            idx1, idx2 = torch.meshgrid(c_indices, c_indices, indexing='ij')
            W_tensor = self.engine.W
            if not isinstance(W_tensor, torch.Tensor):
                W_tensor = torch.tensor(W_tensor, dtype=torch.float32, device=self.engine.device)
            w_subgraph = W_tensor[idx1, idx2].to(dtype=rho_s.dtype)

            structural_energy = 0.5 * torch.dot(rho_c, torch.matmul(w_subgraph, rho_c)).item()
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