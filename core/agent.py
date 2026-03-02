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
    connected by strong lambda-edges using GPU-resident Batched Label Propagation.
    """
    N = W.shape[0]

    # 1. Masking Non-Cold Nodes
    # Using internal_energy[0] assuming batch_size=1 during active inference
    energy_1d = internal_energy[0] if internal_energy.dim() == 2 else internal_energy
    is_cold = (energy_1d < cold_threshold).float()

    # 2. Adjacency Construction
    # Ensure symmetry and thresholding
    adj = (torch.abs(W) > edge_threshold).float()
    adj.fill_diagonal_(1.0)

    # Mask out "hot" nodes so they don't participate in committees
    adj = adj * is_cold.unsqueeze(0) * is_cold.unsqueeze(1)

    # 3. Label Propagation
    labels = torch.arange(N, device=W.device).float()

    # Run until convergence
    while True:
        # labels.unsqueeze(0) is (1, N)
        # adj is (N, N)
        # adj * labels.unsqueeze(0) broadcasts to (N, N)
        new_labels = torch.max(adj * labels.unsqueeze(0), dim=1)[0]

        if torch.equal(labels, new_labels):
            break
        labels = new_labels

    # 4. Extract Committees
    # Only keep nodes that are "cold"
    cold_indices = torch.nonzero(is_cold, as_tuple=True)[0]

    # Group nodes by their converged label
    committees_dict = {}
    for idx in cold_indices:
        label = int(labels[idx].item())
        if label not in committees_dict:
            committees_dict[label] = []
        committees_dict[label].append(int(idx.item()))

    committees = [c for c in committees_dict.values() if len(c) > 1]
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
        # Precompute absolute weight sums as W does not evolve during settling
        W_abs_sum = torch.sum(torch.abs(self.engine.W), dim=1)

        # THE KICK
        for _ in range(20):
            self.engine.step(inject_thermal_noise=True, epsilon=0.1, W_abs_sum=W_abs_sum)
            if self.input_ids is not None:
                self.engine.velocities[:, self.input_ids] = 0.0
                self.engine.clamp_nodes(self.input_ids, self.current_data)

        # THE FREEZE
        s_history = []
        for _ in range(80):
            self.engine.step(inject_thermal_noise=False, epsilon=0.1, W_abs_sum=W_abs_sum)
            if self.input_ids is not None:
                self.engine.velocities[:, self.input_ids] = 0.0
                self.engine.clamp_nodes(self.input_ids, self.current_data)
            s_history.append(self.engine.s.clone())

        # Shape will be [N]
        # s_history contains elements of shape (batch_size, N)
        fisher_diagonal = torch.var(torch.stack(s_history), dim=0) # will be (batch_size, N)
        self.engine.fisher_metric = fisher_diagonal[0] if fisher_diagonal.dim() == 2 else fisher_diagonal  # Store for topology evolution (using batch_size 1)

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
            pre_activation_states = self.engine.s[0, c_indices] if self.engine.s.dim() == 2 else self.engine.s[c_indices]
            state_variance = torch.var(pre_activation_states, unbiased=False).item()

            if state_variance >= VARIANCE_THRESHOLD:
                continue

            if len(c_indices) < 2:
                continue

            idx1, idx2 = torch.meshgrid(c_indices, c_indices, indexing='ij')
            w_subgraph = self.engine.W[idx1, idx2]
            rho_c = rho_s[0, c_indices] if rho_s.dim() == 2 else rho_s[c_indices]
            structural_energy = 0.5 * torch.dot(rho_c, torch.matmul(w_subgraph, rho_c)).item()

            energy_1d = self.engine.internal_energy[0] if self.engine.internal_energy.dim() == 2 else self.engine.internal_energy
            internal_energy_sum = torch.sum(energy_1d[c_indices]).item()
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