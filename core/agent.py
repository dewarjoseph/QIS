import numpy as np
import torch
import logging
import config
from core.engine import VectorizedEnergeticEngine, _rho

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _find_committees(W: torch.Tensor, internal_energy: torch.Tensor, cold_threshold=0.05, edge_threshold=0.8):
    """
    Identifies connected components (Committees) of Cold nodes
    connected by strong lambda-edges.
    """
    n_nodes = W.shape[0]

    # 1. Identify Cold Nodes
    is_cold = internal_energy < cold_threshold
    cold_indices = torch.nonzero(is_cold, as_tuple=True)[0].cpu().numpy()

    # 2. Create Boolean Adjacency for Strong Edges
    strong_edges = torch.abs(W) > edge_threshold

    # 3. Custom BFS to find connected components among Cold nodes
    visited = set()
    committees = []

    for start_node in cold_indices:
        start_node = int(start_node)
        if start_node in visited:
            continue

        # Start a new committee
        committee = []
        queue = [start_node]
        visited.add(start_node)

        while queue:
            current = queue.pop(0)
            committee.append(current)

            # Find neighbors that are strictly:
            # 1. Connected by a strong edge
            # 2. Also "Cold"
            # 3. Not yet visited
            neighbors = torch.nonzero(strong_edges[current], as_tuple=True)[0].cpu().numpy()
            for neighbor in neighbors:
                neighbor = int(neighbor)
                if is_cold[neighbor].item() and neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        # Only keep groupings of 2 or more nodes
        if len(committee) > 1:
            committees.append(committee)

    return committees


class ActiveInferenceEnvironment:
    """
    Agentic wrap for VectorizedEnergeticEngine.
    This system constantly monitors global entropy and natively seeks
    equilibrium states before allowing structural topological changes.
    """

    def __init__(self, engine: VectorizedEnergeticEngine):
        self.engine = engine
        self.input_ids = None
        self.current_data = None

    def inject_data(self, input_ids: np.ndarray, data: np.ndarray | torch.Tensor):
        """
        Observes new data by clamping it to input nodes.
        """
        self.input_ids = input_ids
        self.current_data = data
        self.engine.clamp_nodes(self.input_ids, self.current_data)

    def settle(self, max_steps: int = 1000):
        """
        Wait for the thermal noise and velocities to settle.
        The Free Energy Principle dictates that biological systems act to
        minimize surprise (entropy/free energy).
        """
        steps_taken = 0

        # FIX: Kick the system out of absolute zero so it actually settles
        self.engine.step(inject_thermal_noise=True)
        # Check equilibrium state
        while self.engine.total_entropy() > config.EQUILIBRIUM_THRESHOLD and steps_taken < max_steps:
            # Inject thermal noise to find better minima
            self.engine.step(inject_thermal_noise=True)

            # Re-clamp the nodes to their data inputs
            if self.input_ids is not None and self.current_data is not None:
                self.engine.clamp_nodes(self.input_ids, self.current_data)

            steps_taken += 1

        logger.info(f"System settled in {steps_taken} steps with total entropy {self.engine.total_entropy():.4f}")

    def action_evolution(self):
        """
        Once the system has settled into a low-energy state (explained the data),
        trigger structural updates.
        """
        self.engine.evolve_topology()
        return self.check_symbiogenesis()

    def check_symbiogenesis(self):
        """
        Detects structural equilibrium and extracts the 'Intermediary Product' (New Grammar).
        Performs a 'Virtual Collapse' to extract abstractions without physically resizing matrices.
        """
        COLD_THRESHOLD = 0.05
        STRONG_EDGE_THRESHOLD = 0.8
        VARIANCE_THRESHOLD = 1e-4

        # Part 1: Detect & Commodify (Symbiogenesis)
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
            # Convert to torch tensor for indexing
            c_indices = torch.tensor(c_nodes, dtype=torch.long, device=self.engine.device)

            # State Verification: Variance of pre-activation states must be near zero
            pre_activation_states = self.engine.s[c_indices]
            state_variance = torch.var(pre_activation_states, unbiased=False).item()

            if state_variance >= VARIANCE_THRESHOLD:
                continue

            # Check size - if committee is small it might not matter, but keeping >= 2
            if len(c_indices) < 2:
                continue

            # Virtual Commodification: Calculate total structural energy conserved
            # 1. Structural energy of the sub-graph
            # 0.5 * rho_s[C] @ W[C][:, C] @ rho_s[C]
            # Use meshgrid for indexing
            idx1, idx2 = torch.meshgrid(c_indices, c_indices, indexing='ij')
            w_subgraph = self.engine.W[idx1, idx2]
            rho_c = rho_s[c_indices]
            structural_energy = 0.5 * torch.dot(rho_c, torch.matmul(w_subgraph, rho_c)).item()

            # 2. Internal thermodynamic energy
            internal_energy_sum = torch.sum(self.engine.internal_energy[c_indices]).item()

            total_energy_conserved = structural_energy + internal_energy_sum

            valid_committees.append(c_indices.cpu().numpy()) # Return numpy for outside world compatibility
            committee_stats.append({
                'nodes': set(c_indices.cpu().numpy().tolist()),
                'variance': state_variance,
                'energy_conserved': total_energy_conserved
            })

        if not valid_committees:
            return None, None

        # Part 2: Extracting the New Grammar (Ground Truth)
        greek_alphabet = ['Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon', 'Zeta',
                          'Eta', 'Theta', 'Iota', 'Kappa', 'Lambda', 'Mu',
                          'Nu', 'Xi', 'Omicron', 'Pi', 'Rho', 'Sigma',
                          'Tau', 'Upsilon', 'Phi', 'Chi', 'Psi', 'Omega']

        committee_details = []

        for i, (c_indices, stats) in enumerate(zip(valid_committees, committee_stats)):
            name_idx = i % len(greek_alphabet)
            name_suffix = "" if i < len(greek_alphabet) else f"-{(i // len(greek_alphabet)) + 1}"
            committee_name = f"{greek_alphabet[name_idx]}{name_suffix}"

            # Semantic Mapping: analyze strong input drivers
            input_drivers = []
            if self.input_ids is not None:
                # Weights from committee nodes to all input nodes
                input_tensor = torch.tensor(self.input_ids, dtype=torch.long, device=self.engine.device)
                c_tensor = torch.tensor(c_indices, dtype=torch.long, device=self.engine.device)

                idx_c, idx_in = torch.meshgrid(c_tensor, input_tensor, indexing='ij')
                w_to_inputs = self.engine.W[idx_c, idx_in]
                # Mean connection strength from committee to each input node
                mean_w_to_inputs = torch.mean(w_to_inputs, dim=0).cpu().numpy()

                # Get indices of inputs sorted by absolute connection strength
                sorted_input_indices = np.argsort(np.abs(mean_w_to_inputs))[::-1]

                # Take top 2-3 input drivers (with non-zero mean weight)
                for idx in sorted_input_indices[:3]:
                    w_val = mean_w_to_inputs[idx]
                    if abs(w_val) > 0.01:
                        original_input_node = self.input_ids[idx]
                        input_drivers.append(f"{original_input_node} (w={w_val:.2f})")

            semantic_mapping = ""
            if input_drivers:
                semantic_mapping = f"Strongly driven by Input Nodes {{{', '.join(input_drivers)}}}"
            else:
                semantic_mapping = "Latent abstraction (no strong direct inputs)"

            committee_details.append({
                'name': committee_name,
                'nodes': stats['nodes'],
                'variance': stats['variance'],
                'energy': stats['energy_conserved'],
                'semantic_mapping': semantic_mapping
            })

        # Syntax Rules (Emergent connections)
        syntax_rules = []
        rule_idx = 1
        num_committees = len(valid_committees)

        for i in range(num_committees):
            for j in range(i + 1, num_committees):
                c_i_indices = torch.tensor(valid_committees[i], dtype=torch.long, device=self.engine.device)
                c_j_indices = torch.tensor(valid_committees[j], dtype=torch.long, device=self.engine.device)

                # Weights between constituent nodes of Committee A and Committee B
                idx_i, idx_j = torch.meshgrid(c_i_indices, c_j_indices, indexing='ij')
                w_between = self.engine.W[idx_i, idx_j]

                # Calculate the mean of all NON-ZERO edge weights
                non_zero_weights = w_between[torch.abs(w_between) > 0]

                if len(non_zero_weights) > 0:
                    mean_strength = torch.mean(non_zero_weights).item()

                    if np.abs(mean_strength) > 0.5:
                        name_i = committee_details[i]['name']
                        name_j = committee_details[j]['name']
                        syntax_rules.append(
                            f"  Rule {rule_idx}: [Committee {name_i}] <== mutually predicts ==> [Committee {name_j}] "
                            f"(Connection Strength: {mean_strength:.2f})"
                        )
                        rule_idx += 1

        # Log the Ground Truth
        log_output = ["\n=== SYMBIOGENESIS EVENT: NEW NON-TRIVIAL GROUND TRUTH ==="]

        for c in committee_details:
            log_output.append(f"[Committee {c['name']}] formed by Constituent Nodes: {{{', '.join(map(str, sorted(c['nodes'])))}}}")
            log_output.append(f"  -> Resonance Variance: {c['variance']:.5f}")
            log_output.append(f"  -> Structural Energy Conserved: {c['energy']:.2f} J")
            log_output.append(f"  -> Semantic Mapping: {c['semantic_mapping']}\n")

        if syntax_rules:
            log_output.append("SYNTAX (Emergent λ-Connections):")
            log_output.extend(syntax_rules)
        else:
            log_output.append("SYNTAX (Emergent λ-Connections):")
            log_output.append("  No strong semantic relationships detected between committees.")

        log_output.append("=========================================================\n")

        extracted_grammar_text = "\n".join(log_output)
        print(extracted_grammar_text)

        return valid_committees, extracted_grammar_text
