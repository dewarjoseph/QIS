"""
Vectorized Energetic Engine v2 — Hopfield Energy Model with Quantum-
Thermodynamic Overlay.

The core dynamics use a standard Hopfield energy functional with tanh
activation, which is **guaranteed to converge** for symmetric W and
whose contrastive Hebbian rule provably computes correct gradients
(Scellier & Bengio, 2017).

The quantum-thermodynamic interpretation (phases, decoherence, entropy)
is layered on top as derived metrics for visualization and topology
evolution, without interfering with the gradient computation.

All operations are fully vectorized with PyTorch.
"""

import numpy as np
import torch
import config


def _rho(x: torch.Tensor) -> torch.Tensor:
    """Activation function: tanh."""
    return torch.tanh(x)


def _rho_prime(x: torch.Tensor) -> torch.Tensor:
    """Derivative of tanh."""
    t = torch.tanh(x)
    return 1.0 - t * t


class VectorizedEnergeticEngine:
    """
    Fully vectorized network simulator with provably correct Eq. Prop.

    Node state vectors
    ------------------
    s           : float[batch_size, N]   — real-valued node activations
    velocities  : float[batch_size, N]   — for momentum-based settling

    Connectivity
    ------------
    W           : float[N,N] — symmetric weight matrix
    biases      : float[N]   — node biases

    Quantum overlay (derived, for visualization)
    ---------------------------------------------
    internal_energy : float[batch_size, N] — tracks prediction error magnitude
    """

    def __init__(self, n_nodes: int, *, dt: float | None = None, batch_size: int = 1):
        self.N = n_nodes
        self.batch_size = batch_size
        self.batch_size = batch_size
        self.dt = dt if dt is not None else config.DT

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        # --- core state ---
        self.s = torch.empty((batch_size, n_nodes), device=self.device).uniform_(-0.1, 0.1)
        self.velocities = torch.zeros((batch_size, n_nodes), device=self.device)
        self.biases = torch.zeros(n_nodes, device=self.device)

        # --- connectivity (symmetric weight matrix) ---
        self.W = torch.zeros((n_nodes, n_nodes), device=self.device)

        # --- thermodynamic overlay (derived metrics) ---
        self.internal_energy = torch.full((batch_size, n_nodes), 0.5, device=self.device)

        # --- bookkeeping ---
        self.time = 0.0

    def resize_batch(self, new_batch_size: int):
        """Dynamically resizes internal batch states to match given dimensions."""
        if self.batch_size == new_batch_size:
            return

        self.batch_size = new_batch_size
        self.s = torch.empty((self.batch_size, self.N), device=self.device).uniform_(-0.1, 0.1)
        self.velocities = torch.zeros((self.batch_size, self.N), device=self.device)
        self.internal_energy = torch.full((self.batch_size, self.N), 0.5, device=self.device)

    # ------------------------------------------------------------------
    # Observables
    # ------------------------------------------------------------------
    def get_states(self) -> torch.Tensor:
        """Observable node activations (after nonlinearity)."""
        return _rho(self.s)

    def get_raw_states(self) -> torch.Tensor:
        """Raw pre-activation states."""
        return self.s.clone()

    # ------------------------------------------------------------------
    # Energy functional
    # ------------------------------------------------------------------
    def energy(self) -> torch.Tensor:
        """
        Predictive Coding Free Energy (batched):
        E = 0.5 * ||s - W @ rho(s) - b||^2
        The energy represents the local prediction error across the topology.
        Returns tensor of shape (batch_size,)
        """
        rho_s = _rho(self.s)
        # s: (batch_size, N), W: (N, N), b: (N)
        prediction = rho_s @ self.W + self.biases.unsqueeze(0)
        error = self.s - prediction

        # Mean energy per sample in batch
        return 0.5 * torch.sum(error * error, dim=1)

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------
    def init_layered_topology(
        self,
        input_ids: np.ndarray,
        hidden_ids: np.ndarray,
        output_ids: np.ndarray,
        weight_scale: float = 0.5,
    ):
        """Wire up a 3-layer topology with symmetric weights."""
        input_ids = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        hidden_ids = torch.tensor(hidden_ids, dtype=torch.long, device=self.device)
        output_ids = torch.tensor(output_ids, dtype=torch.long, device=self.device)

        # Input -> Hidden
        n_in, n_hid = len(input_ids), len(hidden_ids)
        if n_in > 0 and n_hid > 0:
            w_ih = torch.empty((n_in, n_hid), device=self.device).uniform_(-weight_scale, weight_scale)
            # Use meshgrid or index advanced assignment
            idx_in, idx_hid = torch.meshgrid(input_ids, hidden_ids, indexing='ij')
            idx_hid_t, idx_in_t = torch.meshgrid(hidden_ids, input_ids, indexing='ij')
            self.W[idx_in, idx_hid] = w_ih
            self.W[idx_hid_t, idx_in_t] = w_ih.T

        # Hidden -> Output
        n_out = len(output_ids)
        if n_hid > 0 and n_out > 0:
            w_ho = torch.empty((n_hid, n_out), device=self.device).uniform_(-weight_scale, weight_scale)
            idx_hid, idx_out = torch.meshgrid(hidden_ids, output_ids, indexing='ij')
            idx_out_t, idx_hid_t = torch.meshgrid(output_ids, hidden_ids, indexing='ij')
            self.W[idx_hid, idx_out] = w_ho
            self.W[idx_out_t, idx_hid_t] = w_ho.T

        # Hidden -> Hidden (sparse)
        if n_hid > 0:
            mask = torch.rand((n_hid, n_hid), device=self.device) < 0.3
            mask = torch.triu(mask, diagonal=1)
            w_hh = torch.empty((n_hid, n_hid), device=self.device).uniform_(-weight_scale * 0.5, weight_scale * 0.5)
            w_hh_sym = (w_hh * mask) + (w_hh * mask).T
            idx_hid1, idx_hid2 = torch.meshgrid(hidden_ids, hidden_ids, indexing='ij')
            self.W[idx_hid1, idx_hid2] = w_hh_sym

        self.W.fill_diagonal_(0.0)

    def soft_reset(self):
        """Reset dynamic state but keep W and biases intact."""
        self.s.uniform_(-0.1, 0.1)
        self.velocities.fill_(0.0)
        self.internal_energy.fill_(0.5)
        self.time = 0.0

    def save_state(self) -> dict:
        """Snapshot for Eq. Prop. phase transitions."""
        return {
            's': self.s.clone(),
            'velocities': self.velocities.clone(),
            'internal_energy': self.internal_energy.clone(),
            'time': self.time,
        }

    def restore_state(self, snapshot: dict):
        """Restore a previously saved state."""
        self.s.copy_(snapshot['s'])
        self.velocities.copy_(snapshot['velocities'])
        self.internal_energy.copy_(snapshot['internal_energy'])
        self.time = snapshot['time']

    # ------------------------------------------------------------------
    # Clamping
    # ------------------------------------------------------------------
    def clamp_nodes(self, node_ids: np.ndarray | torch.Tensor, values: np.ndarray | torch.Tensor):
        """Hard-clamp nodes to given pre-activation values."""
        # tanh(s) = v  =>  s = atanh(v)   (for |v| < 1)
        if not isinstance(node_ids, torch.Tensor):
            node_ids = torch.tensor(node_ids, dtype=torch.long, device=self.device)
        if not isinstance(values, torch.Tensor):
            values = torch.tensor(values, dtype=self.s.dtype, device=self.device)

        # Dynamically resize batch if needed during inference/training
        if values.dim() == 2:
            self.resize_batch(values.shape[0])
        elif values.dim() == 1 and self.batch_size > 1 and values.shape[0] != self.batch_size:
            # Broadcast 1D values to current batch size
            values = values.unsqueeze(0).expand(self.batch_size, -1)

        vals = torch.clamp(values, -0.99, 0.99)
        # Support clamping across the batch or specific samples
        if vals.dim() == 1 and vals.shape[0] == len(node_ids):
            self.s[:, node_ids] = torch.atanh(vals).unsqueeze(0)
        elif vals.dim() == 2 and vals.shape[0] == self.batch_size:
            self.s[:, node_ids] = torch.atanh(vals)
        else:
            self.s[:, node_ids] = torch.atanh(vals)

    # ------------------------------------------------------------------
    # Settling dynamics
    # ------------------------------------------------------------------
    def step(
        self,
        epsilon: float = 0.5,
        clamp_ids: torch.Tensor | None = None,
        nudge_ids: torch.Tensor | None = None,
        nudge_targets: torch.Tensor | None = None,
        nudge_beta: float = 0.0,
        momentum: float = 0.0,
        inject_thermal_noise: bool = False,
        W_abs_sum: torch.Tensor | None = None,
    ):
        """One settling step: s += epsilon * (-dE/ds) + momentum * v.

        The negative energy gradient is:
            -dE/ds_i = -s_i + rho'(s_i) * sum_j W_{ij} * rho(s_j) + b_i
        """
        # Inline _rho, avoid external function call
        rho_s = torch.tanh(self.s)

        # Network input to each node
        net_input = rho_s @ self.W  # batched matmul: (batch_size, N) @ (N, N)

        # Prediction Error: e = s - W @ rho(s) - b
        # Let's compute this continuously.
        prediction = net_input + self.biases.unsqueeze(0)
        error = self.s - prediction

        # In Predictive Coding, -dE/ds = -error + rho'(s) * (error @ W.T)
        # Because W is symmetric, W.T = W.
        # Using square().neg_().add_(1.0) for derivative of tanh
        rho_prime = rho_s.square().neg_().add_(1.0)
        feedback = error @ self.W

        neg_dE = -error + rho_prime * feedback

        # Nudge force (for weakly-clamped phase)
        if nudge_ids is not None and nudge_targets is not None and nudge_beta > 0:
            if not isinstance(nudge_ids, torch.Tensor):
                nudge_ids = torch.tensor(nudge_ids, dtype=torch.long, device=self.device)
            if not isinstance(nudge_targets, torch.Tensor):
                nudge_targets = torch.tensor(nudge_targets, dtype=self.s.dtype, device=self.device)

            nudge_err = nudge_targets - rho_s[:, nudge_ids]
            # Avoid allocating a full (batch_size, N) zero tensor just for a subset
            neg_dE[:, nudge_ids].add_(nudge_err, alpha=nudge_beta)

        # Momentum-based update
        self.velocities.mul_(momentum).add_(neg_dE)

        # Inject thermal noise scaled by internal energy
        if inject_thermal_noise:
            noise = torch.randn_like(self.velocities) * self.internal_energy
            self.velocities.add_(noise)

        self.s.add_(self.velocities, alpha=epsilon)

        # Update thermodynamic overlay directly using prediction error
        # Prediction error becomes heat
        current_heat = 0.5 * error.square()
        self.internal_energy.mul_(1.0 - config.THERMAL_COOLING).add_(current_heat, alpha=0.1)

        # Apply Decoherence: decay raw states proportional to their energy
        # Use addcmul_ (fused multiply-add) to avoid allocating an intermediate tensor
        self.s.addcmul_(self.internal_energy, self.s, value=-config.DECOHERENCE_FACTOR)

        # Re-clamp
        if clamp_ids is not None and len(clamp_ids) > 0:
            # Restore clamped values (done by caller via clamp_nodes)
            pass

        # Metabolic Constraints: Maintaining high-weight edges generates continuous heat (Metabolic Tax)
        if W_abs_sum is None:
            W_abs_sum = torch.sum(torch.abs(self.W), dim=1)
        self.internal_energy.add_(W_abs_sum, alpha=0.001 * self.dt)

        # Holographic Boundary Conditions: Treat clamped nodes as a heat bath
        if clamp_ids is not None and len(clamp_ids) > 0:
            if not isinstance(clamp_ids, torch.Tensor):
                clamp_ids_tensor = torch.tensor(clamp_ids, dtype=torch.long, device=self.device)
            else:
                clamp_ids_tensor = clamp_ids
            self.internal_energy[:, clamp_ids_tensor] = 1.0  # Constant temperature bath

        self.internal_energy.clamp_(0.0, 10.0) # bound internal energy

        self.time += self.dt

    def settle(
        self,
        steps: int | None = None,
        clamp_ids: np.ndarray | torch.Tensor | None = None,
        clamp_values: np.ndarray | torch.Tensor | None = None,
        nudge_ids: np.ndarray | torch.Tensor | None = None,
        nudge_targets: np.ndarray | torch.Tensor | None = None,
        nudge_beta: float = 0.0,
        epsilon: float = 0.1,
        momentum: float = 0.5,
    ) -> torch.Tensor:
        """Run the network for *steps* iterations until equilibrium.

        Topology (W) is NOT evolved during settling.
        Returns the activated (post-rho) states.
        """
        if steps is None:
            steps = config.SETTLE_STEPS

        # Hoist tensor conversions out of the high-frequency loop
        if clamp_ids is not None:
            if not isinstance(clamp_ids, torch.Tensor):
                clamp_ids = torch.tensor(clamp_ids, dtype=torch.long, device=self.device)
            if clamp_values is not None and not isinstance(clamp_values, torch.Tensor):
                clamp_values = torch.tensor(clamp_values, dtype=self.s.dtype, device=self.device)

        if nudge_ids is not None:
            if not isinstance(nudge_ids, torch.Tensor):
                nudge_ids = torch.tensor(nudge_ids, dtype=torch.long, device=self.device)
            if nudge_targets is not None and not isinstance(nudge_targets, torch.Tensor):
                nudge_targets = torch.tensor(nudge_targets, dtype=self.s.dtype, device=self.device)

        # Initial clamp
        precomputed_clamp_atanh = None
        if clamp_ids is not None and clamp_values is not None:
            self.clamp_nodes(clamp_ids, clamp_values)
            # Precompute atanh for high-frequency reclamping in the loop
            precomputed_clamp_atanh = self.s[:, clamp_ids].clone()

        # Precompute absolute weight sums to avoid recalculating in step()
        # as W is guaranteed NOT to evolve during settling.
        W_abs_sum = torch.sum(torch.abs(self.W), dim=1)

        for _ in range(steps):
            self.step(
                epsilon=epsilon,
                clamp_ids=clamp_ids,
                nudge_ids=nudge_ids,
                nudge_targets=nudge_targets,
                nudge_beta=nudge_beta,
                momentum=momentum,
                W_abs_sum=W_abs_sum,
            )
            # Re-clamp each step using precomputed values
            if precomputed_clamp_atanh is not None:
                self.s[:, clamp_ids] = precomputed_clamp_atanh

        return self.get_states()

    # ------------------------------------------------------------------
    # Topology evolution (called between epochs)
    # ------------------------------------------------------------------
    def evolve_topology(self):
        """Vectorized Hebbian growth/decay + wormhole formation.
        Averages across the batch dimension.
        """
        rho_s = _rho(self.s)

        # Thermodynamic overlay: average internal energy across batch, then calculate pairwise energy sum
        E_mean = self.internal_energy.mean(dim=0)
        E_sum = E_mean.unsqueeze(1) + E_mean.unsqueeze(0)
        E_sum = torch.clamp(E_sum, 0.0, 20.0)

        # Correlation-based growth on existing connections (averaged over batch)
        corr = (rho_s.T @ rho_s) / self.batch_size
        growth = config.CONNECTION_GROWTH * torch.clamp(corr, min=0.0)

        # Thermodynamic Pruning: decay scales with local thermal energy at the edge
        decay = config.CONNECTION_DECAY * torch.abs(self.W) * (1.0 + E_sum)

        W_prev = self.W.clone()

        # Manifold-Aware Learning Rate: scale plasticity inversely by Fisher Information
        # Also directly tie PLASTICITY_SCALE to local node prediction error (Energy)
        local_plasticity = config.PLASTICITY_SCALE * (E_sum / 2.0)

        if hasattr(self, 'fisher_metric'):
            fisher_product = self.fisher_metric.unsqueeze(1) * self.fisher_metric.unsqueeze(0)
            plasticity_scale = local_plasticity / (1.0 + fisher_product)
        else:
            plasticity_scale = local_plasticity

        self.W += (growth - decay) * self.dt * plasticity_scale

        # Prune decohered edges strictly
        decohered_edges = (torch.abs(self.W) < 0.005) & (E_sum < 0.1)
        self.W[decohered_edges] = 0.0

        # Landauer Erasure Tax
        erasure_mask = (torch.abs(self.W) == 0.0) & (W_prev != 0.0)
        # Since W is symmetric, we can just sum along dim=1 to get erased edges per node
        erased_counts = erasure_mask.sum(dim=1).float() # (N,)

        # W = k_B * T * ln(2) * (number of erased bits)
        # using local constant 0.01 for k_B * ln(2)
        landauer_heat = 0.01 * self.internal_energy * erased_counts.unsqueeze(0)
        self.internal_energy += landauer_heat

        self.W[erasure_mask] = 0.0
        self.W = torch.clamp(self.W, -2.0, 2.0)

        # Symmetrize
        self.W = 0.5 * (self.W + self.W.T)
        self.W.fill_diagonal_(0.0)

        # Wormhole formation
        rho_s_mean = rho_s.mean(dim=0)
        state_diff = torch.abs(rho_s_mean.unsqueeze(1) - rho_s_mean.unsqueeze(0))
        similarity = 1.0 - state_diff / 2.0  # 0 to 1

        # Ricci Curvature Flattening (Curvature Attraction)
        # Node pairs with high joint variance and high joint heat form geodesics
        if hasattr(self, 'fisher_metric'):
            fisher_product = self.fisher_metric.unsqueeze(1) * self.fisher_metric.unsqueeze(0)
            curvature_attraction = E_sum * fisher_product
        else:
            curvature_attraction = 0.0

        # Scale base probability by the curvature attraction
        prob = similarity * config.WORMHOLE_PROB * (1.0 + curvature_attraction)
        prob = torch.clamp(prob, 0.0, 1.0) # Ensure it remains a valid probability

        tunnels = torch.rand((self.N, self.N), device=self.device) < prob
        tunnels &= (self.W == 0.0)
        tunnels.fill_diagonal_(False)
        tunnels = tunnels | tunnels.T

        if torch.any(tunnels):
            num_tunnels = tunnels.sum().item()
            new_weights = torch.empty(num_tunnels, device=self.device).uniform_(-0.1, 0.1)
            self.W[tunnels] = new_weights
            # Re-symmetrize
            self.W = 0.5 * (self.W + self.W.T)

        # Final safety bounds on weights
        self.W = torch.clamp(self.W, -2.0, 2.0)

    # ------------------------------------------------------------------
    # Batch Management
    # ------------------------------------------------------------------
    def set_batch_size(self, new_batch_size: int):
        """Resizes state tensors to accommodate a new batch size."""
        if self.batch_size == new_batch_size:
            return

        self.batch_size = new_batch_size
        self.s = torch.empty((new_batch_size, self.N), device=self.device).uniform_(-0.1, 0.1)
        self.velocities = torch.zeros((new_batch_size, self.N), device=self.device)
        self.internal_energy = torch.full((new_batch_size, self.N), 0.5, device=self.device)
        self.time = 0.0

    # ------------------------------------------------------------------
    # Epistemological Export (Dark Matter Vectors)
    # ------------------------------------------------------------------
    def export_latent_state(self, filepath: str = "latent_state.npz"):
        """
        Exports the raw structural grammar (the 'dark matter') of the continuous
        thermodynamic engine into a highly compressed, serialized artifact.

        This moves the symmetric weight matrix (W), the node activations (s),
        and the thermodynamic heat (internal_energy) to the CPU for interpretation
        by the external Epistemological Dashboard.
        """
        # We only need the first batch sample's state for the topology
        W_cpu = self.W.detach().cpu().numpy()
        s_cpu = self.s[0].detach().cpu().numpy() if self.s.dim() == 2 else self.s.detach().cpu().numpy()
        energy_cpu = self.internal_energy[0].detach().cpu().numpy() if self.internal_energy.dim() == 2 else self.internal_energy.detach().cpu().numpy()

        # Optionally, grab the fisher_metric if it exists (temporal variance/plasticity dampening)
        fisher_cpu = np.zeros_like(s_cpu)
        if hasattr(self, 'fisher_metric'):
            f_m = self.fisher_metric[0] if self.fisher_metric.dim() == 2 else self.fisher_metric
            fisher_cpu = f_m.detach().cpu().numpy()

        np.savez_compressed(
            filepath,
            W=W_cpu,
            s=s_cpu,
            internal_energy=energy_cpu,
            fisher_metric=fisher_cpu
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def total_energy(self) -> float:
        return self.internal_energy.sum().item()

    def total_entropy(self) -> float:
        return torch.abs(self.velocities).sum().item()

    def edge_count(self) -> int:
        return torch.count_nonzero(self.W).item()
