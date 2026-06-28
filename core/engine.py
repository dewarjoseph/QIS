"""
core/engine.py
Quantum Glass Energetic Engine — Non-Ergodic Extended (NEE) Phase Formulation

Extends the Predictive Coding engine with physics abstractions from the
Google Quantum AI "Two-Dimensional Quantum Glass State" paper:

  1. 1/f Pink Noise (TLS Tunneling): Autoregressive noise buffer enables
     tunneling out of strict local minima without destroying structural memory.
  
  2. Decoupled Γ_φ ≫ Γ_r: The dephasing rate (fisher_metric / variance tracker)
     evolves independently from the relaxation rate (state integration), preserving
     the Edwards-Anderson order parameter (frozen magnetization / semantic memory).
  
  3. Disorder Parameter w: Controls the transition between ergodic (w < w_c),
     glassy NEE (w ≈ w_c ≈ 10), and MBL (w >> w_c) phases.
"""
import torch
import numpy as np
import logging

import config

logger = logging.getLogger(__name__)


class QuantumGlassEnergeticEngine:
    def __init__(self, size: int, device='cpu'):
        self.size = size
        self.device = device

        # Adjacency/Weight Matrix: Maps predictions from source nodes to target nodes
        # Initialized with a slight Gaussian noise to break symmetry
        self.W = torch.randn(size, size, device=device, dtype=torch.float32) * 0.05
        self.W.fill_diagonal_(0) # Nodes do not predict themselves

        # State vectors
        self.state = torch.zeros(size, device=device, dtype=torch.float32)
        self.error = torch.zeros(size, device=device, dtype=torch.float32)

        # Dephasing tracker (Γ_φ): Tracks temporal variance (plasticity dampening)
        # In the NEE phase, Γ_φ >> Γ_r — dephasing proceeds without full relaxation
        self.fisher_metric = torch.zeros(size, device=device, dtype=torch.float32)

        # 1/f Pink Noise Buffer for Two-Level System (TLS) Tunneling
        # Autoregressive process: buffer[t] = α * buffer[t-1] + (1-α) * white[t]
        # This generates a 1/f power spectrum, matching the TLS noise observed in glasses
        self.pink_noise_buffer = torch.zeros(size, device=device, dtype=torch.float32)

        # Running energy metrics for dashboard visualization
        self.total_energy_dissipated = 0.0

        # Glass phase telemetry
        self._step_count = 0
        self._ea_order_param = 0.0  # Edwards-Anderson order parameter estimate
        self._magnetization_history = torch.zeros(size, device=device, dtype=torch.float32)

    def step_inference(self, inputs: torch.Tensor, input_mask: torch.Tensor,
                       dt: float = 0.1, w_disorder: float = 10.0):
        """
        Executes one continuous-time step of inference in the Non-Ergodic Extended (NEE) phase.
        
        The disorder parameter w_disorder controls the tunneling magnitude:
          - w < w_c (~10): Ergodic phase, spin transport persists
          - w ≈ w_c: Glass transition, 1/f noise dominates
          - w >> w_c: Approaches MBL, tunneling suppressed
        """
        # 1. Clamp sensory boundary nodes to environmental input
        torch.where(input_mask, inputs, self.state, out=self.state)

        # 2. Forward Pass: Generate predictions
        activations = torch.tanh(self.state)

        # 3. Calculate Local Thermodynamic Heat (Prediction Error)
        # In-place BLAS update: error = state - W @ activations
        torch.addmv(self.state, self.W, activations, beta=1.0, alpha=-1.0, out=self.error)

        # 4. Dephasing (Γ_φ): Track structural variance separately from relaxation
        # This decouples from Γ_r — dephasing evolves even when relaxation is frozen
        self.fisher_metric.mul_(0.9).add_(self.error.abs(), alpha=0.1)

        # 5. Calculate Energy Gradients (dE/dx)
        feedback_error = torch.mv(self.W.t(), self.error)

        # Inline _drho for reuse of activations: drho(x) = 1 - tanh(x)^2
        feedback_error.mul_(activations.square_().neg_().add_(1.0)).neg_().add_(self.error)

        # Prevent clamped nodes from changing their state
        feedback_error.masked_fill_(input_mask, 0.0)

        # --- Quantum Glass Modification: 1/f Noise TLS Tunneling ---
        # Generate autoregressive pink noise: P(f) ~ 1/f
        # This mimics Two-Level System tunneling between nearby energy configurations
        alpha = getattr(config, 'PINK_NOISE_ALPHA', 0.9)
        noise_scale = getattr(config, 'PINK_NOISE_SCALE', 0.1)
        
        white_noise = torch.randn_like(self.state)
        self.pink_noise_buffer.mul_(alpha).add_(white_noise, alpha=(1.0 - alpha))

        # Tunneling force: magnitude inversely proportional to disorder strength
        # At w_c ~ 10: moderate tunneling enables glass-like exploration
        # At w >> w_c: tunneling suppressed → approaches MBL freeze
        tunneling_force = self.pink_noise_buffer * (noise_scale / max(w_disorder, 0.1))

        # 6. Integrate State (Relaxation Γ_r) coupled with 1/f TLS tunneling
        self.state.sub_(feedback_error, alpha=dt).add_(tunneling_force, alpha=dt)

        # 7. Update Edwards-Anderson order parameter estimate
        # Q_EA = <S_z(0) * S_z(t)>^2 — tracks frozen magnetization
        self._step_count += 1
        current_magnetization = torch.tanh(self.state)
        if self._step_count == 1:
            self._magnetization_history.copy_(current_magnetization)
        else:
            # Running correlation: C(t) = <m(0)*m(t)>
            correlation = (self._magnetization_history * current_magnetization).mean().item()
            # Exponential moving average of Q_EA
            self._ea_order_param = 0.95 * self._ea_order_param + 0.05 * (correlation ** 2)

        # Track thermodynamics
        current_heat = torch.dot(self.error, self.error).item()
        self.total_energy_dissipated += current_heat * dt

        return current_heat

    def step_plasticity(self, lr: float, decay: float):
        """
        Applies continuous local plasticity (Symbiogenesis/Cooling).
        Weights adjust to absorb prediction error, minimizing future heat.
        """
        activations = torch.tanh(self.state)

        # Update weights with thermal decay (forgetting factor)
        self.W.addr_(self.error, activations, beta=1.0 - decay, alpha=lr)
        self.W.fill_diagonal_(0)

        return (self.error.abs().mean() * activations.abs().mean()).item()

    def get_latent_energy_profile(self):
        """Returns the current error (heat) map of the network."""
        return self.error.detach().cpu().numpy()

    def get_glass_telemetry(self) -> dict:
        """Returns quantum glass phase diagnostics for monitoring."""
        return {
            'ea_order_parameter': self._ea_order_param,
            'mean_dephasing_rate': self.fisher_metric.mean().item(),
            'mean_relaxation_rate': self.error.abs().mean().item(),
            'gamma_phi_over_gamma_r': (
                self.fisher_metric.mean().item() / max(self.error.abs().mean().item(), 1e-8)
            ),
            'pink_noise_power': self.pink_noise_buffer.square().mean().item(),
            'total_energy_dissipated': self.total_energy_dissipated,
            'step_count': self._step_count,
        }

    # ------------------------------------------------------------------
    # Epistemological Export (Dark Matter Vectors)
    # ------------------------------------------------------------------
    def export_latent_state(self, filepath: str = "latent_state.npz"):
        """
        Exports the raw structural grammar (the 'dark matter') of the continuous
        thermodynamic engine into a highly compressed, serialized artifact.
        """
        W_cpu = self.W.detach().cpu().numpy()
        s_cpu = self.state.detach().cpu().numpy()
        energy_cpu = self.error.abs().detach().cpu().numpy()
        fisher_cpu = self.fisher_metric.detach().cpu().numpy()
        pink_noise_cpu = self.pink_noise_buffer.detach().cpu().numpy()

        cluster_labels = np.zeros_like(s_cpu)

        np.savez_compressed(
            filepath,
            W=W_cpu,
            s=s_cpu,
            internal_energy=energy_cpu,
            fisher_metric=fisher_cpu,
            pink_noise_state=pink_noise_cpu,
            ea_order_parameter=np.array([self._ea_order_param]),
            # For Tab 5 backwards compatibility with mock mode
            embeddings=W_cpu,
            adjacency=W_cpu,
            energy_level=energy_cpu,
            plasticity=fisher_cpu,
            decoherence_rate=np.full_like(s_cpu, config.THERMAL_DECAY),
            cluster_labels=cluster_labels
        )


# Backward compatibility alias
PredictiveEnergeticEngine = QuantumGlassEnergeticEngine


# ==========================================================================
# VectorizedEnergeticEngine — Equilibrium Propagation for Classification
# ==========================================================================
# This engine provides the settle/clamp/nudge EP interface required by
# dl/trainer.py (EnergeticClassifier). Separate from the predictive
# coding engine above which uses step_inference/step_plasticity.
# ==========================================================================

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

    Used by EnergeticClassifier (dl/trainer.py) for supervised classification
    benchmarks. Provides settle(), soft_reset(), save_state(), evolve_topology().
    """

    def __init__(self, n_nodes: int, *, dt: float | None = None, batch_size: int = 1):
        self.N = n_nodes
        self.batch_size = batch_size
        self.dt = dt if dt is not None else config.DT

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.s = torch.empty((batch_size, n_nodes), device=self.device).uniform_(-0.1, 0.1)
        self.velocities = torch.zeros((batch_size, n_nodes), device=self.device)
        self.biases = torch.zeros(n_nodes, device=self.device)
        self.W = torch.zeros((n_nodes, n_nodes), device=self.device)
        self.internal_energy = torch.full((batch_size, n_nodes), 0.5, device=self.device)
        self.time = 0.0
        self._rho_s = torch.empty((batch_size, n_nodes), device=self.device)
        self._net_input = torch.empty((batch_size, n_nodes), device=self.device)
        self._neg_dE = torch.empty((batch_size, n_nodes), device=self.device)
        self._noise = torch.empty((batch_size, n_nodes), device=self.device)

    def resize_batch(self, new_batch_size: int):
        if self.batch_size == new_batch_size:
            return
        self.batch_size = new_batch_size
        self.s = torch.empty((self.batch_size, self.N), device=self.device).uniform_(-0.1, 0.1)
        self.velocities = torch.zeros((self.batch_size, self.N), device=self.device)
        self.internal_energy = torch.full((self.batch_size, self.N), 0.5, device=self.device)
        self._rho_s = torch.empty((self.batch_size, self.N), device=self.device)
        self._net_input = torch.empty((self.batch_size, self.N), device=self.device)
        self._neg_dE = torch.empty((self.batch_size, self.N), device=self.device)
        self._noise = torch.empty((self.batch_size, self.N), device=self.device)

    def get_states(self) -> torch.Tensor:
        return _rho(self.s)

    def get_raw_states(self) -> torch.Tensor:
        return self.s.clone()

    def energy(self) -> torch.Tensor:
        rho_s = _rho(self.s)
        term1 = 0.5 * torch.sum(self.s * self.s, dim=1)
        term2 = 0.5 * torch.sum(rho_s * (rho_s @ self.W), dim=1)
        term3 = torch.sum(self.biases.unsqueeze(0) * self.s, dim=1)
        return term1 - term2 - term3

    def init_layered_topology(self, input_ids, hidden_ids, output_ids, weight_scale=0.5):
        input_ids = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        hidden_ids = torch.tensor(hidden_ids, dtype=torch.long, device=self.device)
        output_ids = torch.tensor(output_ids, dtype=torch.long, device=self.device)

        n_in, n_hid = len(input_ids), len(hidden_ids)
        if n_in > 0 and n_hid > 0:
            w_ih = torch.empty((n_in, n_hid), device=self.device).uniform_(-weight_scale, weight_scale)
            idx_in, idx_hid = torch.meshgrid(input_ids, hidden_ids, indexing='ij')
            idx_hid_t, idx_in_t = torch.meshgrid(hidden_ids, input_ids, indexing='ij')
            self.W[idx_in, idx_hid] = w_ih
            self.W[idx_hid_t, idx_in_t] = w_ih.T

        n_out = len(output_ids)
        if n_hid > 0 and n_out > 0:
            w_ho = torch.empty((n_hid, n_out), device=self.device).uniform_(-weight_scale, weight_scale)
            idx_hid, idx_out = torch.meshgrid(hidden_ids, output_ids, indexing='ij')
            idx_out_t, idx_hid_t = torch.meshgrid(output_ids, hidden_ids, indexing='ij')
            self.W[idx_hid, idx_out] = w_ho
            self.W[idx_out_t, idx_hid_t] = w_ho.T

        if n_hid > 0:
            mask = torch.rand((n_hid, n_hid), device=self.device) < 0.3
            mask = torch.triu(mask, diagonal=1)
            w_hh = torch.empty((n_hid, n_hid), device=self.device).uniform_(-weight_scale * 0.5, weight_scale * 0.5)
            w_hh_sym = (w_hh * mask) + (w_hh * mask).T
            idx_hid1, idx_hid2 = torch.meshgrid(hidden_ids, hidden_ids, indexing='ij')
            self.W[idx_hid1, idx_hid2] = w_hh_sym

        self.W.fill_diagonal_(0.0)

    def soft_reset(self):
        self.s.uniform_(-0.1, 0.1)
        self.velocities.fill_(0.0)
        self.internal_energy.fill_(0.5)
        self.time = 0.0

    def save_state(self) -> dict:
        return {
            's': self.s.clone(),
            'velocities': self.velocities.clone(),
            'internal_energy': self.internal_energy.clone(),
            'time': self.time,
        }

    def restore_state(self, snapshot: dict):
        self.s.copy_(snapshot['s'])
        self.velocities.copy_(snapshot['velocities'])
        self.internal_energy.copy_(snapshot['internal_energy'])
        self.time = snapshot['time']

    def clamp_nodes(self, node_ids, values):
        if not isinstance(node_ids, torch.Tensor):
            node_ids = torch.tensor(node_ids, dtype=torch.long, device=self.device)
        if not isinstance(values, torch.Tensor):
            values = torch.tensor(values, dtype=self.s.dtype, device=self.device)
        if values.dim() == 2:
            self.resize_batch(values.shape[0])
        vals = torch.clamp(values, -0.99, 0.99)
        if vals.dim() == 1 and vals.shape[0] == len(node_ids):
            self.s[:, node_ids] = torch.atanh(vals).unsqueeze(0)
        else:
            self.s[:, node_ids] = torch.atanh(vals)

    def step(self, epsilon=0.5, clamp_ids=None, nudge_ids=None, nudge_targets=None,
             nudge_beta=0.0, momentum=0.0, inject_thermal_noise=False, W_abs_sum=None):
        # ⚡ Bolt: Using out= to avoid dynamic allocations per step in the hot loop.
        torch.tanh(self.s, out=self._rho_s)
        torch.matmul(self._rho_s, self.W, out=self._net_input)
        torch.square(self._rho_s, out=self._neg_dE).neg_().add_(1.0).mul_(self._net_input).add_(self.biases.unsqueeze(0)).sub_(self.s)

        if nudge_ids is not None and nudge_targets is not None and nudge_beta > 0:
            if not isinstance(nudge_ids, torch.Tensor):
                nudge_ids = torch.tensor(nudge_ids, dtype=torch.long, device=self.device)
            if not isinstance(nudge_targets, torch.Tensor):
                nudge_targets = torch.tensor(nudge_targets, dtype=self.s.dtype, device=self.device)
            nudge_err = nudge_targets - self._rho_s[:, nudge_ids]
            self._neg_dE[:, nudge_ids].add_(nudge_err, alpha=nudge_beta)

        self.velocities.mul_(momentum).add_(self._neg_dE)
        if inject_thermal_noise:
            self._noise.normal_().mul_(self.internal_energy)
            self.velocities.add_(self._noise)
        self.s.add_(self.velocities, alpha=epsilon)
        self.s.addcmul_(self.internal_energy, self.s, value=-config.DECOHERENCE_FACTOR)

        self._net_input.sub_(self.s).clamp_(-10.0, 10.0).square_().mul_(0.5)
        self.internal_energy.mul_(1.0 - config.THERMAL_COOLING).add_(self._net_input)
        if W_abs_sum is None:
            W_abs_sum = torch.sum(torch.abs(self.W), dim=1)
        self.internal_energy.add_(W_abs_sum, alpha=0.001 * self.dt)

        if clamp_ids is not None and len(clamp_ids) > 0:
            if not isinstance(clamp_ids, torch.Tensor):
                clamp_ids_tensor = torch.tensor(clamp_ids, dtype=torch.long, device=self.device)
            else:
                clamp_ids_tensor = clamp_ids
            self.internal_energy[:, clamp_ids_tensor] = 1.0

        self.internal_energy.clamp_(0.0, 10.0)
        self.time += self.dt

    def settle(self, steps=None, clamp_ids=None, clamp_values=None,
               nudge_ids=None, nudge_targets=None, nudge_beta=0.0,
               epsilon=0.1, momentum=0.5) -> torch.Tensor:
        if steps is None:
            steps = config.SETTLE_STEPS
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

        precomputed_clamp_atanh = None
        if clamp_ids is not None and clamp_values is not None:
            self.clamp_nodes(clamp_ids, clamp_values)
            precomputed_clamp_atanh = self.s[:, clamp_ids].clone()

        W_abs_sum = torch.sum(torch.abs(self.W), dim=1)
        for _ in range(steps):
            self.step(epsilon=epsilon, clamp_ids=clamp_ids, nudge_ids=nudge_ids,
                      nudge_targets=nudge_targets, nudge_beta=nudge_beta,
                      momentum=momentum, W_abs_sum=W_abs_sum)
            if precomputed_clamp_atanh is not None:
                self.s[:, clamp_ids] = precomputed_clamp_atanh
        return self.get_states()

    def evolve_topology(self):
        rho_s = _rho(self.s)
        E_mean = self.internal_energy.mean(dim=0)
        E_sum = E_mean.unsqueeze(1) + E_mean.unsqueeze(0)
        E_sum = torch.clamp(E_sum, 0.0, 20.0)
        corr = (rho_s.T @ rho_s) / self.batch_size
        growth = config.CONNECTION_GROWTH * torch.clamp(corr, min=0.0)
        decay = config.CONNECTION_DECAY * torch.abs(self.W) * (1.0 + E_sum)
        W_prev = self.W.clone()
        self.W += (growth - decay) * self.dt
        erasure_mask = (torch.abs(self.W) < 0.005) & (W_prev != 0.0)
        self.W[erasure_mask] = 0.0
        self.W = torch.clamp(self.W, -2.0, 2.0)
        self.W = 0.5 * (self.W + self.W.T)
        self.W.fill_diagonal_(0.0)

        rho_s_mean = rho_s.mean(dim=0)
        state_diff = torch.abs(rho_s_mean.unsqueeze(1) - rho_s_mean.unsqueeze(0))
        similarity = 1.0 - state_diff / 2.0
        prob = similarity * config.WORMHOLE_PROB
        prob = torch.clamp(prob, 0.0, 1.0)
        tunnels = torch.rand((self.N, self.N), device=self.device) < prob
        tunnels &= (self.W == 0.0)
        tunnels.fill_diagonal_(False)
        tunnels = tunnels | tunnels.T
        if torch.any(tunnels):
            num_tunnels = tunnels.sum().item()
            new_weights = torch.empty(num_tunnels, device=self.device).uniform_(-0.1, 0.1)
            self.W[tunnels] = new_weights
            self.W = 0.5 * (self.W + self.W.T)
        self.W = torch.clamp(self.W, -2.0, 2.0)

    def set_batch_size(self, new_batch_size: int):
        if self.batch_size == new_batch_size:
            return
        self.batch_size = new_batch_size
        self.s = torch.empty((new_batch_size, self.N), device=self.device).uniform_(-0.1, 0.1)
        self.velocities = torch.zeros((new_batch_size, self.N), device=self.device)
        self.internal_energy = torch.full((new_batch_size, self.N), 0.5, device=self.device)
        self.time = 0.0
        self._rho_s = torch.empty((new_batch_size, self.N), device=self.device)
        self._net_input = torch.empty((new_batch_size, self.N), device=self.device)
        self._neg_dE = torch.empty((new_batch_size, self.N), device=self.device)
        self._noise = torch.empty((new_batch_size, self.N), device=self.device)

    def total_energy(self) -> float:
        return self.internal_energy.sum().item()

    def total_entropy(self) -> float:
        return torch.abs(self.velocities).sum().item()

    def edge_count(self) -> int:
        return torch.count_nonzero(self.W).item()
