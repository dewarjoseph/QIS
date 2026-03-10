"""
core/engine.py
Vectorized Predictive Energetic Engine — Free Energy Formulation

Replaces legacy Hopfield/Contrastive Hebbian models with continuous-time
Predictive Coding. In this architecture, the 'Energy' of the system is the
squared Prediction Error (Surprise). The system minimizes this energy through
local state updates and local thermodynamic weight plasticity.
"""
import torch
import numpy as np
import logging

import config

logger = logging.getLogger(__name__)

def _rho(x):
    """Non-linear activation function (biological saturation)."""
    return torch.tanh(x)

def _drho(x):
    """Derivative of the activation function for backward flow."""
    t = torch.tanh(x)
    return torch.ones_like(t) - t * t

class PredictiveEnergeticEngine:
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

        # Fisher Metric: Tracks temporal variance (plasticity dampening) for Epistemological extraction
        self.fisher_metric = torch.zeros(size, device=device, dtype=torch.float32)

        # Running energy metrics for dashboard visualization
        self.total_energy_dissipated = 0.0

    def step_inference(self, inputs: torch.Tensor, input_mask: torch.Tensor, dt: float = 0.1):
        """
        Executes one continuous-time step of inference.
        Nodes predict neighbors. The resulting prediction error drives state updates.
        """
        # 1. Clamp sensory boundary nodes to environmental input
        self.state = torch.where(input_mask, inputs, self.state)

        # 2. Forward Pass: Generate predictions
        # mu = W @ rho(state)
        activations = _rho(self.state)
        predictions = self.W @ activations

        # 3. Calculate Local Thermodynamic Heat (Prediction Error)
        # epsilon = x - mu
        self.error = self.state - predictions

        # Update Fisher Info (variance approximation)
        self.fisher_metric = 0.9 * self.fisher_metric + 0.1 * self.error.abs()

        # 4. Calculate Energy Gradients (dE/dx)
        # E = 0.5 * sum(error^2)
        # dE/dx = error - W^T @ (error * drho(x))
        feedback_error = self.W.t() @ self.error
        grad_x = self.error - feedback_error * _drho(self.state)

        # Prevent clamped nodes from changing their state
        grad_x = torch.where(input_mask, torch.zeros_like(grad_x), grad_x)

        # 5. Integrate State (Langevin Dynamics)
        self.state -= dt * grad_x

        # Track thermodynamics
        current_heat = self.error.pow(2).sum().item()
        self.total_energy_dissipated += current_heat * dt

        return current_heat

    def step_plasticity(self, lr: float, decay: float):
        """
        Applies continuous local plasticity (Symbiogenesis/Cooling).
        Weights adjust to absorb prediction error, minimizing future heat.
        """
        activations = _rho(self.state)

        # Local Hebbian predictive update: dW = error @ activation^T
        dW = torch.outer(self.error, activations)

        # Update weights with thermal decay (forgetting factor)
        self.W += (lr * dW) - (decay * self.W)
        self.W.fill_diagonal_(0)

        # Return average absolute weight change as a metric of structural plasticity
        return torch.abs(dW).mean().item()

    def get_latent_energy_profile(self):
        """Returns the current error (heat) map of the network."""
        return self.error.detach().cpu().numpy()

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
        W_cpu = self.W.detach().cpu().numpy()
        s_cpu = self.state.detach().cpu().numpy()
        # In predictive coding, heat = absolute error
        energy_cpu = self.error.abs().detach().cpu().numpy()
        fisher_cpu = self.fisher_metric.detach().cpu().numpy()

        # Try clustering labels simply by top k dimensions (mocked for Dashboard compatibility)
        # Assign clusters randomly to satisfy npz keys if true unsupervised clustering isn't present
        cluster_labels = np.zeros_like(s_cpu)

        np.savez_compressed(
            filepath,
            W=W_cpu,
            s=s_cpu,
            internal_energy=energy_cpu,
            fisher_metric=fisher_cpu,
            # For Tab 5 backwards compatibility with mock mode
            embeddings=W_cpu,
            adjacency=W_cpu,
            energy_level=energy_cpu,
            plasticity=fisher_cpu,
            decoherence_rate=np.full_like(s_cpu, config.THERMAL_DECAY),
            cluster_labels=cluster_labels
        )
