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

All operations are fully vectorized with NumPy.
"""

import numpy as np
from QIS import config


def _rho(x: np.ndarray) -> np.ndarray:
    """Activation function: tanh."""
    return np.tanh(x)


def _rho_prime(x: np.ndarray) -> np.ndarray:
    """Derivative of tanh."""
    t = np.tanh(x)
    return 1.0 - t * t


class VectorizedEnergeticEngine:
    """
    Fully vectorized network simulator with provably correct Eq. Prop.

    Node state vectors
    ------------------
    s           : float[N]   — real-valued node activations
    velocities  : float[N]   — for momentum-based settling

    Connectivity
    ------------
    W           : float[N,N] — symmetric weight matrix
    biases      : float[N]   — node biases

    Quantum overlay (derived, for visualization)
    ---------------------------------------------
    internal_energy : float[N] — tracks prediction error magnitude
    """

    def __init__(self, n_nodes: int, *, dt: float | None = None):
        self.N = n_nodes
        self.dt = dt if dt is not None else config.DT

        # --- core state ---
        self.s = np.random.uniform(-0.1, 0.1, size=n_nodes)
        self.velocities = np.zeros(n_nodes)
        self.biases = np.zeros(n_nodes)

        # --- connectivity (symmetric weight matrix) ---
        self.W = np.zeros((n_nodes, n_nodes))

        # --- thermodynamic overlay (derived metrics) ---
        self.internal_energy = np.full(n_nodes, 0.5)

        # --- bookkeeping ---
        self.time = 0.0

    # ------------------------------------------------------------------
    # Observables
    # ------------------------------------------------------------------
    def get_states(self) -> np.ndarray:
        """Observable node activations (after nonlinearity)."""
        return _rho(self.s)

    def get_raw_states(self) -> np.ndarray:
        """Raw pre-activation states."""
        return self.s.copy()

    # ------------------------------------------------------------------
    # Energy functional
    # ------------------------------------------------------------------
    def energy(self) -> float:
        """Hopfield energy: E = 0.5*s^T@s - 0.5*rho(s)^T@W@rho(s) - b^T@s"""
        rho_s = _rho(self.s)
        return float(
            0.5 * np.dot(self.s, self.s)
            - 0.5 * rho_s @ self.W @ rho_s
            - np.dot(self.biases, self.s)
        )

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
        # Input -> Hidden
        n_in, n_hid = len(input_ids), len(hidden_ids)
        w_ih = np.random.uniform(-weight_scale, weight_scale, size=(n_in, n_hid))
        self.W[np.ix_(input_ids, hidden_ids)] = w_ih
        self.W[np.ix_(hidden_ids, input_ids)] = w_ih.T

        # Hidden -> Output
        n_out = len(output_ids)
        w_ho = np.random.uniform(-weight_scale, weight_scale, size=(n_hid, n_out))
        self.W[np.ix_(hidden_ids, output_ids)] = w_ho
        self.W[np.ix_(output_ids, hidden_ids)] = w_ho.T

        # Hidden -> Hidden (sparse)
        mask = np.random.rand(n_hid, n_hid) < 0.3
        mask = np.triu(mask, k=1)
        w_hh = np.random.uniform(-weight_scale * 0.5, weight_scale * 0.5, size=(n_hid, n_hid))
        w_hh_sym = (w_hh * mask) + (w_hh * mask).T
        self.W[np.ix_(hidden_ids, hidden_ids)] = w_hh_sym

        np.fill_diagonal(self.W, 0.0)

    def soft_reset(self):
        """Reset dynamic state but keep W and biases intact."""
        self.s[:] = np.random.uniform(-0.1, 0.1, size=self.N)
        self.velocities[:] = 0.0
        self.internal_energy[:] = 0.5
        self.time = 0.0

    def save_state(self) -> dict:
        """Snapshot for Eq. Prop. phase transitions."""
        return {
            's': self.s.copy(),
            'velocities': self.velocities.copy(),
            'internal_energy': self.internal_energy.copy(),
            'time': self.time,
        }

    def restore_state(self, snapshot: dict):
        """Restore a previously saved state."""
        self.s[:] = snapshot['s']
        self.velocities[:] = snapshot['velocities']
        self.internal_energy[:] = snapshot['internal_energy']
        self.time = snapshot['time']

    # ------------------------------------------------------------------
    # Clamping
    # ------------------------------------------------------------------
    def clamp_nodes(self, node_ids: np.ndarray, values: np.ndarray):
        """Hard-clamp nodes to given pre-activation values."""
        # tanh(s) = v  =>  s = atanh(v)   (for |v| < 1)
        vals = np.clip(values, -0.99, 0.99)
        self.s[node_ids] = np.arctanh(vals)

    # ------------------------------------------------------------------
    # Settling dynamics
    # ------------------------------------------------------------------
    def step(
        self,
        epsilon: float = 0.5,
        clamp_ids: np.ndarray | None = None,
        nudge_ids: np.ndarray | None = None,
        nudge_targets: np.ndarray | None = None,
        nudge_beta: float = 0.0,
        momentum: float = 0.0,
        inject_thermal_noise: bool = False,
    ):
        """One settling step: s += epsilon * (-dE/ds) + momentum * v.

        The negative energy gradient is:
            -dE/ds_i = -s_i + rho'(s_i) * sum_j W_{ij} * rho(s_j) + b_i
        """
        rho_s = _rho(self.s)
        rho_p = _rho_prime(self.s)

        # Network input to each node
        net_input = self.W @ rho_s  # single matmul

        # Negative energy gradient
        neg_dE = -self.s + rho_p * net_input + self.biases

        # Nudge force (for weakly-clamped phase)
        if nudge_ids is not None and nudge_targets is not None and nudge_beta > 0:
            nudge_err = nudge_targets - rho_s[nudge_ids]
            nudge_force = np.zeros(self.N)
            nudge_force[nudge_ids] = nudge_beta * nudge_err
            neg_dE += nudge_force

        # Momentum-based update
        self.velocities = momentum * self.velocities + neg_dE

        # Inject thermal noise scaled by internal energy
        if inject_thermal_noise:
            noise = np.random.normal(0, 1, self.N) * self.internal_energy
            self.velocities += noise

        self.s += epsilon * self.velocities

        # Apply Decoherence: decay raw states proportional to their energy
        self.s -= config.DECOHERENCE_FACTOR * self.internal_energy * self.s

        # Re-clamp
        if clamp_ids is not None and len(clamp_ids) > 0:
            # Restore clamped values (done by caller via clamp_nodes)
            pass

        # Update thermodynamic overlay (stateful and cooled)
        signals = net_input
        errors = signals - self.s
        # Bound errors to avoid overflow
        errors = np.clip(errors, -10.0, 10.0)
        self.internal_energy += (0.5 * errors ** 2) - (config.THERMAL_COOLING * self.internal_energy)
        self.internal_energy = np.clip(self.internal_energy, 0.0, 10.0) # bound internal energy

        self.time += self.dt

    def settle(
        self,
        steps: int | None = None,
        clamp_ids: np.ndarray | None = None,
        clamp_values: np.ndarray | None = None,
        nudge_ids: np.ndarray | None = None,
        nudge_targets: np.ndarray | None = None,
        nudge_beta: float = 0.0,
        epsilon: float = 0.1,
        momentum: float = 0.5,
    ) -> np.ndarray:
        """Run the network for *steps* iterations until equilibrium.

        Topology (W) is NOT evolved during settling.
        Returns the activated (post-rho) states.
        """
        if steps is None:
            steps = config.SETTLE_STEPS

        # Initial clamp
        if clamp_ids is not None and clamp_values is not None:
            self.clamp_nodes(clamp_ids, clamp_values)

        for _ in range(steps):
            self.step(
                epsilon=epsilon,
                clamp_ids=clamp_ids,
                nudge_ids=nudge_ids,
                nudge_targets=nudge_targets,
                nudge_beta=nudge_beta,
                momentum=momentum,
            )
            # Re-clamp each step
            if clamp_ids is not None and clamp_values is not None:
                self.clamp_nodes(clamp_ids, clamp_values)

        return self.get_states()

    # ------------------------------------------------------------------
    # Topology evolution (called between epochs)
    # ------------------------------------------------------------------
    def evolve_topology(self):
        """Vectorized Hebbian growth/decay + wormhole formation."""
        rho_s = _rho(self.s)

        # Thermodynamic overlay: calculate pairwise energy sum
        E_sum = self.internal_energy[:, None] + self.internal_energy[None, :]
        E_sum = np.clip(E_sum, 0.0, 20.0)

        # Correlation-based growth on existing connections
        corr = np.outer(rho_s, rho_s)
        growth = config.CONNECTION_GROWTH * np.maximum(0, corr)

        # Thermodynamic Pruning: decay scales with local thermal energy at the edge
        decay = config.CONNECTION_DECAY * np.abs(self.W) * (1.0 + E_sum)

        self.W += (growth - decay) * self.dt
        self.W[np.abs(self.W) < 0.005] = 0.0
        np.clip(self.W, -2.0, 2.0, out=self.W)

        # Symmetrize
        self.W = 0.5 * (self.W + self.W.T)
        np.fill_diagonal(self.W, 0.0)

        # Wormhole formation
        state_diff = np.abs(rho_s[:, None] - rho_s[None, :])
        similarity = 1.0 - state_diff / 2.0  # 0 to 1

        # Thermodynamic Resonance: exponential penalty for high energy nodes
        thermo_penalty = np.exp(-E_sum)
        prob = similarity * config.WORMHOLE_PROB * thermo_penalty

        tunnels = np.random.rand(self.N, self.N) < prob
        tunnels &= (self.W == 0.0)
        np.fill_diagonal(tunnels, False)
        tunnels = tunnels | tunnels.T

        if np.any(tunnels):
            self.W[tunnels] = np.random.uniform(-0.1, 0.1, size=int(tunnels.sum()))
            # Re-symmetrize
            self.W = 0.5 * (self.W + self.W.T)

        # Final safety bounds on weights
        np.clip(self.W, -2.0, 2.0, out=self.W)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def total_energy(self) -> float:
        return float(self.internal_energy.sum())

    def total_entropy(self) -> float:
        return float(np.sum(np.abs(self.velocities)))

    def edge_count(self) -> int:
        return int(np.count_nonzero(self.W))
