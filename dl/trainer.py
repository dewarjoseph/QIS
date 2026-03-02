"""
EnergeticClassifier v2 — Vectorized Equilibrium Propagation.

Scikit-learn compatible classifier built on the VectorizedEnergeticEngine.
Training follows the three-phase Equilibrium Propagation protocol:

    1. **Free Phase**   — clamp inputs, settle to energy minimum
    2. **Clamped Phase** — FROM the free-phase equilibrium, apply weak nudge
                          toward target on output nodes, settle again
    3. **Weight Update** — contrastive Hebbian rule on the two snapshots

The engine uses a Hopfield energy functional with tanh activation, ensuring
guaranteed convergence and provably correct gradient computation.
"""

import torch
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from core.engine import VectorizedEnergeticEngine, _rho
import config
import torch


class EnergeticClassifier(BaseEstimator, ClassifierMixin):
    """
    Scikit-Learn compatible classifier based on Energetic Topology v2.

    Parameters
    ----------
    num_hidden     : int    — hidden-layer nodes
    settle_steps   : int    — simulation steps per settling phase
    learning_rate  : float  — weight update step size
    nudge_strength : float  — beta for weak output clamping
    temperature    : float  — initial energy / exploration
    gravity        : float  — coupling strength multiplier
    epochs         : int    — training epochs
    batch_size     : int    — mini-batch size (0 = full batch)
    dt             : float  — simulation time-step
    damping        : float  — velocity damping
    weight_decay   : float  — L2 regularization on weights
    epsilon        : float  — settling step size
    momentum       : float  — settling momentum
    """

    def __init__(
        self,
        num_hidden: int = 20,
        settle_steps: int | None = None,
        learning_rate: float = 0.05,
        nudge_strength: float | None = None,
        temperature: float = 0.5,
        gravity: float = 0.5,
        epochs: int = 50,
        batch_size: int = 1,
        dt: float | None = None,
        damping: float | None = None,
        weight_decay: float = 0.001,
        epsilon: float = 0.5,
        momentum: float = 0.0,
    ):
        self.num_hidden = num_hidden
        self.settle_steps = settle_steps if settle_steps is not None else config.SETTLE_STEPS
        self.learning_rate = learning_rate
        self.nudge_strength = nudge_strength if nudge_strength is not None else config.NUDGE_STRENGTH
        self.temperature = temperature
        self.gravity = gravity
        self.epochs = epochs
        self.batch_size = batch_size
        self.dt = dt if dt is not None else config.DT
        self.damping = damping if damping is not None else config.DAMPING
        self.weight_decay = weight_decay
        self.epsilon = epsilon
        self.momentum = momentum

        # Populated during fit
        self.engine: VectorizedEnergeticEngine | None = None
        self.input_ids: np.ndarray | None = None
        self.hidden_ids: np.ndarray | None = None
        self.output_ids: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

        # Metrics
        self.total_energy_dissipated_: float = 0.0
        self.train_history_: list[dict] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _build_engine(self, n_inputs: int, n_outputs: int):
        total = n_inputs + self.num_hidden + n_outputs
        self.engine = VectorizedEnergeticEngine(total, dt=self.dt)

        self.input_ids = np.arange(n_inputs)
        self.hidden_ids = np.arange(n_inputs, n_inputs + self.num_hidden)
        self.output_ids = np.arange(n_inputs + self.num_hidden, total)

        # Wire up layered topology
        self.engine.init_layered_topology(
            self.input_ids, self.hidden_ids, self.output_ids,
            weight_scale=self.gravity,
        )

    def _encode_target(self, y_val, n_outputs: int) -> np.ndarray:
        if n_outputs == 1:
            return np.array([0.8 if y_val == 1 else -0.8])
        vec = np.full(n_outputs, -0.8)
        vec[int(y_val)] = 0.8
        return vec

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        n_inputs = X.shape[1]
        n_outputs = len(self.classes_) if len(self.classes_) > 2 else 1

        self._build_engine(n_inputs, n_outputs)
        self.total_energy_dissipated_ = 0.0
        self.train_history_ = []

        n_samples = len(X)
        bs = self.batch_size if self.batch_size > 0 else n_samples

        # Scale inputs to [-0.8, 0.8] range appropriate for tanh
        x_scale = 0.8 / (np.abs(X).max() + 1e-8)
        X_scaled = X * x_scale

        for epoch in range(self.epochs):
            perm = np.random.permutation(n_samples)
            epoch_loss = 0.0

            for start in range(0, n_samples, bs):
                batch_idx = perm[start : start + bs]
                actual_bs = len(batch_idx)

                self.engine.resize_batch(actual_bs)

                # Vectorized batch processing
                x_batch = X_scaled[batch_idx]
                y_batch = y[batch_idx]
                target_batch = np.array([self._encode_target(y_t, n_outputs) for y_t in y_batch])

                # === FREE PHASE ===
                self.engine.soft_reset()
                s_free = self.engine.settle(
                    steps=self.settle_steps,
                    clamp_ids=self.input_ids,
                    clamp_values=x_batch,
                    epsilon=self.epsilon,
                    momentum=self.momentum,
                )

                # === SAVE FREE-PHASE EQUILIBRIUM ===
                free_snapshot = self.engine.save_state()

                # === WEAKLY-CLAMPED PHASE ===
                # Start FROM the free-phase equilibrium
                self.engine.restore_state(free_snapshot)
                s_clamped = self.engine.settle(
                    steps=self.settle_steps,
                    clamp_ids=self.input_ids,
                    clamp_values=x_batch,
                    nudge_ids=self.output_ids,
                    nudge_targets=target_batch,
                    nudge_beta=self.nudge_strength,
                    epsilon=self.epsilon,
                    momentum=self.momentum,
                )

                    # === CONTRASTIVE HEBBIAN WEIGHT DELTA ===
                    # dW = (1/beta) * (rho(s_c) @ rho(s_c)^T - rho(s_f) @ rho(s_f)^T)
                    outer_clamped = torch.outer(s_clamped[0], s_clamped[0])
                    outer_free = torch.outer(s_free[0], s_free[0])
                    dW = (outer_clamped - outer_free) / (self.nudge_strength + 1e-8)
                    dW_accum += dW.cpu().numpy()

                    # track loss
                    out_free = s_free[0, self.output_ids].cpu().numpy()
                    epoch_loss += float(np.sum((target_vals - out_free) ** 2))

                # apply averaged weight update
                dW_accum /= actual_bs
                
                # Zero diagonal of dW
                dW_accum.fill_diagonal_(0.0)
                
                # Symmetrize (required for Hopfield convergence)
                dW_accum = 0.5 * (dW_accum + dW_accum.T)
                
                self.engine.W += self.learning_rate * dW_accum

                # weight decay (L2 regularization)
                self.engine.W *= (1.0 - self.weight_decay)

                # Ensure symmetry
                self.engine.W = 0.5 * (self.engine.W + self.engine.W.T)
                self.engine.W.fill_diagonal_(0.0)

            # Evolve topology between epochs
            self.engine.evolve_topology()

            self.total_energy_dissipated_ += self.engine.total_energy()
            avg_loss = epoch_loss / n_samples

            self.train_history_.append({
                "epoch": epoch,
                "loss": avg_loss,
                "energy": self.engine.total_energy(),
                "edges": self.engine.edge_count(),
            })

        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, X, freeze_outputs=True):
        X = np.asarray(X, dtype=np.float64)
        n_samples = len(X)
        predictions = np.empty(n_samples, dtype=int)

        # Use same scaling as training
        x_scale = 0.8 / (np.abs(X).max() + 1e-8)
        X_scaled = X * x_scale

        # Fewer steps for inference
        infer_steps = max(20, self.settle_steps // 2)

        # Adjust engine for batched inference
        n_samples = len(X_scaled)
        self.engine.set_batch_size(n_samples)
        self.engine.soft_reset()

        # Pre-compute constant indices
        if freeze_outputs:
            c_ids = np.concatenate([self.input_ids, self.output_ids])
            # Create a batched buffer for clamped values (inputs + zero-clamped outputs)
            c_vals = np.zeros((n_samples, len(c_ids)))
            c_vals[:, :len(self.input_ids)] = X_scaled
        else:
            c_ids = self.input_ids
            c_vals = X_scaled

        non_output_ids = np.concatenate([self.input_ids, self.hidden_ids])
        # Weight embeddings are constant during the entire prediction call
        # engine.W is a torch tensor, we convert it to numpy for computation or use torch
        weight_embeddings = self.engine.W[non_output_ids][:, self.output_ids].cpu().numpy()

        # Batched settle
        states = self.engine.settle(
            steps=infer_steps,
            clamp_ids=c_ids,
            clamp_values=c_vals,
            epsilon=self.epsilon,
            momentum=self.momentum,
        )
        # Convert to numpy for post-processing
        states_np = states.cpu().numpy()

        # Extract answers via inner product in Hilbert space of output weight embeddings
        # states_np has shape (batch_size, N)
        state_embeddings = states_np[:, non_output_ids]
        # Extract answers via inner product in Hilbert space of output weight embeddings
        state_embeddings = states[:, non_output_ids] # (n_samples, N_non_out)

        # Compute inner products: (batch_size, len(non_output_ids)) @ (len(non_output_ids), len(output_ids))
        out_vals = np.dot(state_embeddings, weight_embeddings)
        # Compute inner products using pre-hoisted weight embeddings
        # batched dot product: (n_samples, N_non_out) @ (N_non_out, N_out) -> (n_samples, N_out)
        out_vals = torch.matmul(state_embeddings, weight_embeddings).cpu().numpy()

        if out_vals.shape[1] == 1:
            predictions = (out_vals[:, 0] > 0).astype(int)
        else:
            predictions = np.argmax(out_vals, axis=1)

        # Restore engine to batch_size 1 to avoid unexpected state
        self.engine.set_batch_size(1)
        if out_vals.shape[1] == 1:
            predictions = (out_vals[:, 0] > 0).astype(int)
        else:
            predictions = np.argmax(out_vals, axis=1).astype(int)

        return predictions
