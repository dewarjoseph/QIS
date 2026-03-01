# DEPRECATED: This module is superseded by core/engine.py (vectorized).
# Kept for reference and backward compatibility with bio/ module.

import numpy as np
import cmath

# Fundamental Constants (Scaled)
BOLTZMANN_K = 1.0 
PLANCK_H_BAR = 1.0 

from QIS import config

class EnergeticNode:
    """
    A continuous quantum-thermodynamic resonant unit.
    """
    def __init__(self, node_id, initial_state=0.0):
        self.node_id = node_id
        
        # --- QUANTUM STATE ---
        # psi = r * e^(i*theta)
        # We model the state as a complex amplitude on the Bloch sphere equator for simplicity
        # Mapped to [-1, 1] via projection
        self.phase = np.random.uniform(0, 2*np.pi)
        self.magnitude = 1.0 # Purity of state (1=Pure, <1=Mixed/Decohered)
        self.quantum_state = cmath.rect(self.magnitude, self.phase)
        
        # --- THERMODYNAMIC STATE ---
        self.internal_energy = 0.5 # Corresponds to Temperature/Plasticity
        self.entropy = 0.0
        
        # --- PREDICTIVE STATE ---
        self.prediction = 0.0
        self.error = 0.0
        self.proper_time = 0.0

    @property
    def observable_state(self):
        """
        The 'Classical' value projected from the quantum state.
        Real component of the wavefunction, scaled by coherence magnitude.
        """
        self.quantum_state = cmath.rect(self.magnitude, self.phase)
        return self.quantum_state.real

    @property
    def state(self):
        return self.observable_state

    @state.setter
    def state(self, value):
        # Force the state (Classical Clamp)
        # We align phase to produce this real value, approx.
        # acos(value) ?
        val = np.clip(value, -1.0, 1.0)
        self.phase = np.arccos(val)
        if np.random.rand() > 0.5: self.phase = -self.phase # Binary ambiguity
        self.magnitude = 1.0 # Clamping restores coherence (Preparation)
        self.quantum_state = cmath.rect(self.magnitude, self.phase)

    def calculate_decoherence_rate(self):
        """
        Quantum Darwinism: High Information (Energy) density leads to faster decoherence.
        """
        return config.DECOHERENCE_FACTOR * self.internal_energy

    def check_landauer_cost(self, delta_info):
        """
        Calculates energy cost continuously.
        Does not block updates, but consumes energy. 
        If energy is 0, the node 'freezes' (learning rate drops).
        """
        # Cost = T * Delta_S
        cost = self.internal_energy * abs(delta_info)
        return cost

    def update(self, signal_input, bottom_up_input=None):
        """
        Continuous evolution of the Wavefunction and Thermodynamics.
        """
        # 1. Quantum Unitary Evolution (Schrödinger)
        # Signal acts as a potential V, rotating phase
        # d(theta)/dt = V / h_bar
        phase_shift = signal_input * 0.1 # Coupling constant
        self.phase += phase_shift
        
        # 2. Decoherence (Non-Unitary Interaction)
        # Interaction with environment reduces off-diagonal terms (Magnitude decreases/stabilizes)
        # We model decoherence as a tendency to align with the 'Eigenstate' of the input (Measurement)
        # Or simply mixing: Magnitude decays if Temperature is high
        decay = self.calculate_decoherence_rate()
        self.magnitude = max(0.1, self.magnitude - decay * 0.01) # Slow decay
        
        # 3. Thermodynamic Feedback (Learning from Failure)
        # Calculate Prediction Error
        current_val = self.observable_state
        if bottom_up_input is not None:
             self.error = bottom_up_input - current_val
        else:
             self.error = signal_input - current_val # Self-prediction
             
        # Free Energy Principle: Error = Energy
        # This Energy flows into the node, heating it up (increasing plasticity)
        energy_influx = 0.5 * (self.error ** 2)
        
        # Dissipation (Cooling)
        cooling = config.THERMAL_COOLING * self.internal_energy
        
        self.internal_energy += energy_influx - cooling
        self.internal_energy = max(0.1, self.internal_energy) # Min temp > 0
        
        # 4. Plasticity / State Update
        learning_rate = config.PLASTICITY_SCALE * self.internal_energy
        
        # The 'Collapse' is just a strong drift towards the target state driven by this energy
        # If error is high, we drift fast.
        drift = learning_rate * self.error
        
        # Apply drift to phase (effectively changing state)
        # Small angle approximation for drift
        self.phase += drift
        self.quantum_state = cmath.rect(self.magnitude, self.phase)
        
        # Landauer Cost Calculation (for metrics)
        self.entropy += self.check_landauer_cost(drift)
        
        # Update Proper Time (Information Density Warp)
        # Faster time events if Energy is high
        dt_proper = 1.0 / (1.0 + self.internal_energy)
        self.proper_time += dt_proper
        
        return self.observable_state

    def schedule_next_update(self, current_sim_time):
        # Time Dilation: High Energy = Frequent Updates (Focus)
        rate = 1.0 + self.internal_energy
        dt = 1.0 / rate
        
        # Poisson process / Thermal Jitter
        jitter = np.random.exponential(0.1 * dt)
        
        return current_sim_time + dt + jitter
