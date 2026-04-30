"""
config.py
Hyperparameters for the Predictive Energetic Topology
"""

# Node Physics & Integration
DT_INFERENCE = 0.05          # Time step for state dynamics (differential equation integration)
INFERENCE_STEPS = 20         # Number of steps the network 'thinks' before weights adapt
ACTIVATION_NOISE = 0.001     # Ambient thermal noise (prevents local minima)

# Quantum Glass Phase Parameters (from NEE / Two-Level System theory)
W_DISORDER = 42.0
PINK_NOISE_ALPHA = 0.7
PINK_NOISE_SCALE = 0.15

# Thermodynamic Plasticity (Symbiogenesis)
PLASTICITY_SCALE = 0.05
THERMAL_DECAY = 0.0005       # Rate at which unused weights dissolve (Decoherence)
CRITICAL_HEAT_THRESHOLD = 5.0 # Energy level at which the system spawns new nodes (for agent.py)

# Agentic/System Parameters
DEVICE = 'cpu'               # Switch to 'cuda' if running on GPU
TOPOLOGY_SIZE = 1024         # Base number of nodes in the simulation

# Legacy parameters mapping for dashboard compatibility
DECOHERENCE_FACTOR = 0.000146
THERMAL_COOLING = 0.001
CONNECTION_GROWTH = 0.02
CONNECTION_DECAY = 0.005
DT = DT_INFERENCE
WORMHOLE_PROB = 0.02

# Equilibrium Propagation Parameters (used by VectorizedEnergeticEngine / dl/trainer.py)
SETTLE_STEPS = 80            # Steps to reach equilibrium per phase
NUDGE_STRENGTH = 0.5         # Beta for weakly-clamped Eq. Prop. phase
DAMPING = 0.8                # Velocity damping coefficient (Verlet)
