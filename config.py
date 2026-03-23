"""
config.py
Hyperparameters for the Predictive Energetic Topology
"""
import os

# Security
API_KEY = os.getenv("API_KEY", "dev-secret-key")

# Node Physics & Integration
DT_INFERENCE = 0.05          # Time step for state dynamics (differential equation integration)
INFERENCE_STEPS = 20         # Number of steps the network 'thinks' before weights adapt
ACTIVATION_NOISE = 0.001     # Ambient thermal noise (prevents local minima)

# Thermodynamic Plasticity (Symbiogenesis)
PLASTICITY_SCALE = 0.01 # Base learning rate for weight updates
THERMAL_DECAY = 0.0005       # Rate at which unused weights dissolve (Decoherence)
CRITICAL_HEAT_THRESHOLD = 5.0 # Energy level at which the system spawns new nodes (for agent.py)

# Agentic/System Parameters
DEVICE = 'cpu'               # Switch to 'cuda' if running on GPU
TOPOLOGY_SIZE = 1024         # Base number of nodes in the simulation

# Legacy parameters mapping for dashboard compatibility
DECOHERENCE_FACTOR = 0.1
THERMAL_COOLING = 0.05
CONNECTION_GROWTH = 0.02
CONNECTION_DECAY = 0.005
DT = DT_INFERENCE
