# Hyperparameters for the Energetic Topology Simulation
# =====================================================
# v2 — Vectorized Engine Parameters

# Node Physics
DECOHERENCE_FACTOR = 0.1      # Rate at which Energy -> Classicality
PLASTICITY_SCALE = 0.5        # Coupling strength (signal -> phase force)
THERMAL_COOLING = 0.05        # Rate of energy dissipation (Annealing)
LANDAUER_COST_SCALE = 1.0     # Energy cost of information change

# Hypergraph / Topology
CONNECTION_GROWTH = 0.02      # Rate of Hebbian weight growth (Resonance)
CONNECTION_DECAY = 0.005      # Rate of weight decay (Forgetting)
WORMHOLE_PROB = 0.02          # Base probability of tunneling (non-local edge)

# Simulation — Vectorized Engine
DT = 0.05                    # Global synchronous time-step
SETTLE_STEPS = 80            # Steps to reach equilibrium per phase
NUDGE_STRENGTH = 0.5         # Beta for weakly-clamped Eq. Prop. phase
DAMPING = 0.8                # Velocity damping coefficient (Verlet)
TIME_DILATION_FACTOR = 1.0   # Scale of proper time updates
EQUILIBRIUM_THRESHOLD = 0.1  # Threshold for agentic loop to stop settling

# Legacy alias (old spelling)
TIME_DIALATION_FACTOR = TIME_DILATION_FACTOR
