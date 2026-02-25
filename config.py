# Hyperparameters for the Energetic Topology Simulation

# Node Physics
DECOHERENCE_FACTOR = 0.1      # Rate at which Energy -> Classicality
PLASTICITY_SCALE = 0.1        # How much Energy -> Learning Rate
THERMAL_COOLING = 0.05        # Rate of energy dissipation (Annealing)
LANDAUER_COST_SCALE = 1.0     # Energy cost of information change

# Hypergraph / Topology
CONNECTION_GROWTH = 0.05      # Rate of Hebbian weight growth (Resonance)
CONNECTION_DECAY = 0.01       # Rate of weight decay (Forgetting)
WORMHOLE_PROB = 0.1           # Base probability of tunneling (non-local edge)

# Simulation
TIME_DIALATION_FACTOR = 1.0   # Scale of proper time updates
