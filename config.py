import torch

# System Architecture & Topology
TOPOLOGY_SIZE = 1024
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Quantum Glass & Thermodynamic Parameters
W_DISORDER = 15.5
PINK_NOISE_ALPHA = 0.92
PINK_NOISE_SCALE = 0.2
DECOHERENCE_FACTOR = 0.04
PLASTICITY_SCALE = 0.035
THERMAL_COOLING = 0.998

# Clustering & Symbiogenesis Thresholds
COLD_THRESHOLD = 0.5
EDGE_THRESHOLD = 0.4
BATCH_SIZE = 1
