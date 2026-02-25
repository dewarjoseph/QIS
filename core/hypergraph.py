# DEPRECATED: This module is superseded by core/engine.py (vectorized).
# The dense weight matrix in VectorizedEnergeticEngine replaces networkx.
# Kept for reference and backward compatibility with bio/ module.

import networkx as nx
import numpy as np
import cmath
from QIS import config

class AssociativeHypergraph(nx.Graph):
    """
    Continuous Energetic Topology.
    Edges are not binary. Connectivity is a field.
    """
    def __init__(self):
        super().__init__()
        self.nodes_map = {} 

    def add_node_obj(self, node):
        self.add_node(node.node_id)
        self.nodes_map[node.node_id] = node

    def evolve_topology(self, dt=1.0):
        """
        Continuous update of edge weights.
        dW/dt = Resonance - Decay.
        """
        nodes = list(self.nodes())
        
        # O(N^2) update for all potential connections (Dense Field)
        # For efficiency, we update existing edges + random sample of non-edges?
        # Or just update all for small N.
        
        # Let's start with existing edges + Wormhole candidates
        # 1. Decay all existing edges
        edges_to_remove = []
        for u, v in self.edges():
            w = self[u][v].get('weight', 0.0)
            
            # Resonance Calculation
            node_u = self.nodes_map[u]
            node_v = self.nodes_map[v]
            
            # Phase Alignment (Synchronization)
            # 1.0 = Aligned, -1.0 = Anti-aligned
            phase_diff = node_u.phase - node_v.phase
            alignment = np.cos(phase_diff)
            
            # Growth term (Hebbian)
            growth = config.CONNECTION_GROWTH * max(0, alignment) * (node_u.internal_energy + node_v.internal_energy)
            
            # Decay term (Entropic Dissipation)
            decay = config.CONNECTION_DECAY * w # Proportional decay
            
            new_w = w + (growth - decay) * dt
            
            if new_w < 0.01:
                edges_to_remove.append((u, v))
            else:
                self[u][v]['weight'] = min(new_w, 2.0) # Saturation
                
        for u, v in edges_to_remove:
            self.remove_edge(u, v)
            
        # 2. Form new Wormholes (Continuous Tunneling)
        # Randomly sample pairs to check for Spontaneous Resonance
        # Monte Carlo sampling of the 'Potential'
        sample_size = min(len(nodes), 20)
        potential_pairs = np.random.choice(nodes, size=(sample_size, 2))
        
        for p in potential_pairs:
            u, v = p[0], p[1]
            if u == v or self.has_edge(u, v): continue
            
            node_u = self.nodes_map[u]
            node_v = self.nodes_map[v]
            
            # Check tunneling probability
            # Tunneling ~ exp(-Barrier)
            # Barrier ~ Distance / Energy
            phase_diff = abs(node_u.phase - node_v.phase)
            barrier = phase_diff # Simplified
            energy = node_u.internal_energy + node_v.internal_energy
            
            prob = np.exp(-barrier / (energy + 1e-6))
            
            if np.random.rand() < prob * config.WORMHOLE_PROB: # Small base rate
                # Tunneling Event!
                self.add_edge(u, v, weight=0.1, type='wormhole')

