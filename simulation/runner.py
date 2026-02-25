# DEPRECATED: This module is superseded by core/engine.py (vectorized).
# The discrete-event simulation with heapq has been replaced by synchronous
# batched time-stepping with Velocity-Verlet integration.
# Kept for reference and backward compatibility.

import heapq
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from QIS.core.node import EnergeticNode
from QIS.core.hypergraph import AssociativeHypergraph
from QIS.core.field import BackgroundField

class DiscreteEventSim:
    """
    Continuous Energetic Simulation.
    Driven by proper time and continuous differential updates.
    """
    def __init__(self, num_nodes=50, max_time=100.0):
        self.max_time = max_time
        self.current_time = 0.0
        self.event_queue = [] # Min-heap: (time, event_type, payload)
        
        self.graph = AssociativeHypergraph()
        self.field = BackgroundField()
        
        # Initialize nodes
        for i in range(num_nodes):
            node = EnergeticNode(i)
            self.graph.add_node_obj(node)
            heapq.heappush(self.event_queue, (np.random.rand()*0.1, 'update_node', i))
            
        # Initial Connectivity - Small World
        for i in range(num_nodes):
            for j in range(i+1, num_nodes):
                if np.random.rand() < 0.1:
                    self.graph.add_edge(i, j, weight=np.random.uniform(0.1, 0.5))
                    
        self.history = {'time': [], 'energy': [], 'entropy': [], 'edges': []}
        
    def schedule_event(self, time, event_type, payload):
        heapq.heappush(self.event_queue, (time, event_type, payload))
        
    def run(self):
        # Schedule Topology Evolution (Continuous)
        self.schedule_event(0.5, 'evolve_topology', None)
        
        while self.event_queue and self.current_time < self.max_time:
            evt_time, evt_type, payload = heapq.heappop(self.event_queue)
            self.current_time = evt_time
            
            if evt_type == 'update_node':
                self.handle_node_update(payload)
            elif evt_type == 'evolve_topology':
                self.handle_topology_evolution()
                self.schedule_event(self.current_time + 0.5, 'evolve_topology', None)
            elif evt_type == 'input_pulse':
                pass # Handled by clamps usually
                
            if np.random.rand() < 0.01:
                self.log_metrics()
        
    def handle_node_update(self, node_id):
        node = self.graph.nodes_map[node_id]
        
        # Integrate Input Signal (Phase Shift)
        signal = 0.0
        neighbors = list(self.graph.neighbors(node_id))
        if neighbors:
            for n_id in neighbors:
                w = self.graph[n_id][node_id].get('weight', 0.0)
                neighbor = self.graph.nodes_map[n_id]
                # Coupling: Strength * sin(neighbor_phase - my_phase) -> Kuramoto Model-like
                # But here we pass the raw state (observable)
                signal += w * neighbor.observable_state
        
        # Field Influence
        signal += self.field.exert_influence([node])
        
        # Clamps
        bottom_up = None
        if hasattr(self, 'input_clamps') and node_id in self.input_clamps:
             bottom_up = self.input_clamps[node_id]
             
        # Update Node State (Continuous)
        node.update(signal, bottom_up_input=bottom_up)
        
        # Schedule Next Update
        next_t = node.schedule_next_update(self.current_time)
        self.schedule_event(next_t, 'update_node', node_id)

    def handle_topology_evolution(self):
        # Evolve weights continuously over dt=0.5
        self.graph.evolve_topology(dt=0.5)

    def log_metrics(self):
        total_e = sum([n.internal_energy for n in self.graph.nodes_map.values()])
        total_s = sum([n.entropy for n in self.graph.nodes_map.values()])
        
        self.history['time'].append(self.current_time)
        self.history['energy'].append(total_e)
        self.history['entropy'].append(total_s)
        self.history['edges'].append(self.graph.number_of_edges())

