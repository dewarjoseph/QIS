import heapq
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from energetic_topology.bio.node import HarmonicOscillatorNode
from energetic_topology.core.hypergraph import AssociativeHypergraph

class BioPhysicsEngine:
    """
    Simulates the network as a system of coupled harmonic oscillators.
    Nodes are masses. Edges are bi-directional information channels:
    - Forward: State transmission (Prediction).
    - Backward: Error transmission (Feedback force).
    """
    def __init__(self, num_nodes=20):
        self.graph = nx.DiGraph() # Directed graph for hierarchy
        self.nodes = {} 
        self.event_queue = []
        self.current_time = 0.0
        
        # Initialize
        for i in range(num_nodes):
            self.add_node(i)

    def add_node(self, i):
        node = HarmonicOscillatorNode(i, initial_state=np.random.uniform(-1, 1))
        self.nodes[i] = node
        self.graph.add_node(i)
        # Schedule first update
        heapq.heappush(self.event_queue, (np.random.rand()*0.1, i))

    def add_edge(self, u, v, weight=1.0):
        # u predicts v (u -> v)
        self.graph.add_edge(u, v, weight=weight)
        
    def run(self, max_time=50.0):
        print("Starting Bio-Physics Simulation...")
        history = {'time': [], 'energy': []}
        
        while self.event_queue and self.current_time < max_time:
            # Pop
            t, node_id = heapq.heappop(self.event_queue)
            self.current_time = t
            
            node = self.nodes[node_id]
            
            # 1. Gather Inputs
            # Top-Down Prediction: Sum(w * u.state) for all u -> node
            pred_input = 0.0
            pre_decessors = list(self.graph.predecessors(node_id))
            for pre in pre_decessors:
                w = self.graph[pre][node_id].get('weight', 1.0)
                pred_input += w * self.nodes[pre].state
                
            # Bottom-Up Feedback: Sum(w * d.error) for all node -> d
            feedback_force = 0.0
            successors = list(self.graph.successors(node_id))
            for succ in successors:
                w = self.graph[node_id][succ].get('weight', 1.0)
                feedback_force += w * self.nodes[succ].error
            
            # 2. Update Node
            # For "Input Nodes" (Roots), we might clamp them
            if len(pre_decessors) == 0: 
                 # Root node (Sensory Input or Top-level Prior?)
                 # Usually Sensory is at the BOTTOM.
                 # Let's say Graph Direction is Top -> Bottom.
                 # Root = Abstract Concept. Leaf = Sensory.
                 # Wait, usually Sensory drives bottom-up.
                 # Let's assume Leaf Nodes (no successors) are Top Level?
                 # No, standard PC: Top (Concept) -> Bottom (Sense).
                 # So Roots (in-degree 0) are Top Level Concepts.
                 # Leaves (out-degree 0) are Sensory.
                 pass
            
            # Clamp Sensory Layer (Leaves)
            if len(successors) == 0: # Leaf
                 # Sensory Drive
                 pass
            
            node.update(pred_input, feedback_force, self.current_time)
            
            # 3. Schedule next
            next_t = node.schedule_next_update(self.current_time)
            heapq.heappush(self.event_queue, (next_t, node_id))
            
            # Log
            if np.random.rand() < 0.01:
                total_e = sum([n.get_energy() for n in self.nodes.values()])
                history['time'].append(self.current_time)
                history['energy'].append(total_e)
                
        return history

if __name__ == "__main__":
    sim = BioPhysicsEngine(num_nodes=10)
    # create chain 0->1->2->3...
    for i in range(9):
        sim.add_edge(i, i+1)
        
    hist = sim.run(20.0)
    
    plt.plot(hist['time'], hist['energy'])
    plt.title("Mass-Spring Energy Dissipation")
    plt.savefig("bio_physics.png")
