import heapq
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from energetic_topology.bio.finite_node import FiniteHarmonicNode

class FinitePhysicsEngine:
    """
    Simulates the network as a system of Finite Field Oscillators.
    """
    def __init__(self, num_nodes=20, p=31):
        self.graph = nx.DiGraph() 
        self.nodes = {} 
        self.event_queue = []
        self.current_time = 0.0
        self.p = p
        
        # Initialize
        for i in range(num_nodes):
            self.add_node(i)

    def add_node(self, i, initial_state=None):
        node = FiniteHarmonicNode(i, p=self.p, initial_state=initial_state)
        self.nodes[i] = node
        self.graph.add_node(i)
        heapq.heappush(self.event_queue, (np.random.rand()*0.1, i))

    def add_edge(self, u, v, weight=1.0):
        self.graph.add_edge(u, v, weight=weight)
        
    def run(self, max_time=50.0):
        print(f"Starting Finite Field (F_{self.p}) Simulation...")
        history = {'time': [], 'energy': [], 'states': []}
        
        while self.event_queue and self.current_time < max_time:
            t, node_id = heapq.heappop(self.event_queue)
            self.current_time = t
            node = self.nodes[node_id]
            
            # 1. Gather Inputs
            pred_input = 0.0
            for pre in self.graph.predecessors(node_id):
                w = self.graph[pre][node_id].get('weight', 1.0)
                pred_input += w * self.nodes[pre].state
                
            feedback_force = 0.0
            for succ in self.graph.successors(node_id):
                w = self.graph[node_id][succ].get('weight', 1.0)
                feedback_force += w * self.nodes[succ].error
            
            # 2. Update
            node.update(pred_input, feedback_force, self.current_time)
            
            # 3. Schedule next
            next_t = node.schedule_next_update(self.current_time)
            heapq.heappush(self.event_queue, (next_t, node_id))
            
            # Log
            if np.random.rand() < 0.02:
                total_e = sum([n.get_energy() for n in self.nodes.values()])
                history['time'].append(self.current_time)
                history['energy'].append(total_e)
                # Snapshot of all states for heatmap
                snapshot = [self.nodes[i].state for i in range(len(self.nodes))]
                history['states'].append(snapshot)
                
        return history

if __name__ == "__main__":
    # Finite Diffusion Experiment (Interpolation on Ring)
    p = 31
    sim = FinitePhysicsEngine(num_nodes=20, p=p)
    # Chain
    for i in range(19):
        sim.add_edge(i, i+1)
        sim.add_edge(i+1, i) # Bidirectional coupling for diffusion
        
    # Clamp ends
    # We can't strictly clamp in this engine yet without modifying update logic 
    # or just resetting state constantly.
    # Let's just set initial states: Start=0, End=15.
    sim.nodes[0].state = 0
    sim.nodes[19].state = 15
    # Others random
    
    hist = sim.run(50.0)
    
    # Plot Energy
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(hist['time'], hist['energy'])
    plt.title(f"Finite Energy (MOD {p})")
    
    # Plot States Heatmap
    plt.subplot(1, 2, 2)
    states_arr = np.array(hist['states'])
    if len(states_arr) > 0:
        plt.imshow(states_arr.T, aspect='auto', cmap='tab20', interpolation='nearest')
        plt.title("Discrete State Evolution")
        plt.colorbar(label=f"State F_{p}")
    
    plt.savefig("finite_quantum.png")
