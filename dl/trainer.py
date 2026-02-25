import numpy as np
import heapq
from sklearn.base import BaseEstimator, ClassifierMixin
from QIS.simulation.runner import DiscreteEventSim
from QIS.core.node import EnergeticNode

class EnergeticClassifier(BaseEstimator, ClassifierMixin):
    """
    A Scikit-Learn compatible classifier based on the Energetic Topology.
    Uses Contrastive Hebbian Learning (Equilibrium Propagation).
    """
    def __init__(self, num_hidden=8, max_time=20.0, learning_rate=0.05, 
                 temperature=0.01, gravity=0.5, epochs=50):
        self.num_hidden = num_hidden
        self.max_time = max_time
        self.learning_rate = learning_rate
        self.temperature = temperature
        self.gravity = gravity
        self.epochs = epochs
        
        self.sim = None
        self.input_nodes = []
        self.hidden_nodes = []
        self.output_nodes = []
        
        # Metrics
        self.total_energy_dissipated_ = 0.0
        
    def _initialize_sim(self, n_inputs, n_outputs):
        total_nodes = n_inputs + self.num_hidden + n_outputs
        self.sim = DiscreteEventSim(num_nodes=total_nodes, max_time=self.max_time)
        
        # Configure Nodes
        for node in self.sim.graph.nodes_map.values():
            node.temperature = self.temperature
            # Gravity isn't directly a node property in my current implementation, 
            # but relies on global constants. A real implementation would inject this.
            # We can tweak precision to simulate gravity/attention.
            node.precision = 5.0 * self.gravity
            
        # Topology
        self.input_nodes = list(range(n_inputs))
        self.hidden_nodes = list(range(n_inputs, n_inputs + self.num_hidden))
        self.output_nodes = list(range(n_inputs + self.num_hidden, total_nodes))
        
        # Fully Connect: Input->Hidden, Hidden->Output
        # (Sparse connections could be better for "Energy Efficiency")
        for i in self.input_nodes:
            for h in self.hidden_nodes:
                self.sim.graph.add_edge(i, h, weight=np.random.uniform(-0.1, 0.1))
                
        for h in self.hidden_nodes:
            for o in self.output_nodes:
                self.sim.graph.add_edge(h, o, weight=np.random.uniform(-0.1, 0.1))

    def fit(self, X, y):
        n_inputs = X.shape[1]
        classes = np.unique(y)
        n_outputs = len(classes) if len(classes) > 2 else 1
        
        self._initialize_sim(n_inputs, n_outputs)
        self.total_energy_dissipated_ = 0.0
        
        print(f"Training EnergeticClassifier (T={self.temperature}, G={self.gravity})")
        
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            
            # Stochastic Gradient Descent (One sample at a time for simplicity)
            # Or mini-batch. Let's do SGD.
            indices = np.random.permutation(len(X))
            for i in indices:
                x_sample = X[i]
                y_target = y[i]
                
                # --- PHASE 1: FREE PHASE (Prediction) ---
                self._reset_sim()
                self.sim.input_clamps = {idx: x_sample[k] for k, idx in enumerate(self.input_nodes)}
                self.sim.run() # Run to equilibrium
                
                s_free = {n: self.sim.graph.nodes_map[n].state for n in self.sim.graph.nodes()}
                
                # --- PHASE 2: NUDGED PHASE (Teaching) ---
                self._reset_sim()
                # Clamp Input AND Output
                # Flatten target to list
                target_vals = self._encode_target(y_target, n_outputs)
                
                clamps = {idx: x_sample[k] for k, idx in enumerate(self.input_nodes)}
                for k, idx in enumerate(self.output_nodes):
                    clamps[idx] = target_vals[k]
                    
                self.sim.input_clamps = clamps
                self.sim.run()
                
                s_clamped = {n: self.sim.graph.nodes_map[n].state for n in self.sim.graph.nodes()}
                
                # --- UPDATE WEIGHTS (Contrastive Hebbian) ---
                self._update_weights(s_free, s_clamped)
                
                self.total_energy_dissipated_ += sum(n.entropy for n in self.sim.graph.nodes_map.values())

    def predict(self, X):
        predictions = []
        for x_sample in X:
            self._reset_sim()
            self.sim.input_clamps = {idx: x_sample[k] for k, idx in enumerate(self.input_nodes)}
            # Remove output clamps!
            # self.sim.input_clamps only has inputs now.
            
            # Hack: DiscreteEventSim.run() prints stuff. We should silence it for prediction loop.
            # Or just redirect stdout.
            self.sim.run()
            
            # Read output nodes
            out_vals = [self.sim.graph.nodes_map[n].state for n in self.output_nodes]
            if len(out_vals) == 1:
                predictions.append(1 if out_vals[0] > 0 else 0)
            else:
                predictions.append(np.argmax(out_vals))
                
        return np.array(predictions)

    def _reset_sim(self):
        self.sim.current_time = 0.0
        self.sim.event_queue = []
        for n in self.sim.graph.nodes_map.values():
            n.state = 0.0 # Reset activation
            n.schedule_next_update(0.0)
            heapq.heappush(self.sim.event_queue, (np.random.rand()*0.1, 'update_node', n.node_id))

    def _encode_target(self, y, n_outputs):
        if n_outputs == 1:
            return [1.0 if y==1 else -1.0]
        else:
            # One-hot like
            vec = [-1.0] * n_outputs
            vec[y] = 1.0
            return vec

    def _update_weights(self, s_free, s_clamped):
        # Hebbian Rule: dW = eta * (u_clamped * v_clamped - u_free * v_free)
        for u, v, data in self.sim.graph.edges(data=True):
            if data.get('type') == 'wormhole': continue # Don't train wormholes? Or do we?
            
            # Standard edges
            term_clamped = s_clamped[u] * s_clamped[v]
            term_free = s_free[u] * s_free[v]
            
            dw = self.learning_rate * (term_clamped - term_free)
            self.sim.graph[u][v]['weight'] += dw

