
import time
import numpy as np
from core.engine import VectorizedEnergeticEngine

def benchmark_init_topology(n_inputs, n_hidden, n_outputs, iterations=100):
    engine = VectorizedEnergeticEngine(n_inputs + n_hidden + n_outputs)
    input_ids = np.arange(n_inputs)
    hidden_ids = np.arange(n_inputs, n_inputs + n_hidden)
    output_ids = np.arange(n_inputs + n_hidden, n_inputs + n_hidden + n_outputs)

    start_time = time.time()
    for _ in range(iterations):
        engine.init_layered_topology(input_ids, hidden_ids, output_ids)
    end_time = time.time()

    avg_time = (end_time - start_time) / iterations
    print(f"Nodes: {engine.N} (I:{n_inputs}, H:{n_hidden}, O:{n_outputs}) | Avg time: {avg_time:.6f}s")
    return avg_time

if __name__ == "__main__":
    print("Baseline Benchmarking init_layered_topology...")
    benchmark_init_topology(10, 20, 5)
    benchmark_init_topology(100, 200, 50)
    benchmark_init_topology(500, 1000, 200)
