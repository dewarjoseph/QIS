import time
import numpy as np
from core.engine import VectorizedEnergeticEngine
from core.agent import ActiveInferenceEnvironment

def benchmark_check_symbiogenesis(n_nodes, iterations=100):
    import torch
    engine = VectorizedEnergeticEngine(n_nodes)

    # Randomly populate W to trigger conditions (as torch.Tensor to match core codebase)
    engine.W = torch.tensor(np.random.uniform(-1.0, 1.0, size=(n_nodes, n_nodes)), dtype=torch.float32)
    engine.internal_energy = torch.tensor(np.random.uniform(0.0, 0.02, size=n_nodes), dtype=torch.float32)

    env = ActiveInferenceEnvironment(engine)

    start_time = time.time()
    for _ in range(iterations):
        env.check_symbiogenesis()
    end_time = time.time()

    avg_time = (end_time - start_time) / iterations
    print(f"Nodes: {n_nodes} | check_symbiogenesis Avg time: {avg_time:.6f}s")
    return avg_time

if __name__ == "__main__":
    print("Baseline Benchmarking check_symbiogenesis...")
    benchmark_check_symbiogenesis(100)
    benchmark_check_symbiogenesis(500)
    benchmark_check_symbiogenesis(1000)
