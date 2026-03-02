import time
import torch
import numpy as np
from core.engine import VectorizedEnergeticEngine

def benchmark_step(n_nodes, batch_size=32, iterations=100):
    engine = VectorizedEnergeticEngine(n_nodes, batch_size=batch_size)
    engine.init_layered_topology(
        np.arange(10), np.arange(10, n_nodes-10), np.arange(n_nodes-10, n_nodes)
    )

    # Warmup
    engine.step()

    start_time = time.time()
    for _ in range(iterations):
        engine.step()
    end_time = time.time()

    avg_time = (end_time - start_time) / iterations
    print(f"Nodes: {n_nodes} | Batch Size: {batch_size} | step() Avg time: {avg_time:.6f}s")

if __name__ == "__main__":
    print("Benchmarking VectorizedEnergeticEngine step()...")
    benchmark_step(100)
    benchmark_step(500)
    benchmark_step(1000)
