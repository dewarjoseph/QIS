import time
import torch
import numpy as np
from core.engine import VectorizedEnergeticEngine

def benchmark_step_inplace():
    """
    Benchmarks the performance of `settle` method to demonstrate the speedup
    gained from hoisting tensor allocations and using in-place operations.
    """
    N = 500
    engine = VectorizedEnergeticEngine(N)

    # Setup a basic topology
    input_ids = np.arange(50)
    hidden_ids = np.arange(50, 450)
    output_ids = np.arange(450, 500)
    engine.init_layered_topology(input_ids, hidden_ids, output_ids)

    # Warmup
    engine.settle(
        steps=10,
        clamp_ids=input_ids,
        clamp_values=np.random.rand(50),
        nudge_ids=output_ids,
        nudge_targets=np.random.rand(50),
        nudge_beta=0.1
    )

    # Benchmark
    iterations = 50
    start_time = time.time()

    for _ in range(iterations):
        engine.settle(
            steps=80, # Represents the 80-step Freeze cycle
            clamp_ids=input_ids,
            clamp_values=np.random.rand(50),
            nudge_ids=output_ids,
            nudge_targets=np.random.rand(50),
            nudge_beta=0.1
        )

    end_time = time.time()
    total_time = end_time - start_time

    print(f"Time for {iterations} settle cycles (80 steps each) with N={N}: {total_time:.4f} seconds")
    return total_time

if __name__ == "__main__":
    benchmark_step_inplace()
