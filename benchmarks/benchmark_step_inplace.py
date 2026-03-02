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

def benchmark_batch_inference():
    N = 1000  # Hidden nodes
    input_size = 784
    output_size = 10
    total_nodes = input_size + N + output_size
    batch_size = 128
    steps = 20

    print(f"Benchmarking VectorizedEnergeticEngine.settle with:")
    print(f"  Nodes: {total_nodes}")
    print(f"  Batch size: {batch_size}")
    print(f"  Steps: {steps}")

    # Initialize Engine
    engine = VectorizedEnergeticEngine(total_nodes)

    # Randomly initialize a dense topology for worst-case performance check
    engine.W = torch.randn(total_nodes, total_nodes, device=engine.device) * 0.01
    engine.W = 0.5 * (engine.W + engine.W.T)
    engine.W.fill_diagonal_(0.0)

    # Set batch size
    engine.set_batch_size(batch_size)

    # Create dummy data
    X_batch = torch.randn(batch_size, input_size, device=engine.device)
    input_ids = torch.arange(input_size, dtype=torch.long, device=engine.device)

    c_ids = input_ids
    c_vals = X_batch

    # Warmup
    print("Warming up...")
    engine.soft_reset()
    engine.settle(steps=5, clamp_ids=c_ids, clamp_values=c_vals)

    # Timing
    print("Running benchmark...")
    if engine.device.type == "cuda":
        torch.cuda.synchronize()

    start = time.time()

    engine.soft_reset()
    engine.settle(steps=steps, clamp_ids=c_ids, clamp_values=c_vals)

    if engine.device.type == "cuda":
        torch.cuda.synchronize()

    end = time.time()

    duration = end - start
    print(f"Total time for batch inference ({batch_size} samples): {duration:.4f}s")
    print(f"Time per sample: {duration / batch_size * 1000:.4f} ms")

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
    print("-" * 40)
    benchmark_batch_inference()
