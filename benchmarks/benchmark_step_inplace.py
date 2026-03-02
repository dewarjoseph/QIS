import time
import tracemalloc
import torch
import numpy as np

# Mock config to avoid loading full config and its dependencies if not needed,
# but it's simpler to just import config
import config

from core.engine import VectorizedEnergeticEngine

def run_benchmark(n_nodes, iterations=100):
    print(f"\n--- Benchmarking VectorizedEnergeticEngine with {n_nodes} nodes ---")

    # Initialize engine
    engine = VectorizedEnergeticEngine(n_nodes)

    # Setup mock data for step
    # 10% of nodes clamped, 10% nudged
    n_clamped = max(1, n_nodes // 10)
    n_nudged = max(1, n_nodes // 10)

    clamp_ids = torch.arange(n_clamped, device=engine.device)
    clamp_values = torch.randn(n_clamped, device=engine.device)

    nudge_ids = torch.arange(n_clamped, n_clamped + n_nudged, device=engine.device)
    nudge_targets = torch.randn(n_nudged, device=engine.device)

    # Populate weight matrix to ensure metabolic tax has work to do
    engine.W = torch.randn((n_nodes, n_nodes), device=engine.device)

    # Warmup
    for _ in range(10):
        engine.step(
            clamp_ids=clamp_ids,
            nudge_ids=nudge_ids,
            nudge_targets=nudge_targets,
            nudge_beta=0.5
        )

    # Synchronize CUDA if available
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    tracemalloc.start()
    start_time = time.perf_counter()

    for _ in range(iterations):
        engine.step(
            clamp_ids=clamp_ids,
            nudge_ids=nudge_ids,
            nudge_targets=nudge_targets,
            nudge_beta=0.5
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end_time = time.perf_counter()

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_time = end_time - start_time
    time_per_step = total_time / iterations

    print(f"Total time for {iterations} iterations: {total_time:.4f} seconds")
    print(f"Time per step: {time_per_step*1000:.4f} ms")
    print(f"Memory allocations: Peak = {peak / 1024:.2f} KB")

if __name__ == "__main__":
    node_sizes = [100, 500, 1000]
    for size in node_sizes:
        run_benchmark(size, iterations=100)
