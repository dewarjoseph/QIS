import time
import torch
import numpy as np

# Mock config to avoid import issues
class Config:
    DT = 0.1
    DECOHERENCE_FACTOR = 0.01
    THERMAL_COOLING = 0.05

import sys
import types
mock_config = types.ModuleType("config")
for key, value in Config.__dict__.items():
    if not key.startswith("__"):
        setattr(mock_config, key, value)
sys.modules["config"] = mock_config

from core.engine import VectorizedEnergeticEngine

def run_benchmark():
    N_NODES = [100, 500, 1000]
    ITERATIONS = 80
    NUM_RUNS = 100

    print(f"Benchmarking nudge_force allocation inside step function:")
    print("-" * 50)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    for n in N_NODES:
        engine = VectorizedEnergeticEngine(n)

        # Setup dummy clamp/nudge ids
        num_nudge = max(1, n // 10)
        nudge_ids = torch.arange(num_nudge, device=engine.device)
        nudge_targets = torch.rand(num_nudge, device=engine.device) * 2 - 1
        nudge_beta = 0.5

        # Warmup
        for _ in range(10):
            engine.settle(
                steps=10,
                nudge_ids=nudge_ids,
                nudge_targets=nudge_targets,
                nudge_beta=nudge_beta
            )

        # Benchmark
        torch.cuda.synchronize() if engine.device.type == 'cuda' else None
        start_time = time.perf_counter()

        for _ in range(NUM_RUNS):
            engine.settle(
                steps=ITERATIONS,
                nudge_ids=nudge_ids,
                nudge_targets=nudge_targets,
                nudge_beta=nudge_beta
            )

        torch.cuda.synchronize() if engine.device.type == 'cuda' else None
        end_time = time.perf_counter()

        avg_time_per_settle_ms = ((end_time - start_time) / NUM_RUNS) * 1000
        avg_time_per_step_us = (avg_time_per_settle_ms / ITERATIONS) * 1000

        print(f"Nodes: {n:4d} | "
              f"Avg Time per Settle (80 steps): {avg_time_per_settle_ms:.3f} ms | "
              f"Avg Time per Step: {avg_time_per_step_us:.3f} us")

if __name__ == "__main__":
    run_benchmark()
