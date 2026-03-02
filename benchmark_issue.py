import time
import torch
import numpy as np
from core.engine import VectorizedEnergeticEngine

def benchmark_settle(engine, iterations=1000):
    start_time = time.time()
    for _ in range(iterations):
        engine.settle(
            steps=1,
            nudge_ids=np.array([0, 1]),
            nudge_targets=np.array([0.5, -0.5]),
            nudge_beta=0.1
        )
    end_time = time.time()
    return end_time - start_time

engine = VectorizedEnergeticEngine(100)
engine.init_layered_topology(np.arange(10), np.arange(10, 90), np.arange(90, 100))

# Warmup
benchmark_settle(engine, 100)

time_taken = benchmark_settle(engine, 1000)
print(f"Time taken for 1000 settle steps: {time_taken:.4f} seconds")
