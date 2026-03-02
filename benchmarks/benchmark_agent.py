import time
import torch
import numpy as np
from core.agent import _find_committees

def benchmark_find_committees(n_nodes, iterations=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create random data on device
    W = torch.rand((n_nodes, n_nodes), device=device) * 2 - 1.0 # values between -1 and 1
    internal_energy = torch.rand(n_nodes, device=device) * 0.1 # mostly cold nodes

    # warmup
    _find_committees(W, internal_energy)

    start_time = time.time()
    for _ in range(iterations):
        _find_committees(W, internal_energy)
    end_time = time.time()

    avg_time = (end_time - start_time) / iterations
    print(f"Nodes: {n_nodes} | _find_committees Avg time: {avg_time:.6f}s")
    return avg_time

if __name__ == "__main__":
    print("Baseline Benchmarking _find_committees...")
    benchmark_find_committees(100)
    benchmark_find_committees(500)
    benchmark_find_committees(1000)
