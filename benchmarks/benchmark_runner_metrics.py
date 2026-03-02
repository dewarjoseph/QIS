import timeit
import tracemalloc
import gc
from unittest.mock import MagicMock

# Create a mock environment to avoid needing to initialize the entire simulation
# and all its heavy dependencies just to test the sum() functionality.

class MockNode:
    def __init__(self, internal_energy, entropy):
        self.internal_energy = internal_energy
        self.entropy = entropy

class MockGraph:
    def __init__(self, num_nodes):
        self.nodes_map = {i: MockNode(float(i), float(i)*0.5) for i in range(num_nodes)}

class MockSim:
    def __init__(self, num_nodes):
        self.graph = MockGraph(num_nodes)
        self.history = {'time': [], 'energy': [], 'entropy': [], 'edges': []}
        self.current_time = 0.0

    def log_metrics_baseline(self):
        # The unoptimized version from simulation/runner.py
        total_e = sum([n.internal_energy for n in self.graph.nodes_map.values()])
        total_s = sum([n.entropy for n in self.graph.nodes_map.values()])

        self.history['time'].append(self.current_time)
        self.history['energy'].append(total_e)
        self.history['entropy'].append(total_s)
        self.history['edges'].append(0)

    def log_metrics_optimized(self):
        # The optimized version
        total_e = sum(n.internal_energy for n in self.graph.nodes_map.values())
        total_s = sum(n.entropy for n in self.graph.nodes_map.values())

        self.history['time'].append(self.current_time)
        self.history['energy'].append(total_e)
        self.history['entropy'].append(total_s)
        self.history['edges'].append(0)

def run_benchmark(func_name, sim, iterations=100):
    gc.collect()
    tracemalloc.start()

    start_time = timeit.default_timer()
    for _ in range(iterations):
        getattr(sim, func_name)()
    end_time = timeit.default_timer()

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # reset history to avoid memory growth from history appends
    sim.history = {'time': [], 'energy': [], 'entropy': [], 'edges': []}

    return {
        'time': (end_time - start_time) / iterations,
        'peak_memory': peak
    }

def main():
    print("Initializing benchmark with 100,000 nodes...")
    num_nodes = 100000
    sim = MockSim(num_nodes)

    print("Running baseline benchmark...")
    baseline_metrics = run_benchmark('log_metrics_baseline', sim)

    print("Running optimized benchmark...")
    optimized_metrics = run_benchmark('log_metrics_optimized', sim)

    print("\n--- Benchmark Results (per execution average) ---")
    print(f"Nodes: {num_nodes}")
    print("\nBaseline (List Comprehension):")
    print(f"Time: {baseline_metrics['time'] * 1000:.4f} ms")
    print(f"Peak Memory: {baseline_metrics['peak_memory'] / 1024 / 1024:.4f} MB")

    print("\nOptimized (Generator Expression):")
    print(f"Time: {optimized_metrics['time'] * 1000:.4f} ms")
    print(f"Peak Memory: {optimized_metrics['peak_memory'] / 1024 / 1024:.4f} MB")

    time_diff = baseline_metrics['time'] - optimized_metrics['time']
    time_pct = (time_diff / baseline_metrics['time']) * 100

    mem_diff = baseline_metrics['peak_memory'] - optimized_metrics['peak_memory']
    mem_pct = (mem_diff / baseline_metrics['peak_memory']) * 100

    print("\nImprovements:")
    print(f"Time: {'Faster' if time_diff > 0 else 'Slower'} by {abs(time_pct):.2f}% ({abs(time_diff) * 1000:.4f} ms)")
    print(f"Memory: {'Less' if mem_diff > 0 else 'More'} by {abs(mem_pct):.2f}% ({abs(mem_diff) / 1024 / 1024:.4f} MB)")

if __name__ == "__main__":
    main()
