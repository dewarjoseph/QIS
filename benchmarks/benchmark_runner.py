import sys
import os

# Ensure the parent directory is in the Python path so 'QIS' can be resolved
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import timeit
import tracemalloc
from QIS.simulation.runner import DiscreteEventSim

def benchmark_log_metrics():
    print("Setting up simulation with 100,000 nodes...")

    # Disable initial events/scheduling during setup to isolate memory usage of log_metrics
    # Create the sim object
    sim = DiscreteEventSim(num_nodes=0) # initialize with 0, then manually add

    # We just need to populate the nodes map
    from QIS.core.node import EnergeticNode
    for i in range(100000):
        node = EnergeticNode(i)
        sim.graph.add_node_obj(node)

    print("Setup complete. Running benchmark...")

    # Measure execution time
    time_taken = timeit.timeit(stmt='sim.log_metrics()', globals={'sim': sim}, number=10)
    print(f"Time taken (10 iterations): {time_taken:.4f} seconds")

    # Measure memory usage specifically for the log_metrics call
    tracemalloc.start()

    # Clear history to avoid measuring the history list growth itself
    sim.history = {'time': [], 'energy': [], 'entropy': [], 'edges': []}

    sim.log_metrics()

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Memory allocation for 1 call: Current: {current / 10**6:.4f} MB, Peak: {peak / 10**6:.4f} MB")

if __name__ == "__main__":
    benchmark_log_metrics()
