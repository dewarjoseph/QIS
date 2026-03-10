import timeit

def baseline(valid_committees):
    # This simulates the current implementation if valid_committees were arrays.
    # If they are already lists, this would crash (AttributeError: 'list' object has no attribute 'tolist').
    # We will simulate with objects that have tolist()
    try:
        return [c.tolist() for c in valid_committees]
    except AttributeError:
        # Fallback if they are lists just to make the benchmark run for comparison
        return [list(c) for c in valid_committees]

def optimized(valid_committees):
    # This safely and quickly handles lists, tensors, or arrays
    # In the real code, valid_committees is already a list of lists.
    # By checking isinstance(c, list), we avoid any method calls or conversions.
    return [c if isinstance(c, list) else c.tolist() if hasattr(c, 'tolist') else list(c) for c in valid_committees]

# Create dummy data: 1000 committees, each with 100 nodes
class MockArray:
    def __init__(self, data):
        self.data = data
    def tolist(self):
        return list(self.data)

mock_arrays = [MockArray(range(100)) for _ in range(1000)]
already_lists = [list(range(100)) for _ in range(1000)]

print("Benchmarking with MockArrays (needs conversion):")
time_baseline_arrays = timeit.timeit(lambda: baseline(mock_arrays), number=1000)
time_optimized_arrays = timeit.timeit(lambda: optimized(mock_arrays), number=1000)
print(f"  Baseline:  {time_baseline_arrays:.4f}s")
print(f"  Optimized: {time_optimized_arrays:.4f}s")

print("\nBenchmarking with Lists (already lists - the actual case in train_server):")
time_baseline_lists = timeit.timeit(lambda: baseline(already_lists), number=1000)
time_optimized_lists = timeit.timeit(lambda: optimized(already_lists), number=1000)
print(f"  Baseline:  {time_baseline_lists:.4f}s (simulated via list(c) because tolist() crashes)")
print(f"  Optimized: {time_optimized_lists:.4f}s")
