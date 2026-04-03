import time
import torch
from core.engine import PredictiveEnergeticEngine

def run_bench():
    engine = PredictiveEnergeticEngine(size=1000, device='cpu')
    inputs = torch.randn(1000)
    input_mask = torch.zeros(1000, dtype=torch.bool)
    input_mask[:100] = True

    # Warmup
    for _ in range(10):
        engine.step_inference(inputs, input_mask, 0.1)

    start = time.time()
    for _ in range(1000):
        engine.step_inference(inputs, input_mask, 0.1)
    end = time.time()
    return end - start

if __name__ == "__main__":
    times = [run_bench() for _ in range(5)]
    print(f"Average time: {sum(times)/len(times):.5f}s")
