import torch
import time
from core.engine import PredictiveEnergeticEngine

def run_benchmark():
    size = 5000
    engine = PredictiveEnergeticEngine(size)

    inputs = torch.randn(size)
    input_mask = torch.rand(size) > 0.9

    # warmup
    for _ in range(10):
        engine.step_inference(inputs, input_mask, dt=0.1)

    start_time = time.time()
    for _ in range(100):
        engine.step_inference(inputs, input_mask, dt=0.1)
    end_time = time.time()

    print(f"100 iterations took {end_time - start_time:.4f} seconds")

if __name__ == '__main__':
    run_benchmark()
