import torch
import time
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from core.engine import PredictiveEnergeticEngine

# Create a mock engine that represents the unoptimized version
class UnoptimizedEngine(PredictiveEnergeticEngine):
    def step_inference(self, inputs: torch.Tensor, input_mask: torch.Tensor, dt: float = 0.1):
        self.state = torch.where(input_mask, inputs, self.state)
        activations = torch.tanh(self.state)
        predictions = self.W @ activations
        self.error = self.state - predictions
        self.fisher_metric.mul_(0.9).add_(self.error.abs(), alpha=0.1)
        feedback_error = self.W.t() @ self.error

        drho_x = 1.0 - activations.square()
        grad_x = self.error - feedback_error * drho_x
        grad_x = torch.where(input_mask, torch.zeros_like(grad_x), grad_x)

        self.state.sub_(grad_x, alpha=dt)
        current_heat = self.error.square().sum().item()
        self.total_energy_dissipated += current_heat * dt
        return current_heat

def benchmark():
    size = 2000
    steps = 1000
    print(f"Benchmarking step_inference with N={size} nodes over {steps} steps")

    # Run Optimized
    engine_opt = PredictiveEnergeticEngine(size, device='cpu')
    inputs = torch.randn(size)
    input_mask = torch.rand(size) > 0.8

    # Warmup
    for _ in range(100):
        engine_opt.step_inference(inputs, input_mask)

    start = time.perf_counter()
    for _ in range(steps):
        engine_opt.step_inference(inputs, input_mask)
    end = time.perf_counter()
    time_opt = end - start
    print(f"Optimized Time:   {time_opt:.5f}s")

    # Run Unoptimized
    engine_unopt = UnoptimizedEngine(size, device='cpu')
    engine_unopt.W = engine_opt.W.clone()

    for _ in range(100):
        engine_unopt.step_inference(inputs, input_mask)

    start = time.perf_counter()
    for _ in range(steps):
        engine_unopt.step_inference(inputs, input_mask)
    end = time.perf_counter()
    time_unopt = end - start
    print(f"Unoptimized Time: {time_unopt:.5f}s")

    speedup = (time_unopt - time_opt) / time_unopt * 100
    print(f"Speedup: {speedup:.2f}%")

if __name__ == '__main__':
    benchmark()
