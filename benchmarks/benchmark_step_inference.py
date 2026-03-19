import torch
import time
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from core.engine import PredictiveEnergeticEngine

class OptimizedEngine(PredictiveEnergeticEngine):
    def step_inference(self, inputs: torch.Tensor, input_mask: torch.Tensor, dt: float = 0.1):
        self.state = torch.where(input_mask, inputs, self.state)

        activations = torch.tanh(self.state)

        # Let's just do self.error = self.state - predictions but use addmv correctly
        torch.addmv(self.state, self.W, activations, beta=1.0, alpha=-1.0, out=self.error)

        self.fisher_metric.mul_(0.9).add_(self.error.abs(), alpha=0.1)

        feedback_error = torch.mv(self.W.t(), self.error)

        feedback_error.mul_(activations.square_().neg_().add_(1.0)).neg_().add_(self.error)

        feedback_error.masked_fill_(input_mask, 0.0)

        self.state.sub_(feedback_error, alpha=dt)
        current_heat = torch.dot(self.error, self.error).item()
        self.total_energy_dissipated += current_heat * dt

        return current_heat

class UnoptimizedEngine(PredictiveEnergeticEngine):
    def step_inference(self, inputs: torch.Tensor, input_mask: torch.Tensor, dt: float = 0.1):
        self.state = torch.where(input_mask, inputs, self.state)
        activations = torch.tanh(self.state)
        predictions = self.W @ activations
        self.error = self.state - predictions
        self.fisher_metric.mul_(0.9).add_(self.error.abs(), alpha=0.1)
        feedback_error = self.W.t() @ self.error

        feedback_error.mul_(activations.square_().neg_().add_(1.0)).neg_().add_(self.error)

        feedback_error.masked_fill_(input_mask, 0.0)

        self.state.sub_(feedback_error, alpha=dt)
        current_heat = torch.dot(self.error, self.error).item()
        self.total_energy_dissipated += current_heat * dt
        return current_heat

def benchmark():
    size = 2000
    steps = 1000
    print(f"Benchmarking step_inference with N={size} nodes over {steps} steps")

    inputs = torch.randn(size)
    input_mask = torch.rand(size) > 0.8

    # Run Optimized
    engine_opt = OptimizedEngine(size, device='cpu')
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
