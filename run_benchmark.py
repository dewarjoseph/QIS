import torch
import time

def orig(W, state, error, input_mask, inputs):
    state = torch.where(input_mask, inputs, state)
    activations = torch.tanh(state)
    predictions = W @ activations
    error = state - predictions

    # 4. Calculate Energy Gradients (dE/dx)
    feedback_error = W.t() @ error

    # Inline _drho for reuse of activations: drho(x) = 1 - tanh(x)^2
    # Use in-place square_(), neg_() and add_() to prevent allocation overhead
    # Re-use feedback_error directly to save grad_x tensor allocation
    feedback_error.mul_(activations.square_().neg_().add_(1.0)).neg_().add_(error)
    return state, error, feedback_error

def opt(W, state, error, input_mask, inputs):
    state = torch.where(input_mask, inputs, state)
    activations = torch.tanh(state)
    torch.addmv(state, W, activations, beta=1.0, alpha=-1.0, out=error)

    feedback_error = torch.mv(W.t(), error)

    # Inline _drho for reuse of activations: drho(x) = 1 - tanh(x)^2
    # Use in-place square_(), neg_() and add_() to prevent allocation overhead
    # Re-use feedback_error directly to save grad_x tensor allocation
    feedback_error.mul_(activations.square_().neg_().add_(1.0)).neg_().add_(error)
    return state, error, feedback_error

size = 2000
W = torch.randn(size, size)
state = torch.randn(size)
error = torch.zeros(size)
inputs = torch.randn(size)
input_mask = torch.rand(size) > 0.8

s1 = time.perf_counter()
for _ in range(50000):
    orig(W, state, error, input_mask, inputs)
s2 = time.perf_counter()

s3 = time.perf_counter()
for _ in range(50000):
    opt(W, state, error, input_mask, inputs)
s4 = time.perf_counter()

print("orig:", s2 - s1)
print("opt:", s4 - s3)
