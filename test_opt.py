import torch
import time

def orig(W, state, error, activations):
    predictions = W @ activations
    error = state - predictions

def opt(W, state, error, activations):
    torch.addmv(state, W, activations, beta=1.0, alpha=-1.0, out=error)

size = 2000
W = torch.randn(size, size)
state = torch.randn(size)
activations = torch.tanh(state)
error = torch.zeros(size)

for _ in range(100):
    orig(W, state, error, activations)
    opt(W, state, error, activations)

orig_start = time.perf_counter()
for _ in range(5000):
    orig(W, state, error, activations)
orig_end = time.perf_counter()

opt_start = time.perf_counter()
for _ in range(5000):
    opt(W, state, error, activations)
opt_end = time.perf_counter()

print("Orig:", orig_end - orig_start)
print("Opt:", opt_end - opt_start)
