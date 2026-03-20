import torch
import time

def orig(W, state, error):
    activations = torch.tanh(state)
    predictions = W @ activations
    error = state - predictions
    feedback_error = W.t() @ error
    return error, feedback_error

def opt(W, W_t, state, error):
    activations = torch.tanh(state)
    torch.addmv(state, W, activations, beta=1.0, alpha=-1.0, out=error)
    feedback_error = torch.mv(W_t, error)
    return error, feedback_error

size = 2000
W = torch.randn(size, size)
W_t = W.t()
state = torch.randn(size)
error = torch.zeros(size)

for _ in range(100):
    orig(W, state, error)
    opt(W, W_t, state, error)

s1 = time.perf_counter()
for _ in range(10000):
    orig(W, state, error)
s2 = time.perf_counter()
for _ in range(10000):
    opt(W, W_t, state, error)
s3 = time.perf_counter()

print("orig:", s2 - s1)
print("opt:", s3 - s2)
