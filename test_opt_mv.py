import torch
import time

def orig(W_t, error):
    feedback_error = W_t @ error
    return feedback_error

def opt(W_t, error):
    feedback_error = torch.mv(W_t, error)
    return feedback_error

size = 2000
W = torch.randn(size, size)
W_t = W.t()
error = torch.randn(size)

for _ in range(100):
    orig(W_t, error)
    opt(W_t, error)

orig_start = time.perf_counter()
for _ in range(10000):
    orig(W_t, error)
orig_end = time.perf_counter()

opt_start = time.perf_counter()
for _ in range(10000):
    opt(W_t, error)
opt_end = time.perf_counter()

print("Orig:", orig_end - orig_start)
print("Opt:", opt_end - opt_start)
