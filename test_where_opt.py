import torch
import time

def orig(state, input_mask, inputs):
    # original code
    state = torch.where(input_mask, inputs, state)
    return state

def opt(state, input_mask, inputs):
    # actually what if we just do:
    return state.masked_scatter(input_mask, inputs[input_mask])

size = 2000
state = torch.randn(size)
inputs = torch.randn(size)
input_mask = torch.rand(size) > 0.8
input_indices = torch.nonzero(input_mask).squeeze()
inputs_vals = inputs[input_mask]

s1 = time.perf_counter()
for _ in range(10000):
    state = orig(state, input_mask, inputs)
s2 = time.perf_counter()

s3 = time.perf_counter()
for _ in range(10000):
    state = opt(state, input_mask, inputs)
s4 = time.perf_counter()

print("orig:", s2 - s1)
print("opt:", s4 - s3)
