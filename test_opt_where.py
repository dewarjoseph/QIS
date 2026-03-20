import torch
import time

def orig(state, input_mask, inputs):
    state = torch.where(input_mask, inputs, state)
    return state

def opt(state, input_mask, inputs):
    # If inputs is the same size as state, we can just do:
    # state[input_mask] = inputs[input_mask]
    state.copy_(torch.where(input_mask, inputs, state))

def opt2(state, input_mask, inputs):
    state[input_mask] = inputs[input_mask]
    return state

size = 2000
state = torch.randn(size)
inputs = torch.randn(size)
input_mask = torch.rand(size) > 0.8

for _ in range(100):
    orig(state.clone(), input_mask, inputs)
    opt2(state.clone(), input_mask, inputs)

orig_start = time.perf_counter()
for _ in range(5000):
    state_copy = state.clone()
    orig(state_copy, input_mask, inputs)
orig_end = time.perf_counter()

opt_start = time.perf_counter()
for _ in range(5000):
    state_copy = state.clone()
    opt2(state_copy, input_mask, inputs)
opt_end = time.perf_counter()

print("Orig:", orig_end - orig_start)
print("Opt2:", opt_end - opt_start)
