import torch
import time

def f1(state, input_mask, inputs):
    return torch.where(input_mask, inputs, state)

def f2(state, input_mask, inputs):
    state.copy_(torch.where(input_mask, inputs, state))

def f3(state, input_mask, inputs):
    # advanced indexing approach
    # assume state, inputs are large
    state[input_mask] = inputs[input_mask]

size = 2000
state = torch.randn(size)
inputs = torch.randn(size)
input_mask = torch.rand(size) > 0.8

s1 = time.perf_counter()
for _ in range(10000):
    f1(state, input_mask, inputs)
s2 = time.perf_counter()
for _ in range(10000):
    f2(state, input_mask, inputs)
s3 = time.perf_counter()
for _ in range(10000):
    f3(state, input_mask, inputs)
s4 = time.perf_counter()

print("f1:", s2 - s1)
print("f2:", s3 - s2)
print("f3:", s4 - s3)
