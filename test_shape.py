import torch
from core.engine import VectorizedEnergeticEngine
engine = VectorizedEnergeticEngine(10)
print(engine.s.shape)
