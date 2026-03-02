from core.engine import VectorizedEnergeticEngine
import numpy as np
engine = VectorizedEnergeticEngine(10)
engine.init_layered_topology(np.arange(2), np.arange(2, 8), np.arange(8, 10))
engine.settle(clamp_ids=np.array([0, 1]), clamp_values=np.array([0.5, -0.5]))
print(engine.s.shape)
print(engine.get_states().shape)
