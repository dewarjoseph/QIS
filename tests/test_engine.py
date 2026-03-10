import unittest
import torch
import numpy as np

class MockConfig:
    TOPOLOGY_SIZE = 100
    DEVICE = 'cpu'
    DT_INFERENCE = 0.05
    INFERENCE_STEPS = 2
    PLASTICITY_SCALE = 0.01
    THERMAL_DECAY = 0.0005

import sys
sys.modules['config'] = MockConfig

from core.engine import PredictiveEnergeticEngine

class TestPredictiveEngine(unittest.TestCase):
    def setUp(self):
        self.engine = PredictiveEnergeticEngine(size=100, device='cpu')

    def test_step_inference(self):
        inputs = torch.ones(100)
        mask = torch.zeros(100, dtype=torch.bool)
        mask[:10] = True

        initial_state = self.engine.state.clone()
        heat = self.engine.step_inference(inputs, mask, dt=0.1)

        # Verify clamped nodes are correct
        self.assertTrue(torch.allclose(self.engine.state[:10], torch.ones(10)))
        # Verify heat is a positive float
        self.assertGreaterEqual(heat, 0.0)
        # Verify unclamped state updated (or remained 0 if no initial gradient, but heat logic applies)

    def test_step_plasticity(self):
        # Force an error
        self.engine.state = torch.ones(100)
        self.engine.error = torch.ones(100)

        initial_W = self.engine.W.clone()
        shift = self.engine.step_plasticity(lr=0.1, decay=0.01)

        # Verify diagonal remains 0
        diag = torch.diagonal(self.engine.W)
        self.assertTrue(torch.all(diag == 0))

        # Verify W updated
        self.assertFalse(torch.allclose(initial_W, self.engine.W))
        self.assertGreater(shift, 0.0)

if __name__ == '__main__':
    unittest.main()
