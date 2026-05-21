import unittest
from unittest.mock import MagicMock, patch
import sys

# Thermodynamic Mocking Layer: Ensure tests can run even in restricted environments missing GPU/Torch dependencies
try:
    import torch
    import numpy as np
except ImportError:
    class MockTensor(MagicMock): pass
    class MockNDArray: pass # Needs to be a real type for isinstance checks

    mock_torch = MagicMock()
    mock_torch.Tensor = MockTensor
    mock_torch.float32 = "float32"
    sys.modules['torch'] = mock_torch

    mock_np = MagicMock()
    mock_np.ndarray = MockNDArray
    sys.modules['numpy'] = mock_np

    import torch
    import numpy as np

class MockConfig:
    TOPOLOGY_SIZE = 100
    DEVICE = 'cpu'
    DT_INFERENCE = 0.05
    INFERENCE_STEPS = 2
    PLASTICITY_SCALE = 0.01
    THERMAL_DECAY = 0.0005

sys.modules['config'] = MockConfig

from core.engine import PredictiveEnergeticEngine

class TestPredictiveEngine(unittest.TestCase):
    def setUp(self):
        self.engine = PredictiveEnergeticEngine(size=100, device='cpu')

    @unittest.skipIf(isinstance(torch.zeros(1), MagicMock), "Requires real PyTorch")
    def test_step_inference(self):
        inputs = torch.ones(100)
        mask = torch.zeros(100, dtype=torch.bool)
        mask[:10] = True

        initial_state = self.engine.state.clone()
        heat = self.engine.step_inference(inputs, mask, dt=0.1)

        # Verify clamped nodes are correct. Using atol to prevent flaky test assertions due to precision/integration errors.
        self.assertTrue(torch.allclose(self.engine.state[:10], torch.ones(10), atol=1e-2))
        # Verify heat is a positive float
        self.assertGreaterEqual(heat, 0.0)
        # Verify unclamped state updated (or remained 0 if no initial gradient, but heat logic applies)

    @unittest.skipIf(isinstance(torch.zeros(1), MagicMock), "Requires real PyTorch")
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

    def test_get_latent_energy_profile(self):
        """Verify that get_latent_energy_profile correctly exports the error tensor as a numpy array."""
        # Check if we are in a mocked or real environment
        if isinstance(torch.zeros(1), MagicMock):
            # Mock-based verification
            mock_error = MagicMock()
            fake_numpy_array = MagicMock(spec=np.ndarray)
            mock_error.detach.return_value.cpu.return_value.numpy.return_value = fake_numpy_array

            self.engine.error = mock_error
            profile = self.engine.get_latent_energy_profile()

            # Verify the detachment/CPU-offload/numpy-conversion chain was executed exactly once
            mock_error.detach.assert_called_once()
            mock_error.detach.return_value.cpu.assert_called_once()
            mock_error.detach.return_value.cpu.return_value.numpy.assert_called_once()

            # In mocked mode, we just ensure the final object is what we expected from the mock chain
            self.assertEqual(profile, fake_numpy_array)
        else:
            # Real Torch/NumPy environment verification
            expected_error = torch.randn(100)
            self.engine.error = expected_error.clone()

            profile = self.engine.get_latent_energy_profile()

            # Assert correct type and value
            self.assertIsInstance(profile, np.ndarray)
            np.testing.assert_array_almost_equal(profile, expected_error.cpu().numpy())

if __name__ == '__main__':
    unittest.main()
