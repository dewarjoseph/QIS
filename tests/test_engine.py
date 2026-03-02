import unittest
from unittest.mock import MagicMock, patch
import sys

class MockTensor(MagicMock):
    """
    A slightly more functional MockTensor that tracks a simple 'value'
    to enable state-based assertions instead of just interaction-based.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.value = None
        self.device = MagicMock()
        self.dtype = MagicMock()

    def fill_(self, val):
        self.value = val
        return self

    def uniform_(self, low, high):
        # Represent 'uniform' as a tuple of its bounds for state checking
        self.value = (low, high)
        return self

    def __matmul__(self, other):
        return MockTensor()

    def __add__(self, other):
        return MockTensor()

    def __sub__(self, other):
        return MockTensor()

    def __mul__(self, other):
        return MockTensor()

    def __truediv__(self, other):
        return MockTensor()

    def __neg__(self):
        return MockTensor()

    @property
    def T(self):
        return MockTensor()

def create_mock_torch():
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = False
    mock_torch.Tensor = MockTensor
    mock_torch.empty.side_effect = lambda *args, **kwargs: MockTensor(name="mock_empty")
    mock_torch.zeros.side_effect = lambda *args, **kwargs: MockTensor(name="mock_zeros")
    mock_torch.full.side_effect = lambda *args, **kwargs: MockTensor(name="mock_full")
    mock_torch.tensor.side_effect = lambda *args, **kwargs: MockTensor(name="mock_tensor")
    mock_torch.meshgrid.return_value = (MockTensor(name="mock_meshgrid_0"), MockTensor(name="mock_meshgrid_1"))
    mock_torch.rand.side_effect = lambda *args, **kwargs: MockTensor(name="mock_rand")
    mock_torch.triu.side_effect = lambda *args, **kwargs: MockTensor(name="mock_triu")
    mock_torch.outer.side_effect = lambda *args, **kwargs: MockTensor(name="mock_outer")
    mock_torch.abs.side_effect = lambda *args, **kwargs: MockTensor(name="mock_abs")
    mock_torch.clamp.side_effect = lambda *args, **kwargs: MockTensor(name="mock_clamp")
    mock_torch.exp.side_effect = lambda *args, **kwargs: MockTensor(name="mock_exp")
    mock_torch.any.return_value = MagicMock()
    mock_torch.count_nonzero.return_value = MagicMock()
    mock_torch.dot.return_value = MagicMock()
    return mock_torch

class TestVectorizedEnergeticEngine(unittest.TestCase):
    def setUp(self):
        self.mock_torch = create_mock_torch()
        self.mock_np = MagicMock()
        self.mock_config = MagicMock()
        self.mock_config.DT = 0.05

        self.patches = {
            'torch': self.mock_torch,
            'numpy': self.mock_np,
            'config': self.mock_config
        }
        self.patcher = patch.dict(sys.modules, self.patches)
        self.patcher.start()

        if 'core.engine' in sys.modules:
            import importlib
            importlib.reload(sys.modules['core.engine'])
        from core.engine import VectorizedEnergeticEngine
        self.EngineClass = VectorizedEnergeticEngine

        self.n_nodes = 10
        self.engine = self.EngineClass(self.n_nodes)

    def tearDown(self):
        self.patcher.stop()

    def test_soft_reset_state(self):
        """Test that soft_reset correctly modifies state values."""
        # Mutate state to non-reset values
        self.engine.s.value = "dirty"
        self.engine.velocities.value = "dirty"
        self.engine.internal_energy.value = "dirty"
        self.engine.time = 10.0

        # Capture weight and bias state (should be preserved)
        self.engine.W.value = "keep_me"
        self.engine.biases.value = "keep_me"

        # Call soft_reset
        self.engine.soft_reset()

        # Assert state-based resets
        self.assertEqual(self.engine.s.value, (-0.1, 0.1))
        self.assertEqual(self.engine.velocities.value, 0.0)
        self.assertEqual(self.engine.internal_energy.value, 0.5)
        self.assertEqual(self.engine.time, 0.0)

        # Assert weight and bias preservation
        self.assertEqual(self.engine.W.value, "keep_me")
        self.assertEqual(self.engine.biases.value, "keep_me")

if __name__ == '__main__':
    unittest.main()
