import unittest
from unittest.mock import MagicMock, patch
import sys

class MockTensor:
    """
    A slightly more functional MockTensor that tracks a simple 'value'
    to enable state-based assertions instead of just interaction-based.
    """
    def __init__(self, *args, **kwargs):
        if 'name' in kwargs:
            self.name_str = kwargs['name']
        else:
            self.name_str = "unnamed"
        self.recorded_last_set_val = None
        self.recorded_last_set_idx = None
        self.value = None
        self.device = MagicMock()
        self.dtype = MagicMock()
        self._shape = (1, 1)

    @property
    def shape(self):
        return self._shape

    @shape.setter
    def shape(self, val):
        self._shape = val

    def dim(self):
        return len(self._shape)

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

    def __getitem__(self, idx):
        res = MockTensor(name=f"slice_of_{self.name_str}")
        res._parent = self
        res._slice_idx = idx
        return res

    def __setitem__(self, idx, val):
        # For testing clamp_nodes, we want to capture what was set
        self.recorded_last_set_idx = idx
        self.recorded_last_set_val = val
        # If this is a slice, also set it on the parent
        if hasattr(self, '_parent'):
            self._parent.recorded_last_set_idx = (self._slice_idx, idx)
            self._parent.recorded_last_set_val = val

    def __getattr__(self, name):
        return MagicMock()

    def __len__(self):
        if len(self._shape) > 0:
            return self._shape[0]
        return 0

    def unsqueeze(self, dim):
        res = MockTensor(name="unsqueezed")
        res.unsqueeze_input = self
        new_shape = list(self._shape)
        new_shape.insert(dim, 1)
        res._shape = tuple(new_shape)
        return res

    def expand(self, *sizes):
        res = MockTensor(name="expanded")
        res.expand_input = self
        res._shape = sizes
        return res

    def clone(self):
        res = MockTensor(name="cloned")
        res.value = self.value
        res._shape = self._shape
        return res

    def copy_(self, other):
        self.value = other.value
        self._shape = other._shape
        return self

    @property
    def T(self):
        return MockTensor()

def create_mock_torch():
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = False
    mock_torch.Tensor = MockTensor
    mock_torch.long = "torch.long"
    mock_torch.float32 = "torch.float32"

    def mock_empty(*args, **kwargs):
        t = MockTensor(name="mock_empty")
        if args and isinstance(args[0], tuple):
            t._shape = args[0]
        return t
    mock_torch.empty.side_effect = mock_empty

    def mock_zeros(*args, **kwargs):
        t = MockTensor(name="mock_zeros")
        if args and isinstance(args[0], tuple):
            t._shape = args[0]
        return t
    mock_torch.zeros.side_effect = mock_zeros

    def mock_full(*args, **kwargs):
        t = MockTensor(name="mock_full")
        if args and isinstance(args[0], tuple):
            t._shape = args[0]
        return t
    mock_torch.full.side_effect = mock_full

    def mock_tensor_fn(data, *args, **kwargs):
        t = MockTensor(name="mock_tensor")
        if hasattr(data, 'shape'):
            t._shape = data.shape
        elif isinstance(data, list):
            # very basic shape inference
            if len(data) > 0 and isinstance(data[0], list):
                t._shape = (len(data), len(data[0]))
            else:
                t._shape = (len(data),)
        t.value = data
        return t
    mock_torch.tensor.side_effect = mock_tensor_fn

    mock_torch.meshgrid.return_value = (MockTensor(name="mock_meshgrid_0"), MockTensor(name="mock_meshgrid_1"))
    mock_torch.rand.side_effect = lambda *args, **kwargs: MockTensor(name="mock_rand")
    mock_torch.triu.side_effect = lambda *args, **kwargs: MockTensor(name="mock_triu")
    mock_torch.outer.side_effect = lambda *args, **kwargs: MockTensor(name="mock_outer")
    mock_torch.abs.side_effect = lambda *args, **kwargs: MockTensor(name="mock_abs")

    def mock_clamp(input, min, max):
        res = MockTensor(name="clamped")
        res._shape = input._shape
        res.clamped_range = (min, max)
        res.clamped_input = input
        return res
    mock_torch.clamp.side_effect = mock_clamp

    def mock_atanh(input):
        res = MockTensor(name="atanh")
        res._shape = input._shape
        res.atanh_input = input
        return res
    mock_torch.atanh.side_effect = mock_atanh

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

    def test_clamp_nodes_basic(self):
        """Test case 1: Basic clamping with 1D tensors when batch_size=1."""
        node_ids = [1, 3, 5]
        values = [0.5, -0.2, 0.8]

        node_ids_tensor = self.mock_torch.tensor(node_ids)
        values_tensor = self.mock_torch.tensor(values)

        self.engine.clamp_nodes(node_ids_tensor, values_tensor)

        # Verify s was updated
        self.assertIsNotNone(self.engine.s.recorded_last_set_val)

        # In basic case, it does .unsqueeze(0)
        val = self.engine.s.recorded_last_set_val
        self.assertEqual(val.name_str, "unsqueezed")
        atanh_val = val.unsqueeze_input
        self.assertEqual(atanh_val.name_str, "atanh")
        self.assertEqual(atanh_val.atanh_input.name_str, "clamped")
        self.assertEqual(atanh_val.atanh_input.clamped_input, values_tensor)
        self.assertEqual(atanh_val.atanh_input.clamped_range, (-0.99, 0.99))

    def test_clamp_nodes_numpy(self):
        """Test case 2: Clamping with numpy arrays (verify conversion to tensors)."""
        node_ids = self.mock_np.array([1, 2])
        values = self.mock_np.array([0.1, 0.2])

        self.engine.clamp_nodes(node_ids, values)

        # Verify torch.tensor was called for conversion
        # Use call_args_list because it might be called multiple times
        tensor_calls = [call for call in self.mock_torch.tensor.call_args_list]
        found_ids = any(call.args[0] is node_ids for call in tensor_calls)
        found_vals = any(call.args[0] is values for call in tensor_calls)
        self.assertTrue(found_ids)
        self.assertTrue(found_vals)

    def test_clamp_nodes_batch_resize(self):
        """Test case 3: Clamping with 2D tensors (verify batch resizing)."""
        node_ids = [0, 1]
        values = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]] # batch_size = 3

        values_tensor = self.mock_torch.tensor(values)
        values_tensor._shape = (3, 2)

        with patch.object(self.EngineClass, 'resize_batch') as mock_resize:
            self.engine.clamp_nodes(node_ids, values_tensor)
            mock_resize.assert_called_once_with(3)

    def test_clamp_nodes_broadcasting(self):
        """Test case 4: Clamping with 1D values and batch_size > 1 (verify broadcasting)."""
        self.engine.set_batch_size(5)
        node_ids = [0, 1]
        values = [0.1, 0.2]

        values_tensor = self.mock_torch.tensor(values)
        values_tensor._shape = (2,)

        self.engine.clamp_nodes(node_ids, values_tensor)

        # In engine.py:
        # values = values.unsqueeze(0).expand(5, -1)
        # then vals = torch.clamp(values, ...)
        # then self.s[...] = torch.atanh(vals)
        val = self.engine.s.recorded_last_set_val

        self.assertEqual(val.name_str, "atanh")
        clamped_val = val.atanh_input
        self.assertEqual(clamped_val.name_str, "clamped")
        expanded_val = clamped_val.clamped_input
        self.assertEqual(expanded_val.name_str, "expanded")
        self.assertEqual(expanded_val.shape, (5, -1))

    def test_clamp_nodes_range_limit(self):
        """Test case 5: Verify value clamping to range [-0.99, 0.99] before atanh."""
        node_ids = [0]
        values = [2.0] # Outside [-1, 1]

        values_tensor = self.mock_torch.tensor(values)
        self.engine.clamp_nodes(node_ids, values_tensor)

        val = self.engine.s.recorded_last_set_val
        # Trace back from unsqueezed -> atanh -> clamped
        atanh_val = val.unsqueeze_input
        clamped_val = atanh_val.atanh_input
        self.assertEqual(clamped_val.clamped_range, (-0.99, 0.99))
        self.assertEqual(clamped_val.clamped_input, values_tensor)

if __name__ == '__main__':
    unittest.main()
