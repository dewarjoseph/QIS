import unittest
from unittest.mock import MagicMock, patch
import sys
import os

# Ensure we can import from the root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

class MockTensor:
    def __init__(self, name="tensor", *args, **kwargs):
        self._name = name
        self.device = MagicMock(name=f"{name}.device")
        self.dtype = MagicMock(name=f"{name}.dtype")

    def __add__(self, other): return MockTensor(name=f"({self._name} + {getattr(other, '_name', str(other))})")
    def __radd__(self, other): return MockTensor(name=f"({str(other)} + {self._name})")
    def __sub__(self, other): return MockTensor(name=f"({self._name} - {getattr(other, '_name', str(other))})")
    def __rsub__(self, other): return MockTensor(name=f"({str(other)} - {self._name})")
    def __mul__(self, other): return MockTensor(name=f"({self._name} * {getattr(other, '_name', str(other))})")
    def __rmul__(self, other): return MockTensor(name=f"({str(other)} * {self._name})")
    def __truediv__(self, other): return MockTensor(name=f"({self._name} / {getattr(other, '_name', str(other))})")
    def __rtruediv__(self, other): return MockTensor(name=f"({str(other)} / {self._name})")
    def __iadd__(self, other): return self
    def __pow__(self, other): return MockTensor(name=f"({self._name} ** {other})")
    def __neg__(self): return MockTensor(name=f"-{self._name}")
    def neg(self): return MockTensor(name=f"{self._name}.neg()")
    def __gt__(self, other): return MockTensor(name=f"({self._name} > {other})")
    def __lt__(self, other): return MockTensor(name=f"({self._name} < {other})")

    def float(self): return self

    def clamp_(self, *args, **kwargs): return self
    def square(self): return MockTensor(name=f"{self._name}.square()")
    def mul_(self, *args, **kwargs): return self
    def add_(self, *args, **kwargs): return self
    def div_(self, *args, **kwargs): return self

    def unsqueeze(self, dim):
        global total_unsqueeze_calls
        total_unsqueeze_calls += 1
        return MockTensor(name=f"{self._name}.unsqueeze({dim})")

total_unsqueeze_calls = 0

def create_mock_torch():
    mock_torch = MagicMock()
    mock_torch.rand.side_effect = lambda *args, **kwargs: MockTensor(name="pos_init")
    mock_torch.abs.side_effect = lambda x: MockTensor(name=f"abs({getattr(x, '_name', 'x')})")
    mock_torch.eye.side_effect = lambda n, **kwargs: MockTensor(name="eye")
    mock_torch.norm.side_effect = lambda *args, **kwargs: MockTensor(name="norm")
    mock_torch.clamp.side_effect = lambda *args, **kwargs: MockTensor(name="clamp")
    mock_torch.sum.side_effect = lambda *args, **kwargs: MockTensor(name="sum")
    return mock_torch

def benchmark():
    global total_unsqueeze_calls
    total_unsqueeze_calls = 0

    mock_torch = create_mock_torch()
    mock_np = MagicMock()
    mock_plt = MagicMock()
    mock_patches = MagicMock()
    mock_collections = MagicMock()

    with patch.dict(sys.modules, {
        'torch': mock_torch,
        'numpy': mock_np,
        'matplotlib': mock_plt,
        'matplotlib.pyplot': mock_plt,
        'matplotlib.patches': mock_patches,
        'matplotlib.collections': mock_collections
    }):
        # Reload viz to use mocked torch
        if 'core.viz' in sys.modules:
            import importlib
            importlib.reload(sys.modules['core.viz'])
        from core.viz import fruchterman_reingold_layout

        N = 10
        W = MockTensor(name="W")
        W.shape = (N, N)

        print(f"Running fruchterman_reingold_layout with N={N} for 50 iterations (Mocked)...")
        fruchterman_reingold_layout(W, iterations=50)

        eye_calls = mock_torch.eye.call_count
        abs_calls = mock_torch.abs.call_count
        unsqueeze_calls = total_unsqueeze_calls

    print(f"--- Benchmark Results ---")
    print(f"torch.eye calls: {eye_calls}")
    print(f"torch.abs calls: {abs_calls}")
    print(f"unsqueeze calls: {unsqueeze_calls}")

    return eye_calls, abs_calls, unsqueeze_calls

if __name__ == "__main__":
    benchmark()
