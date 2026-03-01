import unittest
from unittest.mock import MagicMock, patch
import sys
import cmath

# Mock numpy
mock_np = MagicMock()
mock_np.pi = cmath.pi
mock_np.random.uniform.return_value = 0.5
mock_np.random.rand.return_value = 0.6
mock_np.arccos.side_effect = cmath.acos
mock_np.clip.side_effect = lambda x, low, high: max(low, min(high, x))

sys.modules['numpy'] = mock_np

# Mock QIS.config
mock_config = MagicMock()
# Ensure all attributes are floats, not MagicMocks
mock_config.DECOHERENCE_FACTOR = 0.1
mock_config.THERMAL_COOLING = 0.05
mock_config.PLASTICITY_SCALE = 0.5
mock_config.LANDAUER_COST_SCALE = 1.0
sys.modules['QIS'] = MagicMock()
sys.modules['QIS.config'] = mock_config

from core.node import EnergeticNode

class TestEnergeticNode(unittest.TestCase):
    def setUp(self):
        # Reset mock behaviors
        mock_np.random.uniform.return_value = 0.0

        self.node = EnergeticNode(node_id="test_node")
        # Initialize attributes to float values explicitly
        self.node.phase = 0.0
        self.node.magnitude = 1.0
        self.node.internal_energy = 0.5
        self.node.entropy = 0.0
        self.node.proper_time = 0.0
        self.node.error = 0.0
        self.node.quantum_state = complex(1.0, 0.0)

    def test_update_signal_input(self):
        """Test update with only signal_input."""
        initial_phase = float(self.node.phase)
        initial_energy = float(self.node.internal_energy)

        signal_input = 0.5
        # Ensure config values are floats and not mocked for this call
        with patch('core.node.config') as mock_node_config:
            mock_node_config.DECOHERENCE_FACTOR = 0.1
            mock_node_config.THERMAL_COOLING = 0.05
            mock_node_config.PLASTICITY_SCALE = 0.5
            new_state = self.node.update(signal_input)

        self.assertIsInstance(self.node.phase, float)
        self.assertNotEqual(self.node.phase, initial_phase)
        self.assertNotEqual(self.node.internal_energy, initial_energy)
        self.assertTrue(self.node.magnitude < 1.0)
        self.assertGreater(self.node.entropy, 0.0)
        self.assertGreater(self.node.proper_time, 0.0)
        self.assertEqual(new_state, self.node.observable_state)

    def test_update_bottom_up_input(self):
        """Test update with bottom_up_input."""
        signal_input = 0.1
        bottom_up_input = 0.8

        with patch('core.node.config') as mock_node_config:
            mock_node_config.DECOHERENCE_FACTOR = 0.1
            mock_node_config.THERMAL_COOLING = 0.05
            mock_node_config.PLASTICITY_SCALE = 0.5
            self.node.update(signal_input, bottom_up_input=bottom_up_input)

        self.assertAlmostEqual(float(self.node.error), bottom_up_input - self.node.observable_state, places=2)

    def test_thermodynamic_state_changes(self):
        """Verify thermodynamic state changes."""
        initial_energy = float(self.node.internal_energy)
        with patch('core.node.config') as mock_node_config:
            mock_node_config.DECOHERENCE_FACTOR = 0.1
            mock_node_config.THERMAL_COOLING = 0.05
            mock_node_config.PLASTICITY_SCALE = 0.5
            self.node.update(0.0)
        self.assertNotEqual(float(self.node.internal_energy), initial_energy)

    def test_minimum_internal_energy(self):
        """Test that internal energy doesn't drop below minimum."""
        self.node.internal_energy = 0.0
        with patch('core.node.config') as mock_node_config:
            mock_node_config.DECOHERENCE_FACTOR = 0.1
            mock_node_config.THERMAL_COOLING = 10.0
            mock_node_config.PLASTICITY_SCALE = 0.5
            self.node.update(float(self.node.observable_state))
        self.assertGreaterEqual(float(self.node.internal_energy), 0.1)

    def test_magnitude_decay(self):
        """Test that magnitude decays but stays above 0.1."""
        self.node.magnitude = 0.1001
        with patch('core.node.config') as mock_node_config:
            mock_node_config.DECOHERENCE_FACTOR = 1.0
            mock_node_config.THERMAL_COOLING = 0.05
            mock_node_config.PLASTICITY_SCALE = 0.5
            self.node.update(0.0)
        self.assertEqual(float(self.node.magnitude), 0.1)

    def test_state_setter(self):
        """Test the state setter (clamping)."""
        target_state = 0.5
        mock_np.random.rand.return_value = 0.6 # Ensure positive phase

        # When np.arccos is called, it returns a MagicMock by default if side_effect is None
        # We need it to return a float.
        mock_np.arccos.side_effect = None
        import math
        mock_np.arccos.return_value = math.acos(target_state)

        self.node.state = target_state
        # observable_state should be close to 0.5
        self.assertAlmostEqual(float(self.node.observable_state), target_state, places=5)
        self.assertEqual(float(self.node.magnitude), 1.0)

if __name__ == '__main__':
    unittest.main()
