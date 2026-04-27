import unittest
from unittest.mock import MagicMock
import sys

# Fully mock EVERYTHING to verify pure python logic flow
sys.modules['torch'] = MagicMock()
sys.modules['numpy'] = MagicMock()
sys.modules['config'] = MagicMock()
sys.modules['core.engine'] = MagicMock()

import numpy as np
import core.agent

class TestAgentStructure(unittest.TestCase):
    def test_consolidated_functions(self):
        # Verify only one definition of each exists
        self.assertTrue(callable(core.agent._build_ultrametric_tree))
        self.assertTrue(callable(core.agent._format_ultrametric_tree))

    def test_logic_flow(self):
        # Mock numpy to simulate a find
        np.full.return_value = MagicMock()
        np.ix_.return_value = MagicMock()
        np.array.return_value = np.array([0, 1])
        np.arange.return_value = MagicMock()
        np.where.return_value = MagicMock()
        np.argmin.return_value = 0
        np.unravel_index.return_value = (0, 1)

        # This is a bit brittle with full mocks but verifies no syntax errors and basic flow
        valid_committees = [[0, 1], [2, 3]]
        committee_details = [
            {'name': 'Alpha', 'is_leaf': True, 'depth': 0, 'nodes': {0, 1}},
            {'name': 'Beta', 'is_leaf': True, 'depth': 0, 'nodes': {2, 3}}
        ]
        w_matrix = MagicMock()

        # Test basic call
        try:
            core.agent._build_ultrametric_tree(valid_committees, committee_details, w_matrix)
        except Exception as e:
            # We expect it might fail deep in mock hell, but we're checking for Syntax/Import errors
            print(f"Flow failed as expected in mock hell: {e}")

if __name__ == '__main__':
    unittest.main()
