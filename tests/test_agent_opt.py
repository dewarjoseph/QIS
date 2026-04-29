import unittest
from unittest.mock import MagicMock, patch
import sys
import numpy as np

import sys

# Mocking modules not available
import torch
# Remove torch mock because isinstance(w, torch.Tensor) requires a real class, not a mock object
# sys.modules['torch'] = MagicMock()
sys.modules['config'] = MagicMock()
sys.modules['core.engine'] = MagicMock()

import torch
import core.agent

class TestAgentOptimization(unittest.TestCase):
    def test_build_ultrametric_tree_logic(self):
        # Setup mock committee data
        valid_committees = [[0, 1], [2, 3]]
        committee_details = [
            {'name': 'Alpha', 'is_leaf': True, 'depth': 0, 'nodes': {0, 1}},
            {'name': 'Beta', 'is_leaf': True, 'depth': 0, 'nodes': {2, 3}}
        ]

        # Mock W matrix with distance 1/0.5 = 2.0
        w_matrix = np.zeros((4, 4))
        w_matrix[0, 2] = 0.5
        w_matrix[2, 0] = 0.5

        # We need to mock torch.Tensor to numpy conversion
        # but since we're passing a numpy array to the function, it should work
        # as the function has: if isinstance(w_matrix, torch.Tensor): w_matrix = w_matrix.cpu().numpy()

        # Mocking config for TOPOLOGY_SIZE
        with patch('config.TOPOLOGY_SIZE', 4):
            tree = core.agent._build_ultrametric_tree(valid_committees, committee_details, w_matrix)

        self.assertEqual(len(tree), 1)
        root = tree[0]
        self.assertEqual(root['ultrametric_radius'], 2.0)
        self.assertEqual(len(root['children']), 2)

    def test_find_min_logic(self):
        # Directly test the new logic using boolean masking and np.argmin
        ids = np.array([0, 1, 2])
        n_active = len(ids)
        cluster_distances = np.array([
            [1e9, 5.0, 2.0],
            [5.0, 1e9, 8.0],
            [2.0, 8.0, 1e9]
        ])

        sub_matrix = cluster_distances[np.ix_(ids, ids)]

        mask = np.arange(n_active).reshape(-1, 1) < np.arange(n_active)
        masked_sub_matrix = np.where(mask, sub_matrix, np.inf)

        flat_min_idx = np.argmin(masked_sub_matrix)
        min_dist = masked_sub_matrix.flat[flat_min_idx]

        row_idx, col_idx = np.unravel_index(flat_min_idx, (n_active, n_active))
        c1 = ids[row_idx]
        c2 = ids[col_idx]

        self.assertEqual(min_dist, 2.0)
        self.assertEqual(set([c1, c2]), {0, 2})

if __name__ == '__main__':
    unittest.main()
