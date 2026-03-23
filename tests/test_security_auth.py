import sys
from unittest.mock import MagicMock, patch

# Mock modules that are not available in the environment
sys.modules['torch'] = MagicMock()
sys.modules['numpy'] = MagicMock()
sys.modules['core'] = MagicMock()
sys.modules['core.viz'] = MagicMock()
sys.modules['core.agent'] = MagicMock()

import unittest
from fastapi.testclient import TestClient
from train_server import app, embedding_queue
import train_server
import config

class TestSecurityAuth(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.headers = {"X-API-Key": config.API_KEY}

        while not embedding_queue.empty():
            try:
                embedding_queue.get_nowait()
            except:
                break
        train_server.LATEST_GRAMMAR = None

    def test_inject_unauthorized(self):
        payload = {"embedding": [0.1, 0.2]}
        # No header
        response = self.client.post("/inject", json=payload)
        self.assertEqual(response.status_code, 403)

        # Wrong key
        response = self.client.post("/inject", json=payload, headers={"X-API-Key": "wrong"})
        self.assertEqual(response.status_code, 403)

    def test_grammar_unauthorized(self):
        # No header
        response = self.client.get("/grammar")
        self.assertEqual(response.status_code, 403)

        # Wrong key
        response = self.client.get("/grammar", headers={"X-API-Key": "wrong"})
        self.assertEqual(response.status_code, 403)

    def test_inject_authorized(self):
        payload = {"embedding": [0.1, 0.2]}
        response = self.client.post("/inject", json=payload, headers=self.headers)
        self.assertEqual(response.status_code, 202)

    def test_grammar_authorized(self):
        response = self.client.get("/grammar", headers=self.headers)
        self.assertEqual(response.status_code, 200)

if __name__ == "__main__":
    unittest.main()
