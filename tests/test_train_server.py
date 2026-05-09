import unittest
import asyncio
import unittest
try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None
try:
    from train_server import app, embedding_queue
except ImportError:
    app = None
    embedding_queue = None
import train_server

@unittest.skipIf(TestClient is None or app is None, 'FastAPI or watchdog not installed')
class TestTrainServer(unittest.TestCase):
    """
    Integration tests for the train_server FastAPI application.
    These tests use the standard TestClient to verify endpoint behavior
    and state changes in the background queue.
    """

    def setUp(self):
        # Create a clean TestClient for each test
        self.client = TestClient(app)

        # Reset the global state between tests
        # Empty the embedding queue
        while not embedding_queue.empty():
            try:
                embedding_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        # Reset the latest grammar
        train_server.LATEST_GRAMMAR = None

    def test_inject_embedding_success(self):
        """
        Verify that the /inject endpoint accepts a valid embedding
        and correctly enqueues it for background processing.
        """
        payload = {"embedding": [0.1, 0.2, 0.3, 0.4]}
        response = self.client.post("/inject", json=payload)

        # 1. Verify HTTP Layer
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json(), {"status": "Accepted"})

        # 2. Verify Server Logic (Side Effect)
        self.assertEqual(embedding_queue.qsize(), 1)

        # Check that the data in the queue matches our input
        # Note: In a real test we might need to be careful with async queue access
        # but for unit/integration tests on the same event loop it's generally safe.
        enqueued_item = embedding_queue.get_nowait()
        self.assertEqual(enqueued_item, [0.1, 0.2, 0.3, 0.4])

    def test_inject_embedding_invalid_payload(self):
        """
        Verify that the /inject endpoint returns 422 Unprocessable Entity
        when provided with an invalid payload (missing required fields).
        """
        invalid_payload = {"not_an_embedding": [1, 2, 3]}
        response = self.client.post("/inject", json=invalid_payload)

        # FastAPI/Pydantic should catch this automatically
        self.assertEqual(response.status_code, 422)

    def test_get_grammar_lifecycle(self):
        """
        Verify the lifecycle of the /grammar endpoint:
        1. Returns None when no grammar is available.
        2. Returns the grammar when it has been set.
        3. Resets the grammar to None after it has been consumed.
        """
        # 1. Check initial state
        response = self.client.get("/grammar")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"grammar": None})

        # 2. Simulate a Symbiogenesis event setting the grammar
        test_grammar = "Topological collapse detected in Committee Alpha."
        train_server.LATEST_GRAMMAR = test_grammar

        # 3. Check that it returns the grammar
        response = self.client.get("/grammar")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"grammar": test_grammar})

        # 4. Verify it was cleared after consumption
        response = self.client.get("/grammar")
        self.assertEqual(response.json(), {"grammar": None})

    def test_404_routing(self):
        """Verify that accessing non-existent endpoints returns 404."""
        response = self.client.get("/invalid_endpoint_path")
        self.assertEqual(response.status_code, 404)

if __name__ == "__main__":
    unittest.main()
