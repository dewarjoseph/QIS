import sys
import unittest
from unittest.mock import patch, MagicMock

# Mock out torch, sentence_transformers, transformers and requests before importing inference_client
sys.modules['torch'] = MagicMock()
sys.modules['sentence_transformers'] = MagicMock()
sys.modules['transformers'] = MagicMock()
sys.modules['requests'] = MagicMock()

import inference_client

class TestInferenceClient(unittest.TestCase):
    @patch('inference_client.time.sleep')
    @patch('inference_client.requests.get')
    @patch('inference_client.requests.post')
    @patch('builtins.input', side_effect=['hello', 'exit'])
    @patch('inference_client.sys.stdout.write')
    @patch('inference_client.sys.stdout.flush')
    def test_polling_loop_fast_response(self, mock_flush, mock_write, mock_input, mock_post, mock_get, mock_sleep):
        # Setup mock for GET requests
        # First GET returns 200 with grammar
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"grammar": "Test Grammar"}
        mock_get.return_value = mock_resp

        # Mock chat pipeline
        mock_pipeline_result = [{'generated_text': '<|assistant|>\nThis is a test explanation.'}]
        inference_client.chat_pipeline = MagicMock(return_value=mock_pipeline_result)

        inference_client.embedding_model = MagicMock()
        inference_client.embedding_model.encode.return_value = MagicMock(tolist=lambda: [0.1, 0.2])

        # Run main
        with patch('inference_client.chat_pipeline', MagicMock(return_value=mock_pipeline_result)):
            inference_client.main()

        # Assert post was called once
        mock_post.assert_called_once()

        # Assert GET was called exactly once (because it immediately succeeded)
        mock_get.assert_called_once()

        # In our optimized code, we check BEFORE we sleep. So if it succeeds on first check, sleep is NEVER called.
        mock_sleep.assert_not_called()

if __name__ == '__main__':
    unittest.main()
