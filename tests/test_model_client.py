from io import BytesIO
import json
import unittest
from unittest.mock import patch

from archicad_ai_assistant.model_client import LMStudioClient


class LMStudioClientTests(unittest.TestCase):
    def test_generate_sends_prompt_and_returns_response(self) -> None:
        response_body = {
            "choices": [
                {"message": {"content": "Local model connection works."}}
            ]
        }
        client = LMStudioClient()

        with patch(
            "archicad_ai_assistant.model_client.urlopen",
            return_value=BytesIO(json.dumps(response_body).encode("utf-8")),
        ) as mock_urlopen:
            result = client.generate(
                "Reply exactly: Local model connection works."
            )

        self.assertEqual(result, "Local model connection works.")
        request = mock_urlopen.call_args.args[0]
        self.assertEqual(
            request.full_url,
            "http://localhost:1234/v1/chat/completions",
        )
        self.assertEqual(request.method, "POST")
        self.assertEqual(
            json.loads(request.data),
            {
                "model": "qwen2.5-3b-instruct-mlx",
                "messages": [
                    {
                        "role": "user",
                        "content": "Reply exactly: Local model connection works.",
                    }
                ],
                "temperature": 0.1,
                "max_tokens": 64,
                "stream": False,
            },
        )
        mock_urlopen.assert_called_once_with(request, timeout=180)

    def test_generate_rejects_empty_prompt(self) -> None:
        client = LMStudioClient()

        with patch("archicad_ai_assistant.model_client.urlopen") as mock_urlopen:
            with self.assertRaises(ValueError):
                client.generate("  ")

        mock_urlopen.assert_not_called()

    def test_generate_uses_configured_max_tokens(self) -> None:
        response_body = {"choices": [{"message": {"content": "Response."}}]}
        client = LMStudioClient(max_tokens=256)

        with patch(
            "archicad_ai_assistant.model_client.urlopen",
            return_value=BytesIO(json.dumps(response_body).encode("utf-8")),
        ) as mock_urlopen:
            client.generate("Test prompt.")

        request = mock_urlopen.call_args.args[0]
        self.assertEqual(json.loads(request.data)["max_tokens"], 256)

    def test_generate_with_metadata_returns_finish_reason(self) -> None:
        response_body = {
            "choices": [
                {
                    "message": {"content": "Partial response."},
                    "finish_reason": "length",
                }
            ]
        }
        client = LMStudioClient()

        with patch(
            "archicad_ai_assistant.model_client.urlopen",
            return_value=BytesIO(json.dumps(response_body).encode("utf-8")),
        ):
            result = client.generate_with_metadata("Test prompt.")

        self.assertEqual(result, ("Partial response.", "length"))

    def test_generate_includes_optional_response_format(self) -> None:
        response_body = {"choices": [{"message": {"content": "{}"}}]}
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "example",
                "schema": {"type": "object"},
            },
        }
        client = LMStudioClient()

        with patch(
            "archicad_ai_assistant.model_client.urlopen",
            return_value=BytesIO(json.dumps(response_body).encode("utf-8")),
        ) as mock_urlopen:
            client.generate("Return JSON.", response_format=response_format)

        request = mock_urlopen.call_args.args[0]
        self.assertEqual(
            json.loads(request.data)["response_format"],
            response_format,
        )


if __name__ == "__main__":
    unittest.main()
