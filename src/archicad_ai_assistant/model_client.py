"""Client for LM Studio's OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

import json
from urllib.request import Request, urlopen


class LMStudioClient:
    """Send a prompt to a model served by LM Studio and return its response."""

    def __init__(
        self,
        model_id: str = "qwen2.5-3b-instruct-mlx",
        base_url: str = "http://localhost:1234/v1",
        timeout: float = 180,
        max_tokens: int = 64,
    ) -> None:
        if not model_id.strip():
            raise ValueError("model_id cannot be empty.")
        if not base_url.strip():
            raise ValueError("base_url cannot be empty.")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero.")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")

        self._model_id = model_id
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_tokens = max_tokens

    def generate(
        self,
        prompt: str,
        response_format: dict[str, object] | None = None,
    ) -> str:
        """Return the assistant response for a single user prompt."""
        content, _ = self.generate_with_metadata(prompt, response_format)
        return content

    def generate_with_metadata(
        self,
        prompt: str,
        response_format: dict[str, object] | None = None,
    ) -> tuple[str, str | None]:
        """Return the assistant response and its completion finish reason."""
        if not prompt.strip():
            raise ValueError("prompt cannot be empty.")

        payload: dict[str, object] = {
            "model": self._model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": self._max_tokens,
            "stream": False,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        request = Request(
            f"{self._base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urlopen(request, timeout=self._timeout) as response:
            result = json.load(response)

        try:
            choice = result["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")
        except (IndexError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "LM Studio returned an unexpected chat completion response."
            ) from exc

        if not isinstance(content, str):
            raise RuntimeError(
                "LM Studio returned a chat completion without text content."
            )

        if finish_reason is not None and not isinstance(finish_reason, str):
            raise RuntimeError(
                "LM Studio returned an invalid chat completion finish reason."
            )

        return content, finish_reason
