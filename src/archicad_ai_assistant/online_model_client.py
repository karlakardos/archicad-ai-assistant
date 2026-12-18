"""Small urllib clients for optional online question-answering providers."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OnlineModelError(RuntimeError):
    """A provider failure with a sanitized, user-safe message."""


def _http_error_message(status: int) -> str:
    if status in {401, 403}:
        return "Online provider authentication failed. Check the API key."
    if status == 429:
        return "Online provider quota or rate limit was reached."
    return f"Online provider request failed (HTTP {status}). Try again later."


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
) -> dict[str, Any]:
    try:
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(request, timeout=120) as response:
            result = json.loads(response.read())
    except HTTPError as exc:
        status = exc.code
        exc.close()
        raise OnlineModelError(_http_error_message(status)) from None
    except (URLError, TimeoutError, OSError):
        raise OnlineModelError(
            "Online provider could not be reached. Check the connection and try again."
        ) from None
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        raise OnlineModelError(
            "Online provider returned an unreadable response."
        ) from None
    except ValueError:
        raise OnlineModelError(
            "Online provider configuration is invalid."
        ) from None

    if not isinstance(result, dict):
        raise OnlineModelError("Online provider returned an unexpected response.")
    return result


def generate_claude(
    prompt: str,
    model: str,
    api_key: str,
) -> str:
    result = _post_json(
        "https://api.anthropic.com/v1/messages",
        {
            "model": model,
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
        },
        {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
    )
    content = result.get("content")
    if not isinstance(content, list):
        raise OnlineModelError("Claude returned an unexpected response.")
    answer = "\n".join(
        block["text"]
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )
    return _safe_answer(answer, api_key)


def generate_groq(
    prompt: str,
    model: str,
    api_key: str,
) -> str:
    result = _post_json(
        "https://api.groq.com/openai/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
        },
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        answer = result["choices"][0]["message"]["content"]
    except (IndexError, KeyError, TypeError):
        raise OnlineModelError("Groq returned an unexpected response.") from None
    if not isinstance(answer, str):
        raise OnlineModelError("Groq returned an unexpected response.")
    return _safe_answer(answer, api_key)


def _safe_answer(answer: str, api_key: str) -> str:
    if not answer.strip():
        raise OnlineModelError("Online provider returned an empty answer.")
    if api_key and api_key in answer:
        raise OnlineModelError(
            "The provider response contained sensitive data and was withheld."
        )
    return answer
