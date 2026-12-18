from __future__ import annotations

import io
import json
import os
import threading
import unittest
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from archicad_ai_assistant.archicad_connection import ArchicadConnectionError
from archicad_ai_assistant.local_ui import LocalUIState, create_server
from archicad_ai_assistant.wall_end_explanation import (
    build_qc_report,
    format_qc_report_text,
)


def _geometry_report() -> dict[str, Any]:
    return {
        "tapir_version": "test-version",
        "elements": [
            {
                "guid": "wall-guid-1",
                "element_id": "SW - 001",
                "review_checks": [
                    {
                        "measurement": "wall_height",
                        "original_value": 3000.5,
                        "fractional_distance": 0.5,
                        "tolerance": 0.000002,
                        "unit": "mm",
                        "wall_guids": ["wall-guid-1"],
                        "status": "needs_review",
                    }
                ],
            },
            {
                "guid": "wall-guid-2",
                "element_id": "SW - 001",
                "review_checks": [
                    {
                        "measurement": "wall_height",
                        "original_value": 3100.5,
                        "fractional_distance": 0.5,
                        "tolerance": 0.000002,
                        "unit": "mm",
                        "wall_guids": ["wall-guid-2"],
                        "status": "needs_review",
                    }
                ],
            },
        ],
        "wall_body_geometry": [],
        "wall_end_findings": [],
        "angles": [],
    }


def _retrieve_fixture(connection: Any) -> dict[str, Any]:
    del connection
    return _geometry_report()


def _make_fake_model(**kwargs: Any) -> FakeChatModel:
    del kwargs
    return FakeChatModel()


class FakeChatModel:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "The report marks this height for review."


@contextmanager
def _running_server(state: LocalUIState) -> Any:
    server = create_server(port=0, state=state)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def _request_json(
    url: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any], bytes]:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"} if payload is not None else {},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urlopen(request, timeout=2) as response:
            body = response.read()
            return response.status, json.loads(body), body
    except HTTPError as error:
        try:
            body = error.read()
            return error.code, json.loads(body), body
        finally:
            error.close()


class LocalUIStateTests(unittest.TestCase):
    def _state(
        self,
        *,
        retrieve: Any = None,
        model_factory: Any = None,
        models_provider: Any = None,
    ) -> LocalUIState:
        return LocalUIState(
            retrieve=retrieve or _retrieve_fixture,
            models_provider=models_provider
            or (lambda: {"available": True, "models": ["local-test"]}),
            model_factory=model_factory or _make_fake_model,
        )

    def test_failed_check_does_not_return_old_report_as_current(self) -> None:
        calls = 0

        def retrieve(_connection: Any) -> dict[str, Any]:
            del _connection
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ArchicadConnectionError("Archicad is unavailable.")
            return _geometry_report()

        state = self._state(retrieve=retrieve)
        successful = state.refresh()
        last_success = successful["last_successful_check"]

        with self.assertRaises(ArchicadConnectionError):
            state.refresh()

        failed = state.snapshot()
        self.assertIsNone(failed["report"])
        self.assertIsNone(failed["report_text"])
        self.assertIsNone(failed["report_time"])
        self.assertEqual(failed["last_successful_check"], last_success)
        self.assertEqual(failed["error"], "Archicad is unavailable.")
        self.assertFalse(failed["checking"])

    def test_report_findings_and_counts_match_python_report_builder(self) -> None:
        geometry_report = _geometry_report()
        expected = build_qc_report(geometry_report)

        def retrieve(connection: Any) -> dict[str, Any]:
            del connection
            return geometry_report

        state = self._state(retrieve=retrieve)

        result = state.refresh()

        self.assertEqual(result["report"], expected)
        self.assertEqual(result["finding_count"], expected["finding_count"])
        self.assertEqual(result["distinct_wall_count"], 2)
        self.assertEqual(result["report_text"], format_qc_report_text(expected))
        self.assertEqual(len(result["report"]["findings"]), 2)
        self.assertEqual(
            {wall["guid"] for row in result["report"]["findings"] for wall in row["walls"]},
            {"wall-guid-1", "wall-guid-2"},
        )

    def test_question_is_rejected_before_successful_check(self) -> None:
        state = self._state()

        with self.assertRaisesRegex(LookupError, "Check the current model"):
            state.answer_question("local-test", "What needs review?")

    def test_answer_includes_model_name_and_report_time(self) -> None:
        model = FakeChatModel()

        def model_factory(**kwargs: Any) -> FakeChatModel:
            del kwargs
            return model

        state = self._state(model_factory=model_factory)
        report_state = state.refresh()

        result = state.answer_question("local-test", "What needs review?")

        self.assertEqual(result["model_name"], "local-test")
        self.assertEqual(result["report_time"], report_state["report_time"])
        self.assertEqual(
            result["disclaimer"],
            "Model answer, not verified by Python",
        )
        self.assertIn(report_state["report_text"], model.prompts[0])

    def test_local_model_factory_configuration_is_unchanged(self) -> None:
        model = FakeChatModel()
        factory_arguments: dict[str, Any] = {}

        def model_factory(**kwargs: Any) -> FakeChatModel:
            factory_arguments.update(kwargs)
            return model

        state = self._state(model_factory=model_factory)
        state.refresh()

        answer = state.answer_question("local-test", "What needs review?")

        self.assertEqual(
            factory_arguments,
            {
                "model_id": "local-test",
                "base_url": "http://localhost:1234/v1",
                "max_tokens": 1024,
            },
        )
        self.assertEqual(answer["provider"], "local")
        self.assertEqual(answer["disclaimer"], "Model answer, not verified by Python")

    def test_online_options_are_disabled_when_key_or_model_is_missing(self) -> None:
        cases = [
            ("claude", {"ANTHROPIC_MODEL": "claude-test"}),
            ("claude", {"ANTHROPIC_API_KEY": "anthropic-secret"}),
            ("groq", {"GROQ_MODEL": "groq-test"}),
            ("groq", {"GROQ_API_KEY": "groq-secret"}),
        ]
        with _running_server(self._state()) as base_url:
            for provider, environment in cases:
                with self.subTest(provider=provider, environment=environment):
                    with patch.dict(os.environ, environment, clear=True):
                        status, data, _ = _request_json(
                            f"{base_url}/api/models"
                        )
                    self.assertEqual(status, 200)
                    self.assertTrue(data["online_providers"][provider]["disabled"])
                    self.assertIsNone(
                        data["online_providers"][provider]["model_name"]
                    )

    def test_server_rejects_online_request_without_confirmation(self) -> None:
        state = self._state()
        state.refresh()
        with _running_server(state) as base_url:
            with patch.dict(
                os.environ,
                {
                    "ANTHROPIC_API_KEY": "anthropic-secret",
                    "ANTHROPIC_MODEL": "claude-test",
                },
                clear=True,
            ), patch(
                "archicad_ai_assistant.online_model_client.urlopen",
                side_effect=AssertionError("online request must not be sent"),
            ):
                status, data, _ = _request_json(
                    f"{base_url}/api/chat",
                    {
                        "model_id": "online:claude",
                        "question": "What needs review?",
                    },
                )
        self.assertEqual(status, 403)
        self.assertIn("synthetic test-model data", data["error"])

    def test_online_models_receive_the_same_report_prompt_as_local(self) -> None:
        local_model = FakeChatModel()

        def model_factory(**kwargs: Any) -> FakeChatModel:
            del kwargs
            return local_model

        state = self._state(model_factory=model_factory)
        report_state = state.refresh()
        local_answer = state.answer_question("local-test", "What needs review?")
        self.assertEqual(local_answer["provider"], "local")
        sent_requests: list[tuple[str, dict[str, Any], Any]] = []

        def fake_urlopen(request: Any, timeout: int) -> io.BytesIO:
            del timeout
            payload = json.loads(request.data)
            sent_requests.append((request.full_url, payload, request))
            if request.full_url.endswith("/messages"):
                response = {"content": [{"type": "text", "text": "Claude test answer"}]}
            else:
                response = {
                    "choices": [
                        {"message": {"content": "Groq test answer"}}
                    ]
                }
            return io.BytesIO(json.dumps(response).encode("utf-8"))

        with _running_server(state) as base_url:
            with patch.dict(
                os.environ,
                {
                    "ANTHROPIC_API_KEY": "anthropic-secret",
                    "ANTHROPIC_MODEL": "claude-test",
                    "GROQ_API_KEY": "groq-secret",
                    "GROQ_MODEL": "groq-test",
                },
                clear=True,
            ), patch(
                "archicad_ai_assistant.online_model_client.urlopen",
                side_effect=fake_urlopen,
            ):
                claude_status, claude, _ = _request_json(
                    f"{base_url}/api/chat",
                    {
                        "model_id": "online:claude",
                        "question": "What needs review?",
                        "synthetic_confirmation": True,
                    },
                )
                groq_status, groq, _ = _request_json(
                    f"{base_url}/api/chat",
                    {
                        "model_id": "online:groq",
                        "question": "What needs review?",
                        "synthetic_confirmation": True,
                    },
                )

        self.assertEqual((claude_status, groq_status), (200, 200))
        self.assertEqual(len(sent_requests), 2)
        for _, payload, _ in sent_requests:
            prompt = (
                payload["messages"][0]["content"]
                if "messages" in payload
                else ""
            )
            self.assertEqual(prompt, local_model.prompts[0])
            self.assertIn(report_state["report_text"], prompt)
        self.assertEqual(claude["provider"], "claude")
        self.assertEqual(groq["provider"], "groq")
        self.assertEqual(claude["model_name"], "claude-test")
        self.assertEqual(groq["model_name"], "groq-test")
        self.assertEqual(claude["report_time"], report_state["report_time"])
        self.assertEqual(groq["report_time"], report_state["report_time"])
        self.assertEqual(
            claude["disclaimer"],
            "Online model answer, not verified by Python",
        )
        self.assertEqual(
            groq["disclaimer"],
            "Online model answer, not verified by Python",
        )
        claude_request = sent_requests[0][2]
        groq_request = sent_requests[1][2]
        self.assertEqual(
            sent_requests[0][0],
            "https://api.anthropic.com/v1/messages",
        )
        self.assertEqual(
            sent_requests[1][0],
            "https://api.groq.com/openai/v1/chat/completions",
        )
        self.assertEqual(
            claude_request.get_header("X-api-key"),
            "anthropic-secret",
        )
        self.assertEqual(
            claude_request.get_header("Anthropic-version"),
            "2023-06-01",
        )
        self.assertEqual(
            groq_request.get_header("Authorization"),
            "Bearer groq-secret",
        )
        self.assertEqual(
            claude_request.get_header("Content-type"),
            "application/json",
        )
        self.assertEqual(
            groq_request.get_header("Content-type"),
            "application/json",
        )

    def test_provider_errors_and_responses_never_expose_api_keys(self) -> None:
        state = self._state()
        state.refresh()
        api_key = "anthropic-private-test-key"
        with _running_server(state) as base_url:
            with patch.dict(
                os.environ,
                {
                    "ANTHROPIC_API_KEY": api_key,
                    "ANTHROPIC_MODEL": "claude-test",
                },
                clear=True,
            ):
                _, _, model_status_body = _request_json(
                    f"{base_url}/api/models"
                )
                self.assertNotIn(api_key.encode(), model_status_body)

                def fake_http_error(request: Any, timeout: int) -> Any:
                    del timeout
                    raise HTTPError(
                        request.full_url,
                        401,
                        "Unauthorized",
                        None,
                        io.BytesIO(api_key.encode()),
                    )

                with patch(
                    "archicad_ai_assistant.online_model_client.urlopen",
                    side_effect=fake_http_error,
                ):
                    status, data, body = _request_json(
                        f"{base_url}/api/chat",
                        {
                            "model_id": "online:claude",
                            "question": "What needs review?",
                            "synthetic_confirmation": True,
                        },
                    )
                self.assertEqual(status, 502)
                self.assertNotIn(api_key, data["error"])
                self.assertNotIn(api_key.encode(), body)
                self.assertIn("authentication failed", data["error"])

                for failure, expected_message in (
                    (
                        HTTPError(
                            "https://api.anthropic.com/v1/messages",
                            429,
                            "Too Many Requests",
                            None,
                            io.BytesIO(api_key.encode()),
                        ),
                        "quota or rate limit",
                    ),
                    (URLError(api_key), "could not be reached"),
                ):
                    with self.subTest(expected_message=expected_message):
                        with patch(
                            "archicad_ai_assistant.online_model_client.urlopen",
                            side_effect=failure,
                        ):
                            status, data, body = _request_json(
                                f"{base_url}/api/chat",
                                {
                                    "model_id": "online:claude",
                                    "question": "What needs review?",
                                    "synthetic_confirmation": True,
                                },
                            )
                        self.assertEqual(status, 502)
                        self.assertIn(expected_message, data["error"])
                        self.assertNotIn(api_key, data["error"])
                        self.assertNotIn(api_key.encode(), body)

                def fake_key_echo(request: Any, timeout: int) -> io.BytesIO:
                    del request, timeout
                    response = {
                        "content": [{"type": "text", "text": api_key}]
                    }
                    return io.BytesIO(json.dumps(response).encode("utf-8"))

                with patch(
                    "archicad_ai_assistant.online_model_client.urlopen",
                    side_effect=fake_key_echo,
                ):
                    status, data, body = _request_json(
                        f"{base_url}/api/chat",
                        {
                            "model_id": "online:claude",
                            "question": "What needs review?",
                            "synthetic_confirmation": True,
                        },
                    )
                self.assertEqual(status, 502)
                self.assertNotIn(api_key, data["error"])
                self.assertNotIn(api_key.encode(), body)

    def test_server_binds_to_ipv4_loopback_only(self) -> None:
        server = create_server(port=0, state=self._state())
        try:
            self.assertEqual(server.server_address[0], "127.0.0.1")
        finally:
            server.server_close()

    def test_http_serves_assets_and_uses_injected_local_providers(self) -> None:
        server = create_server(port=0, state=self._state())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urlopen(f"{base_url}/", timeout=2) as response:
                self.assertIn(b"Archicad", response.read())
            with urlopen(f"{base_url}/app.js", timeout=2) as response:
                self.assertIn(b"/api/check", response.read())
            with urlopen(f"{base_url}/api/models", timeout=2) as response:
                models = json.load(response)
            self.assertEqual(models["models"], ["local-test"])

            request = Request(
                f"{base_url}/api/check",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=2) as response:
                state = json.load(response)
            self.assertEqual(state["report"]["finding_count"], 2)
            self.assertTrue(state["report"]["completeness"]["complete"])
        finally:
            server.shutdown()
            thread.join(timeout=2)
            server.server_close()


if __name__ == "__main__":
    unittest.main()
