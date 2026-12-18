from __future__ import annotations

import json
import threading
import unittest
from typing import Any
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
