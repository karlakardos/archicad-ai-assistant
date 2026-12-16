import json
import unittest
from typing import Any

from archicad_ai_assistant.wall_end_explanation import (
    EXPLANATION_RESPONSE_FORMAT,
    _finding_id,
    explain_wall_end_findings,
)


_SW012_GUID = "1c46c6df-bf89-0d48-87c3-ee3d0618980b"
_BOTTOM_WALL_GUID = "2d4583bb-0115-1c46-9ca1-238de052289e"
_SW013_GUID = "05596ea4-1d52-a64a-a29a-1f5a5e61f424"
_SW005_GUID = "1fb3571b-0892-5a4e-b772-8e1cbdc498d3"


def _geometry_report() -> dict[str, Any]:
    return {
        "tapir_version": "3.0.0",
        "elements": [
            {"guid": _SW012_GUID, "element_id": "SW - 012"},
            {"guid": _BOTTOM_WALL_GUID, "element_id": "SW - 002"},
            {"guid": _SW013_GUID, "element_id": "SW - 013"},
            {"guid": _SW005_GUID, "element_id": "SW - 005"},
        ],
        "wall_end_findings": [
            {
                "source_wall_guid": _SW012_GUID,
                "target_wall_guid": _BOTTOM_WALL_GUID,
                "wall_guids": [_SW012_GUID, _BOTTOM_WALL_GUID],
                "source_endpoint": "begin",
                "endpoint_coordinate": {
                    "x": 6.417451536,
                    "y": 9.398422638,
                    "unit": "m",
                },
                "reason": "wall end close to wall",
                "distance_to_nearest_face_mm": 200.0,
                "nearest_face": "inside_face",
                "nearest_face_coordinate_m": {
                    "x": 6.417451536,
                    "y": 9.198422638,
                },
                "thickness_used_mm": 300.0,
                "thickness_source": "Tapir begThickness/endThickness",
                "close_threshold_mm": 600.0,
                "target_body_side": "left_of_reference_line",
                "status": "needs_review",
            },
            {
                "source_wall_guid": _SW013_GUID,
                "target_wall_guid": _SW005_GUID,
                "wall_guids": [_SW013_GUID, _SW005_GUID],
                "source_endpoint": "begin",
                "endpoint_coordinate": {
                    "x": 8.917451536,
                    "y": 11.898422638,
                    "unit": "m",
                },
                "reason": "reference line ends inside wall",
                "distance_to_nearest_face_mm": 100.0,
                "nearest_face": "outside_face",
                "nearest_face_coordinate_m": {
                    "x": 9.017451536,
                    "y": 11.898422638,
                },
                "thickness_used_mm": 300.0,
                "thickness_source": "Tapir begThickness/endThickness",
                "close_threshold_mm": 600.0,
                "target_body_side": "right_of_reference_line",
                "status": "needs_review",
                "reference_line_angle": {
                    "measurement": "reference_line_angle",
                    "original_value": 90.0,
                    "tolerance": 0.00000002,
                    "unit": "degrees",
                    "wall_guids": [_SW005_GUID, _SW013_GUID],
                    "status": "no_review",
                },
            },
        ],
    }


class FakeModelClient:
    def __init__(
        self,
        raw_responses: str | list[str],
        finish_reasons: str | None | list[str | None] = "stop",
    ) -> None:
        self.raw_responses = (
            [raw_responses] if isinstance(raw_responses, str) else raw_responses
        )
        self.finish_reasons = (
            [finish_reasons]
            if isinstance(finish_reasons, str) or finish_reasons is None
            else finish_reasons
        )
        self.prompts: list[str] = []
        self.response_format: dict[str, object] | None = None

    def generate_with_metadata(
        self,
        prompt: str,
        response_format: dict[str, object] | None = None,
    ) -> tuple[str, str | None]:
        self.prompts.append(prompt)
        self.response_format = response_format
        response_index = min(len(self.prompts) - 1, len(self.raw_responses) - 1)
        finish_index = min(len(self.prompts) - 1, len(self.finish_reasons) - 1)
        return (
            self.raw_responses[response_index],
            self.finish_reasons[finish_index],
        )


class WallEndExplanationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry_report = _geometry_report()
        self.findings = self.geometry_report["wall_end_findings"]
        self.ids = [_finding_id(finding) for finding in self.findings]

    def _entries(self, finding_ids: list[str] | None = None) -> list[dict[str, str]]:
        ids = self.ids if finding_ids is None else finding_ids
        entries = []
        sources_by_id = {
            _finding_id(finding): finding for finding in self.findings
        }
        elements_by_guid = {
            element["guid"]: element
            for element in self.geometry_report["elements"]
        }
        for finding_id in ids:
            source = sources_by_id.get(finding_id)
            if source is None:
                entries.append({
                    "explanation": "This item needs review.",
                    "architect_check": "In Archicad, inspect the endpoint of "
                    "WALL-A against the nearest face of WALL-B.",
                })
                continue
            source_id = elements_by_guid[source["source_wall_guid"]]["element_id"]
            target_id = elements_by_guid[source["target_wall_guid"]]["element_id"]
            entries.append(
                {
                    "explanation": (
                        "Python marked this for review. "
                        f"Distance to face: "
                        f"{source['distance_to_nearest_face_mm']} mm; "
                        f"wall thickness: {source['thickness_used_mm']} mm; "
                        f"threshold: {source['close_threshold_mm']} mm."
                    ),
                    "architect_check": (
                        f"In Archicad, inspect the {source['source_endpoint']} "
                        f"endpoint of {source_id} against the nearest face of "
                        f"{target_id}."
                    ),
                }
            )
        return entries

    def _run_response(self, response: str) -> dict[str, Any]:
        return explain_wall_end_findings(
            self.geometry_report,
            FakeModelClient(response),
        )

    def test_valid_response_is_joined_to_unchanged_python_sources(self) -> None:
        raw_responses = [
            json.dumps({"explanations": self._entries([finding_id])})
            for finding_id in self.ids
        ]
        model = FakeModelClient(raw_responses, ["stop", "stop"])

        with self.assertLogs(
            "archicad_ai_assistant.wall_end_explanation", level="INFO"
        ) as logs:
            result = explain_wall_end_findings(self.geometry_report, model)

        self.assertEqual(result["source_findings"], self.findings)
        self.assertNotIn("finding_id", result["source_findings"][0])
        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["accepted", "accepted"],
        )
        self.assertEqual(
            [item["attempts_needed"] for item in result["finding_results"]],
            [1, 1],
        )
        self.assertEqual(result["validation"]["schema"], "passed")
        self.assertEqual(result["validation"]["source_match"], "passed")
        self.assertEqual(
            result["finding_results"][0]["qwen_validated_result"],
            {"explanations": [self._entries([self.ids[0]])[0]]},
        )
        self.assertEqual(len(result["python_joined_findings"]), 2)
        joined = result["python_joined_findings"][1]
        self.assertEqual(joined["finding_id"], self.ids[1])
        self.assertEqual(joined["source_finding"], self.findings[1])
        self.assertEqual(
            joined["source_finding"]["distance_to_nearest_face_mm"],
            100.0,
        )
        self.assertEqual(
            joined["source_finding"]["wall_guids"],
            [_SW013_GUID, _SW005_GUID],
        )
        self.assertEqual(model.response_format, EXPLANATION_RESPONSE_FORMAT)
        self.assertEqual(len(model.prompts), 2)
        self.assertNotIn(
            "finding_id",
            EXPLANATION_RESPONSE_FORMAT["json_schema"]["schema"]["properties"][
                "explanations"
            ]["items"]["properties"],
        )
        for prompt_index, prompt in enumerate(model.prompts):
            self.assertIn('"threshold": {"value": 600, "unit": "mm"}', prompt)
            self.assertIn("350 mm", prompt)
            self.assertIn("450 mm", prompt)
            self.assertNotIn("reference_line_angle", prompt)
            current_finding = json.loads(
                prompt.rsplit("Current finding data:\n", 1)[1]
            )
            self.assertEqual(
                set(current_finding),
                {
                    "finding_type",
                    "review_basis",
                    "source_wall_name",
                    "target_wall_name",
                    "endpoint",
                    "nearest_face",
                    "distance_to_nearest_face",
                    "wall_thickness",
                    "threshold",
                },
            )
            self.assertNotIn(_SW012_GUID, prompt)
            self.assertNotIn(_BOTTOM_WALL_GUID, prompt)
            self.assertNotIn(_SW013_GUID, prompt)
            self.assertNotIn(_SW005_GUID, prompt)
            self.assertNotIn("endpoint_coordinate", prompt)
            self.assertNotIn("finding_id", prompt)
            self.assertIn("WALL-A", prompt)
            self.assertIn("WALL-B", prompt)
            attempt = result["finding_results"][prompt_index]["attempts"][0]
            self.assertEqual(attempt["finish_reason"], "stop")
        self.assertIn("accepted", logs.output[-1].lower())
        self.assertIn("finish_reason=stop", logs.output[-1])

    def test_malformed_json_is_rejected(self) -> None:
        result = self._run_response("{not valid JSON")

        self.assertEqual(result["validation"]["schema"], "failed")
        self.assertEqual(result["validation"]["source_match"], "failed")
        self.assertEqual(
            [item["attempts_needed"] for item in result["finding_results"]],
            [3, 3],
        )
        self.assertTrue(
            all(item["status"] == "rejected" for item in result["finding_results"])
        )
        self.assertEqual(result["python_joined_findings"], [])

    def test_model_generated_finding_id_is_rejected_by_schema(self) -> None:
        entry = self._entries([self.ids[0]])[0]
        entry["finding_id"] = self.ids[0]
        result = self._run_response(
            json.dumps({"explanations": [entry]})
        )

        self.assertTrue(
            any(
                "finding_id" in attempt["reason"]
                for finding in result["finding_results"]
                for attempt in finding["attempts"]
            )
        )

    def test_multiple_explanations_are_rejected_by_schema(self) -> None:
        entries = self._entries([self.ids[0], self.ids[0]])
        result = self._run_response(json.dumps({"explanations": entries}))

        self.assertTrue(
            any(
                "at most 1 item" in attempt["reason"]
                for finding in result["finding_results"]
                for attempt in finding["attempts"]
            )
        )

    def test_example_placeholders_are_rejected(self) -> None:
        entry = self._entries([self.ids[0]])[0]
        entry["architect_check"] = (
            "In Archicad, inspect the endpoint of WALL-A against the face of WALL-B."
        )
        result = self._run_response(json.dumps({"explanations": [entry]}))

        self.assertTrue(
            any(
                "worked-example placeholder" in attempt["reason"]
                for finding in result["finding_results"]
                for attempt in finding["attempts"]
            )
        )

    def test_prompt_rounds_only_within_existing_mm_tolerance(self) -> None:
        self.findings[0]["distance_to_nearest_face_mm"] = 199.9999999999993
        changed_finding_id = _finding_id(self.findings[0])
        first_entry = self._entries([changed_finding_id])[0]
        first_entry["explanation"] = (
            "This endpoint needs review. Distance to face: 200 mm; "
            "wall thickness: 300 mm; threshold: 600 mm."
        )
        raw_responses = [
            json.dumps({"explanations": [first_entry]}),
            json.dumps({"explanations": [self._entries([self.ids[1]])[0]]}),
        ]
        model = FakeModelClient(raw_responses)

        result = explain_wall_end_findings(self.geometry_report, model)

        first_result = result["finding_results"][0]
        self.assertEqual(
            first_result["qwen_input"]["distance_to_nearest_face"]["value"],
            200,
        )
        self.assertEqual(
            result["source_findings"][0]["distance_to_nearest_face_mm"],
            199.9999999999993,
        )
        self.assertEqual(
            result["source_findings"][0]["distance_to_nearest_face_mm"],
            199.9999999999993,
        )
        self.assertEqual(first_result["status"], "accepted")

    def test_measurement_outside_tolerance_keeps_fraction(self) -> None:
        self.findings[0]["distance_to_nearest_face_mm"] = 200.000003
        changed_finding_id = _finding_id(self.findings[0])
        entry = self._entries([changed_finding_id])[0]
        entry["explanation"] = (
            "This endpoint needs review. Distance to face: 200.000003 mm; "
            "wall thickness: 300.0 mm; threshold: 600.0 mm."
        )
        result = explain_wall_end_findings(
            self.geometry_report,
            FakeModelClient(
                [
                    json.dumps({"explanations": [entry]}),
                    json.dumps({"explanations": [self._entries([self.ids[1]])[0]]}),
                ]
            ),
        )

        self.assertEqual(
            result["finding_results"][0]["qwen_input"][
                "distance_to_nearest_face"
            ]["value"],
            200.000003,
        )
        self.assertEqual(result["finding_results"][0]["status"], "accepted")

    def test_invented_number_is_rejected_and_logged(self) -> None:
        raw_responses = []
        for finding_id in self.ids:
            entry = self._entries([finding_id])[0]
            entry["explanation"] += " The additional measurement is 777 mm."
            raw_responses.append(json.dumps({"explanations": [entry]}))
        model = FakeModelClient(raw_responses)

        with self.assertLogs(
            "archicad_ai_assistant.wall_end_explanation", level="INFO"
        ) as logs:
            result = explain_wall_end_findings(self.geometry_report, model)

        self.assertEqual(result["validation"]["schema"], "passed")
        self.assertEqual(result["validation"]["source_match"], "failed")
        self.assertTrue(
            any(
                "not present in its source measurements" in detail
                for finding in result["finding_results"]
                for attempt in finding["attempts"]
                for detail in [attempt["reason"]]
            )
        )
        self.assertTrue(
            all(item["status"] == "rejected" for item in result["finding_results"])
        )
        self.assertTrue(all("rejected" in log.lower() for log in logs.output))

    def test_missing_measured_number_is_rejected(self) -> None:
        raw_responses = []
        for finding_id in self.ids:
            entry = self._entries([finding_id])[0]
            entry["explanation"] = entry["explanation"].replace(
                "wall thickness: 300.0 mm; ",
                "",
            )
            raw_responses.append(json.dumps({"explanations": [entry]}))

        result = explain_wall_end_findings(
            self.geometry_report,
            FakeModelClient(raw_responses),
        )

        self.assertEqual(result["validation"]["source_match"], "failed")
        self.assertTrue(
            any(
                "missing the exact wall thickness value and unit" in detail
                for finding in result["finding_results"]
                for attempt in finding["attempts"]
                for detail in [attempt["reason"]]
            )
        )
        self.assertTrue(
            all(item["status"] == "rejected" for item in result["finding_results"])
        )

    def test_retry_includes_previous_rejection_reason(self) -> None:
        model = FakeModelClient(
            [
                "{not valid JSON",
                json.dumps({"explanations": self._entries([self.ids[0]])}),
                json.dumps({"explanations": self._entries([self.ids[1]])}),
            ],
            ["length", "stop", "stop"],
        )

        result = explain_wall_end_findings(self.geometry_report, model)

        self.assertEqual(
            [item["attempts_needed"] for item in result["finding_results"]],
            [2, 1],
        )
        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["accepted", "accepted"],
        )
        self.assertIn("Previous rejection feedback:", model.prompts[1])
        self.assertIn("Invalid JSON/schema", model.prompts[1])
        self.assertEqual(
            result["finding_results"][0]["attempts"][0]["finish_reason"],
            "length",
        )
        self.assertEqual(
            result["finding_results"][0]["attempts"][1]["finish_reason"],
            "stop",
        )

    def test_unverified_source_findings_are_not_sent_to_model(self) -> None:
        self.geometry_report["wall_end_findings"].append(
            dict(self.findings[0])
        )
        model = FakeModelClient('{"explanations": []}')

        result = explain_wall_end_findings(self.geometry_report, model)

        self.assertEqual(result["validation"]["schema"], "not_sent")
        self.assertEqual(result["validation"]["source_match"], "failed")
        self.assertEqual(model.prompts, [])


if __name__ == "__main__":
    unittest.main()
