import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

from archicad_ai_assistant.wall_end_explanation import (
    EXPLANATION_RESPONSE_FORMAT,
    _display_angle_value,
    _finding_id,
    _report_completeness,
    build_qc_report,
    explain_fractional_findings,
    explain_wall_end_findings,
    format_qc_report_text,
    repeat_fractional_explanations,
    repeat_wall_end_explanations,
    _write_report_output,
)


_SW012_GUID = "1c46c6df-bf89-0d48-87c3-ee3d0618980b"
_BOTTOM_WALL_GUID = "2d4583bb-0115-1c46-9ca1-238de052289e"
_SW013_GUID = "05596ea4-1d52-a64a-a29a-1f5a5e61f424"
_SW005_GUID = "1fb3571b-0892-5a4e-b772-8e1cbdc498d3"


def _set_inside_wall_geometry(
    report: dict[str, Any],
    angle_degrees: float = 90.0,
    reference_line_on_entry_face: bool = True,
) -> None:
    angle = math.radians(angle_degrees)
    direction = (math.cos(angle), math.sin(angle))
    right_normal = (direction[1], -direction[0])
    entry_center = (8.717451536, 11.898422638)
    outside_center = (
        entry_center[0] + right_normal[0] * 0.3,
        entry_center[1] + right_normal[1] * 0.3,
    )
    face_half_length = 1.5

    def endpoints(center: tuple[float, float]) -> tuple[dict[str, float], dict[str, float]]:
        return (
            {
                "x": center[0] - direction[0] * face_half_length,
                "y": center[1] - direction[1] * face_half_length,
            },
            {
                "x": center[0] + direction[0] * face_half_length,
                "y": center[1] + direction[1] * face_half_length,
            },
        )

    entry_start, entry_end = endpoints(entry_center)
    outside_start, outside_end = endpoints(outside_center)
    endpoint = (
        entry_center[0] + right_normal[0] * 0.2,
        entry_center[1] + right_normal[1] * 0.2,
    )
    source_direction = (
        math.cos(math.radians(80)) * direction[0]
        + math.sin(math.radians(80)) * right_normal[0],
        math.cos(math.radians(80)) * direction[1]
        + math.sin(math.radians(80)) * right_normal[1],
    )
    other_endpoint = (
        endpoint[0] - source_direction[0],
        endpoint[1] - source_direction[1],
    )
    far_normalized = (
        "outside_face" if reference_line_on_entry_face else "inside_face"
    )
    far_direction = 1 if far_normalized == "outside_face" else -1
    nearest_coordinate = {
        "x": endpoint[0] + right_normal[0] * 0.1 * far_direction,
        "y": endpoint[1] + right_normal[1] * 0.1 * far_direction,
    }

    elements = {
        element["guid"]: element for element in report["elements"]
    }
    source_element = elements[_SW013_GUID]
    source_element["start_coordinate"] = {
        "x": endpoint[0],
        "y": endpoint[1],
        "unit": "m",
    }
    source_element["end_coordinate"] = {
        "x": other_endpoint[0],
        "y": other_endpoint[1],
        "unit": "m",
    }
    target_start, target_end = (
        (entry_start, entry_end)
        if reference_line_on_entry_face
        else (outside_start, outside_end)
    )
    target_element = elements[_SW005_GUID]
    target_element["start_coordinate"] = {**target_start, "unit": "m"}
    target_element["end_coordinate"] = {**target_end, "unit": "m"}

    finding = next(
        item
        for item in report["wall_end_findings"]
        if item["source_wall_guid"] == _SW013_GUID
    )
    finding["endpoint_coordinate"] = {
        "x": endpoint[0],
        "y": endpoint[1],
        "unit": "m",
    }
    finding["nearest_face"] = far_normalized
    finding["nearest_face_coordinate_m"] = nearest_coordinate
    finding["distance_to_nearest_face_mm"] = 100.0
    finding["target_body_side"] = (
        "right_of_reference_line"
        if reference_line_on_entry_face
        else "left_of_reference_line"
    )

    report["wall_body_geometry"] = [
        {
            "wall_guid": _SW005_GUID,
            "reference_line_location": (
                "Inside" if reference_line_on_entry_face else "Outside"
            ),
            "outside_side": "right_of_reference_line",
            "body_side": finding["target_body_side"],
            "thickness_at_begin_mm": 300.0,
            "thickness_at_end_mm": 300.0,
            "outside_face_start_m": outside_start,
            "outside_face_end_m": outside_end,
            "inside_face_start_m": entry_start,
            "inside_face_end_m": entry_end,
        }
    ]


def _geometry_report() -> dict[str, Any]:
    report = {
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
    _set_inside_wall_geometry(report)
    return report


def _fractional_geometry_report() -> dict[str, Any]:
    report = _geometry_report()
    report["elements"][0]["review_checks"] = [
        {
            "measurement": "wall_height",
            "original_value": 3100.5,
            "fractional_distance": 0.5,
            "tolerance": 0.000002,
            "unit": "mm",
            "wall_guids": [_SW012_GUID],
            "status": "needs_review",
        }
    ]
    report["angles"] = [
        {
            "measurement": "smaller_junction_angle",
            "original_value": 89.5,
            "fractional_distance": 0.5,
            "tolerance": 0.00000002,
            "unit": "degrees",
            "wall_guids": [_SW012_GUID, _BOTTOM_WALL_GUID],
            "status": "needs_review",
            "junction_type": "endpoint_on_segment",
            "junction_coordinate": {"x": 1.5, "y": 2.5, "unit": "m"},
        }
    ]
    return report


def _fractional_entries() -> list[dict[str, str]]:
    return [
        {
            "explanation": (
                "The wall height is 3100.5 mm. This fractional millimetre "
                "value needs review under the current project rule, not as a "
                "confirmed modelling error."
            ),
            "architect_check": (
                "In Archicad, inspect the height of SW - 012."
            ),
        },
        {
            "explanation": (
                "The smaller undirected angle between the reference lines is "
                "89.5 degrees. This non-integer degree value needs review "
                "under the current project rule. This is not a room interior "
                "angle or a confirmed violation."
            ),
            "architect_check": (
                "In Archicad, inspect the junction of SW - 012 and SW - 002."
            ),
        },
    ]


def _measurement_geometry_report() -> dict[str, Any]:
    report = _fractional_geometry_report()
    length_element = report["elements"][1]
    length_element["coordinate_length_mm"] = 4200.5
    length_element["general_3d_length_mm"] = 6100.0
    length_element["review_checks"] = [
        {
            "measurement": "endpoint_reference_line_length",
            "original_value": 4200.5,
            "fractional_distance": 0.5,
            "tolerance": 0.000002,
            "unit": "mm",
            "wall_guids": [_BOTTOM_WALL_GUID],
            "status": "needs_review",
        }
    ]
    return report


def _measurement_entries() -> list[dict[str, str]]:
    return [
        {
            "explanation": (
                "A fractional millimetre height needs review under the "
                "project rule; it is not a confirmed error."
            ),
            "architect_check": (
                "In Archicad, inspect the height of SW - 012."
            ),
        },
        {
            "explanation": (
                "A fractional degree angle needs review under the project "
                "rule; it is not a confirmed error."
            ),
            "architect_check": (
                "In Archicad, inspect the junction of SW - 012 and SW - 002."
            ),
        },
        {
            "explanation": (
                "A fractional millimetre endpoint-based length needs review "
                "under the project rule; it is not a confirmed error."
            ),
            "architect_check": (
                "In Archicad, inspect the reference-line endpoints of SW - 002."
            ),
        },
    ]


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

    def _entries(
        self,
        finding_ids: list[str] | None = None,
        report: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        report = self.geometry_report if report is None else report
        findings = report["wall_end_findings"]
        ids = (
            [_finding_id(finding) for finding in findings]
            if finding_ids is None
            else finding_ids
        )
        entries = []
        sources_by_id = {
            _finding_id(finding): finding for finding in findings
        }
        elements_by_guid = {
            element["guid"]: element
            for element in report["elements"]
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
            if source["reason"] == "reference line ends inside wall":
                explanation = (
                    "This endpoint needs review. Penetration depth: 200 mm; "
                    "wall thickness: 300 mm."
                )
                target_face = "entry face"
            else:
                explanation = (
                    "Python marked this for review. "
                    f"Distance to face: "
                    f"{source['distance_to_nearest_face_mm']} mm; "
                    f"wall thickness: {source['thickness_used_mm']} mm; "
                    f"threshold: {source['close_threshold_mm']} mm."
                )
                target_face = "nearest face"
            entries.append(
                {
                    "explanation": explanation,
                    "architect_check": (
                        f"In Archicad, inspect the {source['source_endpoint']} "
                        f"endpoint of {source_id} against the {target_face} of "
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
            self.assertIn("350 mm", prompt)
            self.assertIn("450 mm", prompt)
            self.assertNotIn("reference_line_angle", prompt)
            current_finding = json.loads(
                prompt.rsplit("Current finding data:\n", 1)[1]
            )
            if prompt_index == 0:
                self.assertIn('"threshold": {"value": 600, "unit": "mm"}', prompt)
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
            else:
                self.assertNotIn("threshold", current_finding)
                self.assertNotIn("600", json.dumps(current_finding))
                self.assertEqual(
                    set(current_finding),
                    {
                        "finding_type",
                        "review_basis",
                        "source_wall_name",
                        "target_wall_name",
                        "endpoint",
                        "entry_face",
                        "penetration_depth",
                        "wall_thickness",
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
        self.assertEqual(
            result["finding_results"][1]["python_measurements"],
            {
                "definition": (
                    "Perpendicular distance from the source wall endpoint to "
                    "the target wall face on the side of the source wall's "
                    "other endpoint."
                ),
                "entry_face": "inside_face",
                "far_face": "outside_face",
                "penetration_depth_mm": 200.0,
                "wall_thickness_mm": 300.0,
                "remaining_to_far_face_mm": 100.0,
            },
        )
        self.assertEqual(
            result["penetration_depth_definition"],
            result["finding_results"][1]["python_measurements"]["definition"],
        )

    def test_malformed_json_is_rejected(self) -> None:
        result = self._run_response("{not valid JSON")

        self.assertEqual(result["validation"]["schema"], "failed")
        self.assertEqual(result["validation"]["source_match"], "failed")
        self.assertEqual(
            [item["attempts_needed"] for item in result["finding_results"]],
            [3, 3],
        )
        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["rejected", "rejected"],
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

    def test_inside_wall_rejects_threshold_word(self) -> None:
        report = _geometry_report()
        inside_entry = self._entries([self.ids[1]], report)[0]
        inside_entry["explanation"] += " The threshold is not relevant."
        model = FakeModelClient(
            [
                json.dumps({"explanations": self._entries([self.ids[0]], report)}),
                json.dumps({"explanations": [inside_entry]}),
            ]
        )

        result = explain_wall_end_findings(report, model)
        inside_result = result["finding_results"][1]

        self.assertEqual(inside_result["status"], "rejected")
        self.assertTrue(
            all(
                "close-threshold information" in attempt["reason"]
                for attempt in inside_result["attempts"]
            )
        )

    def test_inside_wall_rejects_threshold_value_600(self) -> None:
        report = _geometry_report()
        inside_entry = self._entries([self.ids[1]], report)[0]
        inside_entry["explanation"] += " The value is 600 mm."
        model = FakeModelClient(
            [
                json.dumps({"explanations": self._entries([self.ids[0]], report)}),
                json.dumps({"explanations": [inside_entry]}),
            ]
        )

        result = explain_wall_end_findings(report, model)
        inside_result = result["finding_results"][1]

        self.assertEqual(inside_result["status"], "rejected")
        self.assertTrue(
            all(
                "prohibited close-threshold value" in attempt["reason"]
                for attempt in inside_result["attempts"]
            )
        )

    def test_penetration_is_invariant_to_reference_line_side(self) -> None:
        for reference_line_on_entry_face in (True, False):
            with self.subTest(reference_line_on_entry_face=reference_line_on_entry_face):
                report = _geometry_report()
                _set_inside_wall_geometry(
                    report,
                    reference_line_on_entry_face=reference_line_on_entry_face,
                )
                entries = self._entries(report=report)
                result = explain_wall_end_findings(
                    report,
                    FakeModelClient(
                        [
                            json.dumps({"explanations": [entries[0]]}),
                            json.dumps({"explanations": [entries[1]]}),
                        ]
                    ),
                )

                inside_result = result["finding_results"][1]
                self.assertEqual(
                    inside_result["qwen_input"]["penetration_depth"]["value"],
                    200,
                )
                self.assertEqual(
                    inside_result["qwen_input"]["wall_thickness"]["value"],
                    300,
                )
                self.assertNotIn("threshold", inside_result["qwen_input"])
                self.assertEqual(
                    inside_result["python_measurements"][
                        "remaining_to_far_face_mm"
                    ],
                    100.0,
                )

    def test_penetration_is_perpendicular_at_80_degrees(self) -> None:
        report = _geometry_report()
        _set_inside_wall_geometry(report, angle_degrees=80)
        entries = self._entries(report=report)
        result = explain_wall_end_findings(
            report,
            FakeModelClient(
                [
                    json.dumps({"explanations": [entries[0]]}),
                    json.dumps({"explanations": [entries[1]]}),
                ]
            ),
        )

        measurements = result["finding_results"][1]["python_measurements"]
        self.assertAlmostEqual(measurements["penetration_depth_mm"], 200.0)
        self.assertAlmostEqual(measurements["wall_thickness_mm"], 300.0)
        self.assertAlmostEqual(measurements["remaining_to_far_face_mm"], 100.0)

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
        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["rejected", "rejected"],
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
        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["rejected", "accepted"],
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

    def test_repeat_summary_counts_runs_rejections_and_finish_reasons(self) -> None:
        report = _geometry_report()
        entries = self._entries(report=report)
        invalid_inside = dict(entries[1])
        invalid_inside["explanation"] += " This uses threshold 600 mm."
        model = FakeModelClient(
            [
                json.dumps({"explanations": [entries[0]]}),
                json.dumps({"explanations": [invalid_inside]}),
                json.dumps({"explanations": [invalid_inside]}),
                json.dumps({"explanations": [invalid_inside]}),
                json.dumps({"explanations": [entries[0]]}),
                json.dumps({"explanations": [entries[1]]}),
            ],
            ["stop", "length", "length", "length", "stop", "stop"],
        )

        result = repeat_wall_end_explanations(report, model, repeat_count=2)

        close_summary, inside_summary = result["finding_results"]
        self.assertEqual(
            (close_summary["accepted_count"], close_summary["rejected_count"]),
            (2, 0),
        )
        self.assertEqual(
            (inside_summary["accepted_count"], inside_summary["rejected_count"]),
            (1, 1),
        )
        self.assertEqual(len(inside_summary["rejection_reasons"]), 3)
        self.assertEqual(
            [
                item["value"]
                for item in inside_summary["finish_reason_values"]
            ],
            ["length", "length", "length", "stop"],
        )
        self.assertEqual(result["repeat_count"], 2)

    def test_repeat_default_is_five_runs(self) -> None:
        report = _geometry_report()
        entries = self._entries(report=report)
        valid_responses = [
            json.dumps({"explanations": [entries[0]]}),
            json.dumps({"explanations": [entries[1]]}),
        ] * 5

        result = repeat_wall_end_explanations(
            report,
            FakeModelClient(valid_responses),
        )

        self.assertEqual(result["repeat_count"], 5)
        self.assertEqual(len(result["finding_results"][0]["finish_reason_values"]), 5)
        self.assertEqual(
            [item["accepted_count"] for item in result["finding_results"]],
            [5, 5],
        )

    def test_fractional_height_and_angle_explanations_are_accepted(self) -> None:
        report = _fractional_geometry_report()
        angle_source = report["angles"][0]
        angle_source["original_value"] = 89.88890000040158
        angle_source["fractional_distance"] = abs(89.88890000040158 - 90)
        entries = _fractional_entries()
        entries[1]["explanation"] = (
            "The smaller undirected angle between the reference lines is "
            "89.8889 degrees. This non-integer degree value needs review "
            "under the current project rule. This is not a room interior "
            "angle or a confirmed violation."
        )
        model = FakeModelClient(
            [json.dumps({"explanations": [entry]}) for entry in entries],
            ["stop", "stop"],
        )

        result = explain_fractional_findings(report, model)

        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["accepted", "accepted"],
        )
        self.assertEqual(
            [item["finding_type"] for item in result["finding_results"]],
            ["height", "angle"],
        )
        self.assertEqual(
            [item["finish_reason"] for item in (
                finding["attempts"][0]
                for finding in result["finding_results"]
            )],
            ["stop", "stop"],
        )
        height_input = result["finding_results"][0]["qwen_input"]
        angle_input = result["finding_results"][1]["qwen_input"]
        self.assertEqual(
            set(height_input),
            {"finding_type", "review_basis", "source_wall_name", "height"},
        )
        self.assertEqual(
            set(angle_input),
            {
                "finding_type",
                "review_basis",
                "wall_names",
                "junction_type",
                "angle",
            },
        )
        self.assertEqual(height_input["height"], {"value": 3100.5, "unit": "mm"})
        self.assertEqual(
            angle_input["angle"],
            {"value": 89.8889, "unit": "degrees"},
        )
        self.assertEqual(angle_input["junction_type"], "endpoint_on_segment")
        self.assertIn("smaller undirected angle", angle_input["review_basis"])
        self.assertIn("not a room interior angle", angle_input["review_basis"])
        for prompt in model.prompts:
            self.assertNotIn(_SW012_GUID, prompt)
            self.assertNotIn(_BOTTOM_WALL_GUID, prompt)
            self.assertNotIn(_SW013_GUID, prompt)
            self.assertNotIn(_SW005_GUID, prompt)
            self.assertNotIn("junction_coordinate", prompt)
            self.assertNotIn("finding_id", prompt)
        self.assertEqual(
            report["angles"][0]["original_value"],
            89.88890000040158,
        )
        self.assertEqual(result["python_joined_findings"][1]["finding_id"], _finding_id(
            report["angles"][0]
        ))

    def test_fractional_height_and_angle_need_not_repeat_measurements(self) -> None:
        report = _fractional_geometry_report()
        entries = _fractional_entries()
        entries[0]["explanation"] = "This height needs review."
        entries[1]["explanation"] = "This junction angle needs review."
        result = explain_fractional_findings(
            report,
            FakeModelClient(
                [json.dumps({"explanations": [entry]}) for entry in entries]
            ),
        )

        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["accepted", "accepted"],
        )

    def test_fractional_height_and_angle_reject_invented_measurements(self) -> None:
        report = _fractional_geometry_report()
        entries = _fractional_entries()
        entries[0]["explanation"] += " The height is also 3101 mm."
        entries[1]["explanation"] += " A correction would make it 90 degrees."
        result = explain_fractional_findings(
            report,
            FakeModelClient(
                [json.dumps({"explanations": [entry]}) for entry in entries]
            ),
        )

        self.assertTrue(
            all(item["status"] == "rejected" for item in result["finding_results"])
        )
        self.assertIn(
            "not present in its source measurements",
            result["finding_results"][0]["attempts"][0]["reason"],
        )
        self.assertIn(
            "not present in its source measurements",
            result["finding_results"][1]["attempts"][0]["reason"],
        )

    def test_height_and_angle_actions_must_name_all_source_walls(self) -> None:
        report = _fractional_geometry_report()
        entries = _fractional_entries()
        entries[0]["architect_check"] = (
            "In Archicad, inspect the height of another wall."
        )
        entries[1]["architect_check"] = (
            "In Archicad, inspect the junction of SW - 012 with another wall."
        )
        result = explain_fractional_findings(
            report,
            FakeModelClient(
                [json.dumps({"explanations": [entry]}) for entry in entries]
            ),
        )

        self.assertTrue(
            all(item["status"] == "rejected" for item in result["finding_results"])
        )
        self.assertIn(
            "must name both wall IDs",
            result["finding_results"][0]["attempts"][0]["reason"],
        )
        self.assertIn(
            "must name both wall IDs",
            result["finding_results"][1]["attempts"][0]["reason"],
        )

    def test_angle_claiming_90_degrees_is_required_is_rejected(self) -> None:
        report = _fractional_geometry_report()
        entries = _fractional_entries()
        entries[1]["explanation"] += " A 90 degrees is required."
        result = explain_fractional_findings(
            report,
            FakeModelClient(
                [json.dumps({"explanations": [entry]}) for entry in entries]
            ),
        )

        angle_result = result["finding_results"][1]
        self.assertEqual(angle_result["status"], "rejected")
        self.assertIn(
            "claims that 90 degrees is required",
            angle_result["attempts"][0]["reason"],
        )

    def test_angle_display_removes_only_tolerance_noise(self) -> None:
        tolerance = 0.00000002
        self.assertEqual(
            _display_angle_value(90.00000000000001, tolerance),
            90,
        )
        self.assertEqual(_display_angle_value(90.5, tolerance), 90.5)
        self.assertEqual(
            _display_angle_value(89.88890000040158, tolerance),
            89.8889,
        )
        self.assertEqual(_display_angle_value(90.1111, tolerance), 90.1111)

    def test_python_facts_for_height_angle_and_endpoint_length(self) -> None:
        report = _measurement_geometry_report()
        entries = _measurement_entries()
        model = FakeModelClient(
            [json.dumps({"explanations": [entry]}) for entry in entries]
        )

        result = explain_fractional_findings(
            report,
            model,
            ("height", "angle", "length"),
        )

        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["accepted", "accepted", "accepted"],
        )
        self.assertEqual(
            [item["finding_type"] for item in result["finding_results"]],
            ["height", "angle", "length"],
        )
        joined_by_type = {
            item["finding_type"]: item
            for item in result["finding_results"]
        }
        self.assertEqual(
            joined_by_type["height"]["facts_sentence"],
            "Wall SW - 012 has a height of 3100.5 mm.",
        )
        self.assertEqual(
            joined_by_type["angle"]["facts_sentence"],
            "The smaller angle between the reference lines of SW - 012 and "
            "SW - 002 is 89.5 degrees, not a room interior angle.",
        )
        self.assertEqual(
            joined_by_type["length"]["facts_sentence"],
            "Wall SW - 002 has an endpoint-based reference-line length of "
            "4200.5 mm.",
        )
        self.assertEqual(
            joined_by_type["length"]["qwen_input"][
                "endpoint_reference_line_length"
            ],
            {"value": 4200.5, "unit": "mm"},
        )
        self.assertNotIn(
            "general_3d_length_mm",
            joined_by_type["length"]["qwen_input"],
        )
        self.assertNotIn(
            "General_3DLength",
            json.dumps(joined_by_type["length"]["qwen_input"]),
        )
        self.assertNotIn(
            "6100.0",
            json.dumps(joined_by_type["length"]["qwen_input"]),
        )
        for item in result["finding_results"]:
            self.assertEqual(
                item["wall_guids"],
                item["python_joined_finding"]["wall_guids"],
            )
            self.assertEqual(
                item["facts_sentence"],
                item["python_joined_finding"]["facts_sentence"],
            )
            self.assertEqual(
                item["python_joined_finding"]["source_finding"],
                next(
                    source
                    for source in result["source_findings"]
                    if _finding_id(source) == item["finding_id"]
                ),
            )
        self.assertNotIn("In Archicad", entries[0]["explanation"])
        self.assertEqual(len(model.prompts), 3)

    def test_measurement_findings_reject_unsupplied_numbers(self) -> None:
        report = _measurement_geometry_report()
        entries = _measurement_entries()
        for entry in entries:
            entry["explanation"] += " The additional value is 77.0 mm."
        result = explain_fractional_findings(
            report,
            FakeModelClient(
                [json.dumps({"explanations": [entry]}) for entry in entries]
            ),
            ("height", "angle", "length"),
        )

        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["rejected", "rejected", "rejected"],
        )
        self.assertTrue(
            all(
                "not present in its source measurements"
                in item["attempts"][0]["reason"]
                for item in result["finding_results"]
            )
        )

    def test_measurement_findings_reject_confirmed_error_language(self) -> None:
        report = _measurement_geometry_report()
        entries = _measurement_entries()
        for entry in entries:
            entry["explanation"] = "This is a confirmed modelling error."
        result = explain_fractional_findings(
            report,
            FakeModelClient(
                [json.dumps({"explanations": [entry]}) for entry in entries]
            ),
            ("height", "angle", "length"),
        )

        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["rejected", "rejected", "rejected"],
        )
        self.assertTrue(
            all(
                "confirmed error" in item["attempts"][0]["reason"]
                for item in result["finding_results"]
            )
        )

    def test_measurement_explanation_must_not_start_with_archicad(self) -> None:
        report = _measurement_geometry_report()
        entries = _measurement_entries()
        for entry in entries:
            entry["explanation"] = (
                "In Archicad, this fractional value needs review."
            )
        result = explain_fractional_findings(
            report,
            FakeModelClient(
                [json.dumps({"explanations": [entry]}) for entry in entries]
            ),
            ("height", "angle", "length"),
        )

        self.assertEqual(
            [item["status"] for item in result["finding_results"]],
            ["rejected", "rejected", "rejected"],
        )
        self.assertTrue(
            all(
                "must not start with 'In Archicad'"
                in item["attempts"][0]["reason"]
                for item in result["finding_results"]
            )
        )

    def test_repeat_fractional_explanations_summarizes_all_three_types(self) -> None:
        report = _measurement_geometry_report()
        entries = _measurement_entries()
        valid_responses = [
            json.dumps({"explanations": [entry]})
            for _ in range(5)
            for entry in entries
        ]

        result = repeat_fractional_explanations(
            report,
            FakeModelClient(valid_responses),
            repeat_count=5,
            finding_types=("height", "angle", "length"),
        )

        self.assertEqual(result["repeat_count"], 5)
        self.assertEqual(len(result["finding_results"]), 3)
        self.assertTrue(
            all(
                item["accepted_count"] == 5 and item["rejected_count"] == 0
                for item in result["finding_results"]
            )
        )
        self.assertTrue(
            all(item["facts_sentence"] for item in result["finding_results"])
        )
        self.assertEqual(len(result["source_findings"]), 3)

    def test_qc_report_includes_each_source_review_finding_once(self) -> None:
        geometry_report = _measurement_geometry_report()

        report = build_qc_report(geometry_report)

        source_findings = [
            *geometry_report["wall_end_findings"],
            *geometry_report["angles"],
            *[
                check
                for element in geometry_report["elements"]
                for check in element.get("review_checks", [])
                if check["status"] == "needs_review"
            ],
        ]
        self.assertEqual(report["completeness"]["complete"], True)
        self.assertEqual(
            report["completeness"]["source_finding_count"],
            len(source_findings),
        )
        self.assertEqual(
            report["completeness"]["reported_finding_count"],
            len(source_findings),
        )
        self.assertEqual(
            {row["finding_id"] for row in report["findings"]},
            {_finding_id(source) for source in source_findings},
        )
        self.assertEqual(len(report["findings"]), len(source_findings))
        self.assertTrue(
            all(row["review_status"] == "needs_review" for row in report["findings"])
        )

    def test_missing_or_rejected_explanations_do_not_remove_findings(self) -> None:
        geometry_report = _measurement_geometry_report()
        source_ids = [
            _finding_id(source)
            for source in (
                geometry_report["wall_end_findings"]
                + geometry_report["angles"]
                + [
                    check
                    for element in geometry_report["elements"]
                    for check in element.get("review_checks", [])
                    if check["status"] == "needs_review"
                ]
            )
        ]
        accepted_id, rejected_id = source_ids[:2]
        explanation_result = {
            "python_joined_findings": [
                {
                    "finding_id": accepted_id,
                    "explanation": "This finding needs review.",
                    "architect_check": "In Archicad, inspect the wall.",
                }
            ],
            "finding_results": [
                {
                    "finding_id": accepted_id,
                    "status": "accepted",
                },
                {
                    "finding_id": rejected_id,
                    "status": "rejected",
                    "reasons": [{"reason": "Response did not pass validation."}],
                },
            ],
        }

        report = build_qc_report(geometry_report, explanation_result)

        self.assertEqual(len(report["findings"]), len(source_ids))
        self.assertEqual(report["finding_count"], len(source_ids))
        self.assertEqual(
            report["explanation_availability"],
            {
                "available_count": 1,
                "unavailable_count": len(source_ids) - 1,
                "rejected_count": 1,
            },
        )
        by_id = {row["finding_id"]: row for row in report["findings"]}
        self.assertEqual(
            by_id[accepted_id]["optional_explanation"]["status"],
            "available",
        )
        self.assertEqual(
            by_id[rejected_id]["optional_explanation"]["status"],
            "unavailable",
        )
        self.assertIn(
            "Response did not pass validation.",
            by_id[rejected_id]["optional_explanation"]["reason"],
        )

    def test_duplicate_display_ids_remain_distinct_by_wall_guid(self) -> None:
        geometry_report = _measurement_geometry_report()
        geometry_report["elements"][0]["element_id"] = "DUPLICATE"
        geometry_report["elements"][1]["element_id"] = "DUPLICATE"

        report = build_qc_report(geometry_report)
        duplicate_named_walls = [
            wall
            for row in report["findings"]
            for wall in row["walls"]
            if wall["display_id"] == "DUPLICATE"
        ]

        self.assertGreaterEqual(len(duplicate_named_walls), 2)
        self.assertEqual(
            {wall["guid"] for wall in duplicate_named_walls},
            {_SW012_GUID, _BOTTOM_WALL_GUID},
        )
        self.assertNotEqual(
            _SW012_GUID,
            _BOTTOM_WALL_GUID,
        )
        self.assertTrue(report["completeness"]["complete"])

    def test_shared_angle_is_associated_with_both_walls_but_counted_once(self) -> None:
        geometry_report = _measurement_geometry_report()

        report = build_qc_report(geometry_report)
        angle_id = _finding_id(geometry_report["angles"][0])
        angle_rows = [
            row for row in report["findings"]
            if row["finding_id"] == angle_id
        ]

        self.assertEqual(len(angle_rows), 1)
        self.assertEqual(
            report["overview_by_wall_guid"][_SW012_GUID]["finding_types"],
            [
                {"finding_type": "smaller_junction_angle", "count": 1},
                {"finding_type": "wall_end", "count": 1},
                {"finding_type": "wall_height", "count": 1},
            ],
        )
        self.assertEqual(report["finding_count"], len(report["findings"]))
        for guid in (_SW012_GUID, _BOTTOM_WALL_GUID):
            overview_ids = {
                row["finding_id"]
                for row in report["findings"]
                if guid in row["wall_guids"]
            }
            self.assertIn(angle_id, overview_ids)
        self.assertEqual(report["finding_count"], 5)

    def test_completeness_fails_for_missing_duplicate_and_unexpected_ids(self) -> None:
        cases = [
            (["a", "b"], ["a"]),
            (["a"], ["a", "a"]),
            (["a"], ["a", "unexpected"]),
        ]
        for source_ids, reported_ids in cases:
            with self.subTest(source_ids=source_ids, reported_ids=reported_ids):
                result = _report_completeness(source_ids, reported_ids)
                self.assertFalse(result["complete"])

        missing = _report_completeness(["a", "b"], ["a"])
        duplicate = _report_completeness(["a"], ["a", "a"])
        unexpected = _report_completeness(["a"], ["a", "unexpected"])
        self.assertEqual(missing["missing_finding_ids"], ["b"])
        self.assertEqual(duplicate["duplicate_report_finding_ids"], ["a"])
        self.assertEqual(unexpected["unexpected_report_finding_ids"], ["unexpected"])

    def test_wall_end_roles_and_inside_penetration_are_in_report(self) -> None:
        report = build_qc_report(_measurement_geometry_report())
        close_finding = next(
            row for row in report["findings"]
            if row["reason"] == "wall end close to wall"
        )
        inside_finding = next(
            row for row in report["findings"]
            if row["reason"] == "reference line ends inside wall"
        )

        self.assertEqual(
            (close_finding["ending_wall"]["guid"], close_finding["target_wall"]["guid"]),
            (_SW012_GUID, _BOTTOM_WALL_GUID),
        )
        self.assertEqual(
            (inside_finding["ending_wall"]["guid"], inside_finding["target_wall"]["guid"]),
            (_SW013_GUID, _SW005_GUID),
        )
        self.assertIn("close_threshold", close_finding["measurements"])
        self.assertNotIn("close_threshold", inside_finding["measurements"])
        self.assertAlmostEqual(
            inside_finding["measurements"]["penetration_depth"]["value"],
            200.0,
        )
        self.assertEqual(
            inside_finding["measurements"]["penetration_depth"]["unit"],
            "mm",
        )
        self.assertAlmostEqual(
            inside_finding["measurements"]["remaining_to_far_face"]["value"],
            100.0,
        )
        self.assertEqual(
            inside_finding["measurements"]["remaining_to_far_face"]["unit"],
            "mm",
        )
        self.assertEqual(inside_finding["entry_face"], "inside_face")
        self.assertEqual(inside_finding["far_face"], "outside_face")

    def test_text_report_contains_every_finding_id_and_formats_values(self) -> None:
        geometry_report = _measurement_geometry_report()
        geometry_report["angles"][0]["original_value"] = 89.88890000040158
        geometry_report["wall_end_findings"][0][
            "distance_to_nearest_face_mm"
        ] = 199.999999999
        report = build_qc_report(geometry_report)

        text = format_qc_report_text(report)

        self.assertIn("Findings: 5", text)
        self.assertIn("Completeness: complete", text)
        self.assertIn("Tapir version: 3.0.0", text)
        for finding in report["findings"]:
            self.assertEqual(
                text.count(finding["finding_id"]),
                len(finding["wall_guids"]),
            )
        self.assertIn("200 mm from the inside face", text)
        self.assertIn("penetration depth 200 mm", text)
        self.assertIn("100 mm remaining to the outside face", text)
        self.assertNotIn("face face", text)
        self.assertIn("close threshold 600 mm", text)
        self.assertIn("89.8889 degrees", text)
        inside_id = next(
            row["finding_id"]
            for row in report["findings"]
            if row["reason"] == "reference line ends inside wall"
        )
        inside_lines = [
            line for line in text.splitlines()
            if inside_id in line
        ]
        self.assertEqual(len(inside_lines), 2)
        self.assertTrue(all("threshold" not in line for line in inside_lines))
        self.assertNotRegex(text, r"\d+\.\d{7,}")
        self.assertNotIn("error", text.lower())
        self.assertNotIn("incorrect", text.lower())

    def test_report_output_is_saved_only_inside_repository(self) -> None:
        repository_root = Path(__file__).resolve().parents[1]
        content = "QC report text\n"
        with tempfile.TemporaryDirectory(
            prefix="qc-report-test-",
            dir=repository_root,
        ) as temporary_directory:
            output_path = Path(temporary_directory) / "report.txt"
            saved_path = _write_report_output(str(output_path), content)
            self.assertEqual(saved_path.read_text(encoding="utf-8"), content)
            self.assertTrue(saved_path.is_relative_to(repository_root))

        with tempfile.TemporaryDirectory(prefix="qc-report-outside-") as outside:
            with self.assertRaisesRegex(ValueError, "inside the repository"):
                _write_report_output(
                    str(Path(outside) / "report.txt"),
                    content,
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
