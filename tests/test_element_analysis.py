import json
import unittest
from typing import Any

from archicad_ai_assistant.element_analysis import (
    ANALYSIS_PROPERTY_NAMES,
    analyze_elements,
)


def property_value(
    value_type: str, status: str, value: object = None
) -> dict[str, Any]:
    return {"type": value_type, "status": status, "value": value}


def element(
    guid: str,
    element_id: str,
    element_type: str,
    layer: str,
    thickness: float | None = 0.2,
) -> dict[str, Any]:
    thickness_status = "normal" if thickness is not None else "notAvailable"
    return {
        "guid": guid,
        "type": element_type,
        "properties": {
            "General_ElementID": property_value("string", "normal", element_id),
            "ModelView_LayerName": property_value("string", "normal", layer),
            "General_Height": property_value("length", "normal", 3.0),
            "General_Width": property_value("length", "normal", 0.3),
            "General_Thickness": property_value(
                "length", thickness_status, thickness
            ),
        },
    }


class FakeArchicad:
    def __init__(self, source_data: dict[str, Any]) -> None:
        self.source_data = source_data
        self.requested_properties: list[str] | None = None
        self.requested_limit: int | None = None

    def get_element_properties(
        self, property_names: list[str], limit: int
    ) -> dict[str, Any]:
        self.requested_properties = property_names
        self.requested_limit = limit
        return self.source_data


class FakeModelClient:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.prompt: str | None = None
        self.response_format: dict[str, object] | None = None

    def generate(
        self,
        prompt: str,
        response_format: dict[str, object] | None = None,
    ) -> str:
        self.prompt = prompt
        self.response_format = response_format
        return json.dumps(self.response)


class ElementAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source_data = {
            "total_count": 2,
            "returned_count": 2,
            "truncated": False,
            "elements": [
                element(
                    "wall-guid",
                    "SW - 001",
                    "Wall",
                    "Structural - Bearing",
                ),
                element(
                    "chair-guid",
                    "FU - 001",
                    "Object",
                    "Interior - Furniture ",
                    thickness=None,
                ),
            ],
        }

    def test_analysis_returns_findings_with_resolved_element_ids(self) -> None:
        archicad = FakeArchicad(self.source_data)
        model = FakeModelClient(
            {
                "findings": [
                    {
                        "status": "potential_issue",
                        "affected_refs": ["E1", "E2"],
                        "issue_description": (
                            "The wall and furniture object use different layers."
                        ),
                        "reason": (
                            "This may be intentional, but the supplied data "
                            "does not include layer assignment rules."
                        ),
                        "evidence": [
                            {
                                "element_ref": "E1",
                                "property_name": "ModelView_LayerName",
                                "status": "normal",
                                "value": "Structural - Bearing",
                            },
                            {
                                "element_ref": "E2",
                                "property_name": "ModelView_LayerName",
                                "status": "normal",
                                "value": "Interior - Furniture ",
                            },
                        ],
                    }
                ]
            }
        )

        result = analyze_elements(archicad, model, limit=25)

        self.assertEqual(archicad.requested_properties, ANALYSIS_PROPERTY_NAMES)
        self.assertEqual(archicad.requested_limit, 25)
        self.assertEqual(
            (result["total_count"], result["returned_count"], result["truncated"]),
            (2, 2, False),
        )
        finding = result["findings"][0]
        self.assertEqual(finding["status"], "potential_issue")
        self.assertEqual(
            finding["affected_elements"],
            [
                {"element_id": "SW - 001", "guid": "wall-guid"},
                {"element_id": "FU - 001", "guid": "chair-guid"},
            ],
        )
        self.assertEqual(
            finding["evidence"][1]["value"],
            "Interior - Furniture ",
        )
        self.assertIsNotNone(model.response_format)

    def test_unavailable_values_are_preserved_as_null_in_model_input(self) -> None:
        archicad = FakeArchicad(
            {
                **self.source_data,
                "elements": [self.source_data["elements"][1]],
                "total_count": 1,
                "returned_count": 1,
            }
        )
        model = FakeModelClient({"findings": []})

        analyze_elements(archicad, model)

        self.assertIsNotNone(model.prompt)
        input_data = json.loads(model.prompt.split("Input data:\n", 1)[1])
        thickness = input_data["elements"][0]["properties"]["General_Thickness"]
        self.assertEqual(thickness["status"], "notAvailable")
        self.assertIsNone(thickness["value"])

    def test_rejects_evidence_that_does_not_match_archicad_data(self) -> None:
        archicad = FakeArchicad(self.source_data)
        model = FakeModelClient(
            {
                "findings": [
                    {
                        "status": "potential_issue",
                        "affected_refs": ["E1"],
                        "issue_description": "Unexpected wall thickness.",
                        "reason": "The provided thickness appears inconsistent.",
                        "evidence": [
                            {
                                "element_ref": "E1",
                                "property_name": "General_Thickness",
                                "status": "normal",
                                "value": 999,
                            }
                        ],
                    }
                ]
            }
        )

        with self.assertRaisesRegex(ValueError, "does not match"):
            analyze_elements(archicad, model)

    def test_rejects_unknown_element_references(self) -> None:
        archicad = FakeArchicad(self.source_data)
        model = FakeModelClient(
            {
                "findings": [
                    {
                        "status": "potential_issue",
                        "affected_refs": ["E3"],
                        "issue_description": "Unknown element.",
                        "reason": "This element was not returned by Archicad.",
                        "evidence": [
                            {
                                "element_ref": "E3",
                                "property_name": "ModelView_LayerName",
                                "status": "normal",
                                "value": "Unknown",
                            }
                        ],
                    }
                ]
            }
        )

        with self.assertRaisesRegex(ValueError, "unknown element refs"):
            analyze_elements(archicad, model)

    def test_empty_model_skips_local_model_request(self) -> None:
        archicad = FakeArchicad(
            {
                "total_count": 0,
                "returned_count": 0,
                "truncated": False,
                "elements": [],
            }
        )
        model = FakeModelClient({"findings": []})

        result = analyze_elements(archicad, model)

        self.assertEqual(result["findings"], [])
        self.assertIsNone(model.prompt)


if __name__ == "__main__":
    unittest.main()
