"""Explain Python-detected wall findings using the replaceable local model."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol
from urllib.error import URLError

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from archicad_ai_assistant.archicad_connection import (
    ArchicadConnection,
    ArchicadConnectionError,
)
from archicad_ai_assistant.model_client import LMStudioClient
from archicad_ai_assistant.wall_geometry import (
    _CONNECTION_TOLERANCE_M,
    _LENGTH_REVIEW_TOLERANCE_MM,
    TapirUnavailableError,
    meters_to_millimeters,
    retrieve_wall_geometry,
)

logger = logging.getLogger(__name__)

_SW012_GUID = "1c46c6df-bf89-0d48-87c3-ee3d0618980b"
_BOTTOM_WALL_GUID = "2d4583bb-0115-1c46-9ca1-238de052289e"
_SW013_GUID = "05596ea4-1d52-a64a-a29a-1f5a5e61f424"
_SW005_GUID = "1fb3571b-0892-5a4e-b772-8e1cbdc498d3"
_MAX_ATTEMPTS = 3
_EXPECTED_FINDINGS = {
    (_SW012_GUID, _BOTTOM_WALL_GUID): "wall end close to wall",
    (_SW013_GUID, _SW005_GUID): "reference line ends inside wall",
}
_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)
_UNIT_PATTERN = re.compile(r"\s*(mm|m|degrees|°)(?![A-Za-z])", re.IGNORECASE)
_ARCHICAD_ACTION_PATTERN = re.compile(
    r"^\s*In Archicad,\s+inspect\b", re.IGNORECASE
)
_PENETRATION_DEPTH_DEFINITION = (
    "Perpendicular distance from the source wall endpoint to the target wall "
    "face on the side of the source wall's other endpoint."
)
_HEIGHT_PROMPT = """\
Explain why the Python-detected fractional wall height needs review under the
current project rule. Write one short sentence in explanation. Do not start it
with "In Archicad"; do not call the finding a confirmed error.

Write architect_check as one different action beginning "In Archicad, inspect"
and name the supplied wall. Return exactly one JSON explanation matching the
schema. Use only the supplied finding.

Example input:
{{"finding_type":"fractional_wall_height","review_basis":"A fractional millimetre height needs review; it is not a confirmed error.","source_wall_name":"SW - 099","height":{{"value":3100.5,"unit":"mm"}}}}
Example output:
{{"explanations":[{{"explanation":"A fractional millimetre height needs review under the project rule, but it is not a confirmed error.","architect_check":"In Archicad, inspect the height of SW - 099."}}]}}

Previous rejection feedback:
{retry_feedback}

Current finding data:
{input_data}
"""
_ANGLE_PROMPT = """\
Explain why the Python-detected fractional connected-wall angle needs review
under the current project rule. Write one short sentence in explanation. Do not
start it with "In Archicad"; do not call the finding a confirmed error.

Write architect_check as one different action beginning "In Archicad, inspect"
and name both supplied walls. Return exactly one JSON explanation matching the
schema. Use only the supplied finding.

Example input:
{{"finding_type":"connected_wall_angle","review_basis":"A fractional degree angle needs review; it is not a confirmed error.","wall_names":["SW - 098","SW - 099"],"junction_type":"endpoint_to_endpoint","angle":{{"value":89.5,"unit":"degrees"}}}}
Example output:
{{"explanations":[{{"explanation":"A fractional degree angle needs review under the project rule, but it is not a confirmed error.","architect_check":"In Archicad, inspect the junction of SW - 098 and SW - 099."}}]}}

Do not claim that 90 degrees is required, calculate a correction, or judge
whether the angle was intentional.
Previous rejection feedback:
{retry_feedback}

Current finding data:
{input_data}
"""
_LENGTH_PROMPT = """\
Explain why the Python-detected fractional endpoint-based reference-line length
needs review under the current project rule. Write one short sentence in
explanation. Do not start it with "In Archicad"; do not call the finding a
confirmed error.

Write architect_check as one different action beginning "In Archicad, inspect"
and name the supplied wall. Return exactly one JSON explanation matching the
schema. Use only the supplied endpoint-based measurement.

Example input:
{{"finding_type":"fractional_endpoint_reference_line_length","review_basis":"A fractional millimetre endpoint-based reference-line length needs review; it is not a confirmed error.","source_wall_name":"SW - 099","endpoint_reference_line_length":{{"value":4200.5,"unit":"mm"}}}}
Example output:
{{"explanations":[{{"explanation":"A fractional millimetre reference-line length needs review under the project rule, but it is not a confirmed error.","architect_check":"In Archicad, inspect the reference-line endpoints of SW - 099."}}]}}

Previous rejection feedback:
{retry_feedback}

Current finding data:
{input_data}
"""
_ELEMENT_NAME_PATTERN = re.compile(
    r"\b[A-Z]{1,6}\s*-\s*\d+\b",
    re.IGNORECASE,
)
_ANGLE_90_REQUIRED_PATTERN = re.compile(
    r"\b(?:90(?:\.0+)?\s*(?:degrees|°)?\s+(?:is\s+)?"
    r"(?:required|necessary|needed)|"
    r"(?:must|should|needs?\s+to)\s+be\s+(?:exactly\s+)?"
    r"90(?:\.0+)?\s*(?:degrees|°)?)\b",
    re.IGNORECASE,
)
_ANGLE_CORRECTION_PATTERN = re.compile(
    r"\b(?:correct(?:ion)?|adjust(?:ment)?|recalculate|"
    r"(?:change|set|increase|decrease|raise|lower)\s+(?:the\s+)?angle|"
    r"intentional(?:ly)?|design intent)\b",
    re.IGNORECASE,
)
_CONFIRMED_ERROR_PATTERN = re.compile(
    r"\b(?:confirmed|proven)\s+(?:(?:modeling|modelling)\s+)?"
    r"(?:error|violation)\b",
    re.IGNORECASE,
)
_NEGATED_CONFIRMED_ERROR_PATTERN = re.compile(
    r"\bnot\b(?:\s+\w+){0,12}\s+(?:a\s+)?"
    r"(?:confirmed|proven)\s+(?:(?:modeling|modelling)\s+)?"
    r"(?:error|violation)\b",
    re.IGNORECASE,
)

EXPLANATION_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "wall_end_explanations",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "explanations": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "explanation": {"type": "string", "minLength": 1},
                            "architect_check": {"type": "string", "minLength": 1},
                        },
                        "required": ["explanation", "architect_check"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["explanations"],
            "additionalProperties": False,
        },
    },
}

_EXPLANATION_PROMPT = """\
Explain this Python finding in simple language. It needs review; it is not a
confirmed error. Follow review_basis and preserve all supplied measurements
and units. Return one JSON explanation matching the schema.

Use architect_check for one concrete Archicad action. Begin with
"In Archicad, inspect ...". Name the endpoint and both walls. Keep it
different from the explanation.

Worked example (fictional):
{worked_example}

Do not infer causes, design intent, extra findings, or measurements, change
review status, or mention close-threshold information for inside-wall findings.
Do not mention checks whose status is no_review.
Do not use the example placeholders in your answer.

Previous rejection feedback:
{retry_feedback}

Current finding data:
{input_data}
"""

_CLOSE_FINDING_EXAMPLE = """\
Input: distance to face 350 mm; thickness 450 mm; threshold 700 mm.
Output:
{"explanations":[{"explanation":"This endpoint needs review. Its distance to the face is 350 mm; wall thickness is 450 mm; threshold is 700 mm. This is not a confirmed error.","architect_check":"In Archicad, inspect the endpoint of WALL-A against the nearest face of WALL-B."}]}"""
_INSIDE_WALL_EXAMPLE = """\
Input: penetration depth 350 mm; wall thickness 450 mm.
Output:
{"explanations":[{"explanation":"The endpoint penetrates 350 mm into the target wall, which is 450 mm thick. This needs review, not confirmation of an error.","architect_check":"In Archicad, inspect the endpoint of WALL-A against the entry face of WALL-B."}]}"""


class ExplanationModelClient(Protocol):
    def generate_with_metadata(
        self,
        prompt: str,
        response_format: dict[str, object] | None = None,
    ) -> tuple[str, str | None]: ...


class _Explanation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    explanation: str = Field(min_length=1)
    architect_check: str = Field(min_length=1)


class _ExplanationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    explanations: list[_Explanation] = Field(min_length=1, max_length=1)


def _finding_id(source_finding: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        source_finding,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest[:16]


def _finite_number(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{label} must be a finite number.")
    return float(value)


def _rounded_prompt_measurement(value: Any, label: str) -> int | float:
    measurement = _finite_number(value, label)
    nearest_integer = round(measurement)
    if abs(measurement - nearest_integer) <= _LENGTH_REVIEW_TOLERANCE_MM:
        return int(nearest_integer)
    return measurement


def _display_angle_value(value: Any, tolerance: Any) -> int | float:
    angle = _finite_number(value, "angle")
    numerical_tolerance = _finite_number(tolerance, "angle tolerance")
    if numerical_tolerance < 0:
        raise ValueError("angle tolerance must be non-negative.")
    for decimal_places in range(16):
        rounded = round(angle, decimal_places)
        if abs(angle - rounded) <= numerical_tolerance:
            return int(rounded) if rounded.is_integer() else rounded
    return angle


def _coordinate_xy(value: Any, label: str) -> tuple[float, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a coordinate object.")
    return (
        _finite_number(value.get("x"), f"{label}.x"),
        _finite_number(value.get("y"), f"{label}.y"),
    )


def _perpendicular_distance_m(
    point: tuple[float, float],
    face_start: tuple[float, float],
    face_end: tuple[float, float],
    label: str,
) -> float:
    dx = face_end[0] - face_start[0]
    dy = face_end[1] - face_start[1]
    face_length = math.hypot(dx, dy)
    if face_length == 0:
        raise ValueError(f"{label} has zero length.")
    cross_product = dx * (point[1] - face_start[1]) - dy * (
        point[0] - face_start[0]
    )
    return abs(cross_product) / face_length


def _penetration_measurement(
    source_finding: Mapping[str, Any],
    source_element: Mapping[str, Any],
    target_body: Mapping[str, Any],
) -> dict[str, Any]:
    endpoint_name = source_finding.get("source_endpoint")
    if endpoint_name == "begin":
        other_endpoint = source_element.get("end_coordinate")
    elif endpoint_name == "end":
        other_endpoint = source_element.get("start_coordinate")
    else:
        raise ValueError("An inside-wall finding has an invalid source endpoint.")

    endpoint = _coordinate_xy(
        source_finding.get("endpoint_coordinate"),
        "source endpoint",
    )
    other_point = _coordinate_xy(other_endpoint, "source wall's other endpoint")

    face_segments = {
        "outside_face": (
            _coordinate_xy(
                target_body.get("outside_face_start_m"),
                "target outside-face start",
            ),
            _coordinate_xy(
                target_body.get("outside_face_end_m"),
                "target outside-face end",
            ),
        ),
        "inside_face": (
            _coordinate_xy(
                target_body.get("inside_face_start_m"),
                "target inside-face start",
            ),
            _coordinate_xy(
                target_body.get("inside_face_end_m"),
                "target inside-face end",
            ),
        ),
    }
    other_endpoint_distances = {
        face_name: _perpendicular_distance_m(
            other_point,
            face_start,
            face_end,
            face_name,
        )
        for face_name, (face_start, face_end) in face_segments.items()
    }
    if math.isclose(
        other_endpoint_distances["outside_face"],
        other_endpoint_distances["inside_face"],
        rel_tol=0.0,
        abs_tol=_CONNECTION_TOLERANCE_M,
    ):
        raise ValueError(
            "The source wall's other endpoint does not identify a unique "
            "target entry face."
        )

    entry_face = min(other_endpoint_distances, key=other_endpoint_distances.get)
    far_face = (
        "inside_face" if entry_face == "outside_face" else "outside_face"
    )
    entry_start, entry_end = face_segments[entry_face]
    far_start, far_end = face_segments[far_face]
    penetration_depth_mm = meters_to_millimeters(
        _perpendicular_distance_m(
            endpoint,
            entry_start,
            entry_end,
            entry_face,
        )
    )
    remaining_to_far_face_mm = meters_to_millimeters(
        _perpendicular_distance_m(
            endpoint,
            far_start,
            far_end,
            far_face,
        )
    )
    wall_thickness_mm = _finite_number(
        source_finding.get("thickness_used_mm"),
        "thickness_used_mm",
    )
    if penetration_depth_mm > wall_thickness_mm + (
        _CONNECTION_TOLERANCE_M * 1000
    ):
        raise ValueError(
            "The computed penetration depth exceeds the reconstructed wall "
            "thickness."
        )

    return {
        "entry_face": entry_face,
        "far_face": far_face,
        "penetration_depth_mm": penetration_depth_mm,
        "wall_thickness_mm": wall_thickness_mm,
        "remaining_to_far_face_mm": remaining_to_far_face_mm,
    }


def _prepare_model_input(
    geometry_report: Mapping[str, Any],
) -> tuple[
    list[tuple[str, dict[str, Any]]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    source_findings = geometry_report.get("wall_end_findings")
    elements = geometry_report.get("elements")
    if not isinstance(source_findings, list) or len(source_findings) != 2:
        raise ValueError(
            "Expected exactly the two verified wall-end findings; "
            "no model request was made."
        )
    if not isinstance(elements, list):
        raise ValueError("The geometry report has no element identity records.")

    elements_by_guid: dict[str, dict[str, Any]] = {}
    for element in elements:
        if isinstance(element, dict) and isinstance(element.get("guid"), str):
            elements_by_guid[element["guid"]] = element

    body_records = geometry_report.get("wall_body_geometry")
    bodies_by_guid: dict[str, dict[str, Any]] = {}
    if isinstance(body_records, list):
        for body in body_records:
            if isinstance(body, dict) and isinstance(body.get("wall_guid"), str):
                bodies_by_guid[body["wall_guid"]] = body

    model_records: list[tuple[str, dict[str, Any]]] = []
    sources_by_id: dict[str, dict[str, Any]] = {}
    measurements_by_id: dict[str, dict[str, Any]] = {}
    found_expected: set[tuple[str, str]] = set()
    for source_finding in source_findings:
        if not isinstance(source_finding, dict):
            raise ValueError("A source wall-end finding is malformed.")
        if source_finding.get("status") != "needs_review":
            raise ValueError("Only needs_review findings may be explained.")

        source_guid = source_finding.get("source_wall_guid")
        target_guid = source_finding.get("target_wall_guid")
        pair = (source_guid, target_guid)
        expected_reason = _EXPECTED_FINDINGS.get(pair)
        if expected_reason is None or source_finding.get("reason") != expected_reason:
            raise ValueError(
                "A finding is outside the two verified wall-end cases; "
                "no model request was made."
            )
        if pair in found_expected:
            raise ValueError("A verified wall-end case appears more than once.")
        found_expected.add(pair)

        source_element = elements_by_guid.get(source_guid)
        target_element = elements_by_guid.get(target_guid)
        if source_element is None or target_element is None:
            raise ValueError("A finding's wall GUID is missing from source elements.")
        source_id = source_element.get("element_id")
        target_id = target_element.get("element_id")
        if not isinstance(source_id, str) or not isinstance(target_id, str):
            raise ValueError("A source or target wall has no display element ID.")

        finding_id = _finding_id(source_finding)
        if finding_id in sources_by_id:
            raise ValueError("Python generated a duplicate finding_id.")

        common_record: dict[str, Any] = {
            "finding_type": source_finding["reason"],
            "review_basis": (
                "The endpoint lies inside the target wall body and needs "
                "review for its penetration depth."
                if source_finding["reason"] == "reference line ends inside wall"
                else (
                    "The endpoint is outside or on the target wall body, and "
                    "its distance to the nearest face is below the close "
                    "threshold."
                )
            ),
            "source_wall_name": source_id,
            "target_wall_name": target_id,
            "endpoint": source_finding["source_endpoint"],
        }
        if source_finding["reason"] == "reference line ends inside wall":
            target_body = bodies_by_guid.get(target_guid)
            if target_body is None:
                raise ValueError(
                    "An inside-wall finding has no reconstructed target body."
                )
            penetration = _penetration_measurement(
                source_finding,
                source_element,
                target_body,
            )
            record = {
                **common_record,
                "entry_face": penetration["entry_face"],
                "penetration_depth": {
                    "value": _rounded_prompt_measurement(
                        penetration["penetration_depth_mm"],
                        "penetration_depth_mm",
                    ),
                    "unit": "mm",
                },
                "wall_thickness": {
                    "value": _rounded_prompt_measurement(
                        penetration["wall_thickness_mm"],
                        "wall_thickness_mm",
                    ),
                    "unit": "mm",
                },
            }
            measurements_by_id[finding_id] = {
                "definition": _PENETRATION_DEPTH_DEFINITION,
                "entry_face": penetration["entry_face"],
                "far_face": penetration["far_face"],
                "penetration_depth_mm": _rounded_prompt_measurement(
                    penetration["penetration_depth_mm"],
                    "penetration_depth_mm",
                ),
                "wall_thickness_mm": penetration["wall_thickness_mm"],
                "remaining_to_far_face_mm": _rounded_prompt_measurement(
                    penetration["remaining_to_far_face_mm"],
                    "remaining_to_far_face_mm",
                ),
            }
        else:
            record = {
                **common_record,
                "nearest_face": source_finding["nearest_face"],
                "distance_to_nearest_face": {
                    "value": _rounded_prompt_measurement(
                        source_finding["distance_to_nearest_face_mm"],
                        "distance_to_nearest_face_mm",
                    ),
                    "unit": "mm",
                },
                "wall_thickness": {
                    "value": _rounded_prompt_measurement(
                        source_finding["thickness_used_mm"],
                        "thickness_used_mm",
                    ),
                    "unit": "mm",
                },
                "threshold": {
                    "value": _rounded_prompt_measurement(
                        source_finding["close_threshold_mm"],
                        "close_threshold_mm",
                    ),
                    "unit": "mm",
                },
            }
        model_records.append((finding_id, record))
        sources_by_id[finding_id] = source_finding

    if found_expected != set(_EXPECTED_FINDINGS):
        raise ValueError(
            "The geometry report does not contain both verified wall-end cases; "
            "no model request was made."
        )
    return model_records, sources_by_id, measurements_by_id


def _prepare_measurement_model_input(
    geometry_report: Mapping[str, Any],
    finding_types: set[str],
) -> tuple[list[tuple[str, str, dict[str, Any]]], dict[str, dict[str, Any]]]:
    elements = geometry_report.get("elements")
    if not isinstance(elements, list):
        raise ValueError("The geometry report has no element identity records.")

    elements_by_guid: dict[str, dict[str, Any]] = {}
    for element in elements:
        if isinstance(element, dict) and isinstance(element.get("guid"), str):
            elements_by_guid[element["guid"]] = element

    records: list[tuple[str, str, dict[str, Any]]] = []
    sources_by_id: dict[str, dict[str, Any]] = {}

    def add_source(
        kind: str,
        source_finding: dict[str, Any],
        record: dict[str, Any],
    ) -> None:
        finding_id = _finding_id(source_finding)
        if finding_id in sources_by_id:
            raise ValueError("Python generated a duplicate finding_id.")
        records.append((finding_id, kind, record))
        sources_by_id[finding_id] = source_finding

    if "height" in finding_types:
        for element in elements:
            if not isinstance(element, dict):
                raise ValueError("An element identity record is malformed.")
            guid = element.get("guid")
            element_id = element.get("element_id")
            if not isinstance(guid, str):
                continue
            checks = element.get("review_checks", [])
            if not isinstance(checks, list):
                raise ValueError(f"Review checks for wall {guid} are malformed.")
            for check in checks:
                if (
                    not isinstance(check, dict)
                    or check.get("measurement") != "wall_height"
                    or check.get("status") != "needs_review"
                ):
                    continue
                if not isinstance(element_id, str) or not element_id.strip():
                    raise ValueError(
                        f"Wall {guid} has no display ID for its height finding."
                    )
                if check.get("wall_guids") != [guid]:
                    raise ValueError(
                        f"Height finding for wall {guid} has mismatched source IDs."
                    )
                value = _finite_number(check.get("original_value"), "height")
                if check.get("unit") != "mm":
                    raise ValueError("A wall-height finding must use millimetres.")
                record = {
                    "finding_type": "fractional_wall_height",
                    "review_basis": (
                        "This fractional millimetre wall height needs review "
                        "under the current project rule; it is not a confirmed "
                        "modelling error."
                    ),
                    "source_wall_name": element_id.strip(),
                    "height": {"value": value, "unit": "mm"},
                }
                add_source("height", check, record)

    if "length" in finding_types:
        for element in elements:
            if not isinstance(element, dict):
                raise ValueError("An element identity record is malformed.")
            guid = element.get("guid")
            element_id = element.get("element_id")
            if not isinstance(guid, str):
                continue
            checks = element.get("review_checks", [])
            if not isinstance(checks, list):
                raise ValueError(f"Review checks for wall {guid} are malformed.")
            for check in checks:
                if (
                    not isinstance(check, dict)
                    or check.get("measurement")
                    != "endpoint_reference_line_length"
                    or check.get("status") != "needs_review"
                ):
                    continue
                if not isinstance(element_id, str) or not element_id.strip():
                    raise ValueError(
                        f"Wall {guid} has no display ID for its length finding."
                    )
                if check.get("wall_guids") != [guid]:
                    raise ValueError(
                        f"Length finding for wall {guid} has mismatched source IDs."
                    )
                value = _finite_number(
                    check.get("original_value"),
                    "endpoint-based reference-line length",
                )
                if check.get("unit") != "mm":
                    raise ValueError(
                        "An endpoint-based reference-line length must use mm."
                    )
                record = {
                    "finding_type": "fractional_endpoint_reference_line_length",
                    "review_basis": (
                        "This fractional millimetre endpoint-based "
                        "reference-line length needs review under the current "
                        "project rule; it is not a confirmed error."
                    ),
                    "source_wall_name": element_id.strip(),
                    "endpoint_reference_line_length": {
                        "value": value,
                        "unit": "mm",
                    },
                }
                add_source("length", check, record)

    if "angle" in finding_types:
        angles = geometry_report.get("angles")
        if not isinstance(angles, list):
            raise ValueError("The geometry report has no angle findings.")
        for source_finding in angles:
            if (
                not isinstance(source_finding, dict)
                or source_finding.get("measurement") != "smaller_junction_angle"
                or source_finding.get("status") != "needs_review"
            ):
                continue
            wall_guids = source_finding.get("wall_guids")
            if not isinstance(wall_guids, list) or len(wall_guids) != 2:
                raise ValueError("A connected-wall angle must identify two walls.")
            wall_names: list[str] = []
            for guid in wall_guids:
                element = elements_by_guid.get(guid)
                element_id = element.get("element_id") if element else None
                if not isinstance(element_id, str) or not element_id.strip():
                    raise ValueError(
                        f"Angle finding wall {guid!r} has no display ID."
                    )
                wall_names.append(element_id.strip())
            if len(set(wall_guids)) != 2:
                raise ValueError("A connected-wall angle repeats a wall GUID.")
            if source_finding.get("unit") != "degrees":
                raise ValueError("A connected-wall angle must use degrees.")
            value = _finite_number(
                source_finding.get("original_value"),
                "connected-wall angle",
            )
            displayed_value = _display_angle_value(
                value,
                source_finding.get("tolerance"),
            )
            junction_type = source_finding.get("junction_type")
            if not isinstance(junction_type, str) or not junction_type:
                raise ValueError("A connected-wall angle has no junction type.")
            record = {
                "finding_type": "connected_wall_angle",
                "review_basis": (
                    "This is the smaller undirected angle between the two "
                    "connected wall reference lines, not a room interior "
                    "angle. Its non-integer degree value needs review under "
                    "the current project rule; it is not a confirmed violation."
                ),
                "wall_names": wall_names,
                "junction_type": junction_type,
                "angle": {
                    "value": displayed_value,
                    "unit": "degrees",
                },
            }
            add_source("angle", source_finding, record)

    return records, sources_by_id


def _python_facts_sentence(
    finding_kind: str,
    record: Mapping[str, Any],
    source_finding: Mapping[str, Any],
) -> str:
    source_value = _finite_number(
        source_finding.get("original_value"),
        f"{finding_kind} source value",
    )
    source_unit = source_finding.get("unit")
    if finding_kind == "height":
        return (
            f"Wall {record['source_wall_name']} has a height of "
            f"{source_value} {source_unit}."
        )
    if finding_kind == "length":
        return (
            f"Wall {record['source_wall_name']} has an endpoint-based "
            f"reference-line length of {source_value} {source_unit}."
        )
    if finding_kind == "angle":
        wall_names = record["wall_names"]
        return (
            f"The smaller angle between the reference lines of "
            f"{wall_names[0]} and {wall_names[1]} is "
            f"{source_value} {source_unit}, not a room interior angle."
        )
    raise ValueError(f"Unsupported Python facts type: {finding_kind!r}")


def _compare_explanations(
    response: _ExplanationResponse,
    record: dict[str, Any],
    finding_id: str,
    finding_kind: str = "wall_end",
) -> list[str]:
    item = response.explanations[0]
    return _validate_explanation_text(item, record, finding_id, finding_kind)


def _mask_source_identifiers(text: str, record: Mapping[str, Any]) -> str:
    masked = text
    for wall_name in _record_wall_names(record):
        pattern = _display_id_pattern(wall_name)
        if pattern:
            masked = re.sub(pattern, " ", masked, flags=re.IGNORECASE)
    return masked


def _record_wall_names(record: Mapping[str, Any]) -> list[str]:
    names = record.get("wall_names")
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return names
    source_name = record.get("source_wall_name")
    target_name = record.get("target_wall_name")
    if isinstance(source_name, str):
        return (
            [source_name, target_name]
            if isinstance(target_name, str)
            else [source_name]
        )
    return []


def _display_id_pattern(display_id: str) -> str:
    return r"\s*".join(
        re.escape(part) for part in display_id.split()
    )


def _number_mentions(
    text: str,
    record: Mapping[str, Any],
) -> list[tuple[Decimal, str | None]]:
    masked = _mask_source_identifiers(text, record)
    mentions: list[tuple[Decimal, str | None]] = []
    for match in _NUMBER_PATTERN.finditer(masked):
        try:
            value = Decimal(match.group())
        except InvalidOperation:
            continue
        unit_match = _UNIT_PATTERN.match(masked[match.end() :])
        unit = unit_match.group(1).lower() if unit_match else None
        mentions.append((value, unit))
    return mentions


def _validate_explanation_text(
    item: _Explanation,
    record: Mapping[str, Any],
    finding_id: str,
    finding_kind: str = "wall_end",
) -> list[str]:
    errors: list[str] = []
    combined_text = f"{item.explanation} {item.architect_check}"
    is_model_measurement = finding_kind in {"height", "angle", "length"}
    if finding_kind != "angle" and re.search(
        r"\bangle\b", combined_text, re.IGNORECASE
    ):
        errors.append(
            f"Explanation {finding_id!r} mentions an unrelated angle check."
        )
    if re.search(r"\bno[_ -]?review\b", combined_text, re.IGNORECASE):
        errors.append(
            f"Explanation {finding_id!r} mentions a separate no_review check."
        )
    if re.search(r"\bWALL-[AB]\b", combined_text, re.IGNORECASE):
        errors.append(
            f"Explanation {finding_id!r} contains a worked-example placeholder."
        )
    if finding_kind == "angle" and re.search(
        _ANGLE_90_REQUIRED_PATTERN,
        combined_text,
    ):
        errors.append(
            f"Explanation {finding_id!r} claims that 90 degrees is required."
        )
    if finding_kind == "angle" and re.search(
        _ANGLE_CORRECTION_PATTERN,
        combined_text,
    ):
        errors.append(
            f"Explanation {finding_id!r} calculates or recommends an "
            "angle correction or judges design intent."
        )
    if is_model_measurement and re.match(
        r"\s*In\s+Archicad\b",
        item.explanation,
        re.IGNORECASE,
    ):
        errors.append(
            f"Explanation {finding_id!r} must not start with 'In Archicad'."
        )
    if is_model_measurement:
        unnegated_text = _NEGATED_CONFIRMED_ERROR_PATTERN.sub(
            " ",
            combined_text,
        )
        if _CONFIRMED_ERROR_PATTERN.search(unnegated_text):
            errors.append(
                f"Explanation {finding_id!r} presents the finding as a "
                "confirmed error."
            )

    is_inside_wall = finding_kind == "wall_end" and "penetration_depth" in record
    combined_mentions = _number_mentions(combined_text, record)
    if is_inside_wall and re.search(r"\bthreshold\b", combined_text, re.IGNORECASE):
        errors.append(
            f"Explanation {finding_id!r} mentions prohibited close-threshold "
            "information for an inside-wall finding."
        )
    if is_inside_wall and any(
        value == Decimal("600") for value, _ in combined_mentions
    ):
        errors.append(
            f"Explanation {finding_id!r} contains the prohibited "
            "close-threshold value for an inside-wall finding."
        )

    explanation_mentions = _number_mentions(item.explanation, record)
    if finding_kind == "height":
        height = record["height"]
        expected_measurements = [
            (Decimal(str(height["value"])), height["unit"], "wall height")
        ]
    elif finding_kind == "angle":
        angle = record["angle"]
        expected_measurements = [
            (Decimal(str(angle["value"])), angle["unit"], "angle")
        ]
    elif finding_kind == "length":
        length = record["endpoint_reference_line_length"]
        expected_measurements = [
            (
                Decimal(str(length["value"])),
                length["unit"],
                "endpoint-based reference-line length",
            )
        ]
    elif is_inside_wall:
        expected_measurements = [
            (
                Decimal(str(record["penetration_depth"]["value"])),
                "mm",
                "penetration depth",
            ),
            (
                Decimal(str(record["wall_thickness"]["value"])),
                "mm",
                "wall thickness",
            ),
        ]
    else:
        expected_measurements = [
            (
                Decimal(str(record["distance_to_nearest_face"]["value"])),
                "mm",
                "distance to face",
            ),
            (
                Decimal(str(record["wall_thickness"]["value"])),
                "mm",
                "wall thickness",
            ),
            (
                Decimal(str(record["threshold"]["value"])),
                "mm",
                "threshold",
            ),
        ]
    allowed_values = {value for value, _, _ in expected_measurements}
    mentions_to_check = (
        combined_mentions if is_model_measurement else explanation_mentions
    )
    for value, unit in mentions_to_check:
        if value not in allowed_values:
            errors.append(
                f"Explanation {finding_id!r} contains a number "
                f"({value}) not present in its source measurements."
            )
        elif not is_model_measurement and unit != expected_measurements[0][1] and not (
            expected_measurements[0][1] == "degrees" and unit == "°"
        ):
            errors.append(
                f"Explanation {finding_id!r} must state each measurement "
                f"with its source unit {expected_measurements[0][1]!r}."
            )
    if not is_model_measurement:
        for expected_value, expected_unit, label in expected_measurements:
            if (expected_value, expected_unit) not in explanation_mentions:
                errors.append(
                    f"Explanation {finding_id!r} is missing the exact "
                    f"{label} value and unit ({expected_value} {expected_unit})."
                )

    check_mentions = _number_mentions(item.architect_check, record)
    if check_mentions and not is_model_measurement:
        errors.append(
            f"architect_check for {finding_id!r} must not repeat "
            "numeric measurements."
        )
    if not _ARCHICAD_ACTION_PATTERN.match(item.architect_check):
        errors.append(
            f"architect_check for {finding_id!r} must begin with "
            "'In Archicad, inspect' and describe a concrete action."
        )
    wall_names = _record_wall_names(record)
    text_to_check = (
        combined_text
        if is_model_measurement
        else item.architect_check
    )
    masked_text = _mask_source_identifiers(text_to_check, record)
    if _ELEMENT_NAME_PATTERN.search(masked_text):
        errors.append(
            f"Explanation {finding_id!r} names an element not present in its "
            "Python source."
        )
    for wall_name in wall_names:
        if not re.search(
            _display_id_pattern(wall_name),
            item.architect_check,
            re.IGNORECASE,
        ):
            errors.append(
                f"architect_check for {finding_id!r} must name both "
                "wall IDs from Python."
            )
    if finding_kind == "height" and not re.search(
        r"\bheight\b", item.architect_check, re.IGNORECASE
    ):
        errors.append(
            f"architect_check for {finding_id!r} must suggest inspecting "
            "the wall height."
        )
    elif finding_kind == "angle":
        if not re.search(r"\bneeds?\s+review\b", item.explanation, re.IGNORECASE):
            errors.append(
                f"Explanation {finding_id!r} must describe the fractional "
                "angle as needing review."
            )
        if not re.search(r"\bjunction\b", item.architect_check, re.IGNORECASE):
            errors.append(
                f"architect_check for {finding_id!r} must identify the "
                "connected-wall junction."
            )
    elif finding_kind in {"height", "length"}:
        if not re.search(r"\bneeds?\s+review\b", item.explanation, re.IGNORECASE):
            errors.append(
                f"Explanation {finding_id!r} must describe the fractional "
                f"{finding_kind} as needing review."
            )
    elif finding_kind == "wall_end":
        if not re.search(r"\bendpoint\b", item.architect_check, re.IGNORECASE):
            errors.append(
                f"architect_check for {finding_id!r} must identify the endpoint."
            )
        if not re.search(
            r"\b(?:face|reference line)\b",
            item.architect_check,
            re.IGNORECASE,
        ):
            errors.append(
                f"architect_check for {finding_id!r} must name the target "
                "face or reference line."
            )
    normalized_explanation = re.sub(
        r"\W+", " ", item.explanation.casefold()
    ).strip()
    normalized_check = re.sub(
        r"\W+", " ", item.architect_check.casefold()
    ).strip()
    if normalized_explanation == normalized_check:
        errors.append(
            f"architect_check for {finding_id!r} repeats the explanation."
        )
    return errors


def explain_geometry_findings(
    geometry_report: Mapping[str, Any],
    model_client: ExplanationModelClient,
    finding_types: set[str],
) -> dict[str, Any]:
    """Explain selected Python findings and join text to their source data."""
    source_findings: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "tapir_version": geometry_report.get("tapir_version"),
        "source_findings": source_findings,
        "finding_results": [],
        "python_joined_findings": [],
        "validation": {
            "schema": "not_checked",
            "source_match": "not_checked",
            "details": None,
        },
    }

    try:
        if not finding_types or finding_types - {
            "wall_end",
            "height",
            "angle",
            "length",
        }:
            raise ValueError("Unsupported or empty finding type selection.")
        model_records: list[tuple[str, str, dict[str, Any]]] = []
        sources_by_id: dict[str, dict[str, Any]] = {}
        measurements_by_id: dict[str, dict[str, Any]] = {}
        if "wall_end" in finding_types:
            wall_end_records, wall_end_sources, measurements_by_id = (
                _prepare_model_input(geometry_report)
            )
            model_records.extend(
                (finding_id, "wall_end", record)
                for finding_id, record in wall_end_records
            )
            sources_by_id.update(wall_end_sources)
            result["penetration_depth_definition"] = (
                _PENETRATION_DEPTH_DEFINITION
            )
        measurement_types = finding_types & {"height", "angle", "length"}
        if measurement_types:
            measurement_records, measurement_sources = (
                _prepare_measurement_model_input(
                    geometry_report,
                    measurement_types,
                )
            )
            type_order = {"height": 0, "angle": 1, "length": 2}
            measurement_records.sort(key=lambda item: type_order[item[1]])
            model_records.extend(measurement_records)
            sources_by_id.update(measurement_sources)
        source_findings = [
            sources_by_id[finding_id]
            for finding_id, _, _ in model_records
        ]
        result["source_findings"] = source_findings
        if not model_records:
            result["validation"] = {
                "schema": "not_sent",
                "source_match": "passed",
                "details": "No needs_review findings were available for the selection.",
            }
            return result
    except (KeyError, TypeError, ValueError) as exc:
        logger.info("Finding explanation not sent: %s", exc)
        result["validation"] = {
            "schema": "not_sent",
            "source_match": "failed",
            "details": str(exc),
        }
        return result

    joined_findings: list[dict[str, Any]] = []
    overall_errors: list[dict[str, Any]] = []
    for finding_id, finding_kind, record in model_records:
        previous_rejection_reason = "None; this is the first attempt."
        attempts: list[dict[str, Any]] = []
        accepted_result: dict[str, Any] | None = None

        for attempt_number in range(1, _MAX_ATTEMPTS + 1):
            input_data = json.dumps(record, ensure_ascii=False, allow_nan=False)
            if finding_kind == "height":
                prompt = _HEIGHT_PROMPT.format(
                    retry_feedback=previous_rejection_reason,
                    input_data=input_data,
                )
            elif finding_kind == "angle":
                prompt = _ANGLE_PROMPT.format(
                    retry_feedback=previous_rejection_reason,
                    input_data=input_data,
                )
            elif finding_kind == "length":
                prompt = _LENGTH_PROMPT.format(
                    retry_feedback=previous_rejection_reason,
                    input_data=input_data,
                )
            else:
                prompt = _EXPLANATION_PROMPT.format(
                    worked_example=(
                        _INSIDE_WALL_EXAMPLE
                        if "penetration_depth" in record
                        else _CLOSE_FINDING_EXAMPLE
                    ),
                    retry_feedback=previous_rejection_reason,
                    input_data=input_data,
                )
            try:
                raw_response, finish_reason = model_client.generate_with_metadata(
                    prompt,
                    response_format=EXPLANATION_RESPONSE_FORMAT,
                )
            except (URLError, TimeoutError, RuntimeError) as exc:
                finish_reason = None
                reason = f"Model request failed: {exc}"
                attempt_result = {
                    "attempt": attempt_number,
                    "status": "rejected",
                    "reason": reason,
                    "schema": "not_received",
                    "finish_reason": finish_reason,
                    "qwen_raw_response": None,
                    "qwen_schema_output": None,
                }
            else:
                try:
                    response = _ExplanationResponse.model_validate_json(
                        raw_response
                    )
                except ValidationError as exc:
                    reason = f"Invalid JSON/schema: {exc}"
                    attempt_result = {
                        "attempt": attempt_number,
                        "status": "rejected",
                        "reason": reason,
                        "schema": "failed",
                        "finish_reason": finish_reason,
                        "qwen_raw_response": raw_response,
                        "qwen_schema_output": None,
                    }
                else:
                    parsed_output = response.model_dump(mode="json")
                    match_errors = _compare_explanations(
                        response,
                        record,
                        finding_id,
                        finding_kind,
                    )
                    if match_errors:
                        reason = "; ".join(match_errors)
                        attempt_result = {
                            "attempt": attempt_number,
                            "status": "rejected",
                            "reason": reason,
                            "schema": "passed",
                            "finish_reason": finish_reason,
                            "qwen_raw_response": raw_response,
                            "qwen_schema_output": parsed_output,
                        }
                    else:
                        reason = (
                            "Schema, supplied numbers, wall names, and "
                            "architect action passed validation."
                            if finding_kind in {"height", "angle", "length"}
                            else (
                                "Schema, measurements, units, and architect "
                                "action passed validation."
                            )
                        )
                        attempt_result = {
                            "attempt": attempt_number,
                            "status": "accepted",
                            "reason": reason,
                            "schema": "passed",
                            "finish_reason": finish_reason,
                            "qwen_raw_response": raw_response,
                            "qwen_schema_output": parsed_output,
                        }
                        accepted_result = parsed_output

            attempts.append(attempt_result)
            finding_label = (
                "Wall-end"
                if finding_kind == "wall_end"
                else finding_kind.replace("_", " ").title()
            )
            logger.info(
                "%s finding %s attempt %d/%d %s "
                "(finish_reason=%s): %s",
                finding_label,
                finding_id,
                attempt_number,
                _MAX_ATTEMPTS,
                attempt_result["status"],
                finish_reason,
                reason,
            )
            if attempt_result["status"] == "accepted":
                break
            previous_rejection_reason = reason

        accepted = accepted_result is not None
        joined_finding = None
        python_facts_sentence = None
        source_finding = sources_by_id[finding_id]
        if finding_kind in {"height", "angle", "length"}:
            python_facts_sentence = _python_facts_sentence(
                finding_kind,
                record,
                source_finding,
            )
        if accepted:
            explanation = accepted_result["explanations"][0]
            joined_finding = {
                "finding_id": finding_id,
                "source_finding": source_finding,
                "explanation": explanation["explanation"],
                "architect_check": explanation["architect_check"],
            }
            if python_facts_sentence is not None:
                joined_finding["wall_guids"] = source_finding["wall_guids"]
                joined_finding["facts_sentence"] = python_facts_sentence
            joined_findings.append(joined_finding)
        else:
            overall_errors.append(
                {
                    "finding_id": finding_id,
                    "reasons": [
                        attempt["reason"]
                        for attempt in attempts
                        if attempt["status"] == "rejected"
                    ],
                }
            )
        attempt_schema_states = {
            attempt["schema"] for attempt in attempts
        }
        schema_status = (
            "passed"
            if "passed" in attempt_schema_states
            else (
                "failed"
                if "failed" in attempt_schema_states
                else "not_received"
            )
        )

        finding_result = {
            "finding_id": finding_id,
            "status": "accepted" if accepted else "rejected",
            "schema": schema_status,
            "attempts_needed": len(attempts),
            "reasons": [
                {
                    "attempt": attempt["attempt"],
                    "status": attempt["status"],
                    "reason": attempt["reason"],
                }
                for attempt in attempts
            ],
            "qwen_input": record,
            "python_measurements": measurements_by_id.get(finding_id),
            "attempts": attempts,
            "qwen_validated_result": accepted_result,
            "python_joined_finding": joined_finding,
        }
        if finding_kind != "wall_end":
            finding_result["finding_type"] = finding_kind
        if python_facts_sentence is not None:
            finding_result["wall_guids"] = source_finding["wall_guids"]
            finding_result["facts_sentence"] = python_facts_sentence
        result["finding_results"].append(finding_result)

    result["python_joined_findings"] = joined_findings
    result["validation"] = {
        "schema": (
            "passed"
            if all(item["schema"] == "passed" for item in result["finding_results"])
            else "failed"
        ),
        "source_match": "passed" if not overall_errors else "failed",
        "details": overall_errors or None,
    }
    return result


def explain_wall_end_findings(
    geometry_report: Mapping[str, Any],
    model_client: ExplanationModelClient,
) -> dict[str, Any]:
    """Explain the verified wall-end findings using the established workflow."""
    return explain_geometry_findings(
        geometry_report,
        model_client,
        {"wall_end"},
    )


def explain_fractional_findings(
    geometry_report: Mapping[str, Any],
    model_client: ExplanationModelClient,
    finding_types: tuple[str, ...] = ("height", "angle", "length"),
) -> dict[str, Any]:
    """Explain Python-detected fractional height, angle, and length findings."""
    return explain_geometry_findings(
        geometry_report,
        model_client,
        set(finding_types),
    )


def repeat_wall_end_explanations(
    geometry_report: Mapping[str, Any],
    model_client: ExplanationModelClient,
    repeat_count: int = 5,
) -> dict[str, Any]:
    """Repeat the verified wall-end workflow without changing its report."""
    return _repeat_geometry_explanations(
        geometry_report,
        model_client,
        repeat_count,
        {"wall_end"},
    )


def repeat_fractional_explanations(
    geometry_report: Mapping[str, Any],
    model_client: ExplanationModelClient,
    repeat_count: int = 5,
    finding_types: tuple[str, ...] = ("height", "angle", "length"),
) -> dict[str, Any]:
    """Repeat Python-detected height, angle, and length explanations."""
    selected_types = set(finding_types)
    if not selected_types or selected_types - {"height", "angle", "length"}:
        raise ValueError("Select one or more of height, angle, and length.")
    return _repeat_geometry_explanations(
        geometry_report,
        model_client,
        repeat_count,
        selected_types,
    )


def _repeat_geometry_explanations(
    geometry_report: Mapping[str, Any],
    model_client: ExplanationModelClient,
    repeat_count: int,
    finding_types: set[str],
) -> dict[str, Any]:
    """Repeat selected per-finding explanations and summarize each finding."""
    if isinstance(repeat_count, bool) or not isinstance(repeat_count, int):
        raise ValueError("repeat_count must be an integer.")
    if repeat_count < 1:
        raise ValueError("repeat_count must be at least one.")

    runs = [
        explain_geometry_findings(geometry_report, model_client, finding_types)
        for _ in range(repeat_count)
    ]
    source_findings = runs[0]["source_findings"] if runs else []
    summaries: list[dict[str, Any]] = []
    all_schemas_passed = True
    all_findings_accepted = True

    for source_finding in source_findings:
        finding_id = _finding_id(source_finding)
        accepted_count = 0
        rejected_count = 0
        rejection_reasons: list[dict[str, Any]] = []
        finish_reason_values: list[dict[str, Any]] = []
        python_measurements = None
        facts_sentence = None
        wall_guids = source_finding.get("wall_guids")

        for run_number, run_result in enumerate(runs, start=1):
            finding_result = next(
                (
                    item
                    for item in run_result["finding_results"]
                    if item["finding_id"] == finding_id
                ),
                None,
            )
            if finding_result is None:
                rejected_count += 1
                all_findings_accepted = False
                all_schemas_passed = False
                rejection_reasons.append(
                    {
                        "run": run_number,
                        "attempt": None,
                        "reason": str(
                            run_result["validation"].get("details")
                            or "No result was produced for this finding."
                        ),
                    }
                )
                continue

            if finding_result["status"] == "accepted":
                accepted_count += 1
            else:
                rejected_count += 1
                all_findings_accepted = False
            if finding_result["schema"] != "passed":
                all_schemas_passed = False
            if python_measurements is None:
                python_measurements = finding_result["python_measurements"]
            if facts_sentence is None:
                facts_sentence = finding_result.get("facts_sentence")
                wall_guids = finding_result.get("wall_guids", wall_guids)

            for attempt in finding_result["attempts"]:
                finish_reason_values.append(
                    {
                        "run": run_number,
                        "attempt": attempt["attempt"],
                        "value": attempt["finish_reason"],
                    }
                )
                if attempt["status"] == "rejected":
                    rejection_reasons.append(
                        {
                            "run": run_number,
                            "attempt": attempt["attempt"],
                            "reason": attempt["reason"],
                        }
                    )

        summary = {
            "finding_id": finding_id,
            "accepted_count": accepted_count,
            "rejected_count": rejected_count,
            "rejection_reasons": rejection_reasons,
            "finish_reason_values": finish_reason_values,
            "python_measurements": python_measurements,
        }
        if finding_types != {"wall_end"}:
            summary["wall_guids"] = wall_guids
            summary["facts_sentence"] = facts_sentence
        summaries.append(summary)

    result = {
        "tapir_version": geometry_report.get("tapir_version"),
        "repeat_count": repeat_count,
        "source_findings": source_findings,
        "finding_results": summaries,
        "validation": {
            "schema": "passed" if all_schemas_passed else "failed",
            "source_match": "passed" if all_findings_accepted else "failed",
        },
    }
    if finding_types == {"wall_end"}:
        result["penetration_depth_definition"] = _PENETRATION_DEPTH_DEFINITION
    return result


def _positive_repeat_count(value: str) -> int:
    try:
        repeat_count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("repeat count must be an integer.") from exc
    if repeat_count < 1:
        raise argparse.ArgumentTypeError("repeat count must be at least one.")
    return repeat_count


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repeat",
        type=_positive_repeat_count,
        help="number of runs per finding (wall-end default: 5)",
    )
    parser.add_argument(
        "--finding-types",
        nargs="+",
        choices=("wall_end", "height", "angle", "length"),
        default=["wall_end"],
        help="finding categories to explain (default: wall_end)",
    )
    args = parser.parse_args(argv)
    if "wall_end" in args.finding_types and len(args.finding_types) > 1:
        parser.error("wall_end cannot be combined with other finding types.")

    try:
        geometry_report = retrieve_wall_geometry(ArchicadConnection())
    except (ArchicadConnectionError, TapirUnavailableError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        model_client = LMStudioClient(max_tokens=1024)
        if args.finding_types == ["wall_end"]:
            result = repeat_wall_end_explanations(
                geometry_report,
                model_client,
                repeat_count=args.repeat or 5,
            )
        else:
            if args.repeat is None:
                result = explain_fractional_findings(
                    geometry_report,
                    model_client,
                    tuple(args.finding_types),
                )
            else:
                result = repeat_fractional_explanations(
                    geometry_report,
                    model_client,
                    repeat_count=args.repeat,
                    finding_types=tuple(args.finding_types),
                )
    except (URLError, TimeoutError, RuntimeError) as exc:
        result = {
            "tapir_version": geometry_report.get("tapir_version"),
            "source_findings": geometry_report.get("wall_end_findings", []),
            "finding_results": [],
            "python_joined_findings": [],
            "validation": {
                "schema": "not_received",
                "source_match": "not_checked",
                "details": f"Local Qwen request failed: {exc}",
            },
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return (
        0
        if result["validation"]["schema"] == "passed"
        and result["validation"]["source_match"] == "passed"
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
