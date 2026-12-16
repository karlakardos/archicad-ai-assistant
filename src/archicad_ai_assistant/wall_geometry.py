"""Read-only comparison of Tapir wall endpoints and Archicad 3D lengths."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from archicad.releases.ac30.b3000commands import UnsucceededCommandCall

from archicad_ai_assistant.archicad_connection import (
    ArchicadConnection,
    ArchicadConnectionError,
)


_WALL_PROPERTY_NAMES = ["General_3DLength"]
_MAX_WALLS = 500
_COORDINATE_UNIT = "m"
_LENGTH_REVIEW_TOLERANCE_MM = 0.000002
_ANGLE_REVIEW_TOLERANCE_DEGREES = 0.00000002
_CONNECTION_TOLERANCE_M = 0.000000003


class TapirUnavailableError(RuntimeError):
    """Raised when Tapir commands are not registered in the connected Archicad."""


def meters_to_millimeters(value: float) -> float:
    """Convert a metre value to millimetres without rounding."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("The metre value must be numeric.")
    if not math.isfinite(value):
        raise ValueError("The metre value must be finite.")
    return float(Decimal(str(value)) * 1000)


def coordinate_distance_mm(
    start: Mapping[str, float],
    end: Mapping[str, float],
) -> float:
    """Return the 2D Euclidean distance between metre coordinates in mm."""
    start_x, start_y = _coordinate_xy(start, "start")
    end_x, end_y = _coordinate_xy(end, "end")
    distance_m = math.hypot(end_x - start_x, end_y - start_y)
    return meters_to_millimeters(distance_m)


def _coordinate_xy(point: Mapping[str, float], label: str) -> tuple[float, float]:
    values: list[float] = []
    for axis in ("x", "y"):
        value = point.get(axis)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} coordinate is missing a numeric {axis!r}.")
        if not math.isfinite(value):
            raise ValueError(f"{label} coordinate {axis!r} must be finite.")
        values.append(float(value))
    return values[0], values[1]


def classify_integer_measurement(
    value: float,
    tolerance: float,
    unit: str,
    wall_guids: list[str],
    measurement: str,
    source_value: float | None = None,
    source_unit: str | None = None,
) -> dict[str, Any]:
    """Classify a measurement by its distance from the nearest integer."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("The measurement value must be numeric.")
    if not math.isfinite(value):
        raise ValueError("The measurement value must be finite.")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("The numerical tolerance must be finite and non-negative.")

    fractional_distance = abs(value - round(value))
    return {
        "measurement": measurement,
        "original_value": value,
        "fractional_distance": fractional_distance,
        "tolerance": tolerance,
        "unit": unit,
        "wall_guids": wall_guids,
        "status": (
            "needs_review"
            if fractional_distance > tolerance
            else "no_review"
        ),
        **(
            {"source_value": source_value, "source_unit": source_unit}
            if source_value is not None
            else {}
        ),
    }


def _tapir_detail_guid(detail: Mapping[str, Any]) -> str | None:
    element_id = detail.get("elementId")
    if isinstance(element_id, dict) and isinstance(
        element_id.get("elementId"), dict
    ):
        element_id = element_id["elementId"]
    guid = element_id.get("guid") if isinstance(element_id, dict) else None
    return guid.casefold() if isinstance(guid, str) else None


def _point_segment_projection(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> tuple[float, tuple[float, float], float]:
    direction = (end[0] - start[0], end[1] - start[1])
    length_squared = direction[0] ** 2 + direction[1] ** 2
    parameter = (
        (point[0] - start[0]) * direction[0]
        + (point[1] - start[1]) * direction[1]
    ) / length_squared
    clamped_parameter = min(1.0, max(0.0, parameter))
    projection = (
        start[0] + clamped_parameter * direction[0],
        start[1] + clamped_parameter * direction[1],
    )
    distance = math.hypot(point[0] - projection[0], point[1] - projection[1])
    return parameter, projection, distance


def _midpoint(
    first: tuple[float, float],
    second: tuple[float, float],
) -> tuple[float, float]:
    return ((first[0] + second[0]) / 2, (first[1] + second[1]) / 2)


def analyze_wall_junctions(
    elements: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Find pairwise junction angles between straight wall reference lines."""
    segments: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    for element in elements:
        guid = element["guid"]
        geometry_type = element.get("geometry_type")
        if geometry_type != "Straight":
            unsupported.append(
                {
                    "wall_guids": [guid],
                    "reason": f"unsupported_geometry_type: {geometry_type!r}",
                }
            )
            continue
        start = element["start_coordinate"]
        end = element["end_coordinate"]
        start_point = _coordinate_xy(start, "start")
        end_point = _coordinate_xy(end, "end")
        if start_point == end_point:
            unsupported.append(
                {"wall_guids": [guid], "reason": "zero_length_segment"}
            )
            continue
        segments.append(
            {
                "guid": guid,
                "start": start_point,
                "end": end_point,
            }
        )

    angle_findings: list[dict[str, Any]] = []
    checked_pairs: set[tuple[str, str, float, float]] = set()
    for first_index, first in enumerate(segments):
        first_start = first["start"]
        first_end = first["end"]
        first_direction = (
            first_end[0] - first_start[0],
            first_end[1] - first_start[1],
        )
        first_length = math.hypot(*first_direction)

        for second in segments[first_index + 1 :]:
            second_start = second["start"]
            second_end = second["end"]
            second_direction = (
                second_end[0] - second_start[0],
                second_end[1] - second_start[1],
            )
            second_length = math.hypot(*second_direction)
            offset = (
                second_start[0] - first_start[0],
                second_start[1] - first_start[1],
            )
            determinant = (
                first_direction[0] * second_direction[1]
                - first_direction[1] * second_direction[0]
            )
            parallel_sine = abs(determinant) / (
                first_length * second_length
            )
            parallel_limit = min(
                1.0,
                2 * _CONNECTION_TOLERANCE_M
                / min(first_length, second_length),
            )

            if parallel_sine <= parallel_limit:
                second_end_offset = (
                    second_end[0] - first_start[0],
                    second_end[1] - first_start[1],
                )
                line_distances = (
                    abs(
                        offset[0] * first_direction[1]
                        - offset[1] * first_direction[0]
                    )
                    / first_length,
                    abs(
                        second_end_offset[0] * first_direction[1]
                        - second_end_offset[1] * first_direction[0]
                    )
                    / first_length,
                )
                if max(line_distances) <= _CONNECTION_TOLERANCE_M:
                    first_length_squared = first_length**2
                    second_parameters = (
                        (
                            offset[0] * first_direction[0]
                            + offset[1] * first_direction[1]
                        )
                        / first_length_squared,
                        (
                            second_end_offset[0] * first_direction[0]
                            + second_end_offset[1] * first_direction[1]
                        )
                        / first_length_squared,
                    )
                    overlap_length = (
                        min(1.0, max(second_parameters)) -
                        max(0.0, min(second_parameters))
                    ) * first_length
                    if overlap_length > _CONNECTION_TOLERANCE_M:
                        unsupported.append(
                            {
                                "wall_guids": sorted(
                                    [first["guid"], second["guid"]]
                                ),
                                "reason": "collinear_segment_overlap",
                            }
                        )
                        continue

            candidates: list[tuple[tuple[float, float], str]] = []
            for endpoint in (first_start, first_end):
                parameter, projection, distance = _point_segment_projection(
                    endpoint,
                    second_start,
                    second_end,
                )
                if distance <= _CONNECTION_TOLERANCE_M:
                    endpoint_kind = (
                        "endpoint_on_segment"
                        if 0 < parameter < 1
                        else "endpoint_to_endpoint"
                    )
                    candidates.append(
                        (_midpoint(endpoint, projection), endpoint_kind)
                    )
            for endpoint in (second_start, second_end):
                parameter, projection, distance = _point_segment_projection(
                    endpoint,
                    first_start,
                    first_end,
                )
                if distance <= _CONNECTION_TOLERANCE_M:
                    endpoint_kind = (
                        "endpoint_on_segment"
                        if 0 < parameter < 1
                        else "endpoint_to_endpoint"
                    )
                    candidates.append(
                        (_midpoint(endpoint, projection), endpoint_kind)
                    )

            if determinant != 0:
                first_parameter = (
                    offset[0] * second_direction[1]
                    - offset[1] * second_direction[0]
                ) / determinant
                second_parameter = (
                    offset[0] * first_direction[1]
                    - offset[1] * first_direction[0]
                ) / determinant
                if 0 < first_parameter < 1 and 0 < second_parameter < 1:
                    candidates.append(
                        (
                            (
                                first_start[0]
                                + first_parameter * first_direction[0],
                                first_start[1]
                                + first_parameter * first_direction[1],
                            ),
                            "segment_crossing",
                        )
                    )

            distinct_candidates: list[tuple[tuple[float, float], str]] = []
            for candidate, junction_type in candidates:
                existing_index = next(
                    (
                        index
                        for index, (existing, _) in enumerate(
                            distinct_candidates
                        )
                        if math.hypot(
                            candidate[0] - existing[0],
                            candidate[1] - existing[1],
                        )
                        <= 2 * _CONNECTION_TOLERANCE_M
                    ),
                    None,
                )
                if existing_index is None:
                    distinct_candidates.append((candidate, junction_type))
                elif junction_type == "endpoint_to_endpoint":
                    distinct_candidates[existing_index] = (
                        distinct_candidates[existing_index][0],
                        junction_type,
                    )

            wall_guids = sorted([first["guid"], second["guid"]])
            if len(distinct_candidates) > 1:
                unsupported.append(
                    {
                        "wall_guids": wall_guids,
                        "reason": "multiple_ambiguous_junctions_for_wall_pair",
                    }
                )
                continue
            if not distinct_candidates:
                continue

            junction, junction_type = distinct_candidates[0]
            pair_key = (wall_guids[0], wall_guids[1], junction[0], junction[1])
            if pair_key in checked_pairs:
                continue
            checked_pairs.add(pair_key)

            direction_cross = abs(
                first_direction[0] * second_direction[1]
                - first_direction[1] * second_direction[0]
            )
            direction_dot = abs(
                first_direction[0] * second_direction[0]
                + first_direction[1] * second_direction[1]
            )
            smaller_angle = math.degrees(
                math.atan2(direction_cross, direction_dot)
            )
            finding = classify_integer_measurement(
                smaller_angle,
                _ANGLE_REVIEW_TOLERANCE_DEGREES,
                "degrees",
                wall_guids,
                "smaller_junction_angle",
            )
            finding["junction_coordinate"] = {
                "x": junction[0],
                "y": junction[1],
                "unit": _COORDINATE_UNIT,
            }
            finding["junction_type"] = junction_type
            angle_findings.append(finding)

    return angle_findings, unsupported


def _tapir_version(archicad: ArchicadConnection) -> str:
    try:
        response = archicad.execute_tapir_command("GetAddOnVersion")
    except UnsucceededCommandCall as exc:
        result = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else {}
        error = result.get("error", {})
        if error.get("code") == 4010:
            raise TapirUnavailableError(
                "Tapir is not registered in the connected Archicad instance "
                "(API error 4010: GetAddOnVersion was not found). Enable the "
                "Tapir add-on for Archicad 30 and restart Archicad before retrying."
            ) from exc
        raise RuntimeError(f"Tapir GetAddOnVersion failed: {error or exc}") from exc

    version = response.get("version")
    if not isinstance(version, str) or not version.strip():
        raise RuntimeError(
            "Tapir GetAddOnVersion returned no valid 'version' field."
        )
    return version


def retrieve_wall_geometry(
    archicad: ArchicadConnection,
) -> dict[str, Any]:
    """Retrieve read-only wall endpoints and compare their lengths."""
    tapir_version = _tapir_version(archicad)
    wall_data = archicad.get_element_properties(
        _WALL_PROPERTY_NAMES,
        limit=_MAX_WALLS,
        element_type="Wall",
    )
    if wall_data["truncated"]:
        raise RuntimeError(
            f"More than {_MAX_WALLS} walls were found; refusing to return "
            "an incomplete result."
        )

    walls = wall_data["elements"]
    if not walls:
        return {
            "tapir_version": tapir_version,
            "coordinate_unit": _COORDINATE_UNIT,
            "length_unit": "mm",
            "elements": [],
            "angles": [],
            "unsupported_geometry": [],
            "junction_analysis": {
                "status": "no_walls",
                "positional_tolerance_m": _CONNECTION_TOLERANCE_M,
            },
            "review_tolerances": {
                "length_mm": _LENGTH_REVIEW_TOLERANCE_MM,
                "angle_degrees": _ANGLE_REVIEW_TOLERANCE_DEGREES,
            },
        }

    tapir_response = archicad.execute_tapir_command(
        "GetDetailsOfElements",
        {
            "elements": [
                {"elementId": {"guid": wall["guid"]}}
                for wall in walls
            ],
            "fields": ["elementId", "type", "id", "details"],
        },
    )
    details_list = tapir_response.get("detailsOfElements")
    if not isinstance(details_list, list) or len(details_list) != len(walls):
        raise RuntimeError(
            "Tapir GetDetailsOfElements returned an unexpected number of "
            "wall detail records."
        )

    result_elements: list[dict[str, Any]] = []
    for wall, detail in zip(walls, details_list, strict=True):
        if not isinstance(detail, dict):
            raise RuntimeError("Tapir returned a malformed wall detail record.")
        if "error" in detail:
            raise RuntimeError(
                f"Tapir could not read wall {wall['guid']}: {detail['error']}."
            )

        detail_guid = _tapir_detail_guid(detail)
        if detail_guid != wall["guid"].casefold():
            raise RuntimeError(
                f"Tapir returned wall GUID {detail_guid!r} where "
                f"{wall['guid']!r} was expected."
            )
        if detail.get("type") != "Wall":
            raise RuntimeError(
                f"Tapir returned a non-wall element for GUID {wall['guid']}."
            )

        wall_details = detail.get("details")
        if not isinstance(wall_details, dict):
            raise RuntimeError(
                f"Tapir returned no geometry details for wall {wall['guid']}."
            )
        start = wall_details.get("begCoordinate")
        end = wall_details.get("endCoordinate")
        if not isinstance(start, dict) or not isinstance(end, dict):
            raise RuntimeError(
                f"Tapir returned no begin/end coordinates for wall {wall['guid']}."
            )
        geometry_type = wall_details.get("geometryType")
        height_m = wall_details.get("height")
        if (
            isinstance(height_m, bool)
            or not isinstance(height_m, (int, float))
            or not math.isfinite(height_m)
        ):
            raise RuntimeError(
                f"Tapir returned no finite numeric height for wall {wall['guid']}."
            )
        height_mm = meters_to_millimeters(height_m)

        start_x, start_y = _coordinate_xy(start, "start")
        end_x, end_y = _coordinate_xy(end, "end")
        coordinate_length_mm = coordinate_distance_mm(start, end)
        review_checks = [
            classify_integer_measurement(
                coordinate_length_mm,
                _LENGTH_REVIEW_TOLERANCE_MM,
                "mm",
                [wall["guid"]],
                "endpoint_reference_line_length",
            ),
            classify_integer_measurement(
                height_mm,
                _LENGTH_REVIEW_TOLERANCE_MM,
                "mm",
                [wall["guid"]],
                "wall_height",
                source_value=float(height_m),
                source_unit=_COORDINATE_UNIT,
            ),
        ]

        general_property = wall["properties"]["General_3DLength"]
        general_length_status = general_property["status"]
        general_length_value = general_property["value"]
        if (
            general_length_status == "normal"
            and isinstance(general_length_value, (int, float))
            and not isinstance(general_length_value, bool)
        ):
            general_length_mm: float | None = float(general_length_value)
            difference_mm: float | None = (
                coordinate_length_mm - general_length_mm
            )
        else:
            general_length_mm = None
            difference_mm = None

        display_id = detail.get("id")
        result_elements.append(
            {
                "guid": wall["guid"],
                "element_id": (
                    display_id.strip()
                    if isinstance(display_id, str) and display_id.strip()
                    else None
                ),
                "general_3d_length_status": general_length_status,
                "general_3d_length_mm": general_length_mm,
                "geometry_type": geometry_type,
                "height_m": float(height_m),
                "height_mm": height_mm,
                "start_coordinate": {
                    "x": start_x,
                    "y": start_y,
                    "unit": _COORDINATE_UNIT,
                },
                "end_coordinate": {
                    "x": end_x,
                    "y": end_y,
                    "unit": _COORDINATE_UNIT,
                },
                "coordinate_length_mm": coordinate_length_mm,
                "difference_mm": difference_mm,
                "review_checks": review_checks,
            }
        )

    angles, unsupported_geometry = analyze_wall_junctions(result_elements)
    return {
        "tapir_version": tapir_version,
        "coordinate_unit": _COORDINATE_UNIT,
        "length_unit": "mm",
        "review_tolerances": {
            "length_mm": _LENGTH_REVIEW_TOLERANCE_MM,
            "angle_degrees": _ANGLE_REVIEW_TOLERANCE_DEGREES,
        },
        "review_scope": [
            "endpoint_reference_line_length",
            "wall_height",
            "interior_angle",
        ],
        "general_3d_length_classification": (
            "not assessed; retained for comparison"
        ),
        "coordinate_length_formula": (
            "hypot(end_x - start_x, end_y - start_y) in metres, "
            "then multiplied by 1000 to produce millimetres"
        ),
        "difference_formula": (
            "coordinate_length_mm - General_3DLength_mm"
        ),
        "total_wall_count": wall_data["total_count"],
        "returned_wall_count": wall_data["returned_count"],
        "elements": result_elements,
        "angles": angles,
        "unsupported_geometry": unsupported_geometry,
        "junction_analysis": {
            "status": (
                "completed_with_unsupported_geometry"
                if unsupported_geometry
                else "completed"
            ),
            "positional_tolerance_m": _CONNECTION_TOLERANCE_M,
            "angle_method": (
                "atan2(abs(cross), abs(dot)) for the smaller undirected "
                "angle between segment directions"
            ),
        },
    }


def main() -> int:
    try:
        result = retrieve_wall_geometry(ArchicadConnection())
    except (ArchicadConnectionError, TapirUnavailableError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
