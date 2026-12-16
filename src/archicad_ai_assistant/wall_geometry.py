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

        element_id = detail.get("elementId")
        if isinstance(element_id, dict) and isinstance(
            element_id.get("elementId"), dict
        ):
            element_id = element_id["elementId"]
        detail_guid = (
            element_id.get("guid") if isinstance(element_id, dict) else None
        )
        if (
            not isinstance(detail_guid, str)
            or detail_guid.casefold() != wall["guid"].casefold()
        ):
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

        start_x, start_y = _coordinate_xy(start, "start")
        end_x, end_y = _coordinate_xy(end, "end")
        coordinate_length_mm = coordinate_distance_mm(start, end)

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
            }
        )

    return {
        "tapir_version": tapir_version,
        "coordinate_unit": _COORDINATE_UNIT,
        "length_unit": "mm",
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
