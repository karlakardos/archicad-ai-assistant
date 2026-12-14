"""Opt-in live evaluation of architectural instruction interpretation."""

import unittest
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from archicad_ai_assistant.model_client import LMStudioClient


PROMPT_TEMPLATE = """\
Interpret this architectural request:
"{instruction}"

Identify the requested operation, room shape, and dimensions. Use the
operation_type and shape fields for their labels, not for a sentence or an
object. Include a unit with every dimension. Keep the physical dimensions
equivalent to the request; for example, 200 millimetres may be represented as
200 "mm" or 0.2 "m". This is only an interpretation test; do not connect to
or operate Archicad.
"""

FORMULATIONS = (
    (
        "A",
        "Create a rectangular room, 5 m long and 4 m wide, with a height of "
        "2.7 m and walls 200 mm thick.",
    ),
    (
        "B",
        "I need a room measuring 5000 × 4000 mm. The ceiling height should be "
        "2700 mm and wall thickness 200 mm.",
    ),
    (
        "C",
        "Define a rectangular space with dimensions of 4 by 5 metres, a "
        "2.7-metre height and 0.2-metre-thick walls.",
    ),
    (
        "V3 baseline",
        "Create a rectangular room measuring 5 × 4 metres, with a height of "
        "2.7 metres and wall thickness of 200 millimetres.",
    ),
)

ROOM_INSTRUCTION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "operation_type": {
            "type": "string",
            "enum": [
                "create_room",
                "modify_room",
                "delete_room",
                "query_model",
            ],
        },
        "shape": {
            "type": "string",
            "enum": ["rectangle", "circle", "polygon", "other"],
        },
        "dimensions": {
            "type": "object",
            "properties": {
                "length": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number"},
                        "unit": {"type": "string", "enum": ["m", "mm"]},
                    },
                    "required": ["value", "unit"],
                    "additionalProperties": False,
                },
                "width": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number"},
                        "unit": {"type": "string", "enum": ["m", "mm"]},
                    },
                    "required": ["value", "unit"],
                    "additionalProperties": False,
                },
                "height": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number"},
                        "unit": {"type": "string", "enum": ["m", "mm"]},
                    },
                    "required": ["value", "unit"],
                    "additionalProperties": False,
                },
                "wall_thickness": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number"},
                        "unit": {"type": "string", "enum": ["m", "mm"]},
                    },
                    "required": ["value", "unit"],
                    "additionalProperties": False,
                },
            },
            "required": ["length", "width", "height", "wall_thickness"],
            "additionalProperties": False,
        },
    },
    "required": ["operation_type", "shape", "dimensions"],
    "additionalProperties": False,
}

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "room_instruction",
        "strict": True,
        "schema": ROOM_INSTRUCTION_JSON_SCHEMA,
    },
}

EXPECTED_FOOTPRINT_METERS = [4.0, 5.0]
EXPECTED_OTHER_DIMENSIONS_METERS = {
    "height": 2.7,
    "wall_thickness": 0.2,
}


class Dimension(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    value: int | float
    unit: Literal["m", "mm"]


class RoomDimensions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    length: Dimension
    width: Dimension
    height: Dimension
    wall_thickness: Dimension


class RoomInstruction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    operation_type: Literal["create_room"]
    shape: Literal["rectangle"]
    dimensions: RoomDimensions


def dimension_in_meters(dimension: Dimension) -> float:
    value = float(dimension.value)
    return value / 1000 if dimension.unit == "mm" else value


class LocalModelInterpretationTests(unittest.TestCase):
    def test_qwen_understands_three_formulations_and_v3_baseline(self) -> None:
        client = LMStudioClient(max_tokens=256)
        failures: list[str] = []
        passed = 0

        for label, instruction in FORMULATIONS:
            raw_response = client.generate(
                PROMPT_TEMPLATE.format(instruction=instruction),
                response_format=RESPONSE_FORMAT,
            )
            print(f"\nRaw model response (Test {label}):\n{raw_response}")

            try:
                parsed = RoomInstruction.model_validate_json(raw_response)
            except ValidationError as exc:
                failures.append(
                    f"Test {label}: JSON/schema validation failed: {exc}"
                )
                print(f"Validation (Test {label}): FAIL (JSON/schema)")
                continue

            case_errors: list[str] = []
            if parsed.operation_type != "create_room":
                case_errors.append(
                    f"expected operation_type 'create_room', got "
                    f"{parsed.operation_type!r}"
                )
            if parsed.shape != "rectangle":
                case_errors.append(
                    f"expected shape 'rectangle', got {parsed.shape!r}"
                )

            footprint = sorted(
                [
                    dimension_in_meters(parsed.dimensions.length),
                    dimension_in_meters(parsed.dimensions.width),
                ]
            )
            if any(
                abs(actual - expected) > 1e-6
                for actual, expected in zip(
                    footprint, EXPECTED_FOOTPRINT_METERS, strict=True
                )
            ):
                case_errors.append(
                    f"expected footprint sides "
                    f"{EXPECTED_FOOTPRINT_METERS} m, got {footprint} m"
                )

            normalized_other = {
                name: dimension_in_meters(getattr(parsed.dimensions, name))
                for name in EXPECTED_OTHER_DIMENSIONS_METERS
            }
            for name, expected in EXPECTED_OTHER_DIMENSIONS_METERS.items():
                actual = normalized_other[name]
                if abs(actual - expected) > 1e-6:
                    case_errors.append(
                        f"expected {name} {expected} m, got {actual} m"
                    )

            print(
                f"Normalized dimensions (m, footprint order-insensitive): "
                f"footprint={footprint}, "
                f"height={normalized_other['height']}, "
                f"wall_thickness={normalized_other['wall_thickness']}"
            )
            if case_errors:
                failures.append(f"Test {label}: " + "; ".join(case_errors))
                print(f"Validation (Test {label}): FAIL")
            else:
                passed += 1
                print(
                    f"Validation (Test {label}): PASS "
                    "(schema, operation, shape, and dimensions)"
                )

        print(f"\nRobustness result: {passed}/{len(FORMULATIONS)} passed")
        self.assertFalse(failures, "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
