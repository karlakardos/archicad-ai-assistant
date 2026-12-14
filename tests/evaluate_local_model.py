"""Opt-in live evaluation of architectural instruction interpretation."""

import unittest
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from archicad_ai_assistant.model_client import LMStudioClient


PROMPT = """\
Interpret this architectural request:
"Create a rectangular room measuring 5 × 4 metres, with a height of 2.7 metres
and wall thickness of 200 millimetres."

Identify the requested operation, room shape, and dimensions. Use the
operation_type and shape fields for their labels, not for a sentence or an
object. Include a unit with every dimension. Keep the physical dimensions
equivalent to the request; for example, 200 millimetres may be represented as
200 "mm" or 0.2 "m". This is only an interpretation test; do not connect to
or operate Archicad.
"""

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

EXPECTED_METERS = {
    "length": 5.0,
    "width": 4.0,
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
    def test_qwen_returns_complete_room_instruction_json(self) -> None:
        raw_response = LMStudioClient(max_tokens=256).generate(
            PROMPT,
            response_format=RESPONSE_FORMAT,
        )
        print(f"\nRaw model response:\n{raw_response}")

        try:
            parsed = RoomInstruction.model_validate_json(raw_response)
        except ValidationError as exc:
            self.fail(
                f"Model response failed JSON/schema validation:\n{exc}\n"
                f"Raw response:\n{raw_response}"
            )

        self.assertEqual(
            parsed.operation_type,
            "create_room",
            f"Raw response:\n{raw_response}",
        )
        self.assertEqual(
            parsed.shape,
            "rectangle",
            f"Raw response:\n{raw_response}",
        )

        normalized = {
            name: dimension_in_meters(getattr(parsed.dimensions, name))
            for name in EXPECTED_METERS
        }
        for name, expected in EXPECTED_METERS.items():
            self.assertAlmostEqual(
                normalized[name],
                expected,
                places=6,
                msg=f"Incorrect {name}; raw response:\n{raw_response}",
            )

        print(f"Normalized dimensions (m): {normalized}")
        print("Validation: PASS (schema, operation, shape, and dimensions)")


if __name__ == "__main__":
    unittest.main()
