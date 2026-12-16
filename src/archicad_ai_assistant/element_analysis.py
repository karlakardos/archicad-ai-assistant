"""Grounded analysis of read-only Archicad element properties."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from archicad_ai_assistant.archicad_connection import ArchicadConnection
from archicad_ai_assistant.model_client import LMStudioClient


ANALYSIS_PROPERTY_NAMES = [
    "General_ElementID",
    "ModelView_LayerName",
    "General_Height",
    "General_Width",
    "General_Thickness",
]

ANALYSIS_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "archicad_element_analysis",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "status": {
                                "type": "string",
                                "enum": [
                                    "confirmed_problem",
                                    "potential_issue",
                                ],
                            },
                            "affected_refs": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1,
                            },
                            "issue_description": {
                                "type": "string",
                                "minLength": 1,
                            },
                            "reason": {"type": "string", "minLength": 1},
                            "evidence": {
                                "type": "array",
                                "minItems": 1,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "element_ref": {"type": "string"},
                                        "property_name": {"type": "string"},
                                        "status": {"type": "string"},
                                        "unit": {"type": ["string", "null"]},
                                        "value": {
                                            "type": [
                                                "string",
                                                "number",
                                                "boolean",
                                                "null",
                                            ]
                                        },
                                    },
                                    "required": [
                                        "element_ref",
                                        "property_name",
                                        "status",
                                        "unit",
                                        "value",
                                    ],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": [
                            "status",
                            "affected_refs",
                            "issue_description",
                            "reason",
                            "evidence",
                        ],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["findings"],
            "additionalProperties": False,
        },
    },
}

INVENTORY_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "archicad_element_inventory",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "elements": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "element_ref": {"type": "string"},
                            "element_id": {"type": ["string", "null"]},
                            "element_type": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    name: {
                                        "type": "object",
                                        "properties": {
                                            "type": {"type": "string"},
                                            "status": {"type": "string"},
                                            "unit": {"type": ["string", "null"]},
                                            "value": {
                                                "type": [
                                                    "string",
                                                    "number",
                                                    "boolean",
                                                    "null",
                                                ]
                                            },
                                        },
                                        "required": [
                                            "type",
                                            "status",
                                            "unit",
                                            "value",
                                        ],
                                        "additionalProperties": False,
                                    }
                                    for name in ANALYSIS_PROPERTY_NAMES
                                },
                                "required": ANALYSIS_PROPERTY_NAMES,
                                "additionalProperties": False,
                            },
                        },
                        "required": [
                            "element_ref",
                            "element_id",
                            "element_type",
                            "properties",
                        ],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["elements"],
            "additionalProperties": False,
        },
    },
}

_ANALYSIS_PROMPT = """\
Review the supplied Archicad element records for possible inconsistencies in
layer assignment, dimensions, and element information. The records are
read-only observations, not design requirements.

Use only the supplied records. Do not invent IDs, values, project rules, or
expected dimensions. A property whose status is not "normal", or whose value
is null, is unavailable/unknown; never treat it as zero or use it to support a
numerical conclusion.

All length values and units in the supplied records are in millimetres.

Use "confirmed_problem" only when the supplied values directly establish a
contradiction or violate an explicit, unambiguous rule. No project-specific
standards were supplied, so unusual layer assignments or dimension differences
that might be intentional must be "potential_issue", not confirmed.

Every finding must cite exact evidence from the records. Copy each evidence
item's element_ref, property_name, status, unit, and value exactly. Use only
refs present in the input. If no issue is supported by available evidence,
return an empty findings array.

Return only the requested JSON object.

Input data:
{input_data}
"""

_INVENTORY_PROMPT = """\
Transcribe the supplied Archicad element records into the requested JSON
inventory. This is an inventory task only: do not analyze, compare, flag, or
judge any element or value.

Copy every element_ref, element_id, element_type, property name, property
type, status, unit, and value exactly as supplied. Do not invent, round,
convert, or normalize values. Length values are already in millimetres. A
property whose status is not "normal", or whose value is null, must remain
unavailable with a null value.

Return every input element exactly once, in the same order, with all five
properties. Return only the requested JSON object.

Input data:
{input_data}
"""


class _AnalysisEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    element_ref: str = Field(min_length=1)
    property_name: str = Field(min_length=1)
    status: str = Field(min_length=1)
    unit: str | None
    value: str | int | float | bool | None


class _AnalysisFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["confirmed_problem", "potential_issue"]
    affected_refs: list[str] = Field(min_length=1)
    issue_description: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    evidence: list[_AnalysisEvidence] = Field(min_length=1)


class _AnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    findings: list[_AnalysisFinding]


class _InventoryProperty(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: str
    status: str
    unit: str | None
    value: str | int | float | bool | None


class _InventoryElement(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    element_ref: str = Field(min_length=1)
    element_id: str | None
    element_type: str = Field(min_length=1)
    properties: dict[str, _InventoryProperty]

    @field_validator("properties")
    @classmethod
    def require_all_properties(
        cls, properties: dict[str, _InventoryProperty]
    ) -> dict[str, _InventoryProperty]:
        if set(properties) != set(ANALYSIS_PROPERTY_NAMES):
            raise ValueError("Inventory must include exactly the requested properties.")
        return properties


class _InventoryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    elements: list[_InventoryElement]


def _element_id(element: dict[str, Any]) -> str | None:
    property_value = element["properties"].get("General_ElementID")
    if (
        property_value is None
        or property_value["status"] != "normal"
        or not isinstance(property_value["value"], str)
        or not property_value["value"].strip()
    ):
        return None
    return property_value["value"]


def _prepare_input(
    source_data: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    records_by_ref: dict[str, dict[str, Any]] = {}

    for index, element in enumerate(source_data["elements"], start=1):
        element_ref = f"E{index}"
        record = {
            "element_ref": element_ref,
            "element_id": _element_id(element),
            "element_type": element["type"],
            "properties": {
                name: {
                    "type": property_value["type"],
                    "status": property_value["status"],
                    "unit": property_value["unit"],
                    "value": (
                        property_value["value"]
                        if property_value["status"] == "normal"
                        else None
                    ),
                }
                for name, property_value in element["properties"].items()
            },
        }
        records.append(record)
        records_by_ref[element_ref] = element

    return (
        {
            "scope": {
                "total_count": source_data["total_count"],
                "returned_count": source_data["returned_count"],
                "truncated": source_data["truncated"],
            },
            "elements": records,
        },
        records_by_ref,
    )


def _validate_evidence(
    response: _AnalysisResponse,
    records_by_ref: dict[str, dict[str, Any]],
) -> None:
    for finding in response.findings:
        affected_refs = set(finding.affected_refs)
        if len(affected_refs) != len(finding.affected_refs):
            raise ValueError("A finding contains duplicate affected element refs.")

        unknown_refs = affected_refs - records_by_ref.keys()
        if unknown_refs:
            raise ValueError(
                f"A finding contains unknown element refs: {sorted(unknown_refs)}."
            )

        for evidence in finding.evidence:
            if evidence.element_ref not in affected_refs:
                raise ValueError(
                    "Finding evidence must refer to one of its affected elements."
                )
            element = records_by_ref[evidence.element_ref]
            property_value = element["properties"].get(evidence.property_name)
            if property_value is None:
                raise ValueError(
                    "Finding evidence refers to a property not present in the input."
                )

            expected_value = (
                property_value["value"]
                if property_value["status"] == "normal"
                else None
            )
            if (
                evidence.status != property_value["status"]
                or evidence.unit != property_value["unit"]
                or evidence.value != expected_value
            ):
                raise ValueError(
                    "Finding evidence does not match the retrieved property value."
                )


def analyze_elements(
    archicad: ArchicadConnection,
    model_client: LMStudioClient,
    limit: int = 100,
) -> dict[str, Any]:
    """Read current element properties and return grounded model findings."""
    source_data = archicad.get_element_properties(ANALYSIS_PROPERTY_NAMES, limit)
    result_metadata = {
        "total_count": source_data["total_count"],
        "returned_count": source_data["returned_count"],
        "truncated": source_data["truncated"],
    }

    if not source_data["elements"]:
        return {**result_metadata, "findings": []}

    input_data, records_by_ref = _prepare_input(source_data)
    prompt = _ANALYSIS_PROMPT.format(
        input_data=json.dumps(input_data, ensure_ascii=False)
    )
    raw_response = model_client.generate(
        prompt,
        response_format=ANALYSIS_RESPONSE_FORMAT,
    )
    analysis = _AnalysisResponse.model_validate_json(raw_response)
    _validate_evidence(analysis, records_by_ref)

    findings: list[dict[str, Any]] = []
    for finding in analysis.findings:
        affected_elements = [
            {
                "element_id": _element_id(records_by_ref[element_ref]),
                "guid": records_by_ref[element_ref]["guid"],
            }
            for element_ref in finding.affected_refs
        ]
        evidence = []
        for item in finding.evidence:
            element = records_by_ref[item.element_ref]
            evidence.append(
                {
                    "element_id": _element_id(element),
                    "guid": element["guid"],
                    "property_name": item.property_name,
                    "status": item.status,
                    "unit": item.unit,
                    "value": item.value,
                }
            )
        findings.append(
            {
                "status": finding.status,
                "affected_elements": affected_elements,
                "issue_description": finding.issue_description,
                "reason": finding.reason,
                "evidence": evidence,
            }
        )

    return {**result_metadata, "findings": findings}


def _compare_inventory(
    response: _InventoryResponse,
    input_data: dict[str, Any],
) -> list[str]:
    expected_elements = input_data["elements"]
    expected_by_ref = {
        element["element_ref"]: element for element in expected_elements
    }
    actual_by_ref: dict[str, _InventoryElement] = {}
    errors: list[str] = []

    for element in response.elements:
        if element.element_ref in actual_by_ref:
            errors.append(f"Duplicate element ref {element.element_ref!r}.")
        else:
            actual_by_ref[element.element_ref] = element

    expected_refs = set(expected_by_ref)
    actual_refs = set(actual_by_ref)
    if [element.element_ref for element in response.elements] != [
        element["element_ref"] for element in expected_elements
    ]:
        errors.append("Element order differs from the Archicad source.")
    for ref in sorted(expected_refs - actual_refs):
        errors.append(f"Missing element ref {ref!r}.")
    for ref in sorted(actual_refs - expected_refs):
        errors.append(f"Unknown element ref {ref!r}.")

    for ref in expected_refs & actual_refs:
        expected = expected_by_ref[ref]
        actual = actual_by_ref[ref]
        if actual.element_id != expected["element_id"]:
            errors.append(f"Element ID differs for {ref}.")
        if actual.element_type != expected["element_type"]:
            errors.append(f"Element type differs for {ref}.")
        for name, expected_property in expected["properties"].items():
            if name not in actual.properties:
                errors.append(f"Property {name!r} is missing for {ref}.")
                continue
            actual_property = actual.properties[name]
            expected_value = (
                expected_property["value"]
                if expected_property["status"] == "normal"
                else None
            )
            if (
                actual_property.type != expected_property["type"]
                or actual_property.status != expected_property["status"]
                or actual_property.unit != expected_property["unit"]
                or actual_property.value != expected_value
            ):
                errors.append(f"Property {name!r} differs for {ref}.")

    return errors


def inventory_elements(
    archicad: ArchicadConnection,
    model_client: LMStudioClient,
    limit: int = 100,
) -> dict[str, Any]:
    """Return Archicad source data and Qwen's exact parameter inventory."""
    source_data = archicad.get_element_properties(ANALYSIS_PROPERTY_NAMES, limit)
    input_data, _ = _prepare_input(source_data)
    prompt = _INVENTORY_PROMPT.format(
        input_data=json.dumps(input_data, ensure_ascii=False)
    )
    raw_response = model_client.generate(
        prompt,
        response_format=INVENTORY_RESPONSE_FORMAT,
    )

    result: dict[str, Any] = {
        "archicad_source": source_data,
        "qwen_raw_response": raw_response,
        "qwen_parsed_output": None,
        "validation": {
            "schema": "failed",
            "source_match": "not_checked",
            "details": None,
        },
    }
    try:
        inventory = _InventoryResponse.model_validate_json(raw_response)
    except ValidationError as exc:
        result["validation"]["details"] = str(exc)
        return result

    result["qwen_parsed_output"] = inventory.model_dump(mode="json")
    comparison_errors = _compare_inventory(inventory, input_data)
    result["validation"] = {
        "schema": "passed",
        "source_match": "passed" if not comparison_errors else "failed",
        "details": comparison_errors or None,
    }
    return result
