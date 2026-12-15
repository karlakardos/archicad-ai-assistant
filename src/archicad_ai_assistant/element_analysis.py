"""Grounded analysis of read-only Archicad element properties."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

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

_ANALYSIS_PROMPT = """\
Review the supplied Archicad element records for possible inconsistencies in
layer assignment, dimensions, and element information. The records are
read-only observations, not design requirements.

Use only the supplied records. Do not invent IDs, values, project rules, or
expected dimensions. A property whose status is not "normal", or whose value
is null, is unavailable/unknown; never treat it as zero or use it to support a
numerical conclusion.

Use "confirmed_problem" only when the supplied values directly establish a
contradiction or violate an explicit, unambiguous rule. No project-specific
standards were supplied, so unusual layer assignments or dimension differences
that might be intentional must be "potential_issue", not confirmed.

Every finding must cite exact evidence from the records. Copy each evidence
item's element_ref, property_name, status, and value exactly. Use only refs
present in the input. If no issue is supported by available evidence, return
an empty findings array.

Return only the requested JSON object.

Input data:
{input_data}
"""


class _AnalysisEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    element_ref: str = Field(min_length=1)
    property_name: str = Field(min_length=1)
    status: str = Field(min_length=1)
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
