"""Explain two verified wall-end findings using the replaceable local model."""

from __future__ import annotations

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
    _LENGTH_REVIEW_TOLERANCE_MM,
    TapirUnavailableError,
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

Example (fictional):
Input: distance 350 mm; thickness 450 mm; threshold 700 mm.
Output:
{{"explanations":[{{"explanation":"This endpoint needs review. The distance is 350 mm, the wall thickness is 450 mm, and the threshold is 700 mm. This is not a confirmed error.","architect_check":"In Archicad, inspect the endpoint of WALL-A against the nearest face of WALL-B."}}]}}

Do not infer causes, design intent, extra findings, or measurements.
Do not mention checks whose status is no_review.
Do not use the example placeholders in your answer.

Previous rejection feedback:
{retry_feedback}

Current finding data:
{input_data}
"""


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


def _prepare_model_input(
    geometry_report: Mapping[str, Any],
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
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

    model_records: list[tuple[str, dict[str, Any]]] = []
    sources_by_id: dict[str, dict[str, Any]] = {}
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

        record: dict[str, Any] = {
            "finding_type": source_finding["reason"],
            "review_basis": (
                "The endpoint is inside the target wall body and does not meet "
                "its reference line; this condition is independent of the "
                "close-distance threshold."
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
    return model_records, sources_by_id


def _compare_explanations(
    response: _ExplanationResponse,
    record: dict[str, Any],
    finding_id: str,
) -> list[str]:
    item = response.explanations[0]
    return _validate_explanation_text(item, record, finding_id)


def _mask_source_identifiers(text: str, record: Mapping[str, Any]) -> str:
    masked = text
    for wall_name in (record["source_wall_name"], record["target_wall_name"]):
        pattern = _display_id_pattern(wall_name)
        if pattern:
            masked = re.sub(pattern, " ", masked, flags=re.IGNORECASE)
    return masked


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
) -> list[str]:
    errors: list[str] = []
    combined_text = f"{item.explanation} {item.architect_check}"
    if re.search(r"\b(?:angle|no[_ -]?review)\b", combined_text, re.IGNORECASE):
        errors.append(
            f"Explanation {finding_id!r} mentions a separate no_review check."
        )
    if re.search(r"\bWALL-[AB]\b", combined_text, re.IGNORECASE):
        errors.append(
            f"Explanation {finding_id!r} contains a worked-example placeholder."
        )

    explanation_mentions = _number_mentions(item.explanation, record)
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
    for value, unit in explanation_mentions:
        if value not in allowed_values:
            errors.append(
                f"Explanation {finding_id!r} contains a number "
                f"({value}) not present in its source measurements."
            )
        elif unit != "mm":
            errors.append(
                f"Explanation {finding_id!r} must state each measurement "
                "with its source unit 'mm'."
            )
    for expected_value, expected_unit, label in expected_measurements:
        if (expected_value, expected_unit) not in explanation_mentions:
            errors.append(
                f"Explanation {finding_id!r} is missing the exact "
                f"{label} value and unit ({expected_value} {expected_unit})."
            )

    check_mentions = _number_mentions(item.architect_check, record)
    if check_mentions:
        errors.append(
            f"architect_check for {finding_id!r} must not repeat "
            "numeric measurements."
        )
    if not _ARCHICAD_ACTION_PATTERN.match(item.architect_check):
        errors.append(
            f"architect_check for {finding_id!r} must begin with "
            "'In Archicad, inspect' and describe a concrete action."
        )
    for wall_name in (record["source_wall_name"], record["target_wall_name"]):
        if not re.search(
            _display_id_pattern(wall_name),
            item.architect_check,
            re.IGNORECASE,
        ):
            errors.append(
                f"architect_check for {finding_id!r} must name both "
                "wall IDs from Python."
            )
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


def explain_wall_end_findings(
    geometry_report: Mapping[str, Any],
    model_client: ExplanationModelClient,
) -> dict[str, Any]:
    """Explain only the two verified findings and join text to Python sources."""
    source_findings = geometry_report.get("wall_end_findings", [])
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
        model_records, sources_by_id = _prepare_model_input(geometry_report)
    except (KeyError, TypeError, ValueError) as exc:
        logger.info("Wall-end explanation not sent: %s", exc)
        result["validation"] = {
            "schema": "not_sent",
            "source_match": "failed",
            "details": str(exc),
        }
        return result

    joined_findings: list[dict[str, Any]] = []
    overall_errors: list[dict[str, Any]] = []
    for finding_id, record in model_records:
        previous_rejection_reason = "None; this is the first attempt."
        attempts: list[dict[str, Any]] = []
        accepted_result: dict[str, Any] | None = None

        for attempt_number in range(1, _MAX_ATTEMPTS + 1):
            prompt = _EXPLANATION_PROMPT.format(
                retry_feedback=previous_rejection_reason,
                input_data=json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                ),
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
                            "Schema, measurements, units, and architect "
                            "action passed validation."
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
            logger.info(
                "Wall-end finding %s attempt %d/%d %s "
                "(finish_reason=%s): %s",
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
        if accepted:
            explanation = accepted_result["explanations"][0]
            joined_finding = {
                "finding_id": finding_id,
                "source_finding": sources_by_id[finding_id],
                "explanation": explanation["explanation"],
                "architect_check": explanation["architect_check"],
            }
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

        result["finding_results"].append(
            {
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
                "attempts": attempts,
                "qwen_validated_result": accepted_result,
                "python_joined_finding": joined_finding,
            }
        )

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


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        geometry_report = retrieve_wall_geometry(ArchicadConnection())
    except (ArchicadConnectionError, TapirUnavailableError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        result = explain_wall_end_findings(
            geometry_report,
            LMStudioClient(max_tokens=1024),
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
