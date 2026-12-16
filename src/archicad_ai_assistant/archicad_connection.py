"""Small adapter around Graphisoft's installed Archicad Python package."""

from __future__ import annotations

from decimal import Decimal
from typing import Any
from uuid import UUID


def _get_element_type_names(commands: Any, elements: list[Any]) -> list[str]:
    type_results = commands.GetTypesOfElements(elements)
    if len(type_results) != len(elements):
        raise RuntimeError(
            "Archicad returned a different number of element types than "
            "requested elements."
        )

    type_names: list[str] = []
    for type_result in type_results:
        error = getattr(type_result, "error", None)
        if error is not None:
            raise RuntimeError(
                f"Archicad could not return an element type "
                f"({error.code}: {error.message})."
            )

        element_type = getattr(type_result, "typeOfElement", None)
        if element_type is None:
            raise RuntimeError(
                "Archicad returned neither an element type nor an error."
            )
        type_name = element_type.elementType
        if not isinstance(type_name, str):
            raise RuntimeError("Archicad returned an invalid element type.")
        type_names.append(type_name)

    return type_names


class ArchicadConnectionError(RuntimeError):
    """Raised when the Archicad connection cannot be established."""


class ArchicadConnection:
    """Lazily connect to Archicad through the official ``archicad`` package."""

    def __init__(self, connection: Any | None = None) -> None:
        self._connection = connection

    def _get_connection(self) -> Any:
        if self._connection is None:
            try:
                from archicad import ACConnection
            except ImportError as exc:
                raise ArchicadConnectionError(
                    "The official Graphisoft 'archicad' package is not available "
                    "in this Python environment."
                ) from exc

            self._connection = ACConnection.connect()
            if self._connection is None:
                raise ArchicadConnectionError(
                    "Could not connect to Archicad. Confirm Archicad is running "
                    "and its JSON API is available."
                )

        return self._connection

    def get_element_count(self) -> int:
        """Return the number of elements in the current Archicad plan."""
        elements = self._get_connection().commands.GetAllElements()
        return len(elements)

    def list_elements(self, limit: int = 100) -> dict[str, Any]:
        """Return current-plan element GUIDs and types, capped by ``limit``."""
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")

        commands = self._get_connection().commands
        elements = commands.GetAllElements()
        selected_elements = elements[:limit]
        element_types = _get_element_type_names(commands, selected_elements)

        results: list[dict[str, str]] = []
        for element, element_type in zip(
            selected_elements, element_types, strict=True
        ):
            guid = element.elementId.guid
            if not isinstance(guid, (str, UUID)):
                raise RuntimeError(
                    "Archicad returned an element without a valid GUID."
                )
            results.append({"guid": str(guid), "type": element_type})

        return {
            "total_count": len(elements),
            "returned_count": len(results),
            "truncated": len(elements) > len(results),
            "elements": results,
        }

    def get_element_properties(
        self,
        property_names: list[str],
        limit: int = 100,
        element_type: str | None = None,
    ) -> dict[str, Any]:
        """Read named properties, converting length values from metres to mm."""
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        if element_type is not None and (
            not isinstance(element_type, str) or not element_type.strip()
        ):
            raise ValueError("element_type must be a non-empty string when provided.")
        if not property_names:
            raise ValueError("property_names must contain at least one name.")
        if any(not isinstance(name, str) or not name.strip() for name in property_names):
            raise ValueError("property names must be non-empty strings.")
        if len(set(property_names)) != len(property_names):
            raise ValueError("property_names cannot contain duplicates.")

        connection = self._get_connection()
        commands = connection.commands
        elements = commands.GetAllElements()
        if element_type is None:
            total_count = len(elements)
            selected_elements = elements[:limit]
            selected_types = _get_element_type_names(commands, selected_elements)
        else:
            all_types = _get_element_type_names(commands, elements)
            matching_elements = [
                element
                for element, actual_type in zip(elements, all_types, strict=True)
                if actual_type == element_type
            ]
            total_count = len(matching_elements)
            selected_elements = matching_elements[:limit]
            selected_types = [element_type] * len(selected_elements)

        property_id_results = commands.GetPropertyIds(
            [
                connection.types.BuiltInPropertyUserId(name)
                for name in property_names
            ]
        )
        if len(property_id_results) != len(property_names):
            raise RuntimeError(
                "Archicad returned a different number of property IDs than "
                "requested properties."
            )

        property_ids = []
        for name, result in zip(property_names, property_id_results, strict=True):
            property_id = getattr(result, "propertyId", None)
            if property_id is None:
                error = getattr(result, "error", None)
                if error is None:
                    raise RuntimeError(
                        f"Archicad returned no property ID for {name!r}."
                    )
                raise RuntimeError(
                    f"Archicad could not resolve property {name!r} "
                    f"({error.code}: {error.message})."
                )
            property_ids.append(property_id)

        property_results = commands.GetPropertyValuesOfElements(
            selected_elements, property_ids
        )
        if len(property_results) != len(selected_elements):
            raise RuntimeError(
                "Archicad returned a different number of property results than "
                "requested elements."
            )

        results: list[dict[str, Any]] = []
        for element, actual_type, property_result in zip(
            selected_elements, selected_types, property_results, strict=True
        ):
            property_values = getattr(property_result, "propertyValues", None)
            if property_values is None:
                error = getattr(property_result, "error", None)
                if error is None:
                    raise RuntimeError(
                        "Archicad returned no property values and no error."
                    )
                raise RuntimeError(
                    "Archicad could not read element properties "
                    f"({error.code}: {error.message})."
                )
            if len(property_values) != len(property_names):
                raise RuntimeError(
                    "Archicad returned a different number of property values "
                    "than requested properties."
                )

            properties: dict[str, dict[str, Any]] = {}
            for name, property_id, value_result in zip(
                property_names,
                property_ids,
                property_values,
                strict=True,
            ):
                property_value = getattr(value_result, "propertyValue", None)
                if property_value is None:
                    error = getattr(value_result, "error", None)
                    if error is None:
                        raise RuntimeError(
                            f"Archicad returned no value or error for "
                            f"property {name!r}."
                        )
                    raise RuntimeError(
                        f"Archicad could not read property {name!r} "
                        f"({error.code}: {error.message})."
                    )

                value = (
                    connection.utilities.GetValueFromPropertyValue(
                        property_id, property_value
                    )
                    if property_value.status == "normal"
                    else None
                )
                unit = "mm" if property_value.type == "length" else None
                if (
                    property_value.type == "length"
                    and property_value.status == "normal"
                ):
                    if isinstance(value, bool) or not isinstance(
                        value, (int, float)
                    ):
                        raise RuntimeError(
                            f"Archicad returned a non-numeric value for length "
                            f"property {name!r}."
                        )
                    value = float(Decimal(str(value)) * 1000)
                properties[name] = {
                    "type": property_value.type,
                    "status": property_value.status,
                    "unit": unit,
                    "value": value,
                }

            guid = element.elementId.guid
            if not isinstance(guid, (str, UUID)):
                raise RuntimeError("Archicad returned an element without a valid GUID.")
            results.append(
                {
                    "guid": str(guid),
                    "type": actual_type,
                    "properties": properties,
                }
            )

        return {
            "total_count": total_count,
            "returned_count": len(results),
            "truncated": total_count > len(results),
            "elements": results,
        }

    def execute_tapir_command(
        self,
        command_name: str,
        parameters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a Tapir command through Graphisoft's JSON API."""
        if not isinstance(command_name, str) or not command_name.strip():
            raise ValueError("command_name must be a non-empty string.")

        connection = self._get_connection()
        response = connection.commands.ExecuteAddOnCommand(
            connection.types.AddOnCommandId("TapirCommand", command_name),
            parameters,
        )
        if not isinstance(response, dict):
            raise RuntimeError(
                f"Tapir command {command_name!r} returned an invalid response."
            )
        return response
