"""Small adapter around Graphisoft's installed Archicad Python package."""

from __future__ import annotations

from typing import Any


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
        element_ids = [element.elementId for element in selected_elements]
        element_types = commands.GetTypesOfElements(element_ids)

        if len(element_types) != len(selected_elements):
            raise RuntimeError(
                "Archicad returned a different number of element types than "
                "requested elements."
            )

        results: list[dict[str, str]] = []
        for element, element_type in zip(
            selected_elements, element_types, strict=True
        ):
            guid = element.elementId.guid
            type_name = element_type.elementType
            if not isinstance(guid, str) or not isinstance(type_name, str):
                raise RuntimeError(
                    "Archicad returned an element without a string GUID or type."
                )
            results.append({"guid": guid, "type": type_name})

        return {
            "total_count": len(elements),
            "returned_count": len(results),
            "truncated": len(elements) > len(results),
            "elements": results,
        }
