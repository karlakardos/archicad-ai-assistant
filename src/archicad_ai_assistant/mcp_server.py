"""Read-only MCP server for Archicad 30."""

from mcp.server.fastmcp import FastMCP

from archicad_ai_assistant.archicad_connection import ArchicadConnection
from archicad_ai_assistant.element_analysis import (
    analyze_elements,
    inventory_elements,
)
from archicad_ai_assistant.model_client import LMStudioClient


mcp = FastMCP("Archicad 30 (read-only)")
archicad = ArchicadConnection()
model_client = LMStudioClient(max_tokens=1024)


@mcp.tool()
def check_archicad_connection() -> dict[str, int | bool]:
    """Check the local Archicad connection and count current-plan elements."""
    return {
        "connected": True,
        "element_count": archicad.get_element_count(),
    }


@mcp.tool()
def list_archicad_elements(limit: int = 100) -> dict[str, object]:
    """List element GUIDs and types from the current plan; limit must be 1–500."""
    return archicad.list_elements(limit)


@mcp.tool()
def inventory_archicad_elements(limit: int = 100) -> dict[str, object]:
    """Return Archicad element data and Qwen's exact parameter inventory."""
    return inventory_elements(archicad, model_client, limit)


@mcp.tool()
def analyze_archicad_elements(limit: int = 100) -> dict[str, object]:
    """Analyze current elements for potential data inconsistencies."""
    return analyze_elements(archicad, model_client, limit)


if __name__ == "__main__":
    mcp.run(transport="stdio")
