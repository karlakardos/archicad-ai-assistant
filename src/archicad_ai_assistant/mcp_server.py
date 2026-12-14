"""Read-only MCP server for Archicad 30."""

from mcp.server.fastmcp import FastMCP

from archicad_ai_assistant.archicad_connection import ArchicadConnection


mcp = FastMCP("Archicad 30 (read-only)")
archicad = ArchicadConnection()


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


if __name__ == "__main__":
    mcp.run(transport="stdio")
