# Archicad MCP Assistant

A read-only MCP server for Claude Desktop that connects to Archicad 30 through
Graphisoft's official `archicad` Python package. It does not install or replace
that package and does not create or modify Archicad elements.

## Requirements

- Archicad 30 running with its local JSON API available.
- Python 3.14.4, in the same Python environment where
  `archicad` 30.3000 is installed.
- The MCP Python SDK (`mcp`).
- Pydantic 2, used by the local-model interpretation evaluation.

The server uses Graphisoft's tested `ACConnection.connect()`,
`GetAllElements()`, and `GetTypesOfElements()` calls.
The connection adapter also reads built-in element properties through
`GetPropertyIds()` and `GetPropertyValuesOfElements()`. The element analysis
tool passes selected read-only properties to the local model; raw property
retrieval is not exposed as a separate MCP tool.

## Install

In the Python environment that already has the Graphisoft package:

```bash
python3 -m pip install -r requirements.txt
```

This installs the MCP SDK and this project. It does not install another
Archicad connector.

## Run tests

```bash
python3 -m unittest discover -s tests
```

## Local model client

`LMStudioClient` sends prompts to LM Studio's OpenAI-compatible API at
`http://localhost:1234/v1` using Python's standard library. Its default model
ID is `qwen2.5-3b-instruct-mlx`; both the model ID and base URL can be supplied
when creating the client. Start LM Studio's local server before making a live
request:

```python
from archicad_ai_assistant.model_client import LMStudioClient

client = LMStudioClient()
print(client.generate("Reply with a short greeting."))
```

The model-client unit tests use a mocked HTTP response and do not require
LM Studio to be running.

## Local model interpretation evaluation

This opt-in robustness evaluation sends three alternative formulations and
the original successful V3 prompt to the local model, using the same LM
Studio JSON Schema and Pydantic validation for all four cases. It prints and
preserves each raw response, then explicitly converts units to metres for
comparison. The two footprint sides are compared without regard to order, so
reversing “5 by 4” to “4 by 5” is accepted. It does not connect to Archicad.
Start the LM Studio server first, then run only this evaluation module:

```bash
python3 -m unittest discover -s tests -p evaluate_local_model.py -v
```

The module is named separately so ordinary test discovery does not call the
live model. The formulations, schema, expected values, and validation rules
are kept together for repeatable comparisons with other model providers.
Structured output constrains JSON layout, so this evaluates extraction under
that constraint rather than free-form JSON formatting.

## Claude Desktop

Use the absolute path to the Python executable from the environment above and
the absolute path to this project's `src` directory in Claude Desktop's MCP
configuration:

```json
{
  "mcpServers": {
    "archicad": {
      "command": "/absolute/path/to/python3",
      "args": [
        "-m",
        "archicad_ai_assistant.mcp_server"
      ],
      "env": {
        "PYTHONPATH": "/absolute/path/to/archicad-ai-assistant/src"
      }
    }
  }
}
```

Restart Claude Desktop after saving the configuration. Keep Archicad open with
the JSON API enabled before calling the tools.

## Available read-only tools

- `check_archicad_connection`: verifies the connection by reading the current
  plan and returns its element count.
- `list_archicad_elements`: returns current-plan element GUIDs and types. The
  default limit is 100; the maximum is 500.
- `analyze_archicad_elements`: reads element IDs, types, layer names, and
  dimensions, then asks the local model for evidence-backed potential
  inconsistencies. The default limit is 100; the maximum is 500.

All tools use only local MCP stdio and the local Archicad connection. The
analysis tool also requires the LM Studio local server to be running. There
are no drawing or modification tools.

## Read Archicad element properties from Python

The connection adapter can read named built-in properties from the current
plan. For example, with Archicad open and its JSON API available:

```python
from archicad_ai_assistant.archicad_connection import ArchicadConnection

archicad = ArchicadConnection()
result = archicad.get_element_properties(
    ["General_ElementID", "General_Height", "General_Width", "General_Thickness"]
)
print(result)
```

The result includes element GUIDs, element types, and each property's type,
availability status, and value. Archicad length property values are in metres.
This method is read-only. The `analyze_archicad_elements` MCP tool reuses this
reader for `General_ElementID`, `ModelView_LayerName`, `General_Height`,
`General_Width`, and `General_Thickness`, then sends the structured records to
Qwen through LM Studio. Findings include their status, affected element IDs
and GUIDs, explanation, and the exact property values used as evidence.
Unavailable values remain unavailable; they are not treated as zero. Layer or
dimension differences are reported as potential issues unless the supplied
data establishes a direct contradiction.
