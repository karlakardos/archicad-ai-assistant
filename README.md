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

## Local Archicad geometry review

Start Archicad with the project open and the Tapir add-on available. To use
questions, also start LM Studio's local server and load a model. From the
repository root, run:

```bash
python3 -m archicad_ai_assistant.local_ui
```

Open `http://127.0.0.1:8765/` in your browser. The interface listens only on
IPv4 loopback. “Check current model” reads Archicad and builds the existing
Python QC report without saving or modifying the project. Local model answers
are optional and are labelled as unverified by Python. Claude and Groq options
remain disabled until configured; neither receives report data automatically.

Optional Claude and Groq comparisons use `ANTHROPIC_API_KEY`,
`ANTHROPIC_MODEL`, `GROQ_API_KEY`, and `GROQ_MODEL` from the process
environment. Set the required key and model name before starting the UI; do
not put API keys in the repository. An online option stays disabled until both
values are configured. Before each online question, confirm that the report
and question contain synthetic test-model data, not company data. The selected
provider receives the current Python report and that question only. Failed
requests show an error and never switch providers automatically.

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
- `inventory_archicad_elements`: returns the source values, Qwen's raw
  completion, its parsed parameter list, and whether the model output matched
  the source data.
- `analyze_archicad_elements`: reads element IDs, types, layer names, and
  dimensions, then asks the local model for evidence-backed potential
  inconsistencies. The default limit is 100; the maximum is 500.

All tools use only local MCP stdio and the local Archicad connection. The
analysis tool also requires the LM Studio local server to be running. There
are no drawing or modification tools.

The inventory tool is intentionally descriptive: it asks Qwen to transcribe
element IDs, types, layer names, and dimensions without judging them. Its
`qwen_raw_response` is the assistant message content returned by LM Studio;
`qwen_parsed_output` is that response parsed against a strict schema.
`archicad_source` is returned separately, and `validation.source_match`
reports differences without rewriting Qwen's response.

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
availability status, unit, and value. Length property values are converted
from Archicad's metres to millimetres without rounding; non-length values are
unchanged.
This method is read-only. The `analyze_archicad_elements` MCP tool reuses this
reader for `General_ElementID`, `ModelView_LayerName`, `General_Height`,
`General_Width`, and `General_Thickness`, then sends the structured records to
Qwen through LM Studio. Findings include their status, affected element IDs
and GUIDs, explanation, and the exact property values used as evidence.
Unavailable values remain unavailable; they are not treated as zero. Layer or
dimension differences are reported as potential issues unless the supplied
data establishes a direct contradiction.

## Read-only Tapir wall geometry check

The geometry check reads each wall's `General_3DLength` through the existing
Archicad connection and reads `details.begCoordinate` and
`details.endCoordinate` through Tapir's `GetDetailsOfElements` command. It
reports the endpoint coordinates in metres, the 2D Euclidean distance in
millimetres, and the difference from `General_3DLength`. It also reads Tapir's
wall `height` in metres and reports its millimetre conversion.

The read-only review checks classify the endpoint-based reference-line length
and wall height as `needs_review` only when their distance from the nearest
integer exceeds `0.000002 mm`. Connected-wall interior angles are calculated
independently from the endpoints and use a `0.00000002°` numerical tolerance.
Each check reports the original measurement, its fractional distance from the
nearest integer, tolerance, unit, and relevant wall GUIDs. `General_3DLength`
is retained for comparison but is not classified. This is an integer-only
rule: it does not assess design intent or use deviation from 90 degrees.
Interior angles are checked locally between straight wall segments. Endpoint
joins, endpoint-on-segment T-junctions, and interior crossings are recognized
within a separate 0.000000003 m positional tolerance. This tolerance is only
for recognizing connections; it is not a design tolerance. Angles use the
smaller undirected angle between each wall pair, so supplementary angles are
not duplicate findings. Disconnected walls produce no angle finding.
Non-straight or degenerate segments and collinear overlaps are reported under
`unsupported_geometry` rather than treated as successfully checked.

Wall-end checks are independent of wall length, height, and junction-angle
checks. An endpoint that meets another straight reference-line segment within
the same `0.000000003 m` positional tolerance is treated as a normal junction
and is not checked for wall-end proximity. Other endpoints are compared with
the finite plan footprint of each supported wall, including its end faces;
the calculation does not extend wall-face lines infinitely.

The footprint uses Tapir's `begThickness` and `endThickness` in metres,
`referenceLineLocation`, `offsetFromOutside` in metres, `flipped`, and `offset`.
`General_Thickness` in millimetres is a fallback when Tapir's endpoint
thicknesses are unavailable. The directed reference line and `flipped` value
identify which side is outside; `offsetFromOutside` and thickness locate the
two faces. The report's `wall_body_geometry` includes the reconstructed
outside/body sides and face coordinates so they can be checked against
Archicad. If the side is missing, both possible face distances are reported
as alternatives with `side: unknown`; ambiguous or unsupported geometry is
never treated as a successful check.

An endpoint inside another wall's body, but not on its reference line, is
reported as `needs_review` with reason `reference line ends inside wall`; the
smaller angle between the two reference-line directions is included and
classified with the existing integer-angle tolerance. An endpoint on a face
or outside the body is reported as `wall end close to wall` only when its
distance to that wall's nearest finite face is strictly less than the
configurable default of `600 mm`. Exactly `600 mm` does not trigger proximity
review. Findings include both wall GUIDs, the endpoint, nearest face and
distance, thickness used, and threshold. The distance is a geometric
proximity check, not a design tolerance.

The [Tapir command schema](https://archicad-api.com/commands/element-2.md)
defines wall endpoints as `details.begCoordinate` and `details.endCoordinate`,
each with `x` and `y`. Coordinates use the Graphisoft JSON API's SI units
(metres), not the project display units, as documented in the
[Graphisoft JSON Interface documentation](https://archicadapi.graphisoft.com/JSONInterfaceDocumentation/).
The script explicitly multiplies the calculated metre distance by 1000 to
report millimetres. It first calls Tapir's
`GetAddOnVersion`; if Tapir is not registered in the connected Archicad
instance, it stops with a diagnostic. The script makes no model changes and
does not save the project.

From the VS Code integrated terminal, with the repository as the working
directory:

1. Open the intended project in Archicad and close any blocking dialogs.
2. Save the project manually.
3. Run:

   ```bash
   PYTHONPATH=src python3 -m archicad_ai_assistant.wall_geometry
   ```

4. Compare the reported endpoint coordinates and lengths with the wall
   information displayed in Archicad.

## First local wall-end explanation experiment

This separate read-only script retrieves the current wall geometry again and
will send data to the existing local LM Studio/Qwen client only when the two
confirmed wall-end cases are present: SW - 012 stopping short of the bottom
wall, and SW - 013 ending inside SW - 005. Python generates deterministic
finding IDs and supplies the source measurements, units, threshold, display
IDs, GUIDs, and `needs_review` status. Qwen is asked only to explain those
findings in simple language and suggest a focused visual check; it does not
detect or classify geometry.

The script validates the response schema and requires an exact match between
input and returned finding IDs. The raw response and validation result are
reported separately. Python joins validated text to the unchanged source
findings, so measurements and GUIDs in the joined result remain the Python
values. Invalid JSON, missing/duplicate/unknown IDs, or extra explanations
are rejected and are not joined to source findings.

With the intended project open in Archicad, close blocking dialogs and save
manually, then run from the repository root in the VS Code terminal:

```bash
PYTHONPATH=src python3 -m archicad_ai_assistant.wall_end_explanation
```

The script does not add an MCP tool, modify the model, or save the project.
