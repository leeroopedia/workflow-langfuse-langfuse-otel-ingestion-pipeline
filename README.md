# Langfuse OpenTelemetry Ingestion Pipeline

> Converts OpenTelemetry spans from 20+ AI frameworks into Langfuse traces via framework detection, attribute extraction, and ChatML normalization.

## Overview

### What is this?

This pipeline processes standard OpenTelemetry trace data emitted by AI applications and converts it into Langfuse's native trace and observation format. It bridges the gap between the generic OTel span model and Langfuse's domain-specific representation of LLM interactions (generations, tool calls, agent workflows, etc.).

### Why use this?

AI applications instrumented with OpenTelemetry need their trace data translated into a format that captures the semantics of LLM operations — model names, token usage, input/output messages, tool calls, and cost details. Without this pipeline, the rich metadata embedded in OTel spans from frameworks like LangChain, OpenAI, Vercel AI SDK, or Pydantic AI would be lost or stored as opaque key-value pairs.

### When to use this?

Use this pipeline when LLM applications instrumented with any OTel-compatible AI framework send trace data to Langfuse. This covers 20+ frameworks including:

- **LLM Providers:** OpenAI, Anthropic, Google Gemini/Vertex AI, AWS Bedrock
- **Agent Frameworks:** LangChain, LangGraph, OpenAI Agents, Pydantic AI, Microsoft Semantic Kernel
- **SDK Wrappers:** Vercel AI SDK, LlamaIndex, LiteLLM, TraceLoop
- **Others:** MLflow, SmolAgents, LiveKit, Google ADK

**Example use cases:**
- Processing OTel spans from a LangChain application into Langfuse traces with proper generation/chain/tool type mapping
- Converting Vercel AI SDK telemetry into structured Langfuse observations with token usage and cost tracking
- Ingesting multi-framework agent traces where different spans use different attribute conventions

---

## Quick Start

### Prerequisites

- Python 3.10+
- No external dependencies for core functionality (stdlib only)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-langfuse-langfuse-otel-ingestion-pipeline.git
cd workflow-langfuse-langfuse-otel-ingestion-pipeline
pip install -r requirements.txt  # Optional dependencies only
```

### Basic Usage

```bash
# Process an OTel ExportTraceServiceRequest JSON file
python scripts/run_pipeline.py --input config/example_spans.json --project-id my-project

# Save output to a file
python scripts/run_pipeline.py --input config/example_spans.json --output output/events.json

# Inspect the framework detection mapper registry
python scripts/inspect_mappers.py

# Test mapper detection with specific attributes
python scripts/inspect_mappers.py --test-attributes '{"gen_ai.operation.name": "chat"}'

# Test ChatML normalization on a data file
python scripts/normalize_chatml.py --input config/example_spans.json
```

### Run Tests

```bash
python tests/test_pipeline.py
```

---

## Project Structure

```
workflow-langfuse-langfuse-otel-ingestion-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── pipeline_config.yaml          # Pipeline configuration and defaults
│   └── example_spans.json            # Example OTel ExportTraceServiceRequest
├── src/
│   ├── __init__.py
│   ├── endpoint/                     # Step 1: OTel endpoint reception
│   │   ├── __init__.py
│   │   └── receiver.py               # HTTP request parsing (JSON/Protobuf/gzip)
│   ├── processor/                    # Steps 2 & 5: Core processing
│   │   ├── __init__.py
│   │   └── otel_ingestion_processor.py  # ResourceSpan → IngestionEvent conversion
│   ├── mappers/                      # Step 3: Framework detection
│   │   ├── __init__.py
│   │   └── observation_type_mapper.py   # Priority-based type mapping registry
│   ├── extractors/                   # Step 4: Input/output extraction
│   │   ├── __init__.py
│   │   └── input_output_extractor.py    # Framework-specific attribute extraction
│   ├── normalizers/                  # Step 6: ChatML normalization
│   │   ├── __init__.py
│   │   ├── chatml_normalizer.py         # Core normalization logic
│   │   └── adapters/                    # Provider-specific adapters
│   │       ├── __init__.py              # Adapter registry and selection
│   │       ├── base.py                  # Adapter protocol and types
│   │       ├── openai_adapter.py        # OpenAI Chat Completions/Responses
│   │       ├── langgraph_adapter.py     # LangGraph/LangChain
│   │       ├── vercel_aisdk_adapter.py  # Vercel AI SDK v5
│   │       ├── gemini_adapter.py        # Google Gemini/VertexAI
│   │       └── generic_adapter.py       # Universal fallback
│   ├── queue/                        # Steps 2 & 7: Queue dispatch and processing
│   │   ├── __init__.py
│   │   ├── dispatcher.py               # S3 upload + queue dispatch
│   │   └── worker_processor.py          # Queue job processing
│   └── utils/                        # Shared utilities
│       ├── __init__.py
│       ├── types.py                     # Core type definitions
│       ├── attributes.py                # Langfuse OTel attribute constants
│       └── helpers.py                   # Timestamp, ID, and value utilities
├── scripts/
│   ├── run_pipeline.py               # Main entry point: process OTel spans
│   ├── inspect_mappers.py            # Debug framework detection mappers
│   └── normalize_chatml.py           # Test ChatML normalization
└── tests/
    ├── __init__.py
    └── test_pipeline.py              # Comprehensive test suite
```

**Why this structure?** The pipeline follows a data processing/ETL pattern where data flows through distinct transformation stages. Each stage (endpoint → processor → mappers → extractors → normalizers → queue) is isolated in its own module, matching the 7-step execution flow described in the Langfuse OTel ingestion workflow. The `adapters/` subdirectory within normalizers uses a registry pattern because the ChatML normalization handles 8+ distinct provider formats.

---

## Configuration

The pipeline is configured via `config/pipeline_config.yaml` and can be customized for different deployment scenarios.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `queue.shard_count` | Number of queue shards for horizontal scaling | `1` |
| `queue.retry_attempts` | Max retry attempts for failed jobs | `6` |
| `queue.backoff_delay_ms` | Initial exponential backoff delay | `5000` |
| `deduplication.ttl_seconds` | Redis dedup key TTL | `600` |
| `framework_detection.default_type` | Default observation type when no mapper matches | `SPAN` |

---

## Detailed Usage

### Pipeline Execution Flow

The pipeline processes OTel spans through 7 sequential steps:

#### Step 1: OTel Endpoint Reception
Receives `ExportTraceServiceRequest` payloads via HTTP POST. Supports both Protobuf and JSON content types with automatic gzip decompression.

```python
from src.endpoint import OtelEndpointReceiver

receiver = OtelEndpointReceiver()
parsed = receiver.parse_request(
    body=raw_bytes,
    content_type="application/json",
    auth_context={"project_id": "my-project"},
)
```

#### Step 2: S3 Upload and Queue Dispatch
Raw ResourceSpans are uploaded to blob storage and a lightweight job reference is dispatched to the processing queue.

```python
from src.queue import QueueDispatcher

dispatcher = QueueDispatcher()
file_key = dispatcher.dispatch(
    resource_spans=spans_as_dicts,
    project_id="my-project",
)
```

#### Step 3: Framework Detection
The `ObservationTypeMapperRegistry` examines span attributes to detect the originating framework and map each span to a Langfuse observation type.

```python
from src.mappers import ObservationTypeMapperRegistry

registry = ObservationTypeMapperRegistry()
obs_type = registry.map_to_observation_type(
    attributes={"gen_ai.operation.name": "chat"},
    resource_attributes={"service.name": "my-app"},
)
# Returns: "GENERATION"
```

**Mapper priorities (lower = higher priority):**

| Priority | Mapper | Detection Method |
|----------|--------|-----------------|
| P0 | Python SDK v3.3.0 Override | Scope + generation attributes |
| P1 | Langfuse Direct | `langfuse.observation.type` attribute |
| P2 | OpenInference | `openinference.span.kind` attribute |
| P3 | OTel GenAI | `gen_ai.operation.name` attribute |
| P4 | Vercel AI SDK (Generation) | `operation.name` + model info |
| P5 | Vercel AI SDK (Span) | `operation.name` prefix `ai.*` |
| P6 | GenAI Tool | `gen_ai.tool.*` attributes |
| P7 | Model-Based | Any model attribute present |

#### Step 4: Input/Output Extraction
Framework-specific attribute keys are used to extract input and output data from each span.

```python
from src.extractors import InputOutputExtractor

extractor = InputOutputExtractor()
result = extractor.extract(
    events=span_events,
    attributes=span_attributes,
    instrumentation_scope_name="openai",
)
# result.input, result.output, result.filtered_attributes
```

#### Step 5: Trace and Observation Event Generation
Root spans generate full trace events. Every span generates an observation event. Deduplication filters redundant shallow traces.

#### Step 6: ChatML Normalization
Input/output data passes through the ChatML adapter system for normalization into a unified message format.

```python
from src.normalizers import normalize_input

result = normalize_input({"messages": [{"role": "user", "content": "Hello"}]})
# result.success = True, result.messages = [{"role": "user", "content": "Hello"}]
```

#### Step 7: Ingestion and Post-Processing
Events are split into traces (for dual-database storage) and observations (written to ClickHouse). Evaluation scheduling occurs if configured.

### Using the Pipeline Programmatically

```python
from src.processor import OtelIngestionProcessor
from src.processor.otel_ingestion_processor import ProcessorConfig
from src.utils.types import ResourceSpan

# Parse OTel data
resource_span = ResourceSpan.from_dict(otel_export_dict["resourceSpans"][0])

# Process through the pipeline
processor = OtelIngestionProcessor(
    ProcessorConfig(project_id="my-project")
)
events = processor.process_to_ingestion_events([resource_span])

# Events are now Langfuse IngestionEvent objects
for event in events:
    print(f"{event.type}: {event.body.get('name', event.body.get('id'))}")
```

---

## Development

### Running Tests

```bash
# Run the test suite directly
python tests/test_pipeline.py

# Or with pytest (if installed)
pytest tests/ -v
```

### Adding a New Framework Adapter

To add support for a new ChatML format:

1. Create a new adapter file in `src/normalizers/adapters/`
2. Implement the `ProviderAdapter` protocol (id, detect, preprocess)
3. Register it in `src/normalizers/adapters/__init__.py`

To add a new observation type mapper:

1. Add a new mapper entry in `ObservationTypeMapperRegistry._create_default_mappers()`
2. Choose an appropriate priority number
3. Implement `can_map` and `map_to_observation_type` logic

---

## References

- [Langfuse Repository](https://github.com/langfuse/langfuse) — Source implementation
- [Langfuse OTel Documentation](https://langfuse.com/docs/opentelemetry) — Integration guide
- [OpenTelemetry Specification](https://opentelemetry.io/docs/specs/otel/) — OTel protocol reference
- [OTel GenAI Semantic Conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — AI-specific attribute conventions

---

## License

MIT
