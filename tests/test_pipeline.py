"""
Tests for the OTel Ingestion Pipeline.

Tests cover the core pipeline components:
- Observation type mapping
- Input/output extraction
- Trace event generation
- ChatML normalization
- End-to-end processing
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.mappers import ObservationTypeMapperRegistry
from src.extractors import InputOutputExtractor
from src.processor import OtelIngestionProcessor
from src.processor.otel_ingestion_processor import ProcessorConfig
from src.normalizers import normalize_input, normalize_output
from src.normalizers.adapters.base import NormalizerContext
from src.utils.types import ResourceSpan
from src.utils.helpers import (
    convert_nano_timestamp_to_iso,
    parse_otel_id,
    has_meaningful_value,
    flatten_json_to_path_arrays,
)


# ============================================================
# Observation Type Mapper Tests
# ============================================================

def test_direct_langfuse_type_mapping():
    """Test direct langfuse.observation.type attribute mapping."""
    registry = ObservationTypeMapperRegistry()

    assert registry.map_to_observation_type(
        {"langfuse.observation.type": "generation"}
    ) == "GENERATION"

    assert registry.map_to_observation_type(
        {"langfuse.observation.type": "tool"}
    ) == "TOOL"

    assert registry.map_to_observation_type(
        {"langfuse.observation.type": "agent"}
    ) == "AGENT"


def test_openinference_mapping():
    """Test OpenInference semantic convention mapping."""
    registry = ObservationTypeMapperRegistry()

    assert registry.map_to_observation_type(
        {"openinference.span.kind": "LLM"}
    ) == "GENERATION"

    assert registry.map_to_observation_type(
        {"openinference.span.kind": "RETRIEVER"}
    ) == "RETRIEVER"

    assert registry.map_to_observation_type(
        {"openinference.span.kind": "EMBEDDING"}
    ) == "EMBEDDING"


def test_genai_operation_mapping():
    """Test OTel GenAI operation name mapping."""
    registry = ObservationTypeMapperRegistry()

    assert registry.map_to_observation_type(
        {"gen_ai.operation.name": "chat"}
    ) == "GENERATION"

    assert registry.map_to_observation_type(
        {"gen_ai.operation.name": "embeddings"}
    ) == "EMBEDDING"

    assert registry.map_to_observation_type(
        {"gen_ai.operation.name": "execute_tool"}
    ) == "TOOL"


def test_model_based_fallback():
    """Test model-based fallback to GENERATION."""
    registry = ObservationTypeMapperRegistry()

    assert registry.map_to_observation_type(
        {"gen_ai.request.model": "gpt-4"}
    ) == "GENERATION"

    assert registry.map_to_observation_type(
        {"model": "claude-3-opus"}
    ) == "GENERATION"


def test_default_to_span():
    """Test default fallback to SPAN when no mapper matches."""
    registry = ObservationTypeMapperRegistry()
    assert registry.map_to_observation_type({}) == "SPAN"
    assert registry.map_to_observation_type({"some.random.key": "value"}) == "SPAN"


def test_genai_tool_detection():
    """Test GenAI tool call detection."""
    registry = ObservationTypeMapperRegistry()

    assert registry.map_to_observation_type(
        {"gen_ai.tool.name": "search"}
    ) == "TOOL"

    assert registry.map_to_observation_type(
        {"gen_ai.tool.call.id": "call_123"}
    ) == "TOOL"


def test_priority_order():
    """Test that higher priority mappers win over lower ones."""
    registry = ObservationTypeMapperRegistry()

    # Direct mapping (P1) should win over GenAI (P3)
    result = registry.map_to_observation_type({
        "langfuse.observation.type": "span",
        "gen_ai.operation.name": "chat",
    })
    assert result == "SPAN"


# ============================================================
# Input/Output Extractor Tests
# ============================================================

def test_langfuse_sdk_extraction():
    """Test extraction from Langfuse SDK native attributes."""
    extractor = InputOutputExtractor()

    result = extractor.extract(
        events=[],
        attributes={
            "langfuse.observation.input": '{"messages": [{"role": "user", "content": "Hello"}]}',
            "langfuse.observation.output": '{"content": "Hi there!"}',
        },
        instrumentation_scope_name="langfuse-sdk",
    )

    assert result.input == {"messages": [{"role": "user", "content": "Hello"}]}
    assert result.output == {"content": "Hi there!"}


def test_vercel_ai_sdk_extraction():
    """Test extraction from Vercel AI SDK attributes."""
    extractor = InputOutputExtractor()

    result = extractor.extract(
        events=[],
        attributes={
            "ai.prompt.messages": '[{"role": "user", "content": "What is 2+2?"}]',
            "ai.response.text": "4",
        },
        instrumentation_scope_name="ai",
    )

    assert result.input == [{"role": "user", "content": "What is 2+2?"}]
    assert result.output == "4"


def test_generic_extraction():
    """Test generic fallback extraction."""
    extractor = InputOutputExtractor()

    result = extractor.extract(
        events=[],
        attributes={
            "input.value": '{"query": "test"}',
            "output.value": '{"result": "success"}',
        },
        instrumentation_scope_name="unknown-framework",
    )

    assert result.input == {"query": "test"}
    assert result.output == {"result": "success"}


# ============================================================
# ChatML Normalization Tests
# ============================================================

def test_normalize_openai_input():
    """Test normalization of OpenAI Chat Completions input."""
    data = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ]
    }
    result = normalize_input(data)
    assert result.success
    assert len(result.messages) == 2
    assert result.messages[0]["role"] == "system"
    assert result.messages[1]["role"] == "user"


def test_normalize_plain_messages():
    """Test normalization of plain message array."""
    data = [
        {"role": "user", "content": "What is AI?"},
        {"role": "assistant", "content": "AI is artificial intelligence."},
    ]
    result = normalize_input(data)
    assert result.success
    assert len(result.messages) == 2


def test_normalize_string_output():
    """Test normalization of plain string output."""
    result = normalize_output("Hello, world!")
    assert result.success
    assert result.messages[0]["role"] == "assistant"
    assert result.messages[0]["content"] == "Hello, world!"


def test_normalize_langgraph_format():
    """Test normalization of LangGraph type-based messages."""
    data = [
        {"type": "human", "content": "Tell me a joke"},
        {"type": "ai", "content": "Why did the chicken cross the road?"},
    ]
    ctx = NormalizerContext(metadata=data, data=data)
    result = normalize_input(data, ctx)
    assert result.success
    assert result.messages[0]["role"] == "user"
    assert result.messages[1]["role"] == "assistant"


# ============================================================
# Utility Tests
# ============================================================

def test_convert_nano_timestamp():
    """Test nanosecond timestamp conversion."""
    # Known timestamp: 2024-01-01T00:00:00Z in nanos
    nanos = 1704067200_000_000_000
    iso = convert_nano_timestamp_to_iso(nanos)
    assert "2024-01-01" in iso


def test_convert_nano_timestamp_high_low():
    """Test high/low dict timestamp conversion."""
    iso = convert_nano_timestamp_to_iso({"low": 0, "high": 0})
    # Should return current time for zero timestamp
    assert iso  # Just check it doesn't crash


def test_parse_otel_id_string():
    """Test parsing hex string ID."""
    assert parse_otel_id("abcdef1234567890") == "abcdef1234567890"


def test_parse_otel_id_bytes():
    """Test parsing bytes ID."""
    raw = bytes.fromhex("abcdef1234567890")
    assert parse_otel_id(raw) == "abcdef1234567890"


def test_parse_otel_id_dict():
    """Test parsing dict with data key."""
    raw = {"data": [0xab, 0xcd, 0xef]}
    assert parse_otel_id(raw) == "abcdef"


def test_has_meaningful_value():
    """Test meaningful value detection."""
    assert has_meaningful_value("hello") is True
    assert has_meaningful_value(42) is True
    assert has_meaningful_value([1]) is True
    assert has_meaningful_value({"a": 1}) is True

    assert has_meaningful_value(None) is False
    assert has_meaningful_value("") is False
    assert has_meaningful_value([]) is False
    assert has_meaningful_value({}) is False


def test_flatten_json():
    """Test JSON flattening to path arrays."""
    obj = {"foo": {"bar": "baz", "num": 42}}
    names, values = flatten_json_to_path_arrays(obj)
    assert "foo.bar" in names
    assert "foo.num" in names
    assert "baz" in values


# ============================================================
# End-to-End Processing Tests
# ============================================================

def test_end_to_end_simple_span():
    """Test full pipeline processing of a simple span."""
    resource_span = ResourceSpan.from_dict({
        "resource": {
            "attributes": [
                {"key": "service.name", "value": {"stringValue": "my-service"}},
                {"key": "telemetry.sdk.language", "value": {"stringValue": "python"}},
            ]
        },
        "scopeSpans": [{
            "scope": {"name": "openai", "version": "1.0.0"},
            "spans": [{
                "traceId": "abcdef1234567890abcdef1234567890",
                "spanId": "1234567890abcdef",
                "name": "chat gpt-4",
                "kind": 3,
                "startTimeUnixNano": 1704067200000000000,
                "endTimeUnixNano": 1704067201000000000,
                "attributes": [
                    {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                    {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4"}},
                ],
                "status": {"code": 1},
            }],
        }],
    })

    processor = OtelIngestionProcessor(
        ProcessorConfig(project_id="test-project")
    )
    events = processor.process_to_ingestion_events([resource_span])

    assert len(events) >= 2  # At least 1 trace + 1 observation

    trace_events = [e for e in events if e.type == "trace-create"]
    obs_events = [e for e in events if e.type != "trace-create"]

    assert len(trace_events) >= 1
    assert len(obs_events) >= 1

    # Observation should be GENERATION (gen_ai.operation.name = chat)
    assert obs_events[0].type == "generation-create"
    assert obs_events[0].body["model"] == "gpt-4"


def test_end_to_end_multiple_spans():
    """Test processing of multiple spans with parent-child relationships."""
    resource_span = ResourceSpan.from_dict({
        "resource": {
            "attributes": [
                {"key": "service.name", "value": {"stringValue": "agent-app"}},
            ]
        },
        "scopeSpans": [{
            "scope": {"name": "langfuse-sdk", "version": "3.5.0"},
            "spans": [
                {
                    "traceId": "aaaa0000bbbb1111cccc2222dddd3333",
                    "spanId": "1111000011110000",
                    "name": "agent-workflow",
                    "kind": 1,
                    "startTimeUnixNano": 1704067200000000000,
                    "endTimeUnixNano": 1704067210000000000,
                    "attributes": [
                        {"key": "langfuse.observation.type", "value": {"stringValue": "agent"}},
                        {"key": "langfuse.trace.name", "value": {"stringValue": "My Agent"}},
                    ],
                    "status": {"code": 1},
                },
                {
                    "traceId": "aaaa0000bbbb1111cccc2222dddd3333",
                    "spanId": "2222000022220000",
                    "parentSpanId": "1111000011110000",
                    "name": "llm-call",
                    "kind": 3,
                    "startTimeUnixNano": 1704067201000000000,
                    "endTimeUnixNano": 1704067205000000000,
                    "attributes": [
                        {"key": "langfuse.observation.type", "value": {"stringValue": "generation"}},
                        {"key": "langfuse.observation.model.name", "value": {"stringValue": "gpt-4o"}},
                    ],
                    "status": {"code": 1},
                },
            ],
        }],
    })

    processor = OtelIngestionProcessor(
        ProcessorConfig(project_id="test-project")
    )
    events = processor.process_to_ingestion_events([resource_span])

    # Should have trace + 2 observations (agent + generation)
    trace_events = [e for e in events if e.type == "trace-create"]
    agent_events = [e for e in events if e.type == "agent-create"]
    gen_events = [e for e in events if e.type == "generation-create"]

    assert len(trace_events) >= 1
    assert len(agent_events) == 1
    assert len(gen_events) == 1

    # Verify trace name from root span
    assert trace_events[0].body.get("name") == "My Agent"


if __name__ == "__main__":
    # Run all tests
    test_funcs = [v for k, v in globals().items() if k.startswith("test_")]
    passed = 0
    failed = 0
    for func in test_funcs:
        try:
            func()
            print(f"  PASS: {func.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL: {func.__name__}: {e}")
            failed += 1

    print(f"\n{'=' * 50}")
    print(f"Results: {passed} passed, {failed} failed, {passed + failed} total")

    if failed > 0:
        sys.exit(1)
