"""
Core type definitions for the OTel ingestion pipeline.

These types mirror the data structures used in Langfuse's TypeScript implementation,
providing Python equivalents for ResourceSpan, IngestionEvent, and related types.

Reference: packages/shared/src/server/otel/OtelIngestionProcessor.ts
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any


class ObservationType(str, enum.Enum):
    """
    Langfuse observation types that OTel spans can be mapped to.

    The mapper system (ObservationTypeMapper) determines which type each
    span corresponds to based on its attributes and scope data.
    """

    SPAN = "SPAN"
    GENERATION = "GENERATION"
    EVENT = "EVENT"
    EMBEDDING = "EMBEDDING"
    AGENT = "AGENT"
    TOOL = "TOOL"
    CHAIN = "CHAIN"
    RETRIEVER = "RETRIEVER"
    GUARDRAIL = "GUARDRAIL"
    EVALUATOR = "EVALUATOR"


class ObservationLevel(str, enum.Enum):
    """Observation severity level."""

    DEFAULT = "DEFAULT"
    DEBUG = "DEBUG"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class OtelAttribute:
    """
    A single OTel key-value attribute.

    OTel attributes use typed values (stringValue, intValue, doubleValue,
    boolValue, arrayValue, bytesValue). This class handles conversion
    to plain Python types.
    """

    key: str
    value: Any

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OtelAttribute:
        return cls(key=data.get("key", ""), value=data.get("value"))


@dataclass
class Span:
    """An individual OTel span within a scope."""

    trace_id: Any  # Can be Buffer, hex string, or dict with 'data' key
    span_id: Any
    parent_span_id: Any | None = None
    name: str = ""
    kind: int = 0
    start_time_unix_nano: int | dict[str, int] = 0
    end_time_unix_nano: int | dict[str, int] = 0
    attributes: list[OtelAttribute] = field(default_factory=list)
    events: list[Any] = field(default_factory=list)
    status: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Span:
        attrs = [
            OtelAttribute.from_dict(a) for a in data.get("attributes", []) or []
        ]
        return cls(
            trace_id=data.get("traceId"),
            span_id=data.get("spanId"),
            parent_span_id=data.get("parentSpanId"),
            name=data.get("name", ""),
            kind=data.get("kind", 0),
            start_time_unix_nano=data.get("startTimeUnixNano", 0),
            end_time_unix_nano=data.get("endTimeUnixNano", 0),
            attributes=attrs,
            events=data.get("events", []),
            status=data.get("status"),
        )


@dataclass
class Scope:
    """Instrumentation scope identifying the framework/library."""

    name: str = ""
    version: str | None = None
    attributes: list[OtelAttribute] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Scope:
        if not data:
            return cls()
        attrs = [
            OtelAttribute.from_dict(a) for a in data.get("attributes", []) or []
        ]
        return cls(
            name=data.get("name", ""),
            version=data.get("version"),
            attributes=attrs,
        )


@dataclass
class ScopeSpan:
    """A group of spans from a single instrumentation scope."""

    scope: Scope = field(default_factory=Scope)
    spans: list[Span] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScopeSpan:
        scope = Scope.from_dict(data.get("scope"))
        spans = [Span.from_dict(s) for s in data.get("spans", []) or []]
        return cls(scope=scope, spans=spans)


@dataclass
class Resource:
    """OTel resource describing the entity producing spans."""

    attributes: list[OtelAttribute] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Resource:
        if not data:
            return cls()
        attrs = [
            OtelAttribute.from_dict(a) for a in data.get("attributes", []) or []
        ]
        return cls(attributes=attrs)


@dataclass
class ResourceSpan:
    """
    Top-level OTel structure containing resource info and scope spans.

    This is the primary unit of data received from OTel-instrumented applications.
    Each ResourceSpan groups spans by their originating service/resource.
    """

    resource: Resource = field(default_factory=Resource)
    scope_spans: list[ScopeSpan] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResourceSpan:
        resource = Resource.from_dict(data.get("resource"))
        scope_spans = [
            ScopeSpan.from_dict(s) for s in data.get("scopeSpans", []) or []
        ]
        return cls(resource=resource, scope_spans=scope_spans)

    def total_span_count(self) -> int:
        """Count total spans across all scopes."""
        return sum(len(ss.spans) for ss in self.scope_spans)


@dataclass
class IngestionEvent:
    """
    Base Langfuse ingestion event produced by the pipeline.

    Events are the output of OTel-to-Langfuse conversion. Each OTel span
    produces one or more IngestionEvents (typically a trace-create and
    an observation-create).
    """

    id: str
    type: str  # e.g. "trace-create", "span-create", "generation-create"
    timestamp: str  # ISO 8601
    body: dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceEvent:
    """Trace-specific event body fields."""

    id: str
    timestamp: str
    environment: str | None = None
    name: str | None = None
    metadata: dict[str, Any] | None = None
    user_id: str | None = None
    session_id: str | None = None
    public: bool | None = None
    tags: list[str] | None = None
    version: str | None = None
    release: str | None = None
    input: Any = None
    output: Any = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict, excluding None values."""
        result: dict[str, Any] = {"id": self.id, "timestamp": self.timestamp}
        for attr_name in [
            "environment", "name", "metadata", "user_id", "session_id",
            "public", "tags", "version", "release", "input", "output",
        ]:
            val = getattr(self, attr_name)
            if val is not None:
                # Convert snake_case to camelCase for compatibility
                key = attr_name
                if "_" in key:
                    parts = key.split("_")
                    key = parts[0] + "".join(p.capitalize() for p in parts[1:])
                result[key] = val
        return result

    def is_shallow(self) -> bool:
        """
        Determine if this is a shallow trace (minimal fields only).

        Shallow traces contain only id, timestamp, and environment.
        Full traces have additional fields like name, metadata, userId, etc.
        """
        full_indicators = [
            self.name, self.metadata, self.user_id, self.session_id,
            self.public, self.tags, self.version, self.release,
            self.input, self.output,
        ]
        return not any(_has_meaningful_value(v) for v in full_indicators)


@dataclass
class ObservationEvent:
    """Observation-specific event body fields."""

    id: str
    trace_id: str
    parent_observation_id: str | None = None
    name: str | None = None
    start_time: str | None = None
    end_time: str | None = None
    environment: str | None = None
    observation_type: ObservationType = ObservationType.SPAN
    level: str = "DEFAULT"
    status_message: str | None = None
    version: str | None = None
    model: str | None = None
    model_parameters: dict[str, Any] | None = None
    prompt_name: str | None = None
    prompt_version: int | None = None
    usage_details: dict[str, Any] | None = None
    cost_details: dict[str, Any] | None = None
    completion_start_time: str | None = None
    metadata: dict[str, Any] | None = None
    input: Any = None
    output: Any = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict for ingestion event body."""
        result: dict[str, Any] = {
            "id": self.id,
            "traceId": self.trace_id,
        }
        field_map = {
            "parent_observation_id": "parentObservationId",
            "name": "name",
            "start_time": "startTime",
            "end_time": "endTime",
            "environment": "environment",
            "level": "level",
            "status_message": "statusMessage",
            "version": "version",
            "model": "model",
            "model_parameters": "modelParameters",
            "prompt_name": "promptName",
            "prompt_version": "promptVersion",
            "usage_details": "usageDetails",
            "cost_details": "costDetails",
            "completion_start_time": "completionStartTime",
            "metadata": "metadata",
            "input": "input",
            "output": "output",
        }
        for attr_name, key in field_map.items():
            val = getattr(self, attr_name)
            if val is not None:
                result[key] = val
        return result


def _has_meaningful_value(value: Any) -> bool:
    """Check if a value is non-null, non-empty."""
    if value is None or value == "":
        return False
    if isinstance(value, (list, dict)) and len(value) == 0:
        return False
    return True
