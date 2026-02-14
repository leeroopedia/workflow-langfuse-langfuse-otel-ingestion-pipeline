"""
OTel Ingestion Processor (Steps 2 and 5)

Core processor that converts OpenTelemetry resource spans into Langfuse
ingestion events. Manages:
  - S3 upload and queue dispatch (Step 2)
  - Framework detection and type mapping (Step 3 - via ObservationTypeMapperRegistry)
  - Input/output extraction (Step 4 - via InputOutputExtractor)
  - Trace and observation event generation (Step 5)
  - Trace deduplication via seen-traces set

Reference: packages/shared/src/server/otel/OtelIngestionProcessor.ts
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.extractors import InputOutputExtractor
from src.mappers import ObservationTypeMapperRegistry
from src.utils.attributes import LangfuseOtelSpanAttributes
from src.utils.helpers import (
    convert_nano_timestamp_to_iso,
    extract_attributes_dict,
    has_meaningful_value,
    parse_otel_id,
)
from src.utils.types import (
    IngestionEvent,
    ObservationLevel,
    ObservationType,
    ResourceSpan,
)

logger = logging.getLogger(__name__)


@dataclass
class ProcessorConfig:
    """Configuration for the OTel ingestion processor."""

    project_id: str
    public_key: str | None = None
    org_id: str | None = None
    propagated_headers: dict[str, str] = field(default_factory=dict)


@dataclass
class ProcessingStats:
    """Statistics from a processing run."""

    total_spans: int = 0
    trace_events: int = 0
    observation_events: int = 0
    shallow_traces: int = 0
    full_traces: int = 0
    deduplicated: int = 0


class OtelIngestionProcessor:
    """
    Converts OpenTelemetry resource spans into Langfuse ingestion events.

    This is the central processing component of the OTel ingestion pipeline.
    It orchestrates framework detection, input/output extraction, and event
    generation for each incoming OTel span.

    Usage:
        processor = OtelIngestionProcessor(ProcessorConfig(project_id="my-project"))
        events = processor.process_to_ingestion_events(resource_spans)
        # events: list of IngestionEvent (trace-create, span-create, generation-create, etc.)
    """

    def __init__(self, config: ProcessorConfig) -> None:
        self.config = config
        self._type_mapper = ObservationTypeMapperRegistry()
        self._extractor = InputOutputExtractor()
        self._seen_traces: set[str] = set()
        self._stats = ProcessingStats()

    def process_to_ingestion_events(
        self,
        resource_spans: list[ResourceSpan],
    ) -> list[IngestionEvent]:
        """
        Process resource spans and convert them to Langfuse ingestion events.

        Handles trace deduplication and filters redundant shallow trace events
        when full trace events exist for the same trace ID.

        Args:
            resource_spans: List of OTel ResourceSpan objects to process.

        Returns:
            List of IngestionEvent objects ready for downstream storage.
        """
        if not resource_spans:
            return []

        self._stats = ProcessingStats()
        self._stats.total_spans = sum(
            rs.total_span_count() for rs in resource_spans
        )

        # Process all resource spans
        all_events: list[IngestionEvent] = []
        for resource_span in resource_spans:
            events = self._process_resource_span(resource_span)
            all_events.extend(events)

        # Filter redundant shallow traces
        final_events = self._filter_redundant_shallow_traces(all_events)
        self._stats.deduplicated = len(all_events) - len(final_events)

        logger.info(
            "Processed %d spans → %d events (%d traces, %d observations, %d deduplicated)",
            self._stats.total_spans,
            len(final_events),
            self._stats.trace_events,
            self._stats.observation_events,
            self._stats.deduplicated,
        )

        return final_events

    @property
    def stats(self) -> ProcessingStats:
        """Get statistics from the last processing run."""
        return self._stats

    def _process_resource_span(
        self, resource_span: ResourceSpan
    ) -> list[IngestionEvent]:
        """Process a single ResourceSpan into ingestion events."""
        resource_attributes = extract_attributes_dict(
            [{"key": a.key, "value": a.value} for a in resource_span.resource.attributes]
        )
        events: list[IngestionEvent] = []

        for scope_span in resource_span.scope_spans:
            is_langfuse_sdk = (scope_span.scope.name or "").startswith("langfuse-sdk")
            scope_attributes = extract_attributes_dict(
                [{"key": a.key, "value": a.value} for a in scope_span.scope.attributes]
            )
            scope_data = {
                "name": scope_span.scope.name,
                "version": scope_span.scope.version,
            }

            for span in scope_span.spans:
                span_events = self._process_span(
                    span=span,
                    scope_span=scope_span,
                    resource_attributes=resource_attributes,
                    scope_attributes=scope_attributes,
                    scope_data=scope_data,
                    is_langfuse_sdk=is_langfuse_sdk,
                )
                events.extend(span_events)

        return events

    def _process_span(
        self,
        *,
        span: Any,
        scope_span: Any,
        resource_attributes: dict[str, Any],
        scope_attributes: dict[str, Any],
        scope_data: dict[str, Any],
        is_langfuse_sdk: bool,
    ) -> list[IngestionEvent]:
        """Process a single span into trace + observation events."""
        events: list[IngestionEvent] = []

        attributes = extract_attributes_dict(
            [{"key": a.key, "value": a.value} for a in span.attributes]
        )

        # Parse IDs
        is_litellm = scope_data.get("name") == "litellm"
        trace_id = (
            str(attributes.get("langfuse.trace.id"))
            if is_litellm and attributes.get("langfuse.trace.id")
            else parse_otel_id(span.trace_id)
        )
        parent_observation_id = (
            parse_otel_id(span.parent_span_id) if span.parent_span_id else None
        )

        start_time_iso = convert_nano_timestamp_to_iso(span.start_time_unix_nano)
        end_time_iso = convert_nano_timestamp_to_iso(span.end_time_unix_nano)

        is_root_span = (
            not parent_observation_id
            or str(attributes.get(LangfuseOtelSpanAttributes.AS_ROOT)) == "true"
        )
        has_trace_updates = self._has_trace_updates(attributes)

        # Create trace event if needed
        if is_root_span or has_trace_updates or trace_id not in self._seen_traces:
            trace_event = self._create_trace_event(
                trace_id=trace_id,
                start_time_iso=start_time_iso,
                attributes=attributes,
                resource_attributes=resource_attributes,
                scope_data=scope_data,
                scope_attributes=scope_attributes,
                is_langfuse_sdk=is_langfuse_sdk,
                is_root_span=is_root_span,
                has_trace_updates=has_trace_updates,
                span=span,
            )
            events.append(trace_event)
            self._seen_traces.add(trace_id)
            self._stats.trace_events += 1

        # Create observation event
        observation_event = self._create_observation_event(
            span=span,
            trace_id=trace_id,
            parent_observation_id=parent_observation_id,
            attributes=attributes,
            resource_attributes=resource_attributes,
            scope_data=scope_data,
            scope_attributes=scope_attributes,
            is_langfuse_sdk=is_langfuse_sdk,
            start_time_iso=start_time_iso,
            end_time_iso=end_time_iso,
        )
        events.append(observation_event)
        self._stats.observation_events += 1

        return events

    def _create_trace_event(
        self,
        *,
        trace_id: str,
        start_time_iso: str,
        attributes: dict[str, Any],
        resource_attributes: dict[str, Any],
        scope_data: dict[str, Any],
        scope_attributes: dict[str, Any],
        is_langfuse_sdk: bool,
        is_root_span: bool,
        has_trace_updates: bool,
        span: Any,
    ) -> IngestionEvent:
        """
        Create a trace-create ingestion event.

        Root spans produce full traces (with name, metadata, userId, etc.).
        Non-root spans with no trace updates produce shallow traces
        (only id, timestamp, environment).
        """
        environment = self._extract_environment(attributes, resource_attributes)

        # Start with shallow trace
        trace_body: dict[str, Any] = {
            "id": trace_id,
            "timestamp": start_time_iso,
        }
        if environment:
            trace_body["environment"] = environment

        scope_name = scope_data.get("name", "")

        if is_root_span or has_trace_updates:
            # Full trace with all fields
            extraction = self._extractor.extract(
                events=span.events if hasattr(span, "events") else [],
                attributes=attributes,
                instrumentation_scope_name=scope_name,
                domain="trace",
            )

            trace_body.update({
                "name": (
                    attributes.get(LangfuseOtelSpanAttributes.TRACE_NAME)
                    or span.name
                ),
                "metadata": {
                    "resourceAttributes": resource_attributes,
                    "scope": {
                        "name": scope_data.get("name"),
                        "version": scope_data.get("version"),
                        "attributes": scope_attributes,
                    },
                    **(
                        {}
                        if is_langfuse_sdk
                        else {"attributes": extraction.filtered_attributes}
                    ),
                },
                "version": (
                    attributes.get(LangfuseOtelSpanAttributes.VERSION)
                    or resource_attributes.get("service.version")
                ),
                "release": (
                    attributes.get(LangfuseOtelSpanAttributes.RELEASE)
                    or resource_attributes.get(LangfuseOtelSpanAttributes.RELEASE)
                ),
                "userId": self._extract_user_id(attributes),
                "sessionId": self._extract_session_id(attributes),
                "public": self._extract_public(attributes),
                "tags": self._extract_tags(attributes),
                "input": extraction.input,
                "output": extraction.output,
            })
            self._stats.full_traces += 1
        else:
            self._stats.shallow_traces += 1

        return IngestionEvent(
            id=str(uuid.uuid4()),
            type="trace-create",
            timestamp=start_time_iso,
            body=trace_body,
        )

    def _create_observation_event(
        self,
        *,
        span: Any,
        trace_id: str,
        parent_observation_id: str | None,
        attributes: dict[str, Any],
        resource_attributes: dict[str, Any],
        scope_data: dict[str, Any],
        scope_attributes: dict[str, Any],
        is_langfuse_sdk: bool,
        start_time_iso: str,
        end_time_iso: str,
    ) -> IngestionEvent:
        """Create an observation ingestion event (span-create, generation-create, etc.)."""
        scope_name = scope_data.get("name", "")

        # Extract input/output
        extraction = self._extractor.extract(
            events=span.events if hasattr(span, "events") else [],
            attributes=attributes,
            instrumentation_scope_name=scope_name,
        )

        # Determine observation type
        obs_type = self._type_mapper.map_to_observation_type(
            attributes, resource_attributes, scope_data
        )

        # Extract model info
        model_name = self._extract_model_name(attributes)
        model_parameters = self._extract_model_parameters(attributes, scope_name)

        observation_body: dict[str, Any] = {
            "id": parse_otel_id(span.span_id),
            "traceId": trace_id,
            "parentObservationId": parent_observation_id,
            "name": span.name,
            "startTime": start_time_iso,
            "endTime": end_time_iso,
            "environment": self._extract_environment(attributes, resource_attributes),
            "level": (
                attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_LEVEL)
                or (
                    ObservationLevel.ERROR
                    if (span.status or {}).get("code") == 2
                    else ObservationLevel.DEFAULT
                )
            ),
            "statusMessage": (
                attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_STATUS_MESSAGE)
                or (span.status or {}).get("message")
            ),
            "version": (
                attributes.get(LangfuseOtelSpanAttributes.VERSION)
                or resource_attributes.get("service.version")
            ),
            "model": model_name,
            "modelParameters": model_parameters,
            "promptName": (
                attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_PROMPT_NAME)
                or attributes.get("langfuse.prompt.name")
            ),
            "promptVersion": (
                attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_PROMPT_VERSION)
                or attributes.get("langfuse.prompt.version")
            ),
            "usageDetails": self._extract_usage_details(attributes, scope_name),
            "costDetails": self._extract_cost_details(attributes),
            "metadata": {
                "resourceAttributes": resource_attributes,
                "scope": {
                    "name": scope_data.get("name"),
                    "version": scope_data.get("version"),
                    "attributes": scope_attributes,
                },
                **(
                    {}
                    if is_langfuse_sdk
                    else {"attributes": extraction.filtered_attributes}
                ),
            },
            "input": extraction.input,
            "output": extraction.output,
        }

        # Clean None values
        observation_body = {k: v for k, v in observation_body.items() if v is not None}

        # Determine event type from observation type
        event_type = f"{obs_type.lower()}-create" if obs_type else "span-create"

        return IngestionEvent(
            id=str(uuid.uuid4()),
            type=event_type,
            timestamp=datetime.now(timezone.utc).isoformat(),
            body=observation_body,
        )

    def _filter_redundant_shallow_traces(
        self, events: list[IngestionEvent]
    ) -> list[IngestionEvent]:
        """
        Filter out shallow trace-create events when full traces exist.

        Performance: O(n) where n is the number of events.

        A shallow trace contains only {id, timestamp, environment}.
        A full trace has additional fields like name, metadata, userId, etc.
        """
        if not events:
            return events

        # Track trace states
        trace_states: dict[str, dict[str, Any]] = {}

        for event in events:
            if event.type != "trace-create":
                continue

            trace_id = event.body.get("id", "")
            if trace_id not in trace_states:
                trace_states[trace_id] = {
                    "has_full": False,
                    "shallow_ids": [],
                }

            state = trace_states[trace_id]
            if self._is_shallow_trace(event.body):
                state["shallow_ids"].append(event.id)
            else:
                state["has_full"] = True

        # Collect IDs to exclude
        exclude_ids: set[str] = set()
        for state in trace_states.values():
            if state["has_full"] and state["shallow_ids"]:
                exclude_ids.update(state["shallow_ids"])

        if not exclude_ids:
            return events

        return [e for e in events if e.id not in exclude_ids]

    @staticmethod
    def _is_shallow_trace(body: dict[str, Any]) -> bool:
        """Check if a trace event body is shallow (minimal fields only)."""
        full_indicators = [
            "name", "metadata", "userId", "sessionId", "public",
            "tags", "version", "release", "input", "output",
        ]
        return not any(has_meaningful_value(body.get(f)) for f in full_indicators)

    def _has_trace_updates(self, attributes: dict[str, Any]) -> bool:
        """Check if span attributes contain trace-level update information."""
        trace_attributes = [
            LangfuseOtelSpanAttributes.TRACE_NAME,
            LangfuseOtelSpanAttributes.TRACE_INPUT,
            LangfuseOtelSpanAttributes.TRACE_OUTPUT,
            LangfuseOtelSpanAttributes.TRACE_METADATA,
            LangfuseOtelSpanAttributes.TRACE_USER_ID,
            LangfuseOtelSpanAttributes.TRACE_SESSION_ID,
            LangfuseOtelSpanAttributes.TRACE_PUBLIC,
            LangfuseOtelSpanAttributes.TRACE_TAGS,
            LangfuseOtelSpanAttributes.TRACE_COMPAT_USER_ID,
            LangfuseOtelSpanAttributes.TRACE_COMPAT_SESSION_ID,
            # Framework-specific trace metadata patterns
            f"{LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.langfuse_user_id",
            f"{LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.langfuse_session_id",
            f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.langfuse_session_id",
            f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.langfuse_user_id",
            "ai.telemetry.metadata.sessionId",
            "ai.telemetry.metadata.userId",
            "tag.tags",
        ]

        if any(attributes.get(key) for key in trace_attributes):
            return True

        # Check for any key starting with trace metadata prefix
        return any(
            k.startswith(LangfuseOtelSpanAttributes.TRACE_METADATA)
            for k in attributes
        )

    @staticmethod
    def _extract_environment(
        attributes: dict[str, Any],
        resource_attributes: dict[str, Any],
    ) -> str | None:
        """Extract environment from attributes or resource attributes."""
        return (
            attributes.get(LangfuseOtelSpanAttributes.ENVIRONMENT)
            or resource_attributes.get(LangfuseOtelSpanAttributes.ENVIRONMENT)
            or resource_attributes.get("deployment.environment")
            or resource_attributes.get("deployment.environment.name")
        )

    @staticmethod
    def _extract_user_id(attributes: dict[str, Any]) -> str | None:
        """Extract user ID from various attribute sources."""
        return (
            attributes.get(LangfuseOtelSpanAttributes.TRACE_USER_ID)
            or attributes.get(LangfuseOtelSpanAttributes.TRACE_COMPAT_USER_ID)
            or attributes.get(
                f"{LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.langfuse_user_id"
            )
            or attributes.get(
                f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.langfuse_user_id"
            )
            or attributes.get("ai.telemetry.metadata.userId")
        )

    @staticmethod
    def _extract_session_id(attributes: dict[str, Any]) -> str | None:
        """Extract session ID from various attribute sources."""
        return (
            attributes.get(LangfuseOtelSpanAttributes.TRACE_SESSION_ID)
            or attributes.get(LangfuseOtelSpanAttributes.TRACE_COMPAT_SESSION_ID)
            or attributes.get(
                f"{LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.langfuse_session_id"
            )
            or attributes.get(
                f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.langfuse_session_id"
            )
            or attributes.get("ai.telemetry.metadata.sessionId")
        )

    @staticmethod
    def _extract_public(attributes: dict[str, Any]) -> bool | None:
        """Extract public flag from attributes."""
        value = (
            attributes.get(LangfuseOtelSpanAttributes.TRACE_PUBLIC)
            or attributes.get("langfuse.public")
        )
        if value is None:
            return None
        return value is True or value == "true"

    @staticmethod
    def _extract_tags(attributes: dict[str, Any]) -> list[str] | None:
        """Extract tags from various attribute sources."""
        tags = (
            attributes.get(LangfuseOtelSpanAttributes.TRACE_TAGS)
            or attributes.get(
                f"{LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.langfuse_tags"
            )
            or attributes.get(
                f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.langfuse_tags"
            )
            or attributes.get("ai.telemetry.metadata.tags")
            or attributes.get("tag.tags")
        )
        if tags is None:
            return None
        if isinstance(tags, list):
            return [str(t) for t in tags]
        if isinstance(tags, str):
            try:
                parsed = json.loads(tags)
                if isinstance(parsed, list):
                    return [str(t) for t in parsed]
            except (json.JSONDecodeError, ValueError):
                return [tags]
        return None

    @staticmethod
    def _extract_model_name(attributes: dict[str, Any]) -> str | None:
        """Extract model name from attributes (multiple key sources)."""
        for key in [
            LangfuseOtelSpanAttributes.OBSERVATION_MODEL,
            "gen_ai.request.model",
            "gen_ai.response.model",
            "ai.model.id",
            "llm.model_name",
            "model",
        ]:
            val = attributes.get(key)
            if has_meaningful_value(val):
                return str(val)
        return None

    @staticmethod
    def _extract_model_parameters(
        attributes: dict[str, Any], scope_name: str
    ) -> dict[str, Any] | None:
        """Extract model parameters from attributes."""
        # Try Langfuse SDK format first
        params_val = attributes.get(
            LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
        )
        if params_val:
            if isinstance(params_val, str):
                try:
                    return json.loads(params_val)
                except (json.JSONDecodeError, ValueError):
                    pass
            elif isinstance(params_val, dict):
                return params_val

        # Try GenAI convention keys
        params: dict[str, Any] = {}
        genai_param_keys = {
            "gen_ai.request.temperature": "temperature",
            "gen_ai.request.max_tokens": "max_tokens",
            "gen_ai.request.top_p": "top_p",
            "gen_ai.request.top_k": "top_k",
            "gen_ai.request.frequency_penalty": "frequency_penalty",
            "gen_ai.request.presence_penalty": "presence_penalty",
        }
        for attr_key, param_name in genai_param_keys.items():
            val = attributes.get(attr_key)
            if val is not None:
                params[param_name] = val

        return params if params else None

    @staticmethod
    def _extract_usage_details(
        attributes: dict[str, Any], scope_name: str
    ) -> dict[str, Any] | None:
        """Extract token usage details from attributes."""
        # Langfuse SDK format
        usage_val = attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS)
        if usage_val:
            if isinstance(usage_val, str):
                try:
                    return json.loads(usage_val)
                except (json.JSONDecodeError, ValueError):
                    pass
            elif isinstance(usage_val, dict):
                return usage_val

        # GenAI convention keys
        usage: dict[str, Any] = {}
        usage_keys = {
            "gen_ai.usage.input_tokens": "input",
            "gen_ai.usage.output_tokens": "output",
            "gen_ai.usage.prompt_tokens": "input",
            "gen_ai.usage.completion_tokens": "output",
            "gen_ai.response.input_tokens": "input",
            "gen_ai.response.output_tokens": "output",
            "llm.usage.prompt_tokens": "input",
            "llm.usage.completion_tokens": "output",
            "llm.usage.total_tokens": "total",
        }
        for attr_key, usage_field in usage_keys.items():
            val = attributes.get(attr_key)
            if val is not None:
                usage[usage_field] = val

        # Vercel AI SDK
        for key in ["ai.usage.promptTokens", "ai.usage.completionTokens"]:
            val = attributes.get(key)
            if val is not None:
                field_name = "input" if "prompt" in key else "output"
                usage[field_name] = val

        return usage if usage else None

    @staticmethod
    def _extract_cost_details(attributes: dict[str, Any]) -> dict[str, Any] | None:
        """Extract cost details from attributes."""
        cost_val = attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_COST_DETAILS)
        if cost_val:
            if isinstance(cost_val, str):
                try:
                    return json.loads(cost_val)
                except (json.JSONDecodeError, ValueError):
                    pass
            elif isinstance(cost_val, dict):
                return cost_val
        return None
