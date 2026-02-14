"""
Input/Output Extractor (Step 4)

Extracts input and output data from OTel span attributes using framework-specific
attribute keys. Over 20 framework formats are supported, with a priority cascade
that tries Langfuse-specific attributes first and falls back through progressively
more generic conventions.

Supported frameworks:
  - Langfuse SDK (native attributes)
  - Vercel AI SDK
  - OpenTelemetry GenAI conventions
  - Google Vertex AI / Google ADK
  - OpenInference
  - Pydantic AI
  - TraceLoop
  - MLflow
  - SmolAgents
  - LiteLLM
  - LiveKit
  - LangChain/LangGraph
  - And more via generic fallbacks

Reference: packages/shared/src/server/otel/OtelIngestionProcessor.ts:L1153-1561
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from src.utils.attributes import LangfuseOtelSpanAttributes
from src.utils.helpers import has_meaningful_value

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    """Result of input/output extraction from a span."""

    input: Any = None
    output: Any = None
    filtered_attributes: dict[str, Any] = field(default_factory=dict)


class InputOutputExtractor:
    """
    Extracts input and output data from OTel span attributes.

    Uses a framework detection cascade based on the instrumentation scope name
    and attribute patterns. Each framework stores input/output in different
    attribute keys and formats, so extraction logic varies per framework.

    The extraction follows this priority:
    1. Langfuse SDK native attributes (langfuse.observation.input/output)
    2. Vercel AI SDK (ai.* attributes and events)
    3. OTel GenAI conventions (gen_ai.* events and attributes)
    4. Framework-specific attribute patterns
    5. Generic fallback extraction
    """

    # Attribute keys to exclude from filtered_attributes output
    _EXCLUDED_ATTRIBUTE_PREFIXES = (
        "langfuse.",
        "gen_ai.",
        "ai.",
        "openinference.",
    )

    def extract(
        self,
        *,
        events: list[Any],
        attributes: dict[str, Any],
        instrumentation_scope_name: str = "",
        domain: str = "observation",
    ) -> ExtractionResult:
        """
        Extract input and output from span attributes and events.

        Args:
            events: OTel span events list.
            attributes: Span attributes dict.
            instrumentation_scope_name: Name of the instrumentation scope
                (e.g., "ai", "litellm", "langfuse-sdk").
            domain: Either "trace" or "observation" - determines which
                attribute keys to check first.

        Returns:
            ExtractionResult with extracted input, output, and filtered attributes.
        """
        input_val = None
        output_val = None

        # Priority 1: Langfuse SDK native attributes
        if domain == "trace":
            input_val = self._try_parse_json(
                attributes.get(LangfuseOtelSpanAttributes.TRACE_INPUT)
            )
            output_val = self._try_parse_json(
                attributes.get(LangfuseOtelSpanAttributes.TRACE_OUTPUT)
            )
        else:
            input_val = self._try_parse_json(
                attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_INPUT)
            )
            output_val = self._try_parse_json(
                attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT)
            )

        if input_val is not None or output_val is not None:
            return ExtractionResult(
                input=input_val,
                output=output_val,
                filtered_attributes=self._filter_attributes(attributes),
            )

        # Priority 2: Framework-specific extraction
        scope = instrumentation_scope_name.lower()

        if scope.startswith("langfuse"):
            result = self._extract_langfuse_sdk(attributes)
        elif scope == "ai" or scope.startswith("ai."):
            result = self._extract_vercel_ai_sdk(attributes, events)
        elif scope == "litellm":
            result = self._extract_litellm(attributes, events)
        elif "vertex" in scope or "google" in scope:
            result = self._extract_google_vertex(attributes, events)
        elif "logfire" in scope or "pydantic" in scope:
            result = self._extract_pydantic(attributes, events)
        elif "livekit" in scope:
            result = self._extract_livekit(attributes)
        elif "mlflow" in scope:
            result = self._extract_mlflow(attributes, events)
        elif "traceloop" in scope:
            result = self._extract_traceloop(attributes, events)
        elif "smolagent" in scope:
            result = self._extract_smolagents(attributes)
        elif "openinference" in scope:
            result = self._extract_openinference(attributes)
        else:
            result = self._extract_generic(attributes, events)

        # Apply filtered attributes
        result.filtered_attributes = self._filter_attributes(attributes)
        return result

    def _extract_langfuse_sdk(
        self, attributes: dict[str, Any]
    ) -> ExtractionResult:
        """Extract from Langfuse SDK native attributes."""
        return ExtractionResult(
            input=self._try_parse_json(
                attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_INPUT)
                or attributes.get(LangfuseOtelSpanAttributes.TRACE_INPUT)
            ),
            output=self._try_parse_json(
                attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT)
                or attributes.get(LangfuseOtelSpanAttributes.TRACE_OUTPUT)
            ),
        )

    def _extract_vercel_ai_sdk(
        self, attributes: dict[str, Any], events: list[Any]
    ) -> ExtractionResult:
        """
        Extract from Vercel AI SDK format.

        Vercel AI SDK uses:
        - ai.prompt.messages for input
        - ai.response.text or ai.response.object for output
        - gen_ai.* events for message content
        """
        input_val = self._try_parse_json(attributes.get("ai.prompt.messages"))
        if input_val is None:
            input_val = self._try_parse_json(attributes.get("ai.prompt"))

        output_val = (
            attributes.get("ai.response.text")
            or self._try_parse_json(attributes.get("ai.response.object"))
            or attributes.get("ai.result.text")
            or self._try_parse_json(attributes.get("ai.result.object"))
        )

        # Fall back to GenAI events
        if input_val is None or output_val is None:
            event_result = self._extract_from_genai_events(events)
            input_val = input_val or event_result.input
            output_val = output_val or event_result.output

        return ExtractionResult(input=input_val, output=output_val)

    def _extract_litellm(
        self, attributes: dict[str, Any], events: list[Any]
    ) -> ExtractionResult:
        """Extract from LiteLLM format using GenAI conventions."""
        return self._extract_from_genai_attributes_and_events(attributes, events)

    def _extract_google_vertex(
        self, attributes: dict[str, Any], events: list[Any]
    ) -> ExtractionResult:
        """Extract from Google Vertex AI / Google ADK format."""
        result = self._extract_from_genai_attributes_and_events(attributes, events)
        if result.input is None:
            result.input = self._try_parse_json(
                attributes.get("gcp.vertex.agent.input")
            )
        if result.output is None:
            result.output = self._try_parse_json(
                attributes.get("gcp.vertex.agent.output")
            )
        return result

    def _extract_pydantic(
        self, attributes: dict[str, Any], events: list[Any]
    ) -> ExtractionResult:
        """Extract from Pydantic AI / Logfire format."""
        result = self._extract_from_genai_attributes_and_events(attributes, events)
        if result.input is None:
            result.input = self._try_parse_json(
                attributes.get("logfire.msg")
                or attributes.get("all_messages_json")
            )
        return result

    def _extract_livekit(
        self, attributes: dict[str, Any]
    ) -> ExtractionResult:
        """Extract from LiveKit format."""
        return ExtractionResult(
            input=self._try_parse_json(attributes.get("livekit.input")),
            output=self._try_parse_json(attributes.get("livekit.output")),
        )

    def _extract_mlflow(
        self, attributes: dict[str, Any], events: list[Any]
    ) -> ExtractionResult:
        """Extract from MLflow format."""
        result = self._extract_from_genai_attributes_and_events(attributes, events)
        if result.input is None:
            result.input = self._try_parse_json(
                attributes.get("mlflow.spanInputs")
            )
        if result.output is None:
            result.output = self._try_parse_json(
                attributes.get("mlflow.spanOutputs")
            )
        return result

    def _extract_traceloop(
        self, attributes: dict[str, Any], events: list[Any]
    ) -> ExtractionResult:
        """Extract from TraceLoop/OpenLLMetry format."""
        result = self._extract_from_genai_attributes_and_events(attributes, events)
        if result.input is None:
            result.input = self._try_parse_json(
                attributes.get("traceloop.entity.input")
            )
        if result.output is None:
            result.output = self._try_parse_json(
                attributes.get("traceloop.entity.output")
            )
        return result

    def _extract_smolagents(
        self, attributes: dict[str, Any]
    ) -> ExtractionResult:
        """Extract from HuggingFace SmolAgents format."""
        return ExtractionResult(
            input=self._try_parse_json(attributes.get("smolagents.input")),
            output=self._try_parse_json(attributes.get("smolagents.output")),
        )

    def _extract_openinference(
        self, attributes: dict[str, Any]
    ) -> ExtractionResult:
        """Extract from OpenInference format."""
        return ExtractionResult(
            input=self._try_parse_json(attributes.get("input.value")),
            output=self._try_parse_json(attributes.get("output.value")),
        )

    def _extract_generic(
        self, attributes: dict[str, Any], events: list[Any]
    ) -> ExtractionResult:
        """
        Generic fallback extraction.

        Tries GenAI conventions first, then common attribute patterns.
        """
        result = self._extract_from_genai_attributes_and_events(attributes, events)

        if result.input is None:
            for key in ["input.value", "input", "traceloop.entity.input"]:
                val = self._try_parse_json(attributes.get(key))
                if val is not None:
                    result.input = val
                    break

        if result.output is None:
            for key in ["output.value", "output", "traceloop.entity.output"]:
                val = self._try_parse_json(attributes.get(key))
                if val is not None:
                    result.output = val
                    break

        return result

    def _extract_from_genai_events(
        self, events: list[Any]
    ) -> ExtractionResult:
        """
        Extract input/output from OTel GenAI span events.

        GenAI events use names like "gen_ai.system.message", "gen_ai.user.message",
        "gen_ai.assistant.message", "gen_ai.choice", etc.
        """
        input_messages: list[dict[str, Any]] = []
        output_messages: list[dict[str, Any]] = []

        for event in events or []:
            event_name = ""
            if isinstance(event, dict):
                event_name = event.get("name", "")
            elif hasattr(event, "name"):
                event_name = event.name

            event_attrs = {}
            raw_attrs = (
                event.get("attributes", [])
                if isinstance(event, dict)
                else getattr(event, "attributes", [])
            )
            for attr in raw_attrs or []:
                if isinstance(attr, dict):
                    from src.utils.helpers import convert_otel_value
                    event_attrs[attr.get("key", "")] = convert_otel_value(
                        attr.get("value")
                    )

            if event_name.startswith("gen_ai.") and event_name.endswith(".message"):
                role = event_name.replace("gen_ai.", "").replace(".message", "")
                content = event_attrs.get("gen_ai.content", "")
                msg: dict[str, Any] = {"role": role, "content": content}

                if role in ("system", "user"):
                    input_messages.append(msg)
                elif role in ("assistant",):
                    output_messages.append(msg)

            elif event_name == "gen_ai.choice":
                content = event_attrs.get("gen_ai.content", "")
                output_messages.append({"role": "assistant", "content": content})

        return ExtractionResult(
            input=input_messages if input_messages else None,
            output=output_messages if output_messages else None,
        )

    def _extract_from_genai_attributes_and_events(
        self, attributes: dict[str, Any], events: list[Any]
    ) -> ExtractionResult:
        """Extract using GenAI attribute conventions combined with events."""
        # Try attribute-based extraction first
        input_val = self._try_parse_json(attributes.get("gen_ai.prompt"))
        output_val = (
            attributes.get("gen_ai.completion")
            or self._try_parse_json(attributes.get("gen_ai.response.text"))
        )

        # Fall back to events
        if input_val is None or output_val is None:
            event_result = self._extract_from_genai_events(events)
            input_val = input_val or event_result.input
            output_val = output_val or event_result.output

        return ExtractionResult(input=input_val, output=output_val)

    def _filter_attributes(
        self, attributes: dict[str, Any]
    ) -> dict[str, Any]:
        """Filter out Langfuse/GenAI/AI specific attributes for metadata."""
        return {
            k: v
            for k, v in attributes.items()
            if not any(k.startswith(p) for p in self._EXCLUDED_ATTRIBUTE_PREFIXES)
        }

    @staticmethod
    def _try_parse_json(value: Any) -> Any:
        """Try to parse a string as JSON, returning the parsed value or the original."""
        if value is None:
            return None
        if not has_meaningful_value(value):
            return None
        if isinstance(value, str):
            try:
                return json.loads(value)
            except (json.JSONDecodeError, ValueError):
                return value
        return value
