"""
Observation Type Mapper Registry (Step 3)

Priority-based framework detection system that examines OTel span attributes
and maps each span to a Langfuse observation type (GENERATION, SPAN, AGENT,
TOOL, etc.).

Mappers are evaluated in priority order (lower number = higher priority).
The first mapper that matches wins. If no mapper matches, defaults to SPAN.

Reference: packages/shared/src/server/otel/ObservationTypeMapper.ts

Mapper Priority:
  P0: Python SDK <= 3.3.0 override (fixes incorrect SPAN for GENERATIONs)
  P1: Direct langfuse.observation.type attribute mapping
  P2: OpenInference semantic conventions
  P3: OTel GenAI operation name conventions
  P4: Vercel AI SDK generation/embedding operations (with model info)
  P5: Vercel AI SDK span-like operations (tools)
  P6: GenAI tool call detection
  P7: Model-based fallback (any span with model info → GENERATION)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from src.utils.attributes import LangfuseOtelSpanAttributes
from src.utils.helpers import has_meaningful_value

logger = logging.getLogger(__name__)

# Valid Langfuse observation types
VALID_OBSERVATION_TYPES = {
    "SPAN", "GENERATION", "EVENT", "EMBEDDING", "AGENT",
    "TOOL", "CHAIN", "RETRIEVER", "GUARDRAIL", "EVALUATOR",
}


class ObservationTypeMapper(ABC):
    """Base class for observation type mappers."""

    def __init__(self, name: str, priority: int):
        self.name = name
        self.priority = priority

    @abstractmethod
    def can_map(
        self,
        attributes: dict[str, Any],
        resource_attributes: dict[str, Any] | None = None,
        scope_data: dict[str, Any] | None = None,
    ) -> bool:
        """Check if this mapper can handle the given attributes."""
        ...

    @abstractmethod
    def map_to_observation_type(
        self,
        attributes: dict[str, Any],
        resource_attributes: dict[str, Any] | None = None,
        scope_data: dict[str, Any] | None = None,
    ) -> str | None:
        """Map attributes to an observation type string, or None if not applicable."""
        ...


class SimpleAttributeMapper(ObservationTypeMapper):
    """
    Maps a single attribute key's value to an observation type via a lookup dict.

    Example: "openinference.span.kind" = "LLM" → "GENERATION"
    """

    def __init__(
        self,
        name: str,
        priority: int,
        attribute_key: str,
        mappings: dict[str, str],
    ):
        super().__init__(name, priority)
        self.attribute_key = attribute_key
        self.mappings = mappings

    def can_map(
        self,
        attributes: dict[str, Any],
        resource_attributes: dict[str, Any] | None = None,
        scope_data: dict[str, Any] | None = None,
    ) -> bool:
        return (
            self.attribute_key in attributes
            and has_meaningful_value(attributes[self.attribute_key])
        )

    def map_to_observation_type(
        self,
        attributes: dict[str, Any],
        resource_attributes: dict[str, Any] | None = None,
        scope_data: dict[str, Any] | None = None,
    ) -> str | None:
        value = str(attributes.get(self.attribute_key, ""))
        mapped = self.mappings.get(value)
        if mapped and mapped.upper() in VALID_OBSERVATION_TYPES:
            return mapped
        return None


class CustomAttributeMapper(ObservationTypeMapper):
    """
    Mapper using custom functions for complex detection logic.

    Used for cases requiring multi-attribute checks or conditional logic
    (e.g., Vercel AI SDK detection, Python SDK version override).
    """

    def __init__(
        self,
        name: str,
        priority: int,
        can_map_fn: Any,  # Callable
        map_fn: Any,  # Callable
    ):
        super().__init__(name, priority)
        self._can_map_fn = can_map_fn
        self._map_fn = map_fn

    def can_map(
        self,
        attributes: dict[str, Any],
        resource_attributes: dict[str, Any] | None = None,
        scope_data: dict[str, Any] | None = None,
    ) -> bool:
        return self._can_map_fn(attributes, resource_attributes, scope_data)

    def map_to_observation_type(
        self,
        attributes: dict[str, Any],
        resource_attributes: dict[str, Any] | None = None,
        scope_data: dict[str, Any] | None = None,
    ) -> str | None:
        result = self._map_fn(attributes, resource_attributes, scope_data)
        if result and isinstance(result, str) and result.upper() in VALID_OBSERVATION_TYPES:
            return result
        return None


def _matches_vercel_ai_sdk_operation(
    attributes: dict[str, Any], prefixes: list[str]
) -> bool:
    """Check if span matches Vercel AI SDK operation patterns."""
    op_name = attributes.get("operation.name")
    op_id = attributes.get("ai.operationId")

    if has_meaningful_value(op_name):
        if any(str(op_name).startswith(prefix) for prefix in prefixes):
            return True

    if has_meaningful_value(op_id):
        if str(op_id) in prefixes:
            return True

    return False


class ObservationTypeMapperRegistry:
    """
    Registry managing all observation type mappers.

    Mappers are registered at construction time and evaluated in priority order.
    This is the central component of framework detection in the OTel pipeline.

    Usage:
        registry = ObservationTypeMapperRegistry()
        obs_type = registry.map_to_observation_type(span_attributes, resource_attrs, scope)
        # Returns "GENERATION", "SPAN", "TOOL", etc.
    """

    def __init__(self) -> None:
        self._mappers: list[ObservationTypeMapper] = self._create_default_mappers()
        self._sorted_cache: list[ObservationTypeMapper] | None = None

    def _create_default_mappers(self) -> list[ObservationTypeMapper]:
        """Create the default set of mappers matching Langfuse's implementation."""
        generation_keys = [
            LangfuseOtelSpanAttributes.OBSERVATION_MODEL,
            LangfuseOtelSpanAttributes.OBSERVATION_COST_DETAILS,
            LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS,
            LangfuseOtelSpanAttributes.OBSERVATION_COMPLETION_START_TIME,
            LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS,
            LangfuseOtelSpanAttributes.OBSERVATION_PROMPT_NAME,
            LangfuseOtelSpanAttributes.OBSERVATION_PROMPT_VERSION,
        ]

        model_keys = [
            LangfuseOtelSpanAttributes.OBSERVATION_MODEL,
            "ai.model.id",
            "gen_ai.request.model",
            "gen_ai.response.model",
        ]

        gen_embed_prefixes = [
            "ai.generateText.doGenerate",
            "ai.streamText.doStream",
            "ai.generateObject.doGenerate",
            "ai.streamObject.doStream",
            "ai.embedMany.doEmbed",
            "ai.embed.doEmbed",
        ]

        return [
            # P0: Python SDK <= 3.3.0 override
            CustomAttributeMapper(
                name="PythonSDKv330Override",
                priority=0,
                can_map_fn=lambda attrs, res_attrs, scope: (
                    attrs.get(LangfuseOtelSpanAttributes.OBSERVATION_TYPE) == "span"
                    and (scope or {}).get("name") == "langfuse-sdk"
                    and (res_attrs or {}).get("telemetry.sdk.language") == "python"
                ),
                map_fn=lambda attrs, res_attrs, scope: (
                    "GENERATION"
                    if (
                        _check_python_sdk_version(scope)
                        and any(k in attrs for k in generation_keys)
                    )
                    else None
                ),
            ),
            # P1: Direct langfuse.observation.type mapping
            SimpleAttributeMapper(
                name="LangfuseObservationTypeDirectMapping",
                priority=1,
                attribute_key=LangfuseOtelSpanAttributes.OBSERVATION_TYPE,
                mappings={
                    "span": "SPAN", "generation": "GENERATION", "event": "EVENT",
                    "embedding": "EMBEDDING", "agent": "AGENT", "tool": "TOOL",
                    "chain": "CHAIN", "retriever": "RETRIEVER",
                    "guardrail": "GUARDRAIL", "evaluator": "EVALUATOR",
                },
            ),
            # P2: OpenInference semantic conventions
            SimpleAttributeMapper(
                name="OpenInference",
                priority=2,
                attribute_key="openinference.span.kind",
                mappings={
                    "CHAIN": "CHAIN", "RETRIEVER": "RETRIEVER", "LLM": "GENERATION",
                    "EMBEDDING": "EMBEDDING", "AGENT": "AGENT", "TOOL": "TOOL",
                    "GUARDRAIL": "GUARDRAIL", "EVALUATOR": "EVALUATOR",
                },
            ),
            # P3: OTel GenAI operation name
            SimpleAttributeMapper(
                name="OTel_GenAI_Operation",
                priority=3,
                attribute_key="gen_ai.operation.name",
                mappings={
                    "chat": "GENERATION", "completion": "GENERATION",
                    "text_completion": "GENERATION", "generate_content": "GENERATION",
                    "generate": "GENERATION", "embeddings": "EMBEDDING",
                    "invoke_agent": "AGENT", "create_agent": "AGENT",
                    "execute_tool": "TOOL",
                },
            ),
            # P4: Vercel AI SDK generation/embedding (with model info)
            CustomAttributeMapper(
                name="Vercel_AI_SDK_Operation_Generation_Like",
                priority=4,
                can_map_fn=lambda attrs, _r, _s: (
                    any(has_meaningful_value(attrs.get(k)) for k in model_keys)
                    and _matches_vercel_ai_sdk_operation(attrs, gen_embed_prefixes)
                ),
                map_fn=lambda attrs, _r, _s: (
                    "EMBEDDING"
                    if _matches_vercel_ai_sdk_operation(
                        attrs, ["ai.embedMany.doEmbed", "ai.embed.doEmbed"]
                    )
                    else "GENERATION"
                    if _matches_vercel_ai_sdk_operation(attrs, [
                        "ai.generateText.doGenerate", "ai.streamText.doStream",
                        "ai.generateObject.doGenerate", "ai.streamObject.doStream",
                    ])
                    else None
                ),
            ),
            # P5: Vercel AI SDK span-like operations
            CustomAttributeMapper(
                name="Vercel_AI_SDK_Operation_Span_Like",
                priority=5,
                can_map_fn=lambda attrs, _r, _s: (
                    _is_vercel_ai_operation(attrs)
                    and not _matches_vercel_ai_sdk_operation(attrs, gen_embed_prefixes)
                ),
                map_fn=lambda attrs, _r, _s: (
                    "TOOL"
                    if _matches_vercel_ai_sdk_operation(attrs, ["ai.toolCall"])
                    else None
                ),
            ),
            # P6: GenAI tool call detection
            CustomAttributeMapper(
                name="GenAI_Tool_Call",
                priority=6,
                can_map_fn=lambda attrs, _r, _s: (
                    has_meaningful_value(attrs.get("gen_ai.tool.name"))
                    or has_meaningful_value(attrs.get("gen_ai.tool.call.id"))
                ),
                map_fn=lambda _a, _r, _s: "TOOL",
            ),
            # P7: Model-based fallback
            CustomAttributeMapper(
                name="ModelBased",
                priority=7,
                can_map_fn=lambda attrs, _r, _s: any(
                    has_meaningful_value(attrs.get(k))
                    for k in [
                        LangfuseOtelSpanAttributes.OBSERVATION_MODEL,
                        "gen_ai.request.model", "gen_ai.response.model",
                        "llm.model_name", "model",
                    ]
                ),
                map_fn=lambda _a, _r, _s: "GENERATION",
            ),
        ]

    def _get_sorted_mappers(self) -> list[ObservationTypeMapper]:
        """Get mappers sorted by priority (cached)."""
        if self._sorted_cache is None:
            self._sorted_cache = sorted(self._mappers, key=lambda m: m.priority)
        return self._sorted_cache

    def map_to_observation_type(
        self,
        attributes: dict[str, Any],
        resource_attributes: dict[str, Any] | None = None,
        scope_data: dict[str, Any] | None = None,
    ) -> str:
        """
        Map span attributes to a Langfuse observation type.

        Evaluates mappers in priority order. Returns the first successful match,
        or "SPAN" as the default fallback.

        Args:
            attributes: Span-level attributes.
            resource_attributes: Resource-level attributes (service info).
            scope_data: Instrumentation scope data (name, version).

        Returns:
            Observation type string (e.g., "GENERATION", "SPAN", "TOOL").
        """
        for mapper in self._get_sorted_mappers():
            if mapper.can_map(attributes, resource_attributes, scope_data):
                result = mapper.map_to_observation_type(
                    attributes, resource_attributes, scope_data
                )
                if result:
                    logger.debug(
                        "Mapper '%s' (P%d) matched → %s",
                        mapper.name, mapper.priority, result,
                    )
                    return result

        return "SPAN"

    def get_mappers(self) -> list[ObservationTypeMapper]:
        """Return all registered mappers (for debugging/inspection)."""
        return list(self._mappers)


def _check_python_sdk_version(scope: dict[str, Any] | None) -> bool:
    """Check if Python SDK version is <= 3.3.0."""
    if not scope:
        return True  # Default to applying the override if version unknown
    version = scope.get("version", "")
    if not version:
        return True
    try:
        parts = version.split(".")
        major, minor = int(parts[0]), int(parts[1])
        return major < 3 or (major == 3 and minor <= 3)
    except (ValueError, IndexError):
        return True


def _is_vercel_ai_operation(attributes: dict[str, Any]) -> bool:
    """Check if span is a Vercel AI SDK operation."""
    op_name = attributes.get("operation.name")
    op_id = attributes.get("ai.operationId")
    return (
        (has_meaningful_value(op_name) and str(op_name).startswith("ai."))
        or (has_meaningful_value(op_id) and str(op_id).startswith("ai."))
    )
