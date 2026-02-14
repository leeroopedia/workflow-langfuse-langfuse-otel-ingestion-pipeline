"""
ChatML Normalizer (Step 6)

Normalizes extracted input and output data into a unified ChatML message format.
Uses a priority-ordered registry of provider-specific adapters that detect the
data format and preprocess it into a standard chat message structure.

Adapter priority order:
  1. LangGraph (must be before OpenAI due to format overlap)
  2. Vercel AI SDK v5
  3. OpenAI (Chat Completions & Responses API)
  4. Gemini/VertexAI
  5. Microsoft Agent Framework
  6. Pydantic AI
  7. Semantic Kernel
  8. Generic fallback (always matches)

Reference: packages/shared/src/utils/chatml/core.ts
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from src.normalizers.adapters import ADAPTER_REGISTRY, select_adapter
from src.normalizers.adapters.base import NormalizerContext

logger = logging.getLogger(__name__)


@dataclass
class NormalizationResult:
    """Result of ChatML normalization."""

    success: bool
    messages: list[dict[str, Any]] | None = None
    error: str | None = None


class ChatMLNormalizer:
    """
    Normalizes raw input/output into ChatML format.

    The normalizer auto-detects the data format using the adapter registry
    and preprocesses data into a standard list of chat messages. Each message
    has at minimum a 'role' field and typically a 'content' field.

    Supported formats:
    - OpenAI Chat Completions: {messages: [{role, content}]}
    - OpenAI Responses API: {output: [{type, ...}]}
    - Vercel AI SDK: [{role, content, tool_calls}]
    - Gemini: {candidates: [{content: {parts: [...]}}]}
    - LangGraph: {messages: [{type, content}]}
    - And more via the generic fallback
    """

    def normalize_input(
        self,
        input_data: Any,
        context: NormalizerContext | None = None,
    ) -> NormalizationResult:
        """
        Normalize input data to ChatML format.

        Args:
            input_data: Raw input data in any supported format.
            context: Optional normalizer context with framework hints.

        Returns:
            NormalizationResult with normalized messages or error.
        """
        return normalize_input(input_data, context)

    def normalize_output(
        self,
        output_data: Any,
        context: NormalizerContext | None = None,
    ) -> NormalizationResult:
        """
        Normalize output data to ChatML format.

        Args:
            output_data: Raw output data in any supported format.
            context: Optional normalizer context with framework hints.

        Returns:
            NormalizationResult with normalized messages or error.
        """
        return normalize_output(output_data, context)


def normalize_input(
    input_data: Any,
    context: NormalizerContext | None = None,
) -> NormalizationResult:
    """
    Normalize input data using the adapter registry.

    Selects the appropriate adapter based on data format detection,
    preprocesses the data, then validates against the ChatML schema.

    Args:
        input_data: Raw input data.
        context: Optional normalizer context.

    Returns:
        NormalizationResult with success/failure and messages.
    """
    ctx = context or NormalizerContext()
    ctx.metadata = ctx.metadata or input_data
    ctx.data = input_data

    try:
        adapter = select_adapter(ctx)
        preprocessed = adapter.preprocess(input_data, "input", ctx)
        messages = _to_chatml_array(preprocessed)
        if messages is not None:
            return NormalizationResult(success=True, messages=messages)
        return NormalizationResult(
            success=False,
            error="Input does not conform to ChatML format after preprocessing",
        )
    except Exception as e:
        logger.debug("ChatML input normalization failed: %s", e)
        return NormalizationResult(success=False, error=str(e))


def normalize_output(
    output_data: Any,
    context: NormalizerContext | None = None,
) -> NormalizationResult:
    """
    Normalize output data using the adapter registry.

    Args:
        output_data: Raw output data.
        context: Optional normalizer context.

    Returns:
        NormalizationResult with success/failure and messages.
    """
    ctx = context or NormalizerContext()
    ctx.metadata = ctx.metadata or output_data
    ctx.data = output_data

    try:
        adapter = select_adapter(ctx)
        preprocessed = adapter.preprocess(output_data, "output", ctx)
        messages = _to_chatml_output(preprocessed)
        if messages is not None:
            return NormalizationResult(success=True, messages=messages)
        return NormalizationResult(
            success=False,
            error="Output does not conform to ChatML format after preprocessing",
        )
    except Exception as e:
        logger.debug("ChatML output normalization failed: %s", e)
        return NormalizationResult(success=False, error=str(e))


def _to_chatml_array(data: Any) -> list[dict[str, Any]] | None:
    """
    Attempt to parse data into a ChatML message array.

    Handles:
    - Direct array of messages
    - Nested [[messages]] format
    - {messages: [...]} wrapper
    """
    if isinstance(data, list):
        if all(_is_chatml_message(m) for m in data):
            return data
        # Check nested array [[msg, ...]]
        if len(data) == 1 and isinstance(data[0], list):
            inner = data[0]
            if all(_is_chatml_message(m) for m in inner):
                return inner

    if isinstance(data, dict) and "messages" in data:
        messages = data["messages"]
        if isinstance(messages, list) and all(_is_chatml_message(m) for m in messages):
            return messages

    # Single message
    if _is_chatml_message(data):
        return [data]

    return None


def _to_chatml_output(data: Any) -> list[dict[str, Any]] | None:
    """Parse output data into ChatML message array."""
    # Object with messages key
    if isinstance(data, dict) and not isinstance(data, list) and "messages" in data:
        messages = data["messages"]
        if isinstance(messages, list):
            return messages

    # Array format
    if isinstance(data, list):
        if all(_is_chatml_message(m) for m in data):
            return data
    elif _is_chatml_message(data):
        return [data]

    # Wrap non-message output
    if isinstance(data, str):
        return [{"role": "assistant", "content": data}]

    return None


def _is_chatml_message(msg: Any) -> bool:
    """Check if a value looks like a ChatML message (has role field)."""
    return isinstance(msg, dict) and "role" in msg
