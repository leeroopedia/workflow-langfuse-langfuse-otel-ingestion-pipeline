"""
ChatML adapter registry.

Provides framework-specific adapters for normalizing input/output data
into the unified ChatML format. Adapters are tried in priority order;
the first matching adapter handles the normalization.

Reference: packages/shared/src/utils/chatml/adapters/index.ts
"""

from .base import NormalizerContext, ProviderAdapter
from .openai_adapter import openai_adapter
from .generic_adapter import generic_adapter
from .langgraph_adapter import langgraph_adapter
from .vercel_aisdk_adapter import aisdk_adapter
from .gemini_adapter import gemini_adapter

# Adapter registry in priority order
ADAPTER_REGISTRY: list[ProviderAdapter] = [
    langgraph_adapter,  # Must be before OpenAI due to format overlap
    aisdk_adapter,      # Vercel AI SDK v5
    openai_adapter,     # OpenAI Chat Completions & Responses API
    gemini_adapter,     # Gemini/VertexAI
    generic_adapter,    # Always last (fallback)
]


def select_adapter(ctx: NormalizerContext) -> ProviderAdapter:
    """
    Select the appropriate adapter for the given context.

    Checks for explicit framework override first, then tries each adapter's
    detect method in priority order. Falls back to generic adapter.

    Args:
        ctx: Normalizer context with metadata and framework hints.

    Returns:
        The first matching ProviderAdapter.
    """
    # Explicit framework override
    if ctx.framework:
        for adapter in ADAPTER_REGISTRY:
            if adapter.id == ctx.framework:
                return adapter

    # Priority-ordered detection
    for adapter in ADAPTER_REGISTRY:
        if adapter.detect(ctx):
            return adapter

    return generic_adapter


__all__ = [
    "NormalizerContext",
    "ProviderAdapter",
    "ADAPTER_REGISTRY",
    "select_adapter",
    "openai_adapter",
    "generic_adapter",
    "langgraph_adapter",
    "aisdk_adapter",
    "gemini_adapter",
]
