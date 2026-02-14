"""
Generic fallback ChatML adapter.

Always matches as the last resort. Handles common message formats
that don't match any specific provider pattern.

Reference: packages/shared/src/utils/chatml/adapters/generic.ts
"""

from __future__ import annotations

from typing import Any

from .base import NormalizerContext


class _GenericAdapter:
    """Generic fallback adapter - always matches."""

    @property
    def id(self) -> str:
        return "generic"

    def detect(self, ctx: NormalizerContext) -> bool:
        # Always matches as fallback
        return True

    def preprocess(self, data: Any, kind: str, ctx: NormalizerContext) -> Any:
        """Pass through data with minimal normalization."""
        if data is None:
            return data

        # String → wrap as assistant message for output
        if isinstance(data, str):
            if kind == "output":
                return [{"role": "assistant", "content": data}]
            return data

        # Dict with messages key
        if isinstance(data, dict) and "messages" in data:
            return data

        # Already an array
        if isinstance(data, list):
            return data

        # Single message object
        if isinstance(data, dict) and "role" in data:
            return [data]

        return data


generic_adapter = _GenericAdapter()
