"""
Base types for ChatML provider adapters.

Reference: packages/shared/src/utils/chatml/types.ts
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class NormalizerContext:
    """
    Context passed to ChatML normalizer adapters.

    Provides hints and metadata to help adapters detect the data format
    and perform appropriate preprocessing.
    """

    metadata: Any = None
    observation_name: str | None = None
    framework: str | None = None  # Explicit adapter override
    data: Any = None  # Actual input/output content


class ProviderAdapter(Protocol):
    """
    Protocol for ChatML provider adapters.

    Each adapter must:
    1. Have an 'id' identifying the provider
    2. Implement 'detect' to check if data matches the provider's format
    3. Implement 'preprocess' to normalize data into ChatML-compatible structure
    """

    @property
    def id(self) -> str:
        ...

    def detect(self, ctx: NormalizerContext) -> bool:
        ...

    def preprocess(
        self, data: Any, kind: str, ctx: NormalizerContext
    ) -> Any:
        ...


@dataclass
class ToolEvent:
    """
    Unified tool event representation across all providers.

    Reference: packages/shared/src/utils/chatml/types.ts
    """

    type: str  # "call" or "result"
    id: str | None = None
    name: str | None = None
    args_json: str | None = None
    content: str | None = None
    status: str | None = None  # "ok" or "error"
