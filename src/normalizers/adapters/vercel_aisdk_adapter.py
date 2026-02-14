"""
Vercel AI SDK ChatML adapter.

Handles the Vercel AI SDK v5 message format which extends standard
ChatML with additional fields like toolInvocations, experimental_providerMetadata.

Reference: packages/shared/src/utils/chatml/adapters/aisdk.ts
"""

from __future__ import annotations

import json
from typing import Any

from .base import NormalizerContext


def _normalize_tool_invocations(msg: dict[str, Any]) -> dict[str, Any]:
    """Convert AI SDK toolInvocations to standard tool_calls format."""
    invocations = msg.get("toolInvocations", [])
    if not invocations or not isinstance(invocations, list):
        return msg

    tool_calls = []
    for inv in invocations:
        if isinstance(inv, dict):
            args = inv.get("args", {})
            tool_calls.append({
                "id": inv.get("toolCallId", inv.get("id", "")),
                "name": inv.get("toolName", inv.get("name", "")),
                "arguments": args if isinstance(args, str) else json.dumps(args or {}),
                "type": "function",
            })

    result = {k: v for k, v in msg.items() if k != "toolInvocations"}
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


class _AISdkAdapter:
    """Vercel AI SDK ChatML adapter."""

    @property
    def id(self) -> str:
        return "aisdk"

    def detect(self, ctx: NormalizerContext) -> bool:
        """Detect Vercel AI SDK format."""
        meta = ctx.metadata
        if isinstance(meta, dict):
            # Check for AI SDK specific fields
            if "ai.operationId" in meta or "ai.model.id" in meta:
                return True

            # Check for scope name containing 'ai'
            if "scope" in meta and isinstance(meta["scope"], dict):
                scope_name = meta["scope"].get("name", "")
                if scope_name == "ai" or scope_name.startswith("ai."):
                    return True

        # Check data for toolInvocations (AI SDK specific)
        data = ctx.data
        if isinstance(data, list):
            if any(
                isinstance(m, dict) and "toolInvocations" in m
                for m in data
            ):
                return True

        return False

    def preprocess(self, data: Any, kind: str, ctx: NormalizerContext) -> Any:
        """Normalize AI SDK message format."""
        if isinstance(data, list):
            return [
                _normalize_tool_invocations(m) if isinstance(m, dict) else m
                for m in data
            ]

        if isinstance(data, dict) and "messages" in data:
            messages = data["messages"]
            if isinstance(messages, list):
                return [
                    _normalize_tool_invocations(m) if isinstance(m, dict) else m
                    for m in messages
                ]

        return data


aisdk_adapter = _AISdkAdapter()
