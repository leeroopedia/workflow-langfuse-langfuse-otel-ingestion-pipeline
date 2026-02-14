"""
LangGraph/LangChain ChatML adapter.

Handles the LangGraph/LangChain message format which uses 'type' instead
of 'role' for message classification (e.g., "human", "ai", "tool", "system").

Must be registered before the OpenAI adapter due to format overlap.

Reference: packages/shared/src/utils/chatml/adapters/langgraph.ts
"""

from __future__ import annotations

from typing import Any

from .base import NormalizerContext

# LangGraph type → standard role mapping
_TYPE_TO_ROLE = {
    "human": "user",
    "ai": "assistant",
    "tool": "tool",
    "system": "system",
    "function": "function",
}


def _is_langgraph_message(msg: Any) -> bool:
    """Check if a message uses LangGraph format (type-based, no role)."""
    if not isinstance(msg, dict):
        return False
    return (
        "type" in msg
        and isinstance(msg["type"], str)
        and msg["type"] in _TYPE_TO_ROLE
        and "role" not in msg
    )


def _normalize_langgraph_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Convert LangGraph message to standard role-based format."""
    msg_type = msg.get("type", "")
    role = _TYPE_TO_ROLE.get(msg_type, msg_type)

    result: dict[str, Any] = {"role": role}

    if "content" in msg:
        result["content"] = msg["content"]

    # Preserve tool call info
    if "tool_calls" in msg:
        result["tool_calls"] = msg["tool_calls"]
    if "tool_call_id" in msg:
        result["tool_call_id"] = msg["tool_call_id"]
    if "name" in msg:
        result["name"] = msg["name"]

    # Copy additional_kwargs if present
    if "additional_kwargs" in msg:
        kwargs = msg["additional_kwargs"]
        if isinstance(kwargs, dict):
            if "tool_calls" in kwargs and "tool_calls" not in result:
                result["tool_calls"] = kwargs["tool_calls"]

    return result


class _LangGraphAdapter:
    """LangGraph/LangChain ChatML adapter."""

    @property
    def id(self) -> str:
        return "langgraph"

    def detect(self, ctx: NormalizerContext) -> bool:
        """Detect LangGraph format from metadata indicators."""
        meta = ctx.metadata
        if isinstance(meta, dict):
            # Explicit LangGraph indicators
            if any(k in meta for k in ("langgraph_step", "langgraph_node", "langgraph_path")):
                return True
            if meta.get("framework") == "langgraph":
                return True
            if isinstance(meta.get("tags"), list) and "langgraph" in meta["tags"]:
                return True

            # Check messages array for LangGraph-style type-based messages
            if "messages" in meta and isinstance(meta["messages"], list):
                messages = meta["messages"]
                if messages and any(_is_langgraph_message(m) for m in messages):
                    return True

        # Check data directly
        data = ctx.data
        if isinstance(data, dict) and "messages" in data:
            messages = data["messages"]
            if isinstance(messages, list) and any(_is_langgraph_message(m) for m in messages):
                return True

        if isinstance(data, list) and data:
            if any(_is_langgraph_message(m) for m in data):
                return True

        return False

    def preprocess(self, data: Any, kind: str, ctx: NormalizerContext) -> Any:
        """Convert LangGraph messages to standard ChatML format."""
        if isinstance(data, list):
            return [
                _normalize_langgraph_message(m) if _is_langgraph_message(m) else m
                for m in data
            ]

        if isinstance(data, dict):
            if "messages" in data and isinstance(data["messages"], list):
                return {
                    **data,
                    "messages": [
                        _normalize_langgraph_message(m) if _is_langgraph_message(m) else m
                        for m in data["messages"]
                    ],
                }

        return data


langgraph_adapter = _LangGraphAdapter()
