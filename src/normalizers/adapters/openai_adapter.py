"""
OpenAI ChatML adapter.

Handles normalization for:
- OpenAI Chat Completions API input/output
- OpenAI Responses API input/output
- Function calls and tool calls
- Reasoning/thinking content

Reference: packages/shared/src/utils/chatml/adapters/openai.ts
"""

from __future__ import annotations

import json
from typing import Any

from .base import NormalizerContext


def _normalize_message(msg: Any) -> dict[str, Any]:
    """Normalize a single message to standard ChatML format."""
    if not msg or not isinstance(msg, dict):
        return {}

    working = dict(msg)

    # Handle function_call / tool_call → tool_calls array
    if working.get("type") in ("function_call", "tool_call") and working.get("name"):
        args = working.get("arguments", {})
        tool_call = {
            "id": working.get("call_id") or working.get("id", ""),
            "name": working["name"],
            "arguments": args if isinstance(args, str) else json.dumps(args or {}),
            "type": "function",
        }
        working = {
            "role": working.get("role", "assistant"),
            "tool_calls": [tool_call],
        }

    # Handle function_call_output → tool message
    if working.get("type") == "function_call_output":
        content = working.get("output", "")
        if not isinstance(content, str):
            content = json.dumps(content)
        working = {
            "role": "tool",
            "tool_call_id": working.get("call_id"),
            "content": content,
        }

    # Flatten nested tool_calls format: function.name → name
    if "tool_calls" in working and isinstance(working["tool_calls"], list):
        working["tool_calls"] = [
            _flatten_tool_call(tc)
            for tc in working["tool_calls"]
            if isinstance(tc, dict)
        ]

    # Normalize camelCase toolCalls → tool_calls
    if "toolCalls" in working and isinstance(working["toolCalls"], list):
        working["tool_calls"] = working.pop("toolCalls")

    return working


def _flatten_tool_call(tc: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested OpenAI tool call format to flat format."""
    if "function" in tc and isinstance(tc["function"], dict):
        func = tc["function"]
        args = func.get("arguments", {})
        return {
            "id": tc.get("id"),
            "name": func.get("name"),
            "arguments": args if isinstance(args, str) else json.dumps(args or {}),
            "type": tc.get("type", "function"),
        }
    # Already flat
    args = tc.get("arguments", {})
    return {
        **tc,
        "arguments": args if isinstance(args, str) else json.dumps(args or {}),
    }


def _preprocess_data(data: Any) -> Any:
    """Preprocess OpenAI-formatted data into ChatML-compatible structure."""
    if not data:
        return data

    # Chat Completions: {tools, messages} or Responses: {tools, output}
    if isinstance(data, dict) and "tools" in data:
        messages_key = "messages" if "messages" in data else "output" if "output" in data else None
        if messages_key and isinstance(data.get(messages_key), list):
            tools = [_flatten_tool_def(t) for t in data.get("tools", []) if t]
            return [
                {**_normalize_message(msg), "tools": tools}
                for msg in data[messages_key]
            ]

    # Responses API without tools: {output: [...]}
    if isinstance(data, dict) and "output" in data and "messages" not in data and "tools" not in data:
        if isinstance(data["output"], list):
            return [_normalize_message(msg) for msg in data["output"]]

    # Chat Completions response: {choices: [{message: {...}}]}
    if isinstance(data, dict) and "choices" in data:
        choices = data["choices"]
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict) and "message" in first:
                return _normalize_message(first["message"])

    # Array of messages
    if isinstance(data, list):
        return [_normalize_message(msg) for msg in data]

    # Object with messages key
    if isinstance(data, dict) and "messages" in data:
        messages = data["messages"]
        return {
            **data,
            "messages": [_normalize_message(m) for m in messages] if isinstance(messages, list) else messages,
        }

    # Single message
    if isinstance(data, dict) and "role" in data:
        return _normalize_message(data)

    return data


def _flatten_tool_def(tool: Any) -> dict[str, Any]:
    """Flatten tool definition from nested or flat format."""
    if not isinstance(tool, dict):
        return {}
    func = tool.get("function", tool)
    result: dict[str, Any] = {
        "name": func.get("name"),
        "description": func.get("description", ""),
    }
    if func.get("parameters") is not None:
        result["parameters"] = func["parameters"]
    return result


class _OpenAIAdapter:
    """OpenAI ChatML adapter."""

    @property
    def id(self) -> str:
        return "openai"

    def detect(self, ctx: NormalizerContext) -> bool:
        """Detect OpenAI format from context metadata and data."""
        if ctx.framework == "openai":
            return True

        meta = ctx.metadata
        if isinstance(meta, dict):
            # Reject LangGraph format
            if any(k in meta for k in ("langgraph_step", "langgraph_node")):
                return False

            # Structural detection
            if "messages" in meta and "tools" in meta:
                return True
            if "output" in meta and "tools" in meta:
                return True
            if "model" in meta and "choices" in meta:
                return True

        # Check data structure
        data = ctx.data
        if isinstance(data, dict):
            if "messages" in data and isinstance(data.get("messages"), list):
                messages = data["messages"]
                if messages and all(
                    isinstance(m, dict) and "role" in m for m in messages
                ):
                    return True

        if isinstance(data, list) and data:
            if all(isinstance(m, dict) and "role" in m for m in data):
                return True

        return False

    def preprocess(self, data: Any, kind: str, ctx: NormalizerContext) -> Any:
        return _preprocess_data(data)


openai_adapter = _OpenAIAdapter()
