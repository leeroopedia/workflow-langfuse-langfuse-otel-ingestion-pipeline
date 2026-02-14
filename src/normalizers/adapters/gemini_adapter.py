"""
Gemini/VertexAI ChatML adapter.

Handles the Google Gemini message format which uses 'parts' arrays
within messages instead of a flat 'content' field.

Reference: packages/shared/src/utils/chatml/adapters/gemini.ts
"""

from __future__ import annotations

from typing import Any

from .base import NormalizerContext


def _normalize_gemini_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Convert Gemini message format to standard ChatML."""
    result: dict[str, Any] = {"role": msg.get("role", "user")}

    parts = msg.get("parts", [])
    if isinstance(parts, list) and parts:
        # Extract text from parts
        text_parts = []
        for part in parts:
            if isinstance(part, dict):
                if "text" in part:
                    text_parts.append(part["text"])
            elif isinstance(part, str):
                text_parts.append(part)

        if text_parts:
            result["content"] = "\n".join(text_parts)
    elif "content" in msg:
        result["content"] = msg["content"]

    return result


class _GeminiAdapter:
    """Gemini/VertexAI ChatML adapter."""

    @property
    def id(self) -> str:
        return "gemini"

    def detect(self, ctx: NormalizerContext) -> bool:
        """Detect Gemini format from parts-based messages."""
        data = ctx.data or ctx.metadata

        if isinstance(data, dict):
            # Gemini response: {candidates: [{content: {parts}}]}
            if "candidates" in data:
                return True
            # Gemini request: {contents: [{parts}]}
            if "contents" in data:
                return True

        # Array of messages with parts
        if isinstance(data, list):
            return any(
                isinstance(m, dict) and "parts" in m and isinstance(m.get("parts"), list)
                for m in data
            )

        return False

    def preprocess(self, data: Any, kind: str, ctx: NormalizerContext) -> Any:
        """Normalize Gemini format to ChatML."""
        if isinstance(data, dict):
            # Response format: {candidates: [{content: {parts, role}}]}
            if "candidates" in data and isinstance(data["candidates"], list):
                messages = []
                for candidate in data["candidates"]:
                    if isinstance(candidate, dict) and "content" in candidate:
                        content = candidate["content"]
                        if isinstance(content, dict):
                            messages.append(_normalize_gemini_message(content))
                return messages

            # Request format: {contents: [{parts, role}]}
            if "contents" in data and isinstance(data["contents"], list):
                return [
                    _normalize_gemini_message(c)
                    for c in data["contents"]
                    if isinstance(c, dict)
                ]

        if isinstance(data, list):
            return [
                _normalize_gemini_message(m) if isinstance(m, dict) and "parts" in m else m
                for m in data
            ]

        return data


gemini_adapter = _GeminiAdapter()
