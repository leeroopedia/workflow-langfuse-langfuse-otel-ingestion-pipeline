"""
Utility functions for the OTel ingestion pipeline.

Provides common operations like timestamp conversion, ID parsing,
JSON flattening, and OTel value type conversion.

Reference:
  - packages/shared/src/server/otel/utils.ts
  - packages/shared/src/server/otel/OtelIngestionProcessor.ts (helper methods)
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any


def convert_nano_timestamp_to_iso(nano_timestamp: int | dict[str, int]) -> str:
    """
    Convert an OTel nanosecond timestamp to ISO 8601 string.

    OTel timestamps can be either a plain integer (nanoseconds since epoch)
    or a dict with {low, high} for 64-bit representation from protobuf.

    Args:
        nano_timestamp: Nanosecond timestamp as int or {low, high} dict.

    Returns:
        ISO 8601 formatted datetime string.
    """
    if isinstance(nano_timestamp, dict):
        low = nano_timestamp.get("low", 0)
        high = nano_timestamp.get("high", 0)
        nanos = high * (2**32) + low
    else:
        nanos = int(nano_timestamp)

    if nanos == 0:
        return datetime.now(timezone.utc).isoformat()

    seconds = nanos / 1_000_000_000
    dt = datetime.fromtimestamp(seconds, tz=timezone.utc)
    return dt.isoformat()


def parse_otel_id(raw_id: Any) -> str:
    """
    Parse an OTel trace/span ID from various formats to a hex string.

    OTel IDs can come as:
    - bytes/Buffer objects (protobuf)
    - Hex strings (JSON)
    - Dicts with a 'data' key containing bytes

    Args:
        raw_id: Raw ID in any supported format.

    Returns:
        Hex string representation of the ID.
    """
    if raw_id is None:
        return ""

    # Dict with 'data' key (protobuf Buffer representation)
    if isinstance(raw_id, dict) and "data" in raw_id:
        data = raw_id["data"]
        if isinstance(data, (bytes, bytearray)):
            return data.hex()
        if isinstance(data, list):
            return bytes(data).hex()
        return str(data)

    # Already a string (hex format from JSON)
    if isinstance(raw_id, str):
        return raw_id

    # Bytes/bytearray
    if isinstance(raw_id, (bytes, bytearray)):
        return raw_id.hex()

    return str(raw_id)


def convert_otel_value(value: dict[str, Any] | Any) -> Any:
    """
    Convert an OTel typed attribute value to a plain Python value.

    OTel uses typed value wrappers: stringValue, intValue, doubleValue,
    boolValue, arrayValue, bytesValue, kvlistValue.

    Args:
        value: OTel attribute value (may be a typed wrapper dict or plain value).

    Returns:
        Converted plain Python value.
    """
    if not isinstance(value, dict):
        return value

    if "stringValue" in value:
        return value["stringValue"]
    if "doubleValue" in value:
        return value["doubleValue"]
    if "boolValue" in value:
        return value["boolValue"]
    if "bytesValue" in value:
        return value["bytesValue"]

    # Array values
    if "arrayValue" in value:
        arr = value["arrayValue"]
        if isinstance(arr, dict) and "values" in arr:
            return [convert_otel_value(v) for v in arr["values"]]
        return arr

    # Integer values (can be plain int or {low, high} for 64-bit)
    if "intValue" in value:
        int_val = value["intValue"]
        if isinstance(int_val, (int, float)):
            return int(int_val)
        if isinstance(int_val, dict):
            low = int_val.get("low", 0)
            high = int_val.get("high", 0)
            if high == 0:
                return low
            if high == -1 and low == -1:
                return -1
            return high * int(math.pow(2, 32)) + low
        return int_val

    # Key-value list
    if "kvlistValue" in value:
        kvlist = value["kvlistValue"]
        if isinstance(kvlist, dict) and "values" in kvlist:
            return {
                kv["key"]: convert_otel_value(kv.get("value"))
                for kv in kvlist["values"]
                if "key" in kv
            }
        return kvlist

    return value


def flatten_json_to_path_arrays(
    obj: dict[str, Any], prefix: str = ""
) -> tuple[list[str], list[str | None]]:
    """
    Flatten a nested JSON object into path-based names and string values.

    Example:
        {"foo": {"bar": "baz", "num": 42}} becomes:
        names:  ["foo.bar", "foo.num"]
        values: ["baz", "42"]

    Args:
        obj: The nested dictionary to flatten.
        prefix: Optional key prefix for recursive calls.

    Returns:
        Tuple of (names, values) lists.

    Reference: packages/shared/src/server/otel/utils.ts
    """
    names: list[str] = []
    values: list[str | None] = []

    for key, value in obj.items():
        path = f"{prefix}.{key}" if prefix else key

        if (
            value is not None
            and isinstance(value, dict)
            and not isinstance(value, list)
        ):
            nested_names, nested_values = flatten_json_to_path_arrays(value, path)
            names.extend(nested_names)
            values.extend(nested_values)
        else:
            names.append(path)
            if value is None or isinstance(value, str):
                values.append(value)
            else:
                import json

                values.append(json.dumps(value))

    return names, values


def is_valid_date_string(date_string: str) -> bool:
    """
    Check if a string is a valid date.

    Reference: packages/shared/src/server/otel/utils.ts
    """
    try:
        datetime.fromisoformat(date_string.replace("Z", "+00:00"))
        return True
    except (ValueError, AttributeError):
        return False


def has_meaningful_value(value: Any) -> bool:
    """
    Check if a value is meaningful (not null, empty string, or empty collection).

    Used throughout the pipeline for attribute presence checks.
    """
    if value is None or value == "":
        return False
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    if isinstance(value, dict):
        return len(value) > 0
    return True


def extract_attributes_dict(attributes: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Convert a list of OTel key-value attributes to a flat dict.

    Args:
        attributes: List of {"key": str, "value": OtelTypedValue} dicts.

    Returns:
        Dict mapping attribute keys to plain Python values.
    """
    result: dict[str, Any] = {}
    for attr in attributes or []:
        key = attr.get("key", "")
        value = attr.get("value")
        if key and value is not None:
            result[key] = convert_otel_value(value)
    return result
