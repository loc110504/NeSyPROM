"""A deliberately small JSON-schema subset: validation, light coercion and
JSON extraction from model text.

Only the constructs the NeSyPROM prompts use are supported (object / array / string /
integer / number / boolean, ``enum``, ``required``, ``minimum``/``maximum``,
``maxItems``). Coercion is limited to lossless fixes an 8B model commonly
needs (``"2"`` -> ``2`` for integers, surplus keys dropped); anything else is
a validation error, never a silent guess.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

__all__ = ["SchemaError", "coerce", "extract_json_object"]


class SchemaError(ValueError):
    pass


def _coerce_value(value: Any, schema: Mapping[str, Any], path: str) -> Any:
    kind = schema.get("type")
    if "enum" in schema:
        allowed = list(schema["enum"])
        if value not in allowed:
            # "2" vs 2 mismatch is the only tolerated enum repair.
            as_str = str(value).strip()
            matches = [a for a in allowed if str(a) == as_str]
            if not matches:
                raise SchemaError(f"{path}: {value!r} not in {allowed}")
            value = matches[0]
        return value
    if kind == "object":
        if not isinstance(value, dict):
            raise SchemaError(f"{path}: expected object")
        props: Mapping[str, Any] = schema.get("properties", {})
        out: dict[str, Any] = {}
        for key in schema.get("required", []):
            if key not in value:
                raise SchemaError(f"{path}: missing {key!r}")
        for key, sub in props.items():
            if key in value and value[key] is not None:
                out[key] = _coerce_value(value[key], sub, f"{path}.{key}")
            elif (
                key in value
                and value[key] is None
                and key in schema.get("required", [])
            ):
                raise SchemaError(f"{path}.{key}: null")
        return out
    if kind == "array":
        if not isinstance(value, list):
            raise SchemaError(f"{path}: expected array")
        item_schema = schema.get("items", {})
        items = [
            _coerce_value(v, item_schema, f"{path}[{i}]") for i, v in enumerate(value)
        ]
        limit = schema.get("maxItems")
        return items[: int(limit)] if limit is not None else items
    if kind == "string":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        if not isinstance(value, str):
            raise SchemaError(f"{path}: expected string")
        return value
    if kind == "integer":
        if isinstance(value, bool):
            raise SchemaError(f"{path}: expected integer")
        if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
            value = int(value)
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if not isinstance(value, int):
            raise SchemaError(f"{path}: expected integer")
        return _bounded(value, schema, path)
    if kind == "number":
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError as exc:
                raise SchemaError(f"{path}: expected number") from exc
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SchemaError(f"{path}: expected number")
        return _bounded(value, schema, path)
    if kind == "boolean":
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        if not isinstance(value, bool):
            raise SchemaError(f"{path}: expected boolean")
        return value
    return value


def _bounded(value: float, schema: Mapping[str, Any], path: str) -> Any:
    lo = schema.get("minimum")
    hi = schema.get("maximum")
    if lo is not None and value < lo:
        raise SchemaError(f"{path}: {value} < {lo}")
    if hi is not None and value > hi:
        raise SchemaError(f"{path}: {value} > {hi}")
    return value


def coerce(payload: Any, schema: Mapping[str, Any]) -> dict[str, Any]:
    result = _coerce_value(payload, schema, "$")
    if not isinstance(result, dict):
        raise SchemaError("$: expected object")
    return result


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json_object(text: str) -> Any:
    """Parse the whole reply as JSON, else a fenced block, else the last
    balanced ``{...}`` span. Returns ``None`` when nothing parses."""

    stripped = text.strip()
    try:
        return json.loads(stripped)
    except ValueError:
        pass
    for block in reversed(_FENCE.findall(stripped)):
        try:
            return json.loads(block)
        except ValueError:
            continue
    spans: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escape = False
    for i, ch in enumerate(stripped):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                spans.append(stripped[start : i + 1])
    for span in reversed(spans):
        try:
            return json.loads(span)
        except ValueError:
            continue
    return None
