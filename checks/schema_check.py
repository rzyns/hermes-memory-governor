"""memory_governor/checks/schema_check.py — Schema/structural validation checks.

Implements check class SCHEMA: validate JSON, YAML, and Pydantic-compatible
dicts against schemas.  Results are scoped — `schema-valid` does not imply
semantic correctness of field contents.
"""
from __future__ import annotations

import json
from typing import Any


def _shorten(value: Any, max_len: int = 200) -> str:
    s = str(value)
    return s[:max_len] + ("..." if len(s) > max_len else "")


def _validate_json(data: Any, *, strict: bool = True) -> tuple[bool, str]:
    """Validate that data is JSON-serialisable and optionally that it round-trips."""
    try:
        s = json.dumps(data, ensure_ascii=False, default=str)
        if strict:
            _ = json.loads(s)
        return True, "JSON serializable and round-trips."
    except (TypeError, ValueError) as exc:
        return False, f"JSON validation error: {exc}"


def _validate_against_json_schema(value: dict[str, Any], schema: dict[str, Any]) -> tuple[bool, str]:
    """Validate a dict against a JSON Schema (draft-07)."""
    try:
        # jsonschema is optional; if unavailable, skip
        import jsonschema  # type: ignore[import-untyped]
        jsonschema.validate(instance=value, schema=schema)
        return True, "JSON Schema validation passed."
    except ImportError:
        return False, "jsonschema package not installed; cannot validate."
    except jsonschema.ValidationError as exc:  # type: ignore[union-attr]
        return False, f"JSON Schema validation failed: {_shorten(exc.message)}"


def check_value_against_schema(
    value: Any,
    schema: dict[str, Any],
    *,
    kind: str = "json_schema",
) -> tuple[bool, str, dict[str, Any]]:
    """Validate a value against a schema and return (ok, reason, details).

    Returns scoped result only; does not claim semantic correctness.
    """
    if kind == "json_schema":
        ok, reason = _validate_against_json_schema(value, schema)
        return ok, reason, {"kind": kind, "schema_keys": list(schema.keys())}
    if kind == "json":
        ok, reason = _validate_json(value)
        return ok, reason, {"kind": kind}
    return False, f"Unknown schema kind: {kind}", {"kind": kind}


def check_dict_keys_required(
    data: dict[str, Any],
    required: set[str],
) -> tuple[bool, str, set[str]]:
    """Check that all required keys are present in the dict."""
    missing = required - set(data.keys())
    if missing:
        return False, f"Missing required keys: {sorted(missing)}", missing
    return True, "All required keys present.", set()
