"""memory_governor/schemas/validators.py — fail-closed enum parsing and typed dict ingestion."""
from __future__ import annotations

from enum import Enum
from typing import Any, TypeVar

E = TypeVar("E", bound=Enum)


def parse_enum(enum_cls: type[E], value: Any, field_name: str = "") -> E:
    """Fail-closed enum parser: raises ValueError on unknown string or non-string."""
    if isinstance(value, enum_cls):
        return value
    if not isinstance(value, str):
        raise ValueError(
            f"{field_name}: expected str or {enum_cls.__name__}, got {type(value).__name__}"
        )
    try:
        return enum_cls[value.upper().replace("-", "_")]
    except KeyError:
        members = ", ".join(sorted(m.name for m in enum_cls))
        raise ValueError(
            f"{field_name}: invalid {enum_cls.__name__} '{value}'. Accepted: {members}"
        )


def require_str(d: dict[str, Any], key: str, field_name: str = "") -> str:
    """Fail-closed: missing or non-str raises ValueError."""
    if key not in d:
        raise ValueError(f"{field_name}: missing required field '{key}'")
    v = d[key]
    if not isinstance(v, str):
        raise ValueError(f"{field_name}: field '{key}' must be str, got {type(v).__name__}")
    return v


def optional_str(d: dict[str, Any], key: str, default: str = "") -> str:
    """Optional string with default."""
    v = d.get(key, default)
    if v is None:
        return default
    if not isinstance(v, str):
        raise ValueError(f"field '{key}' must be str or None, got {type(v).__name__}")
    return v


def require_bool(d: dict[str, Any], key: str, default: bool = False) -> bool:
    v = d.get(key, default)
    if isinstance(v, bool):
        return v
    raise ValueError(f"field '{key}' must be bool, got {type(v).__name__}")


def require_list(d: dict[str, Any], key: str) -> list[Any]:
    v = d.get(key, [])
    if not isinstance(v, list):
        raise ValueError(f"field '{key}' must be list, got {type(v).__name__}")
    return v


def require_dict(d: dict[str, Any], key: str) -> dict[str, Any]:
    v = d.get(key, {})
    if not isinstance(v, dict):
        raise ValueError(f"field '{key}' must be dict, got {type(v).__name__}")
    return v


def optional_int(d: dict[str, Any], key: str) -> int | None:
    v = d.get(key)
    if v is None:
        return None
    if not isinstance(v, int):
        raise ValueError(f"field '{key}' must be int or None, got {type(v).__name__}")
    return v


def require_float(d: dict[str, Any], key: str) -> float:
    v = d[key]
    if isinstance(v, (int, float)):
        return float(v)
    raise ValueError(f"field '{key}' must be numeric, got {type(v).__name__}")
