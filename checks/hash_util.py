"""memory_governor/checks/hash_util.py — Hash utilities for artifact integrity."""
from __future__ import annotations

import hashlib
from typing import Any


def sha256_hex(content: bytes) -> str:
    """Return full SHA-256 hex digest of bytes."""
    return hashlib.sha256(content).hexdigest()


def sha256_hex_str(text: str) -> str:
    """Return full SHA-256 hex digest of a UTF-8 string."""
    return sha256_hex(text.encode("utf-8"))


def sha256_trunc16(content: bytes) -> str:
    """Return truncated 16-char SHA-256 hex digest (legacy compat)."""
    return sha256_hex(content)[:16]


def hash_dict(d: dict[str, Any]) -> str:
    """Return SHA-256 hex of a deterministically-serialised JSON dict."""
    import json
    canonical = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_hex_str(canonical)
