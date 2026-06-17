"""memory_governor/schemas/payload.py — safe payload/output structures for audit, check, and staged actions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Union


@dataclass(frozen=True)
class RedactedSnippet:
    """Redacted payload snippet for audit-safe serialization."""
    kind: str  # e.g. 'hash_prefix', 'ref', 'placeholder'
    value: str
    original_length: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "value": self.value,
            "original_length": self.original_length,
        }


@dataclass(frozen=True)
class PayloadDigest:
    """Hash-based payload reference for non-repudiation."""
    algorithm: str
    digest: str

    def to_dict(self) -> dict[str, Any]:
        return {"algorithm": self.algorithm, "digest": self.digest}


@dataclass(frozen=True)
class ProviderRef:
    """Reference to a provider-native stored object."""
    provider: str
    native_id: str | None = None
    locator: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"provider": self.provider, "native_id": self.native_id, "locator": self.locator}


@dataclass(frozen=True)
class VaultRef:
    """Reference to an external vault-stored secret or payload."""
    vault_type: str
    vault_id: str
    key_path: str = ""
    version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vault_type": self.vault_type,
            "vault_id": self.vault_id,
            "key_path": self.key_path,
            "version": self.version,
        }


@dataclass(frozen=True)
class ExternalDeletableRef:
    """Reference to an externally deletable payload artifact."""
    ref_type: str
    ref_id: str
    deletion_endpoint: str | None = None
    ttl_seconds: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_type": self.ref_type,
            "ref_id": self.ref_id,
            "deletion_endpoint": self.deletion_endpoint,
            "ttl_seconds": self.ttl_seconds,
        }


SafePayload = Union[RedactedSnippet, PayloadDigest, ProviderRef, VaultRef, ExternalDeletableRef, None]


def safe_payload_to_dict(sp: SafePayload) -> dict[str, Any] | None:
    if sp is None:
        return None
    return sp.to_dict()


TestOnlyRaw = Union[dict[str, Any], None]
