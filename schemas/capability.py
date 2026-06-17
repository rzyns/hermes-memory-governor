
"""memory_governor/schemas/capability.py — typed provider capability and memory source primitives."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from memory_governor.schemas import validators as V


class StorageLocality(Enum):
    """Where a provider physically stores data."""
    LOCAL_ONLY = auto()
    LOCAL_QUEUE = auto()  # e.g. local SQLite queue with async cloud flush
    SELF_HOSTED = auto()
    CLOUD = auto()
    UNKNOWN = auto()


class WriteGate(Enum):
    """Default write posture for a provider adapter."""
    ALLOW = auto()
    STAGE = auto()
    BLOCK = auto()


class RecallMode(Enum):
    """Recall capabilities exposed by a provider."""
    SYSTEM_PROMPT_BLOCK = auto()
    PREFETCH = auto()
    QUEUE_PREFETCH = auto()
    TOOL_SEARCH = auto()
    TOOL_PROFILE = auto()
    TOOL_REASONING = auto()
    TOOL_CONCLUDE = auto()


class MaintenanceCapability(Enum):
    """Maintenance operations available on a provider."""
    DELETE = auto()
    REDACT = auto()
    SUPERSEDE = auto()
    EXPLAIN = auto()
    LIST = auto()


class ProvenanceShape(Enum):
    """Known provenance shapes for provider records."""
    UNKNOWN = auto()
    FILE_PATH_AND_ENTRY_TEXT = auto()
    MESSAGES_AND_SESSION_CONTEXT = auto()
    FACT_IDS_TRUST_COUNTS = auto()


@dataclass(frozen=True)
class MemorySource:
    """Canonical identity of a memory source/provider."""
    source_id: str  # e.g. "builtin", "honcho", "holographic"
    display_name: str
    locality: StorageLocality
    identity_scope: list[str] = field(default_factory=list)
    recall_modes: list[RecallMode] = field(default_factory=list)
    write_classes: list[str] = field(default_factory=list)
    maintenance: list[MaintenanceCapability] = field(default_factory=list)
    provenance_shape: ProvenanceShape = ProvenanceShape.UNKNOWN
    secret_refs: bool = False
    adapter_priority: int = 3  # 0 = P0 mandatory, higher = later
    write_gate: WriteGate = WriteGate.BLOCK
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "display_name": self.display_name,
            "locality": self.locality.name,
            "identity_scope": self.identity_scope,
            "recall_modes": [m.name for m in self.recall_modes],
            "write_classes": self.write_classes,
            "maintenance": [m.name for m in self.maintenance],
            "provenance_shape": self.provenance_shape.name,
            "secret_refs": self.secret_refs,
            "adapter_priority": self.adapter_priority,
            "write_gate": self.write_gate.name,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MemorySource:
        return cls(
            source_id=V.require_str(d, "source_id", "MemorySource"),
            display_name=V.require_str(d, "display_name", "MemorySource"),
            locality=V.parse_enum(StorageLocality, d.get("locality", ""), "MemorySource.locality"),
            identity_scope=V.require_list(d, "identity_scope"),
            recall_modes=[V.parse_enum(RecallMode, x, "MemorySource.recall_modes") for x in V.require_list(d, "recall_modes")],
            write_classes=V.require_list(d, "write_classes"),
            maintenance=[V.parse_enum(MaintenanceCapability, x, "MemorySource.maintenance") for x in V.require_list(d, "maintenance")],
            provenance_shape=V.parse_enum(ProvenanceShape, d.get("provenance_shape", ""), "MemorySource.provenance_shape"),
            secret_refs=V.require_bool(d, "secret_refs", False),
            adapter_priority=d.get("adapter_priority", 3),
            write_gate=V.parse_enum(WriteGate, d.get("write_gate", ""), "MemorySource.write_gate"),
            notes=V.optional_str(d, "notes"),
        )


@dataclass(frozen=True)
class ProviderCapability:
    """Typed capability record for a provider adapter."""
    provider_id: str
    version: str = "1"
    source: MemorySource = field(default_factory=lambda: MemorySource(
        source_id="unknown", display_name="Unknown", locality=StorageLocality.UNKNOWN
    ))
    features: list[str] = field(default_factory=list)
    config_required: list[str] = field(default_factory=list)
    config_optional: dict[str, Any] = field(default_factory=dict)
    health_check_command: str | None = None
    circuit_breaker_threshold: int = 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "version": self.version,
            "source": self.source.to_dict(),
            "features": self.features,
            "config_required": self.config_required,
            "config_optional": self.config_optional,
            "health_check_command": self.health_check_command,
            "circuit_breaker_threshold": self.circuit_breaker_threshold,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProviderCapability:
        return cls(
            provider_id=V.require_str(d, "provider_id", "ProviderCapability"),
            version=V.optional_str(d, "version", "1"),
            source=MemorySource.from_dict(V.require_dict(d, "source")) if "source" in d else MemorySource(source_id="unknown", display_name="Unknown", locality=StorageLocality.UNKNOWN),
            features=V.require_list(d, "features"),
            config_required=V.require_list(d, "config_required"),
            config_optional=V.require_dict(d, "config_optional"),
            health_check_command=d.get("health_check_command"),
            circuit_breaker_threshold=d.get("circuit_breaker_threshold", 3),
        )

    @classmethod
    def from_yaml(cls, raw: dict[str, Any]) -> ProviderCapability:
        """YAML fixture loader with fail-closed enum parsing."""
        return cls.from_dict(raw)
