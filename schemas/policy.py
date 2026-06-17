
"""memory_governor/schemas/policy.py — PolicyRule, SensitivityLabel, ExportabilityLabel, RetentionPolicy."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from memory_governor.schemas import validators as V


class Gate(Enum):
    """Policy gate outcomes."""
    ALLOW = auto()
    STAGE = auto()
    BLOCK = auto()


class AuthorityRequired(Enum):
    """Authority levels required for a write/delete."""
    EXPLICIT_USER = auto()
    SOURCE_BACKED = auto()
    OPERATOR_REVIEWED = auto()
    MECHANICALLY_CHECKED = auto()


class SensitivityLabel(Enum):
    """Sensitivity classification for policy read bounds."""
    NORMAL = auto()
    PII = auto()
    SECRET = auto()
    CREDENTIAL = auto()
    HEALTH = auto()
    FINANCIAL = auto()


class ExportabilityLabel(Enum):
    """Export boundary."""
    USER_EXPORTABLE = auto()
    INTERNAL_ONLY = auto()
    NON_EXPORTABLE = auto()


class RefreshPolicy(Enum):
    """Retention refresh strategies."""
    NONE = auto()
    EXPIRE_OR_REFRESH = auto()
    SUMMARIZE_THEN_ARCHIVE = auto()
    CONFIRM_OR_SUPERSEDE = auto()


@dataclass(frozen=True)
class ReadPolicy:
    """Read-side policy constraints."""
    allowed_sources: list[str] = field(default_factory=list)
    denied_sources: list[str] = field(default_factory=list)
    max_sensitivity: SensitivityLabel = SensitivityLabel.NORMAL
    require_citations: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_sources": self.allowed_sources,
            "denied_sources": self.denied_sources,
            "max_sensitivity": self.max_sensitivity.name,
            "require_citations": self.require_citations,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReadPolicy:
        return cls(
            allowed_sources=V.require_list(d, "allowed_sources"),
            denied_sources=V.require_list(d, "denied_sources"),
            max_sensitivity=V.parse_enum(SensitivityLabel, d.get("max_sensitivity", "NORMAL"), "ReadPolicy.max_sensitivity"),
            require_citations=V.require_bool(d, "require_citations", False),
        )


@dataclass(frozen=True)
class WritePolicy:
    """Write-side policy constraints."""
    allowed_sources: list[str] = field(default_factory=list)
    gate: Gate = Gate.BLOCK
    authority_required: AuthorityRequired | None = None
    dedup_check: bool = False
    conflict_check: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_sources": self.allowed_sources,
            "gate": self.gate.name,
            "authority_required": self.authority_required.name if self.authority_required else None,
            "dedup_check": self.dedup_check,
            "conflict_check": self.conflict_check,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> WritePolicy:
        auth = d.get("authority_required")
        return cls(
            allowed_sources=V.require_list(d, "allowed_sources"),
            gate=V.parse_enum(Gate, d.get("gate", ""), "WritePolicy.gate"),
            authority_required=V.parse_enum(AuthorityRequired, auth, "WritePolicy.authority_required") if auth else None,
            dedup_check=V.require_bool(d, "dedup_check", False),
            conflict_check=V.require_bool(d, "conflict_check", False),
        )


@dataclass(frozen=True)
class DeletePolicy:
    """Delete-side policy constraints."""
    gate: Gate = Gate.STAGE
    authority_required: AuthorityRequired = AuthorityRequired.OPERATOR_REVIEWED
    fanout_required: bool = True
    readback_verify: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate": self.gate.name,
            "authority_required": self.authority_required.name,
            "fanout_required": self.fanout_required,
            "readback_verify": self.readback_verify,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DeletePolicy:
        auth = d.get("authority_required")
        return cls(
            gate=V.parse_enum(Gate, d.get("gate", ""), "DeletePolicy.gate"),
            authority_required=V.parse_enum(AuthorityRequired, auth, "DeletePolicy.authority_required") if auth else AuthorityRequired.OPERATOR_REVIEWED,
            fanout_required=V.require_bool(d, "fanout_required", True),
            readback_verify=V.require_bool(d, "readback_verify", True),
        )


@dataclass(frozen=True)
class ExportPolicy:
    """Export boundary for a memory class."""
    exportability: ExportabilityLabel = ExportabilityLabel.INTERNAL_ONLY

    def to_dict(self) -> dict[str, Any]:
        return {"exportability": self.exportability.name}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExportPolicy:
        return cls(
            exportability=V.parse_enum(ExportabilityLabel, d.get("exportability", ""), "ExportPolicy.exportability"),
        )


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention constraints for a memory class."""
    ttl_days: int | None = None
    stale_after_days: int | None = None
    refresh_policy: RefreshPolicy = RefreshPolicy.NONE

    def to_dict(self) -> dict[str, Any]:
        return {
            "ttl_days": self.ttl_days,
            "stale_after_days": self.stale_after_days,
            "refresh_policy": self.refresh_policy.name,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RetentionPolicy:
        return cls(
            ttl_days=V.optional_int(d, "ttl_days"),
            stale_after_days=V.optional_int(d, "stale_after_days"),
            refresh_policy=V.parse_enum(RefreshPolicy, d.get("refresh_policy", ""), "RetentionPolicy.refresh_policy"),
        )


class MemoryClass(Enum):
    """Canonical memory class names for policy rules."""
    TASK_STATE = auto()
    SESSION_EPISODE = auto()
    PROFILE_FACT = auto()
    PREFERENCE = auto()
    PROJECT_CONVENTION = auto()
    DERIVED_SUMMARY = auto()
    PROCEDURAL_INSTRUCTION = auto()
    SENSITIVE_FACT = auto()
    EXTERNAL_KNOWLEDGE = auto()
    CHECKABLE_CLAIM = auto()
    UNCLASSIFIED = auto()


class ScopeLabel(Enum):
    """Scope of a policy rule."""
    USER = auto()
    SESSION = auto()
    PROJECT = auto()
    AGENT = auto()
    SYSTEM = auto()


@dataclass(frozen=True)
class PolicyRule:
    """One row in the policy matrix."""
    rule_id: str
    memory_class: MemoryClass
    scope: ScopeLabel = ScopeLabel.USER
    read: ReadPolicy = field(default_factory=ReadPolicy)
    write: WritePolicy = field(default_factory=WritePolicy)
    delete: DeletePolicy = field(default_factory=DeletePolicy)
    export: ExportPolicy = field(default_factory=ExportPolicy)
    retention: RetentionPolicy = field(default_factory=RetentionPolicy)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "memory_class": self.memory_class.name,
            "scope": self.scope.name,
            "read": self.read.to_dict(),
            "write": self.write.to_dict(),
            "delete": self.delete.to_dict(),
            "export": self.export.to_dict(),
            "retention": self.retention.to_dict(),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PolicyRule:
        return cls(
            rule_id=V.require_str(d, "rule_id", "PolicyRule"),
            memory_class=V.parse_enum(MemoryClass, d.get("memory_class", ""), "PolicyRule.memory_class"),
            scope=V.parse_enum(ScopeLabel, d.get("scope", "USER"), "PolicyRule.scope"),
            read=ReadPolicy.from_dict(V.require_dict(d, "read")) if "read" in d else ReadPolicy(),
            write=WritePolicy.from_dict(V.require_dict(d, "write")) if "write" in d else WritePolicy(),
            delete=DeletePolicy.from_dict(V.require_dict(d, "delete")) if "delete" in d else DeletePolicy(),
            export=ExportPolicy.from_dict(V.require_dict(d, "export")) if "export" in d else ExportPolicy(),
            retention=RetentionPolicy.from_dict(V.require_dict(d, "retention")) if "retention" in d else RetentionPolicy(),
            description=V.optional_str(d, "description"),
        )

    @classmethod
    def from_yaml(cls, raw: dict[str, Any]) -> PolicyRule:
        """YAML fixture loader with fail-closed enum parsing."""
        return cls.from_dict(raw)
