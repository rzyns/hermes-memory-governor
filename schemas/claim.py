
"""memory_governor/schemas/claim.py — MemoryClaim, SourceRef, ProvenanceActivity."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from memory_governor.schemas import validators as V


class MemoryClass(Enum):
    """Memory classification used by the policy engine."""
    PROFILE_FACT = auto()
    PREFERENCE = auto()
    PROJECT_CONVENTION = auto()
    SESSION_EPISODE = auto()
    TASK_STATE = auto()
    DERIVED_SUMMARY = auto()
    EXTERNAL_KNOWLEDGE = auto()
    PROCEDURAL_INSTRUCTION = auto()
    SENSITIVE_FACT = auto()
    CHECKABLE_CLAIM = auto()


class ClaimStatus(Enum):
    """Lifecycle status of a memory claim."""
    ACTIVE = auto()
    STAGED = auto()
    CONFLICTED = auto()
    SUPERSEDED = auto()
    REDACTED = auto()
    DELETED = auto()


class SensitivityLabel(Enum):
    """Sensitivity classification."""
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


class RetentionLabel(Enum):
    """Retention intent."""
    EPHEMERAL = auto()
    DURABLE = auto()
    TTL = auto()


class StorageLabel(Enum):
    """Storage locality intent."""
    LOCAL_ONLY = auto()
    CLOUD_OK = auto()
    PROVIDER_NATIVE = auto()


class SubjectType(Enum):
    """Kind of subject a claim is about."""
    USER = auto()
    AGENT = auto()
    SYSTEM = auto()
    OPERATOR = auto()
    PROJECT = auto()
    SESSION = auto()
    UNKNOWN = auto()


class ObjectType(Enum):
    """Kind of object/value in a claim."""
    TEXT = auto()
    NUMBER = auto()
    BOOLEAN = auto()
    LIST = auto()
    DICT = auto()
    URI = auto()
    HASH = auto()


class CalibrationLabel(Enum):
    """Confidence calibration source."""
    UNCALIBRATED = auto()
    GOVERNOR_CALIBRATED = auto()
    USER_STATED = auto()
    INFERRED = auto()
    VERIFIED = auto()


class AuthorityTier(Enum):
    """Authority tier for a claim."""
    LOW = auto()
    MEDIUM = auto()
    HIGH = auto()
    CRITICAL = auto()


class SourceType(Enum):
    """Type of primary source reference."""
    FILE = auto()
    SESSION = auto()
    TOOL_OUTPUT = auto()
    USER_MESSAGE = auto()
    PROVIDER_NATIVE = auto()
    EXTERNAL = auto()


@dataclass(frozen=True)
class SourceRef:
    """Reference to a primary source/evidence artifact."""
    source_type: SourceType
    source_id: str
    locator: str = ""
    content_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type.name,
            "source_id": self.source_id,
            "locator": self.locator,
            "content_hash": self.content_hash,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SourceRef:
        return cls(
            source_type=V.parse_enum(SourceType, d.get("source_type", ""), "SourceRef.source_type"),
            source_id=V.require_str(d, "source_id", "SourceRef"),
            locator=V.optional_str(d, "locator"),
            content_hash=d.get("content_hash"),
        )


@dataclass(frozen=True)
class ProviderRef:
    """Reference to a native provider record."""
    provider: str
    native_id: str | None = None
    capabilities_used: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "native_id": self.native_id,
            "capabilities_used": self.capabilities_used,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProviderRef:
        return cls(
            provider=V.require_str(d, "provider", "ProviderRef"),
            native_id=d.get("native_id"),
            capabilities_used=V.require_list(d, "capabilities_used"),
        )


@dataclass(frozen=True)
class Subject:
    """Subject of a memory claim."""
    type: SubjectType
    id: str
    canonical_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.name,
            "id": self.id,
            "canonical_name": self.canonical_name,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Subject:
        return cls(
            type=V.parse_enum(SubjectType, d.get("type", ""), "Subject.type"),
            id=V.require_str(d, "id", "Subject"),
            canonical_name=V.optional_str(d, "canonical_name"),
        )


@dataclass(frozen=True)
class ClaimObject:
    """Object/value of a memory claim."""
    type: ObjectType
    value: Any

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type.name, "value": self.value}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClaimObject:
        return cls(
            type=V.parse_enum(ObjectType, d.get("type", ""), "ClaimObject.type"),
            value=d.get("value"),
        )


@dataclass(frozen=True)
class Confidence:
    """Confidence calibration for a claim."""
    score: float
    calibration: CalibrationLabel
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "calibration": self.calibration.name,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Confidence:
        return cls(
            score=V.require_float(d, "score"),
            calibration=V.parse_enum(CalibrationLabel, d.get("calibration", ""), "Confidence.calibration"),
            reason=V.optional_str(d, "reason"),
        )


@dataclass(frozen=True)
class Authority:
    """Authority tier and policy basis for a claim."""
    tier: AuthorityTier
    policy_basis: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"tier": self.tier.name, "policy_basis": self.policy_basis}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Authority:
        return cls(
            tier=V.parse_enum(AuthorityTier, d.get("tier", ""), "Authority.tier"),
            policy_basis=V.optional_str(d, "policy_basis"),
        )


@dataclass(frozen=True)
class Temporal:
    """Temporal bounds for a claim."""
    observed_at: str
    valid_from: str | None = None
    valid_until: str | None = None
    stale_after: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_at": self.observed_at,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "stale_after": self.stale_after,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Temporal:
        return cls(
            observed_at=V.require_str(d, "observed_at", "Temporal"),
            valid_from=d.get("valid_from"),
            valid_until=d.get("valid_until"),
            stale_after=d.get("stale_after"),
        )


@dataclass(frozen=True)
class ClaimLabels:
    """Label bundle for a memory claim."""
    sensitivity: SensitivityLabel = SensitivityLabel.NORMAL
    storage: StorageLabel = StorageLabel.PROVIDER_NATIVE
    exportability: ExportabilityLabel = ExportabilityLabel.INTERNAL_ONLY
    retention: RetentionLabel = RetentionLabel.DURABLE

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensitivity": self.sensitivity.name,
            "storage": self.storage.name,
            "exportability": self.exportability.name,
            "retention": self.retention.name,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClaimLabels:
        return cls(
            sensitivity=V.parse_enum(SensitivityLabel, d.get("sensitivity", "NORMAL"), "ClaimLabels.sensitivity"),
            storage=V.parse_enum(StorageLabel, d.get("storage", "PROVIDER_NATIVE"), "ClaimLabels.storage"),
            exportability=V.parse_enum(ExportabilityLabel, d.get("exportability", "INTERNAL_ONLY"), "ClaimLabels.exportability"),
            retention=V.parse_enum(RetentionLabel, d.get("retention", "DURABLE"), "ClaimLabels.retention"),
        )


@dataclass(frozen=True)
class ProvenanceActivity:
    """PROV-style activity that generated or used a claim."""
    activity_id: str
    activity_type: str
    started_at: str
    ended_at: str | None = None
    agent_id: str | None = None
    used_source_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "activity_id": self.activity_id,
            "activity_type": self.activity_type,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "agent_id": self.agent_id,
            "used_source_ids": self.used_source_ids,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProvenanceActivity:
        return cls(
            activity_id=V.require_str(d, "activity_id", "ProvenanceActivity"),
            activity_type=V.require_str(d, "activity_type", "ProvenanceActivity"),
            started_at=V.require_str(d, "started_at", "ProvenanceActivity"),
            ended_at=d.get("ended_at"),
            agent_id=d.get("agent_id"),
            used_source_ids=V.require_list(d, "used_source_ids"),
        )


@dataclass(frozen=True)
class ProvenanceBlock:
    """Typed provenance container replacing raw dict."""
    primary_sources: list[SourceRef] = field(default_factory=list)
    generated_by_activity_id: str | None = None
    activity_chain: list[ProvenanceActivity] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_sources": [s.to_dict() for s in self.primary_sources],
            "generated_by_activity_id": self.generated_by_activity_id,
            "activity_chain": [a.to_dict() for a in self.activity_chain],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProvenanceBlock:
        return cls(
            primary_sources=[SourceRef.from_dict(x) for x in V.require_list(d, "primary_sources")],
            generated_by_activity_id=d.get("generated_by_activity_id"),
            activity_chain=[ProvenanceActivity.from_dict(x) for x in V.require_list(d, "activity_chain")],
        )


@dataclass(frozen=True)
class MemoryClaim:
    """Typed memory claim — the central unit of the governor."""
    claim_id: str
    schema_version: str = "memory-claim/v1"
    memory_class: MemoryClass = MemoryClass.PROFILE_FACT
    scope: dict[str, str | None] = field(default_factory=dict)
    subject: Subject = field(default_factory=lambda: Subject(type=SubjectType.UNKNOWN, id="unknown"))
    predicate: str = ""
    object: ClaimObject = field(default_factory=lambda: ClaimObject(type=ObjectType.TEXT, value=""))
    status: ClaimStatus = ClaimStatus.ACTIVE
    claim_status_flags: list[str] = field(default_factory=list)
    confidence: Confidence = field(default_factory=lambda: Confidence(score=0.0, calibration=CalibrationLabel.UNCALIBRATED))
    authority: Authority = field(default_factory=lambda: Authority(tier=AuthorityTier.LOW))
    temporal: Temporal = field(default_factory=lambda: Temporal(observed_at=""))
    labels: ClaimLabels = field(default_factory=ClaimLabels)
    provenance: ProvenanceBlock | None = None
    provider_refs: list[ProviderRef] = field(default_factory=list)
    # Explicit test-only non-serializable field for raw debug provenance
    _provenance_test_only: Any = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "claim_id": self.claim_id,
            "schema_version": self.schema_version,
            "memory_class": self.memory_class.name,
            "scope": self.scope,
            "subject": self.subject.to_dict(),
            "predicate": self.predicate,
            "object": self.object.to_dict(),
            "status": self.status.name,
            "claim_status_flags": self.claim_status_flags,
            "confidence": self.confidence.to_dict(),
            "authority": self.authority.to_dict(),
            "temporal": self.temporal.to_dict(),
            "labels": self.labels.to_dict(),
            "provider_refs": [r.to_dict() for r in self.provider_refs],
        }
        if self.provenance is not None:
            d["provenance"] = self.provenance.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MemoryClaim:
        provenance = d.get("provenance")
        return cls(
            claim_id=V.require_str(d, "claim_id", "MemoryClaim"),
            schema_version=V.optional_str(d, "schema_version", "memory-claim/v1"),
            memory_class=V.parse_enum(MemoryClass, d.get("memory_class", ""), "MemoryClaim.memory_class"),
            scope=V.require_dict(d, "scope"),
            subject=Subject.from_dict(V.require_dict(d, "subject")) if "subject" in d else Subject(type=SubjectType.UNKNOWN, id="unknown"),
            predicate=V.optional_str(d, "predicate"),
            object=ClaimObject.from_dict(V.require_dict(d, "object")) if "object" in d else ClaimObject(type=ObjectType.TEXT, value=""),
            status=V.parse_enum(ClaimStatus, d.get("status", "ACTIVE"), "MemoryClaim.status"),
            claim_status_flags=V.require_list(d, "claim_status_flags"),
            confidence=Confidence.from_dict(V.require_dict(d, "confidence")) if "confidence" in d else Confidence(score=0.0, calibration=CalibrationLabel.UNCALIBRATED),
            authority=Authority.from_dict(V.require_dict(d, "authority")) if "authority" in d else Authority(tier=AuthorityTier.LOW),
            temporal=Temporal.from_dict(V.require_dict(d, "temporal")) if "temporal" in d else Temporal(observed_at=""),
            labels=ClaimLabels.from_dict(V.require_dict(d, "labels")) if "labels" in d else ClaimLabels(),
            provenance=ProvenanceBlock.from_dict(provenance) if provenance else None,
            provider_refs=[ProviderRef.from_dict(x) for x in V.require_list(d, "provider_refs")],
        )
