
"""memory_governor/schemas/conflict.py — Conflict, DuplicateCandidate, ResolutionDecision, StagedAction, DeletionPlan."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from memory_governor.schemas import validators as V
from memory_governor.schemas.payload import SafePayload, safe_payload_to_dict


class ConflictType(Enum):
    """Kinds of memory conflicts."""
    DUPLICATE = auto()
    CONTRADICTION = auto()
    STALE = auto()
    AUTHORITY_MISMATCH = auto()
    SENSITIVITY_ESCALATION = auto()


class ResolutionStatus(Enum):
    """Status of a conflict resolution."""
    OPEN = auto()
    SUPERCEDED = auto()
    MERGED = auto()
    REJECTED = auto()
    STAGED = auto()


class MatchBasis(Enum):
    """Basis for duplicate matching."""
    HASH = auto()
    SEMANTIC = auto()
    SOURCE = auto()
    TEMPORAL = auto()


class ActionType(Enum):
    """Type of staged action."""
    WRITE = auto()
    DELETE = auto()
    REDACT = auto()
    SUPERSEDE = auto()
    MERGE = auto()


class ActionStatus(Enum):
    """Lifecycle status of a staged action."""
    PENDING = auto()
    APPROVED = auto()
    REJECTED = auto()
    COMMITTED = auto()
    EXPIRED = auto()


class DeletionStatus(Enum):
    """Status of a deletion plan."""
    PLANNED = auto()
    CONFIRMED = auto()
    EXECUTED = auto()
    VERIFIED = auto()
    CANCELLED = auto()


@dataclass(frozen=True)
class DuplicateCandidate:
    """Candidate duplicate claim for deduplication review."""
    candidate_id: str
    claim_id: str
    match_basis: MatchBasis
    match_score: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "claim_id": self.claim_id,
            "match_basis": self.match_basis.name,
            "match_score": self.match_score,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DuplicateCandidate:
        return cls(
            candidate_id=V.require_str(d, "candidate_id", "DuplicateCandidate"),
            claim_id=V.require_str(d, "claim_id", "DuplicateCandidate"),
            match_basis=V.parse_enum(MatchBasis, d.get("match_basis", ""), "DuplicateCandidate.match_basis"),
            match_score=V.require_float(d, "match_score") if "match_score" in d else 0.0,
            notes=V.optional_str(d, "notes"),
        )


@dataclass(frozen=True)
class Conflict:
    """First-class conflict object — never silently merged."""
    conflict_id: str
    conflict_type: ConflictType
    claim_ids: list[str] = field(default_factory=list)
    primary_claim_id: str | None = None
    conflicting_claim_id: str | None = None
    detected_at: str = ""
    surfaced_to: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "conflict_type": self.conflict_type.name,
            "claim_ids": self.claim_ids,
            "primary_claim_id": self.primary_claim_id,
            "conflicting_claim_id": self.conflicting_claim_id,
            "detected_at": self.detected_at,
            "surfaced_to": self.surfaced_to,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Conflict:
        return cls(
            conflict_id=V.require_str(d, "conflict_id", "Conflict"),
            conflict_type=V.parse_enum(ConflictType, d.get("conflict_type", ""), "Conflict.conflict_type"),
            claim_ids=V.require_list(d, "claim_ids"),
            primary_claim_id=d.get("primary_claim_id"),
            conflicting_claim_id=d.get("conflicting_claim_id"),
            detected_at=V.optional_str(d, "detected_at"),
            surfaced_to=V.require_list(d, "surfaced_to"),
            notes=V.optional_str(d, "notes"),
        )


@dataclass(frozen=True)
class ResolutionDecision:
    """How a conflict was (or will be) resolved."""
    resolution_id: str
    conflict_id: str
    status: ResolutionStatus
    chosen_claim_id: str | None = None
    reason: str = ""
    operator_id: str | None = None
    decided_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolution_id": self.resolution_id,
            "conflict_id": self.conflict_id,
            "status": self.status.name,
            "chosen_claim_id": self.chosen_claim_id,
            "reason": self.reason,
            "operator_id": self.operator_id,
            "decided_at": self.decided_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ResolutionDecision:
        return cls(
            resolution_id=V.require_str(d, "resolution_id", "ResolutionDecision"),
            conflict_id=V.require_str(d, "conflict_id", "ResolutionDecision"),
            status=V.parse_enum(ResolutionStatus, d.get("status", ""), "ResolutionDecision.status"),
            chosen_claim_id=d.get("chosen_claim_id"),
            reason=V.optional_str(d, "reason"),
            operator_id=d.get("operator_id"),
            decided_at=V.optional_str(d, "decided_at"),
        )


@dataclass(frozen=True)
class StagedAction:
    """A durable action awaiting review/approval."""
    action_id: str
    action_type: ActionType
    claim_id: str | None = None
    payload: SafePayload = None
    requested_by: str = ""
    requested_at: str = ""
    approved_by: str | None = None
    approved_at: str | None = None
    status: ActionStatus = ActionStatus.PENDING
    # Test-only non-serializable raw payload
    _payload_test_only: Any = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "action_id": self.action_id,
            "action_type": self.action_type.name,
            "claim_id": self.claim_id,
            "requested_by": self.requested_by,
            "requested_at": self.requested_at,
            "approved_by": self.approved_by,
            "approved_at": self.approved_at,
            "status": self.status.name,
        }
        pd = safe_payload_to_dict(self.payload)
        if pd is not None:
            d["payload"] = pd
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StagedAction:
        return cls(
            action_id=V.require_str(d, "action_id", "StagedAction"),
            action_type=V.parse_enum(ActionType, d.get("action_type", ""), "StagedAction.action_type"),
            claim_id=d.get("claim_id"),
            payload=None,  # safe payload reconstruction deferred
            requested_by=V.optional_str(d, "requested_by"),
            requested_at=V.optional_str(d, "requested_at"),
            approved_by=d.get("approved_by"),
            approved_at=d.get("approved_at"),
            status=V.parse_enum(ActionStatus, d.get("status", "PENDING"), "StagedAction.status"),
        )


@dataclass(frozen=True)
class DeletionPlan:
    """Planned deletion with fanout and readback requirements."""
    plan_id: str
    claim_id: str
    provider_ids: list[str] = field(default_factory=list)
    readback_verified: bool = False
    operator_confirmed: bool = False
    status: DeletionStatus = DeletionStatus.PLANNED
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "claim_id": self.claim_id,
            "provider_ids": self.provider_ids,
            "readback_verified": self.readback_verified,
            "operator_confirmed": self.operator_confirmed,
            "status": self.status.name,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DeletionPlan:
        return cls(
            plan_id=V.require_str(d, "plan_id", "DeletionPlan"),
            claim_id=V.require_str(d, "claim_id", "DeletionPlan"),
            provider_ids=V.require_list(d, "provider_ids"),
            readback_verified=V.require_bool(d, "readback_verified", False),
            operator_confirmed=V.require_bool(d, "operator_confirmed", False),
            status=V.parse_enum(DeletionStatus, d.get("status", ""), "DeletionPlan.status"),
            created_at=V.optional_str(d, "created_at"),
        )
