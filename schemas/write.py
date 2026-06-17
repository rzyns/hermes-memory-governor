"""memory_governor/schemas/write.py — write path schemas and decision types."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any



class WriteGate(Enum):
    """Decision gate for write proposals."""
    ALLOW = auto()
    STAGE = auto()
    BLOCK = auto()


class WriteReasonCode(Enum):
    """Reason codes for write decisions."""
    ALLOWED_LOCAL = auto()
    ALLOWED_POLICY = auto()
    STAGED_SENSITIVITY = auto()
    STAGED_SOURCE = auto()
    STAGED_AUTHORITY = auto()
    STAGED_DEDUP = auto()
    BLOCKED_POLICY = auto()
    BLOCKED_SOURCE = auto()
    BLOCKED_SENSITIVITY = auto()
    DEDUP_DETECTED = auto()
    CONFLICT_DETECTED = auto()
    EXPORT_BLOCKED = auto()
    READBACK_FAILED = auto()
    BRIDGE_ONLY = auto()


@dataclass(frozen=True)
class WriteProposal:
    """A proposed write before evaluation."""
    proposal_id: str
    source_id: str
    entry_type: str
    title: str
    body: str
    labels: dict[str, Any] = field(default_factory=dict)
    authority_tier: str = "LOW"
    memory_class: str = ""
    sensitivity: str = "NORMAL"

    @classmethod
    def from_entry_dict(
        cls,
        entry: dict[str, Any],
        proposal_id: str,
        source_id: str,
    ) -> WriteProposal:
        labels = dict(entry.get("labels", {}))
        return cls(
            proposal_id=proposal_id,
            source_id=source_id,
            entry_type=entry.get("entry_type", ""),
            title=entry.get("title", ""),
            body=entry.get("body", ""),
            labels=labels,
            authority_tier=entry.get("authority_tier", "LOW"),
            memory_class=labels.get("memory_class", ""),
            sensitivity=labels.get("sensitivity", "NORMAL"),
        )


@dataclass(frozen=True)
class WriteDecision:
    """Outcome of write pipeline evaluation."""
    decision_id: str
    proposal_id: str
    gate: WriteGate
    reason_code: WriteReasonCode
    reason: str
    authority_required: str = ""
    dedup_hits: list[dict[str, Any]] = field(default_factory=list)
    conflict_hits: list[dict[str, Any]] = field(default_factory=list)
    readback_verified: bool | None = None
    bridge_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "proposal_id": self.proposal_id,
            "gate": self.gate.name,
            "reason_code": self.reason_code.name,
            "reason": self.reason,
            "authority_required": self.authority_required,
            "dedup_hits": self.dedup_hits,
            "conflict_hits": self.conflict_hits,
            "readback_verified": self.readback_verified,
            "bridge_used": self.bridge_used,
        }


@dataclass(frozen=True)
class WriteResult:
    """Final result of a write attempt."""
    ok: bool
    action: str  # add, replace, delete, supersede, staged, blocked
    entry_id: str | None
    decision: WriteDecision | None = None
    readback_verification: dict[str, Any] | None = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ok": self.ok,
            "action": self.action,
            "entry_id": self.entry_id,
            "error": self.error,
        }
        if self.decision:
            d["decision"] = self.decision.to_dict()
        if self.readback_verification:
            d["readback_verification"] = self.readback_verification
        return d
