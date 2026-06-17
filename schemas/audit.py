
"""memory_governor/schemas/audit.py — AuditEvent, PolicyDecision, RouteDecision."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from memory_governor.schemas import validators as V
from memory_governor.schemas.payload import SafePayload, safe_payload_to_dict


class AuditOperation(Enum):
    """Operations that appear in the audit log."""
    RECALL = auto()
    WRITE_PROPOSE = auto()
    WRITE_COMMIT = auto()
    STAGE = auto()
    APPROVE = auto()
    REJECT = auto()
    DELETE_PLAN = auto()
    DELETE_COMMIT = auto()
    REDACT = auto()
    SUPERSEDE = auto()
    CONFLICT_DETECT = auto()


class ActorKind(Enum):
    """Kind of actor performing an operation."""
    USER = auto()
    AGENT = auto()
    OPERATOR = auto()
    SYSTEM = auto()


class RouteAction(Enum):
    """Routing decision action."""
    ALLOW = auto()
    STAGE = auto()
    BLOCK = auto()
    REDIRECT = auto()


@dataclass(frozen=True)
class Actor:
    """Actor in an audit event."""
    kind: ActorKind
    id: str
    model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.name,
            "id": self.id,
            "model": self.model,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Actor:
        return cls(
            kind=V.parse_enum(ActorKind, d.get("kind", ""), "Actor.kind"),
            id=V.require_str(d, "id", "Actor"),
            model=d.get("model"),
        )


@dataclass(frozen=True)
class SessionRef:
    """Session context for an audit event."""
    session_id: str
    profile: str
    workspace: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "profile": self.profile,
            "workspace": self.workspace,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SessionRef:
        return cls(
            session_id=V.require_str(d, "session_id", "SessionRef"),
            profile=V.require_str(d, "profile", "SessionRef"),
            workspace=V.optional_str(d, "workspace"),
        )


@dataclass(frozen=True)
class PolicyRef:
    """Policy reference in an audit event."""
    policy_id: str
    rule_id: str
    rule_version: str = "1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "rule_id": self.rule_id,
            "rule_version": self.rule_version,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PolicyRef:
        return cls(
            policy_id=V.require_str(d, "policy_id", "PolicyRef"),
            rule_id=V.require_str(d, "rule_id", "PolicyRef"),
            rule_version=V.optional_str(d, "rule_version", "1"),
        )


@dataclass(frozen=True)
class RouteResult:
    """Result of a routing decision."""
    target_source: str
    action: RouteAction
    reason: str = ""
    readback_verified: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_source": self.target_source,
            "action": self.action.name,
            "reason": self.reason,
            "readback_verified": self.readback_verified,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RouteResult:
        return cls(
            target_source=V.require_str(d, "target_source", "RouteResult"),
            action=V.parse_enum(RouteAction, d.get("action", ""), "RouteResult.action"),
            reason=V.optional_str(d, "reason"),
            readback_verified=d.get("readback_verified"),
        )


@dataclass(frozen=True)
class AuditEvent:
    """One JSONL row in the governor audit log."""
    event_id: str
    seq: int
    ts: str  # ISO 8601
    schema_version: str = "memory-audit/v1"
    operation: AuditOperation = AuditOperation.RECALL
    actor: Actor = field(default_factory=lambda: Actor(kind=ActorKind.SYSTEM, id="governor"))
    session: SessionRef = field(default_factory=lambda: SessionRef(session_id="", profile=""))
    policy: PolicyRef | None = None
    claim_id: str | None = None
    route_results: list[RouteResult] = field(default_factory=list)
    payload: SafePayload = None
    # Test-only non-serializable raw payload
    _payload_test_only: Any = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "event_id": self.event_id,
            "seq": self.seq,
            "ts": self.ts,
            "schema_version": self.schema_version,
            "operation": self.operation.name,
            "actor": self.actor.to_dict(),
            "session": self.session.to_dict(),
            "policy": self.policy.to_dict() if self.policy else None,
            "claim_id": self.claim_id,
            "route_results": [r.to_dict() for r in self.route_results],
        }
        pd = safe_payload_to_dict(self.payload)
        if pd is not None:
            d["payload"] = pd
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AuditEvent:
        policy = d.get("policy")
        return cls(
            event_id=V.require_str(d, "event_id", "AuditEvent"),
            seq=d["seq"] if isinstance(d.get("seq"), int) else int(V.require_str(d, "seq", "AuditEvent")),
            ts=V.require_str(d, "ts", "AuditEvent"),
            schema_version=V.optional_str(d, "schema_version", "memory-audit/v1"),
            operation=V.parse_enum(AuditOperation, d.get("operation", ""), "AuditEvent.operation"),
            actor=Actor.from_dict(V.require_dict(d, "actor")) if "actor" in d else Actor(kind=ActorKind.SYSTEM, id="governor"),
            session=SessionRef.from_dict(V.require_dict(d, "session")) if "session" in d else SessionRef(session_id="", profile=""),
            policy=PolicyRef.from_dict(policy) if policy else None,
            claim_id=d.get("claim_id"),
            route_results=[RouteResult.from_dict(x) for x in V.require_list(d, "route_results")],
            payload=None,  # safe payload reconstruction deferred; raw dict dropped
        )


class PolicyGate(Enum):
    """Policy decision gate outcomes."""
    ALLOW = auto()
    STAGE = auto()
    BLOCK = auto()


@dataclass(frozen=True)
class PolicyDecision:
    """Outcome of a policy rule evaluation."""
    decision_id: str
    rule_id: str
    memory_class: str  # kept as canonical enum name string for cross-module use
    gate: PolicyGate
    authority_required: str = ""
    dedup_check: bool = False
    conflict_check: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "rule_id": self.rule_id,
            "memory_class": self.memory_class,
            "gate": self.gate.name,
            "authority_required": self.authority_required,
            "dedup_check": self.dedup_check,
            "conflict_check": self.conflict_check,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PolicyDecision:
        return cls(
            decision_id=V.require_str(d, "decision_id", "PolicyDecision"),
            rule_id=V.require_str(d, "rule_id", "PolicyDecision"),
            memory_class=V.require_str(d, "memory_class", "PolicyDecision"),
            gate=V.parse_enum(PolicyGate, d.get("gate", ""), "PolicyDecision.gate"),
            authority_required=V.optional_str(d, "authority_required"),
            dedup_check=V.require_bool(d, "dedup_check", False),
            conflict_check=V.require_bool(d, "conflict_check", False),
            reason=V.optional_str(d, "reason"),
        )


@dataclass(frozen=True)
class RouteDecision:
    """Aggregated routing decision for a claim across providers."""
    decision_id: str
    claim_id: str
    primary_route: RouteResult | None = None
    fallback_routes: list[RouteResult] = field(default_factory=list)
    conflicts_surfaced: list[str] = field(default_factory=list)
    staged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "claim_id": self.claim_id,
            "primary_route": self.primary_route.to_dict() if self.primary_route else None,
            "fallback_routes": [r.to_dict() for r in self.fallback_routes],
            "conflicts_surfaced": self.conflicts_surfaced,
            "staged": self.staged,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RouteDecision:
        primary = d.get("primary_route")
        return cls(
            decision_id=V.require_str(d, "decision_id", "RouteDecision"),
            claim_id=V.require_str(d, "claim_id", "RouteDecision"),
            primary_route=RouteResult.from_dict(primary) if primary else None,
            fallback_routes=[RouteResult.from_dict(x) for x in V.require_list(d, "fallback_routes")],
            conflicts_surfaced=V.require_list(d, "conflicts_surfaced"),
            staged=V.require_bool(d, "staged", False),
        )
