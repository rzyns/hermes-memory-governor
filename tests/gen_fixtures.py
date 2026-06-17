
"""Generate golden JSONL audit fixtures for memory_governor tests using typed constructors."""
from __future__ import annotations

import json
import pathlib
from datetime import datetime, timezone

import memory_governor.schemas.audit as audit
from memory_governor.schemas.payload import RedactedSnippet


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _emit_builtin_recall() -> dict:
    return audit.AuditEvent(
        event_id="evt_builtin_recall_001",
        seq=1,
        ts="2026-06-06T12:00:00Z",
        operation=audit.AuditOperation.RECALL,
        actor=audit.Actor(kind=audit.ActorKind.SYSTEM, id="memory_governor", model=None),
        session=audit.SessionRef(session_id="sess_001", profile="default", workspace="/workspace"),
        policy=audit.PolicyRef(policy_id="default-v1", rule_id="profile-fact"),
        claim_id="claim_builtin_pref_001",
        route_results=[
            audit.RouteResult(target_source="builtin", action=audit.RouteAction.ALLOW, reason="local high-authority source")
        ],
        payload=RedactedSnippet(kind="ref", value="recall_mode=PREFETCH,entries_returned=3"),
    ).to_dict()


def _emit_honcho_read() -> dict:
    return audit.AuditEvent(
        event_id="evt_honcho_read_001",
        seq=2,
        ts="2026-06-06T12:01:00Z",
        operation=audit.AuditOperation.RECALL,
        actor=audit.Actor(kind=audit.ActorKind.SYSTEM, id="memory_governor"),
        session=audit.SessionRef(session_id="sess_001", profile="default"),
        policy=audit.PolicyRef(policy_id="default-v1", rule_id="profile-fact"),
        claim_id="claim_honcho_peer_001",
        route_results=[
            audit.RouteResult(target_source="honcho", action=audit.RouteAction.ALLOW, reason="cloud read permitted by policy")
        ],
        payload=RedactedSnippet(kind="ref", value="recall_mode=TOOL_PROFILE,provider_latency_ms=120"),
    ).to_dict()


def _emit_honcho_stage() -> dict:
    return audit.AuditEvent(
        event_id="evt_honcho_stage_001",
        seq=3,
        ts="2026-06-06T12:02:00Z",
        operation=audit.AuditOperation.STAGE,
        actor=audit.Actor(kind=audit.ActorKind.AGENT, id="backend-eng", model="kimi-k2.6"),
        session=audit.SessionRef(session_id="sess_001", profile="default"),
        policy=audit.PolicyRef(policy_id="default-v1", rule_id="profile-fact"),
        claim_id="claim_new_profile_fact_001",
        route_results=[
            audit.RouteResult(target_source="honcho", action=audit.RouteAction.STAGE, reason="cloud write requires explicit user approval")
        ],
        payload=RedactedSnippet(kind="ref", value="staged_action_id=act_stage_001,pending_approval=true"),
    ).to_dict()


def _emit_holographic_write() -> dict:
    return audit.AuditEvent(
        event_id="evt_holographic_write_001",
        seq=4,
        ts="2026-06-06T12:03:00Z",
        operation=audit.AuditOperation.WRITE_COMMIT,
        actor=audit.Actor(kind=audit.ActorKind.SYSTEM, id="memory_governor"),
        session=audit.SessionRef(session_id="sess_001", profile="default"),
        policy=audit.PolicyRef(policy_id="default-v1", rule_id="task-state"),
        claim_id="claim_task_state_001",
        route_results=[
            audit.RouteResult(target_source="holographic", action=audit.RouteAction.ALLOW, reason="local low-risk task state")
        ],
        payload=RedactedSnippet(kind="ref", value="fact_id=holo_fact_42,trust_initial=0.5"),
    ).to_dict()


def _emit_generic_fallback() -> dict:
    return audit.AuditEvent(
        event_id="evt_generic_block_001",
        seq=5,
        ts="2026-06-06T12:04:00Z",
        operation=audit.AuditOperation.REJECT,
        actor=audit.Actor(kind=audit.ActorKind.SYSTEM, id="memory_governor"),
        session=audit.SessionRef(session_id="sess_001", profile="default"),
        policy=audit.PolicyRef(policy_id="default-v1", rule_id="external-knowledge"),
        claim_id="claim_external_001",
        route_results=[
            audit.RouteResult(target_source="generic", action=audit.RouteAction.BLOCK, reason="unknown provider; write blocked by default")
        ],
        payload=RedactedSnippet(kind="ref", value="provider_id=generic,write_gate=BLOCK"),
    ).to_dict()


def _emit_conflict_detect() -> dict:
    return audit.AuditEvent(
        event_id="evt_conflict_001",
        seq=6,
        ts="2026-06-06T12:05:00Z",
        operation=audit.AuditOperation.CONFLICT_DETECT,
        actor=audit.Actor(kind=audit.ActorKind.SYSTEM, id="memory_governor"),
        session=audit.SessionRef(session_id="sess_001", profile="default"),
        policy=None,
        claim_id=None,
        route_results=[],
        payload=RedactedSnippet(kind="ref", value="conflict_id=conf_001,conflict_type=CONTRADICTION,surfaced_to=operator"),
    ).to_dict()


def generate_fixtures(out_dir: pathlib.Path) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [
        _emit_builtin_recall(),
        _emit_honcho_read(),
        _emit_honcho_stage(),
        _emit_holographic_write(),
        _emit_generic_fallback(),
        _emit_conflict_detect(),
    ]
    path = out_dir / "golden_audit.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path
    return path


if __name__ == "__main__":
    out = pathlib.Path(__file__).with_name("fixtures")
    p = generate_fixtures(out)
    print(p)
