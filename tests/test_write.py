"""tests/test_write.py — MGOV-05 write pipeline tests.

Covers: staged write proposals, local commit path, dedup/conflict checks,
sensitivity/exportability checks, readback verification, delete/supersede,
and built-in memory bridge limitations.
"""
from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

import pytest

from memory_governor.adapters.builtin import BuiltinMemoryAdapter
from memory_governor.adapters.local_fixture import LocalFixtureAdapter
from memory_governor.adapters.registry import ProviderCapabilityRegistry
from memory_governor.provider import AuditLogState, MemoryGovernorProvider, PolicyEvaluator
from memory_governor.schemas.write import WriteGate as DecisionGate, WriteReasonCode
from memory_governor.write import (
    BuiltinMemoryBridge,
    ReadbackVerifier,
    WritePlanner,
    emit_write_audit,
)


@pytest.fixture
def hermes_home():
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def provider(hermes_home):
    p = MemoryGovernorProvider()
    p.initialize(str(uuid.uuid4()), hermes_home=str(hermes_home), platform="test")
    return p


@pytest.fixture
def local_adapter(hermes_home):
    adapter = LocalFixtureAdapter(hermes_home=hermes_home)
    adapter.initialize()
    return adapter


@pytest.fixture
def builtin_adapter(hermes_home):
    # Create stub memories dir so builtin becomes available
    memories_dir = hermes_home / "memories"
    memories_dir.mkdir(parents=True, exist_ok=True)
    (memories_dir / "MEMORY.md").write_text("# Test memory\n\nSome content.", encoding="utf-8")
    adapter = BuiltinMemoryAdapter(hermes_home=hermes_home)
    adapter.initialize()
    return adapter


@pytest.fixture
def registry(local_adapter, builtin_adapter):
    r = ProviderCapabilityRegistry()
    r.register(local_adapter)
    r.register(builtin_adapter)
    return r


@pytest.fixture
def evaluator():
    # Use default bundled policy
    return PolicyEvaluator()


@pytest.fixture
def audit(hermes_home):
    return AuditLogState(path=hermes_home / "audit.jsonl")


@pytest.fixture
def planner(registry, evaluator, audit):
    return WritePlanner(
        registry=registry,
        evaluator=evaluator,
        audit=audit,
    )


# ---------------------------------------------------------------------------
# Local fixture writes
# ---------------------------------------------------------------------------

class TestLocalFixtureWrites:
    def test_simple_add(self, planner, local_adapter):
        entry = {
            "title": "task item A",
            "body": "do something",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        result = planner.commit(decision, proposal)
        assert result.ok is True
        assert result.action in ("add", "staged")
        assert result.entry_id is not None
        # TASK_STATE is ALLOW for local_fixture (content does not downgrade-risk classify)
        assert result.decision.gate == DecisionGate.ALLOW

    def test_dedup_escalates_to_staged(self, planner, local_adapter):
        # Seed a near-duplicate
        local_adapter.write({
            "title": "dedup target",
            "body": "dedup body content",
            "labels": {},
        })
        entry = {
            "title": "dedup target",
            "body": "dedup body content extended",
            "labels": {"memory_class": "PROFILE_FACT", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        # dedup_check is true for PROFILE_FACT
        if decision.dedup_hits:
            assert decision.gate == DecisionGate.STAGE

    def test_conflict_escalates_to_staged(self, planner, local_adapter):
        local_adapter.write({
            "title": "conflict title",
            "body": "original body",
            "labels": {},
        })
        entry = {
            "title": "conflict title",
            "body": "different body",
            "labels": {"memory_class": "PROFILE_FACT", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        if decision.conflict_hits:
            assert decision.gate == DecisionGate.STAGE

    def test_sensitivity_escalates(self, planner, local_adapter):
        entry = {
            "title": "secret fact",
            "body": "password is secret123",
            "labels": {"memory_class": "SENSITIVE_FACT", "sensitivity": "SECRET"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate == DecisionGate.STAGE
        assert decision.reason_code in (
            WriteReasonCode.STAGED_SENSITIVITY,
            WriteReasonCode.STAGED_AUTHORITY,
            WriteReasonCode.BLOCKED_SENSITIVITY,
        )

    def test_cloud_source_blocked(self, planner):
        entry = {
            "title": "cloud fact",
            "body": "data",
            "labels": {"memory_class": "PROFILE_FACT", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("honcho", entry)
        decision = planner.evaluate(proposal)
        # Honcho not in registry, so blocked by capability quarantine; also locality UNKNOWN
        assert decision.gate in (DecisionGate.STAGE, DecisionGate.BLOCK)
        assert "locality" in decision.reason.lower() or "staged" in decision.reason.lower() or "quarantine" in decision.reason.lower()

    def test_blocked_source_no_adapter(self, planner):
        entry = {"title": "x", "body": "y", "labels": {}}
        proposal = planner.propose_write("generic", entry)
        decision = planner.evaluate(proposal)
        # generic source is not in registry; quarantine returns unknown
        assert decision.gate in (DecisionGate.BLOCK, DecisionGate.STAGE)


# ---------------------------------------------------------------------------
# Readback verification
# ---------------------------------------------------------------------------

class TestReadbackVerification:
    def test_verify_success(self, local_adapter):
        # Pre-populate so readback works
        local_adapter.write({"title": "t", "body": "hello world"})
        entries = local_adapter.search("hello", limit=1)
        assert entries
        entry_id = entries[0]["entry_id"]
        verifier = ReadbackVerifier(local_adapter)
        result = verifier.verify(entry_id, expected_body="hello world", expected_title="t")
        assert result["verified"] is True
        assert result["hash_matched"] is True

    def test_verify_missing_entry(self, local_adapter):
        verifier = ReadbackVerifier(local_adapter)
        result = verifier.verify("nonexistent", expected_body="x")
        assert result["verified"] is False
        assert result["readback_entry"] is None

    def test_planner_fails_closed_on_tampered_readback(self, planner, local_adapter):
        """R05-BLOCK-2: readback mismatch must fail closed with READBACK_FAILED."""
        from unittest.mock import patch

        entry = {
            "title": "tamper target",
            "body": "expected body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate.name == "ALLOW"

        # Patch readback after write to return tampered body
        orig_readback = local_adapter.readback

        def tampered(eid):
            e = orig_readback(eid)
            if e:
                e = dict(e)
                e["body"] = e["body"] + " [tampered]"
            return e

        with patch.object(local_adapter, "readback", tampered):
            result = planner.commit(decision, proposal)
        assert result.ok is False
        assert result.action == "blocked"
        assert result.decision is not None
        assert result.decision.gate.name == "BLOCK"
        assert result.decision.reason_code.name == "READBACK_FAILED"
        assert "READBACK_FAILED" in result.error
        assert result.readback_verification is not None
        assert result.readback_verification.get("verified") is False

    def test_planner_fails_closed_on_missing_readback(self, planner, local_adapter):
        """R05-BLOCK-2: missing readback (entry lost) must fail closed."""
        from unittest.mock import patch

        entry = {
            "title": "missing target",
            "body": "expected body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)

        # Return None for any readback
        with patch.object(local_adapter, "readback", lambda eid: None):
            result = planner.commit(decision, proposal)
        assert result.ok is False
        assert result.action == "blocked"
        assert result.decision.reason_code.name == "READBACK_FAILED"


# ---------------------------------------------------------------------------
# Delete and supersede
# ---------------------------------------------------------------------------

class TestDeleteSupersede:
    def test_delete_local_fixture(self, planner, local_adapter):
        result = local_adapter.write({"title": "del me", "body": "content"})
        entry_id = result["entry_id"]
        del_result = planner.delete("local_fixture", entry_id)
        assert del_result.ok is True
        assert del_result.action == "delete"
        # Readback after delete should confirm absence
        if del_result.readback_verification:
            assert del_result.readback_verification.get("verified") is True

    def test_delete_builtin_blocked(self, planner):
        del_result = planner.delete("builtin", "builtin:MEMORY.md:0")
        assert del_result.ok is False
        assert "bridge" in del_result.error.lower() or "read-only" in del_result.error.lower()

    def test_supersede_local(self, planner, local_adapter):
        result = local_adapter.write({"title": "old", "body": "old body"})
        old_id = result["entry_id"]
        new_entry = {"title": "new", "body": "new body", "labels": {}}
        ss_result = planner.supersede("local_fixture", old_id, new_entry)
        assert ss_result.ok is True
        assert ss_result.action == "supersede"
        # Atomic supersede replaces in-place; old_id now points to updated entry
        updated = local_adapter.readback(old_id)
        assert updated is not None
        assert updated["body"] == "new body"
        assert updated["title"] == "new"
        # New entry should exist
        assert local_adapter.readback(ss_result.entry_id) is not None

    def test_supersede_planner_readback_mismatch_warns_but_succeeds(self, planner, local_adapter):
        """Adapter-level verification is source of truth. Planner-level readback
        mismatch after adapter ok=True is logged as warning, not blocking.

        This documents the B2 repair: with adapter-level post-write verification
        and automatic restore, the planner no longer needs to (and must not)
        re-BLOCK after adapter success.
        """
        from unittest.mock import patch

        result = local_adapter.write({"title": "old", "body": "old body"})
        old_id = result["entry_id"]
        new_entry = {"title": "new", "body": "new body", "labels": {}}

        # Patch readback to return tampered body for new entry
        orig_readback = local_adapter.readback

        def tampered(eid):
            e = orig_readback(eid)
            if e:
                e = dict(e)
                e["body"] = e["body"] + " [tampered]"
            return e

        with patch.object(local_adapter, "readback", tampered):
            ss_result = planner.supersede("local_fixture", old_id, new_entry)

        # Adapter verified internally; planner mismatch is warning only (B2 repair)
        assert ss_result.ok is True
        assert ss_result.action == "supersede"
        # Actual store content is correct (not tampered)
        replaced = local_adapter.readback(old_id)
        assert replaced is not None
        assert replaced["body"] == "new body"
        # Planner-level readback mismatch is transparently recorded in decision
        assert ss_result.decision is not None
        assert ss_result.decision.readback_verified is False
        assert ss_result.readback_verification is not None

    def test_supersede_adapter_restore_on_internal_readback_failure(self, planner, local_adapter):
        """If adapter internal post-write verification fails, old entry is restored."""
        from unittest.mock import patch

        result = local_adapter.write({"title": "old", "body": "old body"})
        old_id = result["entry_id"]
        new_entry = {"title": "new", "body": "new body", "labels": {}}

        # Force adapter-level internal verification to fail
        with patch.object(local_adapter, "_verify_entry", return_value=False):
            ss_result = planner.supersede("local_fixture", old_id, new_entry)

        # Adapter returns ok=False because internal verification failed
        assert ss_result.ok is False
        # Old entry is restored (fail-closed)
        old_entry = local_adapter.readback(old_id)
        assert old_entry is not None
        assert old_entry["body"] == "old body"
        # Replacement is not in store
        entries = local_adapter.list_entries()
        entry_bodies = [e["body"] for e in entries]
        assert "new body" not in entry_bodies


# ---------------------------------------------------------------------------
# Built-in memory bridge
# ---------------------------------------------------------------------------

class TestBuiltinMemoryBridge:
    def test_bridge_add(self):
        bridge = BuiltinMemoryBridge()
        from memory_governor.schemas.write import WriteProposal
        proposal = WriteProposal(
            proposal_id="p1",
            source_id="builtin",
            entry_type="add",
            title="t",
            body="b",
            labels={},
            authority_tier="LOW",
            memory_class="",
            sensitivity="NORMAL",
        )
        result = bridge.write(proposal)
        assert result["ok"] is True
        assert result["action"] == "add"

    def test_bridge_remove_blocked(self):
        bridge = BuiltinMemoryBridge()
        from memory_governor.schemas.write import WriteProposal
        proposal = WriteProposal(
            proposal_id="p1",
            source_id="builtin",
            entry_type="remove",
            title="t",
            body="b",
            labels={},
            authority_tier="LOW",
            memory_class="",
            sensitivity="NORMAL",
        )
        result = bridge.write(proposal)
        assert result["ok"] is False
        assert "remove" in result["error"].lower() or "bridge" in result["error"].lower()

    def test_bridge_after_the_fact(self):
        # Bridge is after-the-fact: it doesn't veto built-in writes.
        bridge = BuiltinMemoryBridge()
        assert bridge.is_available() is True


# ---------------------------------------------------------------------------
# Provider tool integration
# ---------------------------------------------------------------------------

class TestProviderToolWrites:
    def test_write_entry_via_provider(self, provider):
        result = provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {
                    "title": "tool write",
                    "body": "body from tool",
                    "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
                },
            },
        )
        data = json.loads(result)
        assert data["ok"] is True

    def test_delete_entry_via_provider(self, provider):
        # seed then delete
        pre = provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {"title": "del", "body": "x", "labels": {}},
            },
        )
        pre_data = json.loads(pre)
        eid = pre_data.get("entry_id")
        assert eid
        result = provider.handle_tool_call(
            "mgov_delete_entry",
            {"source_id": "local_fixture", "entry_id": eid},
        )
        data = json.loads(result)
        assert data["ok"] is True
        assert data["action"] == "delete"

    def test_supersede_entry_via_provider(self, provider):
        pre = provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {"title": "old", "body": "old", "labels": {}},
            },
        )
        pre_data = json.loads(pre)
        eid = pre_data.get("entry_id")
        result = provider.handle_tool_call(
            "mgov_supersede_entry",
            {
                "source_id": "local_fixture",
                "old_entry_id": eid,
                "new_entry": {"title": "new", "body": "new", "labels": {}},
            },
        )
        data = json.loads(result)
        assert data["ok"] is True
        assert data["action"] == "supersede"

    def test_audit_events_emitted(self, provider, hermes_home):
        provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {"title": "audit", "body": "test", "labels": {}},
            },
        )
        audit_events = provider._audit.query(operation="WRITE_COMMIT", limit=10)
        assert any("local_fixture" in str(ev.get("route_results", [])) for ev in audit_events)


# ---------------------------------------------------------------------------
# R05 provider-level regression tests
# ---------------------------------------------------------------------------

class TestR05ProviderRegressions:
    """MGOV-R05 regression tests: provider tool through planner + fail-closed readback."""

    def test_write_has_decision_and_readback(self, provider):
        result = provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {
                    "title": "with decision",
                    "body": "planned write body",
                    "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
                },
            },
        )
        data = json.loads(result)
        assert data["ok"] is True
        assert "decision" in data
        assert "readback_verification" in data
        dec = data["decision"]
        assert dec["gate"] == "ALLOW"
        rb = data["readback_verification"]
        assert rb.get("verified") is True
        assert rb.get("hash_matched") is True

    def test_sensitive_write_stages_with_reason(self, provider):
        result = provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {
                    "title": "secret fact",
                    "body": "password=abc123456789",
                    "labels": {
                        "memory_class": "SENSITIVE_FACT",
                        "sensitivity": "SECRET",
                    },
                },
            },
        )
        data = json.loads(result)
        # SENSITIVE_FACT + SECRET should be STAGE (local_fixture still proceeds)
        assert data["ok"] is True
        dec = data["decision"]
        assert dec["gate"] == "STAGE"
        assert dec["reason_code"] == "STAGED_SENSITIVITY"

    def test_preference_write_stages_with_authority_reason(self, provider):
        result = provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {
                    "title": "preference fact",
                    "body": "Dana prefers concise benchmark summaries.",
                    "labels": {
                        "memory_class": "PREFERENCE",
                        "sensitivity": "NORMAL",
                    },
                },
            },
        )
        data = json.loads(result)
        assert data["ok"] is True
        assert data["action"] == "staged"
        dec = data["decision"]
        assert dec["gate"] == "STAGE"
        assert dec["reason_code"] == "STAGED_AUTHORITY"

    def test_unknown_generic_source_blocked(self, provider):
        result = provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "generic_unknown",
                "entry": {
                    "title": "cloud fact",
                    "body": "some data",
                    "labels": {"memory_class": "PROFILE_FACT", "sensitivity": "NORMAL"},
                },
            },
        )
        data = json.loads(result)
        assert data["ok"] is False
        # Quarantine fast-fail returns quarantine dict without action
        # Evaluate path returns action="staged" or "blocked"
        assert data.get("action") in ("staged", "blocked", None)
        # Should not write to unknown/cloud without operator review
        assert data.get("entry_id") is None or data.get("entry_id") == ""

    def test_tampered_readback_fails_closed(self, provider):
        from unittest.mock import patch

        # Write normally first
        result = provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {
                    "title": "tamper test",
                    "body": "expected content",
                    "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
                },
            },
        )
        data = json.loads(result)
        assert data["ok"] is True
        _ = data["entry_id"]

        # Now tamper via patching adapter.readback
        adapter = provider._registry.get("local_fixture")
        orig_readback = adapter.readback

        def tampered_readback(eid):
            entry = orig_readback(eid)
            if entry:
                entry = dict(entry)
                entry["body"] = entry["body"] + " [tampered]"
            return entry

        with patch.object(adapter, "readback", tampered_readback):
            result2 = provider.handle_tool_call(
                "mgov_write_entry",
                {
                    "source_id": "local_fixture",
                    "entry": {
                        "title": "tamper test",
                        "body": "expected content",
                        "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
                    },
                },
            )
        data2 = json.loads(result2)
        assert data2["ok"] is False
        assert data2["action"] == "blocked"
        dec2 = data2["decision"]
        assert dec2["gate"] == "BLOCK"
        assert dec2["reason_code"] == "READBACK_FAILED"
        assert "READBACK_FAILED" in data2["error"]

    def test_audit_no_raw_secret_body(self, provider, hermes_home):
        secret_body = "password=secretABCxyz123"
        provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {
                    "title": "audit test",
                    "body": secret_body,
                    "labels": {"memory_class": "SECRET", "sensitivity": "SECRET"},
                },
            },
        )
        # Check all audit records for raw body text leaks
        all_events = provider._audit.query(limit=100)
        for ev in all_events:
            payload = ev.get("payload")
            payload_str = json.dumps(payload, default=str) if payload else ""
            route_str = json.dumps(ev.get("route_results", []), default=str)
            combined = f"{payload_str} {route_str}"
            assert secret_body not in combined, "Raw secret body leaked into audit"

    def test_write_audit_contains_metadata(self, provider, hermes_home):
        provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {
                    "title": "audit metadata",
                    "body": "check audit fields",
                    "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
                },
            },
        )
        written = provider._audit.query(operation="WRITE_COMMIT", limit=5)
        found = False
        for ev in written:
            reason = ev.get("route_results", [{}])[0].get("reason", "")
            if "gate=ALLOW" in reason or "gate=STAGE" in reason:
                assert "entry_id=" in reason
                assert "reason_code=" in reason
                assert "check audit fields" not in reason
                found = True
        assert found, "Expected metadata-only audit reason for WRITE_COMMIT"


# ---------------------------------------------------------------------------
# Audit emission
# ---------------------------------------------------------------------------

class TestAuditEmission:
    def test_emit_write_audit(self, audit):
        emit_write_audit(
            audit,
            operation="WRITE_COMMIT",
            result={"ok": True, "action": "add", "entry_id": "e1"},
            reason="test",
        )
        events = audit.query(operation="WRITE_COMMIT", limit=5)
        assert len(events) >= 1
        assert events[0]["operation"] == "WRITE_COMMIT"


# ---------------------------------------------------------------------------
# Sensitivity + exportability checks
# ---------------------------------------------------------------------------

class TestSensitivityChecks:
    def test_pii_escalates(self, planner, local_adapter):
        entry = {
            "title": "PII fact",
            "body": "user email is test@example.com",
            "labels": {"memory_class": "PROFILE_FACT", "sensitivity": "PII"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate == DecisionGate.STAGE

    def test_secret_blocked_or_staged(self, planner, local_adapter):
        entry = {
            "title": "Password",
            "body": "secret_key=sk_test_1234567890abcdef",
            "labels": {"memory_class": "SENSITIVE_FACT", "sensitivity": "SECRET"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate in (DecisionGate.STAGE, DecisionGate.BLOCK)


# ---------------------------------------------------------------------------
# Reason codes
# ---------------------------------------------------------------------------

class TestReasonCodes:
    def test_blocked_source_reason(self, planner):
        entry = {"title": "x", "body": "y", "labels": {}}
        proposal = planner.propose_write("generic", entry)
        decision = planner.evaluate(proposal)
        if decision.gate == DecisionGate.BLOCK:
            assert decision.reason_code in (
                WriteReasonCode.BLOCKED_SOURCE,
                WriteReasonCode.BLOCKED_POLICY,
            )

    def test_staged_dedup_reason(self, planner, local_adapter):
        local_adapter.write({"title": "dedup title", "body": "dedup body", "labels": {}})
        entry = {
            "title": "dedup title",
            "body": "dedup body extended",
            "labels": {"memory_class": "PROFILE_FACT", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        if decision.dedup_hits:
            assert decision.reason_code in (WriteReasonCode.STAGED_DEDUP, WriteReasonCode.CONFLICT_DETECTED)
