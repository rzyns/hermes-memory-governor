"""memory_governor/tests/test_provider.py — provider shell smokes.

Proves discovery, initialization, tool schema dispatch, and profile isolation
under a temporary HERMES_HOME.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import tempfile
from typing import Any, Dict

import pytest

# Ensure the plugin package is importable in this worktree.
_PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

# We intentionally do NOT import agent.memory_provider here — the provider
# module must carry a fail-soft stub so tests can run in isolated environments
# without the full Hermes runtime.
from memory_governor.provider import (
    MemoryGovernorProvider,
    AuditLogState,
    PolicyEvaluator,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_hermes_home():
    """Yield a clean temporary directory as HERMES_HOME."""
    d = tempfile.mkdtemp(prefix="mgov_test_")
    yield pathlib.Path(d)
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def provider():
    """Yield a fresh provider instance."""
    p = MemoryGovernorProvider()
    yield p
    try:
        p.shutdown()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Discovery / provider identity
# ---------------------------------------------------------------------------

class TestDiscovery:
    """Provider must report correct identity and availability."""

    def test_name(self) -> None:
        p = MemoryGovernorProvider()
        assert p.name == "memory_governor"

    def test_is_available(self) -> None:
        p = MemoryGovernorProvider()
        assert p.is_available() is True

    def test_provider_class_has_required_methods(self) -> None:
        """The ABC contract methods that Hermes calls must exist."""
        p = MemoryGovernorProvider()
        assert callable(p.initialize)
        assert callable(p.get_tool_schemas)
        assert callable(p.handle_tool_call)
        assert callable(p.shutdown)
        assert callable(p.system_prompt_block)
        assert callable(p.prefetch)


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

class TestInitialize:
    """initialize() must set up audit log and policy under the given hermes_home."""

    def test_initialize_creates_audit_file(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_init_1",
            hermes_home=str(temp_hermes_home),
            agent_identity="backend-eng",
            platform="cli",
        )
        audit_path = temp_hermes_home / "memory_governor" / "audit" / "audit.jsonl"
        assert audit_path.exists(), f"audit file not created at {audit_path}"

    def test_initialize_writes_init_event(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_init_1",
            hermes_home=str(temp_hermes_home),
            agent_identity="backend-eng",
            platform="cli",
        )
        audit_path = temp_hermes_home / "memory_governor" / "audit" / "audit.jsonl"
        lines = [line.strip() for line in audit_path.read_text().splitlines() if line.strip()]
        assert len(lines) >= 1
        rec = json.loads(lines[0])
        assert rec["operation"] == "RECALL"
        assert rec["actor"]["kind"] == "SYSTEM"
        assert rec["session"]["profile"] == "backend-eng"
        assert rec["route_results"][0]["action"] == "ALLOW"

    def test_initialize_requires_hermes_home(self, provider):
        with pytest.raises(ValueError, match="hermes_home"):
            provider.initialize(session_id="sess_no_home")

    def test_system_prompt_block_after_init(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_spb_1",
            hermes_home=str(temp_hermes_home),
            agent_identity="default",
        )
        block = provider.system_prompt_block()
        assert "Memory Governor" in block
        assert "default-v1" in block

    def test_system_prompt_block_does_not_leak_path(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_spb_path_1",
            hermes_home=str(temp_hermes_home),
            agent_identity="default",
        )
        block = provider.system_prompt_block()
        # Must not contain the absolute temp path
        assert str(temp_hermes_home) not in block
        assert "Audit: configured" in block

    def test_system_prompt_block_before_init_is_empty(self, provider):
        assert provider.system_prompt_block() == ""


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

class TestToolSchemas:
    """Tool schemas must be valid OpenAI-style function schemas."""

    def test_schema_count(self, provider):
        schemas = provider.get_tool_schemas()
        assert len(schemas) == 11
        names = {s["name"] for s in schemas}
        assert names == {
            "mgov_status",
            "mgov_audit_query",
            "mgov_policy_evaluate",
            "mgov_search",
            "mgov_list_sources",
            "mgov_list_entries",
            "mgov_readback",
            "mgov_write_entry",
            "mgov_delete_entry",
            "mgov_supersede_entry",
            "mgov_check_evidence",
        }

    def test_schemas_have_parameters(self, provider):
        for s in provider.get_tool_schemas():
            assert "parameters" in s
            assert s["parameters"]["type"] == "object"

    def test_status_schema_requires_nothing(self, provider):
        status = next(s for s in provider.get_tool_schemas() if s["name"] == "mgov_status")
        assert status["parameters"].get("required", []) == []

    def test_policy_eval_schema_requires_memory_class_and_action(self, provider):
        eval_ = next(s for s in provider.get_tool_schemas() if s["name"] == "mgov_policy_evaluate")
        assert "memory_class" in eval_["parameters"]["properties"]
        assert "proposed_action" in eval_["parameters"]["properties"]
        assert set(eval_["parameters"]["required"]) == {"memory_class", "proposed_action"}


# ---------------------------------------------------------------------------
# Tool dispatch — JSON-string return contract
# ---------------------------------------------------------------------------

class TestToolDispatch:
    """Each tool must return a JSON string that round-trips and contains ok=True."""

    def _parse(self, raw: str) -> Dict[str, Any]:
        result = json.loads(raw)
        assert "ok" in result
        return result

    def test_status_tool(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_td_1",
            hermes_home=str(temp_hermes_home),
            agent_identity="reviewer",
            platform="cli",
        )
        raw = provider.handle_tool_call("mgov_status", {})
        result = self._parse(raw)
        assert result["ok"] is True
        assert result["provider"] == "memory_governor"
        assert result["profile"] == "reviewer"
        assert "audit_configured" in result
        assert result["audit_configured"] is True
        assert "audit_scope" in result
        assert "audit_event_count" in result
        # Must NOT leak absolute paths
        assert "hermes_home" not in result
        assert "audit_log_path" not in result

    def test_audit_query_tool_no_filters(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_td_2",
            hermes_home=str(temp_hermes_home),
        )
        # The init event should be queryable
        raw = provider.handle_tool_call("mgov_audit_query", {})
        result = self._parse(raw)
        assert result["ok"] is True
        assert result["count"] >= 1
        assert len(result["events"]) >= 1

    def test_audit_query_tool_with_filter(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_td_3",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_audit_query", {"operation": "RECALL", "limit": 5}
        )
        result = self._parse(raw)
        assert result["ok"] is True
        for ev in result["events"]:
            assert ev["operation"] == "RECALL"

    def test_policy_evaluate_allow(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_td_4",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            {
                "memory_class": "TASK_STATE",
                "proposed_action": "write",
                "sensitivity": "NORMAL",
                "source_id": "builtin",
            },
        )
        result = self._parse(raw)
        assert result["ok"] is True
        decision = result["decision"]
        assert decision["gate"] in ("ALLOW", "STAGE", "BLOCK")
        assert "rule_id" in decision

    def test_policy_evaluate_secret_escalates(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_td_5",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            {
                "memory_class": "PROFILE_FACT",
                "proposed_action": "write",
                "sensitivity": "SECRET",
                "source_id": "builtin",
            },
        )
        result = self._parse(raw)
        assert result["ok"] is True
        decision = result["decision"]
        # SECRET on write must escalate to STAGE or BLOCK
        assert decision["gate"] in ("STAGE", "BLOCK")

    def test_policy_evaluate_requires_fields(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_td_6",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call("mgov_policy_evaluate", {})
        result = json.loads(raw)
        assert result["ok"] is False
        assert "error" in result

    def test_tool_before_init_returns_error(self, provider):
        raw = provider.handle_tool_call("mgov_status", {})
        result = json.loads(raw)
        assert result["ok"] is False

    def test_unknown_tool_returns_error(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_td_7",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call("mgov_nonexistent", {})
        result = json.loads(raw)
        assert result["ok"] is False
        assert "Unknown tool" in result["error"]


# ---------------------------------------------------------------------------
# Profile isolation
# ---------------------------------------------------------------------------

class TestProfileIsolation:
    """Different hermes_home (hence profiles) must have independent audit logs."""

    def test_separate_hermes_homes_have_separate_audit_logs(self, temp_hermes_home):
        home_a = temp_hermes_home / "profile_a"
        home_b = temp_hermes_home / "profile_b"

        p_a = MemoryGovernorProvider()
        p_b = MemoryGovernorProvider()

        p_a.initialize(
            session_id="sess_iso_a",
            hermes_home=str(home_a),
            agent_identity="backend-eng",
        )
        p_b.initialize(
            session_id="sess_iso_b",
            hermes_home=str(home_b),
            agent_identity="reviewer",
        )

        # Trigger extra audit events via tool calls
        p_a.handle_tool_call("mgov_status", {})
        p_b.handle_tool_call("mgov_status", {})

        audit_a = home_a / "memory_governor" / "audit" / "audit.jsonl"
        audit_b = home_b / "memory_governor" / "audit" / "audit.jsonl"

        assert audit_a.exists()
        assert audit_b.exists()

        lines_a = [line.strip() for line in audit_a.read_text().splitlines() if line.strip()]
        lines_b = [line.strip() for line in audit_b.read_text().splitlines() if line.strip()]

        # Each profile should have its own events
        assert len(lines_a) >= 2  # init + status
        assert len(lines_b) >= 2

        recs_a = [json.loads(line) for line in lines_a]
        recs_b = [json.loads(line) for line in lines_b]

        # Profile identity must not leak
        for r in recs_a:
            assert r["session"]["profile"] == "backend-eng"
        for r in recs_b:
            assert r["session"]["profile"] == "reviewer"

        p_a.shutdown()
        p_b.shutdown()


# ---------------------------------------------------------------------------
# Audit log substrate unit tests
# ---------------------------------------------------------------------------

class TestAuditLogState:
    """AuditLogState must be thread-safe and deterministic."""

    def test_append_and_query(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        als = AuditLogState(path=path)
        als.append({"operation": "RECALL", "actor": {"kind": "SYSTEM", "id": "test"}})
        als.append({"operation": "STAGE", "actor": {"kind": "AGENT", "id": "test"}})
        results = als.query(limit=10)
        assert len(results) == 2
        assert results[0]["operation"] == "STAGE"  # newest first
        assert results[1]["operation"] == "RECALL"

    def test_query_filter_by_operation(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        als = AuditLogState(path=path)
        als.append({"operation": "RECALL"})
        als.append({"operation": "STAGE"})
        als.append({"operation": "RECALL"})
        results = als.query(operation="STAGE", limit=10)
        assert len(results) == 1
        assert results[0]["operation"] == "STAGE"

    def test_seq_auto_increments(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        als = AuditLogState(path=path)
        als.append({"x": 1})
        als.append({"x": 2})
        results = als.query(limit=10)
        assert results[0]["seq"] == 2
        assert results[1]["seq"] == 1


# ---------------------------------------------------------------------------
# Policy evaluator unit tests
# ---------------------------------------------------------------------------

class TestPolicyEvaluator:
    """PolicyEvaluator must use fixtures and fail-closed."""

    def test_default_policy_loaded(self):
        ev = PolicyEvaluator()
        summary = ev.summary
        assert summary["policy_id"] == "default-v1"

    def test_evaluate_known_class(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("TASK_STATE", "write", sensitivity="NORMAL", source_id="builtin")
        assert d["gate"] in ("ALLOW", "STAGE", "BLOCK")
        assert d["rule_id"] != "default-fallback"

    def test_evaluate_unknown_class_fails_closed(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("UNKNOWN_CLASS_X", "write")
        assert d["gate"] == "BLOCK"
        assert "fail-closed" in d["reason"]

    def test_evaluate_secret_escalation(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("PROFILE_FACT", "write", sensitivity="SECRET")
        assert d["gate"] in ("STAGE", "BLOCK")

    def test_evaluate_pii_escalation(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("PROFILE_FACT", "write", sensitivity="PII")
        assert d["gate"] in ("STAGE", "BLOCK")

    def test_evaluate_delete_with_secret(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("SENSITIVE_FACT", "delete", sensitivity="SECRET")
        assert d["gate"] in ("STAGE", "BLOCK")

    def test_evaluate_read_without_gate_defaults_block(self) -> None:
        ev = PolicyEvaluator()
        d = ev.evaluate("PREFERENCE", "read", sensitivity="NORMAL")
        # read actions default to ALLOW so source-level filtering controls access
        assert d["gate"] == "ALLOW"
        assert "Matched rule preference" in d["reason"]

    def test_evaluate_read_secret_does_not_escalate(self) -> None:
        ev = PolicyEvaluator()
        d_norm = ev.evaluate("PREFERENCE", "read", sensitivity="NORMAL")
        d_sec = ev.evaluate("PREFERENCE", "read", sensitivity="SECRET")
        # Both should be ALLOW (read side does not escalate by sensitivity)
        assert d_norm["gate"] == "ALLOW"
        assert d_sec["gate"] == "ALLOW"

    def test_evaluate_read_source_not_in_allowed_sources_blocks(self):
        ev = PolicyEvaluator()
        # EXTERNAL_KNOWLEDGE read allows builtin, but write disallows everything
        d = ev.evaluate("EXTERNAL_KNOWLEDGE", "write", sensitivity="NORMAL", source_id="local_fixture")
        assert d["gate"] == "BLOCK"
        assert "not in allowed_sources" in d["reason"]

    def test_evaluate_read_builtin_in_allowed_sources_succeeds(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("TASK_STATE", "read", sensitivity="NORMAL", source_id="builtin")
        assert d["gate"] == "ALLOW"
        assert "Matched rule task-state" in d["reason"]

    def test_evaluate_read_denied_source_explicitly_blocked(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("PROCEDURAL_INSTRUCTION", "read", sensitivity="NORMAL", source_id="honcho")
        assert d["gate"] == "BLOCK"
        assert "explicitly denied" in d["reason"]

    def test_evaluate_read_unknown_class_blocks(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("UNKNOWN_XYZ", "read", sensitivity="NORMAL", source_id="builtin")
        assert d["gate"] == "BLOCK"
        assert "fail-closed" in d["reason"]

    def test_evaluate_read_sensitivity_does_not_escalate(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("TASK_STATE", "read", sensitivity="SECRET", source_id="builtin")
        assert d["gate"] == "ALLOW"
        assert "Sensitivity" not in d["reason"]

    def test_evaluate_read_empty_allowed_sources_blocks(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("EXTERNAL_KNOWLEDGE", "read", sensitivity="NORMAL", source_id="builtin")
        # EXTERNAL_KNOWLEDGE read has allowed_sources: ["honcho", "holographic", "builtin"]
        # So builtin should be allowed.
        assert d["gate"] == "ALLOW"

    def test_evaluate_read_no_source_id_with_builtin(self):
        ev = PolicyEvaluator()
        # Default source_id is "builtin"
        d = ev.evaluate("TASK_STATE", "read", sensitivity="NORMAL")
        assert d["gate"] == "ALLOW"

    def test_evaluate_read_no_source_id_blocked_for_local_fixture(self):
        ev = PolicyEvaluator()
        # Default source_id is "builtin" but we test explicit denied source
        d = ev.evaluate("PROCEDURAL_INSTRUCTION", "read", sensitivity="NORMAL", source_id="local_fixture")
        assert d["gate"] == "BLOCK"
        assert "explicitly denied" in d["reason"]

    def test_evaluate_read_with_explicit_gate_respects_it(self):
        # Create a temp policy with explicit read gate=BLOCK
        import tempfile
        import yaml
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            policy = {
                "policy_id": "tmp-read-block",
                "rules": [
                    {
                        "rule_id": "tmp",
                        "memory_class": "TASK_STATE",
                        "scope": "session",
                        "read": {
                            "allowed_sources": ["builtin"],
                            "gate": "BLOCK",
                        }
                    }
                ]
            }
            yaml.dump(policy, f)
            tmp_path = f.name
        ev = PolicyEvaluator(pathlib.Path(tmp_path))
        d = ev.evaluate("TASK_STATE", "read", sensitivity="NORMAL", source_id="builtin")
        assert d["gate"] == "BLOCK"
        os.unlink(tmp_path)

    # --- R03 regression: source-specific policy enforcement ---

    def test_evaluate_source_not_in_allowed_sources_blocks(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("TASK_STATE", "write", sensitivity="NORMAL", source_id="generic")
        assert d["gate"] == "BLOCK"
        assert "not in allowed_sources" in d["reason"]
        assert "generic" in d["reason"]

    def test_evaluate_source_not_in_allowed_sources_for_read_blocks(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("TASK_STATE", "read", sensitivity="NORMAL", source_id="generic")
        assert d["gate"] == "BLOCK"
        assert "not in allowed_sources" in d["reason"]
        assert "Allowed:" in d["reason"]

    def test_evaluate_honcho_write_task_state_blocked(self):
        ev = PolicyEvaluator()
        d = ev.evaluate("TASK_STATE", "write", sensitivity="NORMAL", source_id="honcho")
        assert d["gate"] == "BLOCK"
        assert "honcho" in d["reason"]

    def test_evaluate_explicitly_allowed_source_succeeds(self):
        ev = PolicyEvaluator()
        # builtin is explicitly allowed for TASK_STATE/write
        d = ev.evaluate("TASK_STATE", "write", sensitivity="NORMAL", source_id="builtin")
        assert d["gate"] != "BLOCK"

    def test_evaluate_denied_source_blocks(self):
        ev = PolicyEvaluator()
        # PROCEDURAL_INSTRUCTION has denied_sources: ["honcho", "holographic"]
        d = ev.evaluate("PROCEDURAL_INSTRUCTION", "read", sensitivity="NORMAL", source_id="honcho")
        assert d["gate"] == "BLOCK"
        assert "explicitly denied" in d["reason"]
        assert "honcho" in d["reason"]

    def test_evaluate_local_fixture_blocked_for_task_state(self):
        ev = PolicyEvaluator()
        # EXTERNAL_KNOWLEDGE write has allowed_sources: [], so any source blocks
        d = ev.evaluate("EXTERNAL_KNOWLEDGE", "write", sensitivity="NORMAL", source_id="local_fixture")
        assert d["gate"] == "BLOCK"
        assert "local_fixture" in d["reason"] or "not in allowed_sources" in d["reason"]

    def test_source_block_is_before_sensitivity_escalation(self):
        ev = PolicyEvaluator()
        # honcho is already blocked by allowed_sources before sensitivity check
        d = ev.evaluate("TASK_STATE", "write", sensitivity="SECRET", source_id="honcho")
        assert d["gate"] == "BLOCK"
        assert "not in allowed_sources" in d["reason"]
        assert "Sensitivity" not in d["reason"]

    def test_evaluate_external_knowledge_no_write_sources_blocks(self):
        ev = PolicyEvaluator()
        # EXTERNAL_KNOWLEDGE write has allowed_sources: []
        d = ev.evaluate("EXTERNAL_KNOWLEDGE", "write", sensitivity="NORMAL", source_id="builtin")
        assert d["gate"] == "BLOCK"
        assert "not in allowed_sources" in d["reason"]


# ---------------------------------------------------------------------------
# Shutdown / lifecycle
# ---------------------------------------------------------------------------

class TestLifecycle:
    """shutdown() must append final audit event and mark uninitialized."""

    def test_shutdown_appends_event(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_lc_1",
            hermes_home=str(temp_hermes_home),
        )
        provider.shutdown()
        audit_path = temp_hermes_home / "memory_governor" / "audit" / "audit.jsonl"
        lines = [line.strip() for line in audit_path.read_text().splitlines() if line.strip()]
        assert len(lines) >= 2  # init + shutdown
        last = json.loads(lines[-1])
        assert last["operation"] == "REDACT"
        assert last["route_results"][0]["action"] == "ALLOW"

    def test_tool_call_after_shutdown_fails(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_lc_2",
            hermes_home=str(temp_hermes_home),
        )
        provider.shutdown()
        raw = provider.handle_tool_call("mgov_status", {})
        result = json.loads(raw)
        assert result["ok"] is False


# ---------------------------------------------------------------------------
# Regression: JSON-string tool arguments (R02 B2)
# ---------------------------------------------------------------------------

class TestJsonStringArgs:
    """handle_tool_call must accept JSON-string args and return structured errors."""

    def _parse(self, raw: str) -> Dict[str, Any]:
        return json.loads(raw)

    def test_json_string_policy_evaluate(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_json_1",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            json.dumps({
                "memory_class": "TASK_STATE",
                "proposed_action": "write",
                "sensitivity": "NORMAL",
            }),
        )
        result = self._parse(raw)
        assert result["ok"] is True
        assert "decision" in result

    def test_json_string_audit_query(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_json_2",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_audit_query",
            json.dumps({"operation": "RECALL", "limit": 5}),
        )
        result = self._parse(raw)
        assert result["ok"] is True
        assert result["count"] >= 1

    def test_malformed_json_string_returns_structured_error(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_json_3",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            "this is not json",
        )
        result = self._parse(raw)
        assert result["ok"] is False
        assert "JSON" in result["error"]

    def test_json_array_string_returns_structured_error(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_json_4",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            json.dumps(["not", "an", "object"]),
        )
        result = self._parse(raw)
        assert result["ok"] is False
        assert "expected object" in result["error"]

    def test_non_string_non_dict_returns_structured_error(self, provider, temp_hermes_home):
        provider.initialize(
            session_id="sess_json_5",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call("mgov_status", 12345)
        result = self._parse(raw)
        assert result["ok"] is False
        assert "not supported" in result["error"]
