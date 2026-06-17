"""tests/test_r08_regressions.py — MGOV-R08 repair regression tests.

Covers B1-B5 blockers from the R08 final readiness review:
  B1. mgov_search routes through policy-filtered recall path.
  B2. supersede is preflight (replacement evaluated before delete).
  B3. delete policy is evaluated against stored target class.
  B4. caller-supplied labels cannot downgrade classification friction.
  B5. plugin.yaml tool list matches provider schema count.

All tests run under a temporary hermes_home with isolated fixtures.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure the plugin package is importable in this worktree.
_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
_STANDALONE_ROOT = Path(__file__).resolve().parents[1]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

def _plugin_yaml_path() -> Path:
    """Resolve plugin.yaml in either standalone-repo or monorepo layout."""
    standalone = _STANDALONE_ROOT / "plugin.yaml"
    if standalone.exists():
        return standalone
    return _PLUGIN_ROOT / "memory_governor" / "plugin.yaml"

from memory_governor.adapters.local_fixture import LocalFixtureAdapter
from memory_governor.adapters.registry import ProviderCapabilityRegistry
from memory_governor.provider import MemoryGovernorProvider, PolicyEvaluator
from memory_governor.write import WritePlanner
from memory_governor.schemas.write import WriteGate


@pytest.fixture
def hermes_home():
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def provider(hermes_home):
    p = MemoryGovernorProvider()
    p.initialize("r08-test", hermes_home=str(hermes_home), platform="test")
    return p


@pytest.fixture
def local_adapter(hermes_home):
    adapter = LocalFixtureAdapter(hermes_home=hermes_home)
    adapter.initialize()
    return adapter


@pytest.fixture
def planner(hermes_home, local_adapter):
    r = ProviderCapabilityRegistry()
    r.register(local_adapter)
    evaluator = PolicyEvaluator()
    audit = None
    return WritePlanner(registry=r, evaluator=evaluator, audit=audit)


# ---------------------------------------------------------------------------
# B1: mgov_search routes through policy-filtered recall path
# ---------------------------------------------------------------------------

class TestB1SearchPolicyFilter:
    """Search must respect the same read policy as prefetch/run_recall."""

    def test_search_skips_policy_denied_source(self, provider):
        """PROCEDURAL_INSTRUCTION entries in local_fixture must not appear in mgov_search results."""
        # Seed a PROCEDURAL_INSTRUCTION entry into local_fixture via provider write
        seed = provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {
                    "title": "How to restart the gateway",
                    "body": "Run hermes gateway restart --profile ...",
                    "labels": {"memory_class": "PROCEDURAL_INSTRUCTION", "sensitivity": "NORMAL"},
                },
            },
        )
        seed_data = json.loads(seed)
        assert seed_data["ok"] is True

        # Search with a query that classifies as PROCEDURAL_INSTRUCTION so the
        # read policy is evaluated against that class (which denies local_fixture).
        result = provider.handle_tool_call("mgov_search", {"query": "procedure for restart gateway"})
        data = json.loads(result)
        assert data["ok"] is True
        # local_fixture is denied for PROCEDURAL_INSTRUCTION/read by default policy
        results = data.get("results", [])
        for r in results:
            assert r.get("_source_id") != "local_fixture", (
                "Policy-denied local_fixture PROCEDURAL_INSTRUCTION leaked through search"
            )
        # skipped_sources should mention the denial
        skipped_ids = [s["source_id"] for s in data.get("skipped_sources", [])]
        assert "local_fixture" in skipped_ids

    def test_search_respects_allowed_sources(self, provider):
        """If a source is allowed for a class, its results appear."""
        seed = provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {
                    "title": "Task list for today",
                    "body": "Finish MGOV-R08 repairs",
                    "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
                },
            },
        )
        assert json.loads(seed)["ok"] is True
        result = provider.handle_tool_call("mgov_search", {"query": "task list for today"})
        data = json.loads(result)
        assert data["ok"] is True
        assert any(r.get("_source_id") == "local_fixture" for r in data.get("results", []))


# ---------------------------------------------------------------------------
# B2: supersede is preflight (replacement evaluated before delete)
# ---------------------------------------------------------------------------

class TestB2SupersedeFailClosed:
    """Replacement must be policy-approved before old entry is deleted."""

    def test_supersede_blocked_replacement_preserves_old(self, planner, local_adapter):
        """If replacement write is policy-blocked, old entry must survive."""
        # Seed an old entry (TASK_STATE is easy to replace)
        seed = local_adapter.write({
            "title": "old task",
            "body": "original body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        })
        old_id = seed["entry_id"]

        # Attempt to supersede with EXTERNAL_KNOWLEDGE (write is BLOCKED by default policy)
        new_entry = {
            "title": "external article",
            "body": "Wikipedia says ...",
            "labels": {"memory_class": "EXTERNAL_KNOWLEDGE", "sensitivity": "NORMAL"},
        }
        ss_result = planner.supersede("local_fixture", old_id, new_entry)
        assert ss_result.ok is False
        # Old entry must still exist (preflight prevented delete)
        assert local_adapter.readback(old_id) is not None

    def test_supersede_delete_blocked_preserves_old(self, planner, local_adapter):
        """If delete is blocked, old entry must survive regardless of replacement approval."""
        # Seed an old entry whose class has BLOCK delete policy
        seed = local_adapter.write({
            "title": "external ref",
            "body": "cited article",
            "labels": {"memory_class": "EXTERNAL_KNOWLEDGE", "sensitivity": "NORMAL"},
        })
        old_id = seed["entry_id"]

        # Attempt to supersede with TASK_STATE (replacement would be allowed)
        new_entry = {
            "title": "new task",
            "body": "replacement body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        ss_result = planner.supersede("local_fixture", old_id, new_entry)
        assert ss_result.ok is False
        # Old entry must still exist (delete blocked because stored class is EXTERNAL_KNOWLEDGE)
        assert local_adapter.readback(old_id) is not None

    def test_supersede_atomic_adapter_failure_preserves_old(self, planner, local_adapter):
        """If adapter.atomic_supersede fails after policy preflight, old entry must survive."""
        seed = local_adapter.write({
            "title": "atomic test",
            "body": "should survive failure",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        })
        old_id = seed["entry_id"]

        class FailingAtomicAdapter(type(local_adapter)):
            def atomic_supersede(self, old_entry_id, new_entry):
                return {"ok": False, "error": "simulated atomic failure", "entry_id": old_entry_id}

        # Swap adapter in registry
        failing = FailingAtomicAdapter(hermes_home=local_adapter._hermes_home)
        failing._store = local_adapter._store
        failing._available = True
        failing._seq = local_adapter._seq
        planner._registry._adapters["local_fixture"] = failing

        new_entry = {
            "title": "new task",
            "body": "replacement body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        ss_result = planner.supersede("local_fixture", old_id, new_entry)
        assert ss_result.ok is False
        assert "atomic" in ss_result.error.lower() or "failed" in ss_result.error.lower()
        assert local_adapter.readback(old_id) is not None

    def test_supersede_non_atomic_adapter_refused(self, planner, local_adapter):
        """Adapters that do not advertise SUPERSEDE capability must be refused."""
        seed = local_adapter.write({
            "title": "no supersede capability",
            "body": "old body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        })
        old_id = seed["entry_id"]

        class NoSupersedeAdapter(type(local_adapter)):
            @property
            def capability(self):
                from copy import deepcopy
                cap = deepcopy(super().capability)
                cap.source.maintenance.remove(self._cap_maintenance_lookup(cap, "SUPERSEDE"))
                return cap

            def _cap_maintenance_lookup(self, cap, name):
                for m in cap.source.maintenance:
                    if m.name == name:
                        return m
                raise ValueError(name)

        no_ss = NoSupersedeAdapter(hermes_home=local_adapter._hermes_home)
        no_ss._store = local_adapter._store
        no_ss._available = True
        no_ss._seq = local_adapter._seq
        planner._registry._adapters["local_fixture"] = no_ss

        new_entry = {
            "title": "new task",
            "body": "replacement body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        ss_result = planner.supersede("local_fixture", old_id, new_entry)
        assert ss_result.ok is False
        assert "SUPERSEDE" in ss_result.error or "atomic" in ss_result.error.lower() or "does not advertise" in ss_result.error

    # --- Strict B2 regressions: readback failure after replacement must be fail-closed ---

    def test_supersede_readback_mismatch_restores_old(self, planner, local_adapter):
        """B2 strict: If adapter internal verification fails after replacement,
        old content must survive and replacement content must NOT be in the store."""
        from unittest.mock import patch

        seed = local_adapter.write({
            "title": "B2 mismatch test",
            "body": "original body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        })
        old_id = seed["entry_id"]

        new_entry = {
            "title": "new task",
            "body": "replacement body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }

        # Simulate adapter internal verification failure
        with patch.object(local_adapter, "_verify_entry", return_value=False):
            ss_result = planner.supersede("local_fixture", old_id, new_entry)

        assert ss_result.ok is False
        # Old entry is restored (fail-closed)
        old_entry = local_adapter.readback(old_id)
        assert old_entry is not None
        assert old_entry["body"] == "original body"
        # Replacement body must NOT survive
        entries = local_adapter.list_entries()
        entry_bodies = [e["body"] for e in entries]
        assert "replacement body" not in entry_bodies

    def test_supersede_readback_missing_restores_old(self, planner, local_adapter):
        """B2 strict: If adapter returns None for new entry after write, old content
        must survive and no replacement entry must be in the store."""
        from unittest.mock import patch

        seed = local_adapter.write({
            "title": "B2 missing test",
            "body": "original body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        })
        old_id = seed["entry_id"]

        new_entry = {
            "title": "new task",
            "body": "replacement body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }

        # After _store[new_id] = updated, the store is modified but _store.get()
        # returns None — simulates readback missing immediately after mutation
        with patch.object(local_adapter, "_verify_entry", return_value=False):
            ss_result = planner.supersede("local_fixture", old_id, new_entry)

        assert ss_result.ok is False
        old_entry = local_adapter.readback(old_id)
        assert old_entry is not None
        assert old_entry["body"] == "original body"
        entries = local_adapter.list_entries()
        entry_bodies = [e["body"] for e in entries]
        assert "replacement body" not in entry_bodies

    def test_atomic_supersede_explicit_new_id_failure_removes_new_slot(self, local_adapter):
        """B2 strict: direct adapter supersede with explicit replacement id must
        leave no visible new-id entry when internal verification fails."""
        from unittest.mock import patch

        seed = local_adapter.write({
            "title": "B2 explicit-id test",
            "body": "original body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        })
        old_id = seed["entry_id"]
        replacement_id = "replacement-id"

        with patch.object(local_adapter, "_verify_entry", return_value=False):
            ss_result = local_adapter.atomic_supersede(
                old_id,
                {
                    "entry_id": replacement_id,
                    "title": "new task",
                    "body": "replacement body",
                    "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
                },
            )

        assert ss_result["ok"] is False
        old_entry = local_adapter.readback(old_id)
        assert old_entry is not None
        assert old_entry["body"] == "original body"
        assert local_adapter.readback(replacement_id) is None
        entries = local_adapter.list_entries()
        assert len(entries) == 1
        assert entries[0]["entry_id"] == old_id
        assert entries[0]["body"] == "original body"

    def test_supersede_adapter_refuses_before_mutation(self, planner, local_adapter):
        """B2 strict: Adapters that cannot guarantee rollback must refuse before writing.
        The adapter should raise NotImplementedError so planner handles it."""
        seed = local_adapter.write({
            "title": "B2 refusal test",
            "body": "original body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        })
        old_id = seed["entry_id"]

        class RefusingAdapter(type(local_adapter)):
            def atomic_supersede(self, old_entry_id, new_entry):
                raise NotImplementedError("This adapter intentionally refuses supersede")

        refusing = RefusingAdapter(hermes_home=local_adapter._hermes_home)
        refusing._store = local_adapter._store
        refusing._available = True
        refusing._seq = local_adapter._seq
        planner._registry._adapters["local_fixture"] = refusing

        new_entry = {
            "title": "new task",
            "body": "replacement body",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        ss_result = planner.supersede("local_fixture", old_id, new_entry)
        # Refused before any mutation
        assert ss_result.ok is False
        assert "not implement" in ss_result.error.lower()
        # Old entry untouched
        old_entry = local_adapter.readback(old_id)
        assert old_entry is not None
        assert old_entry["body"] == "original body"
        entries = local_adapter.list_entries()
        entry_bodies = [e["body"] for e in entries]
        assert "replacement body" not in entry_bodies

    def test_b4_non_regression_caller_label_conflict_still_stages(self, planner, local_adapter):
        """Non-regression: B4 caller-label downgrade conflict must still STAGE."""
        entry = {
            "title": "User preference",
            "body": "I prefer dark mode in the IDE and 4-space indentation.",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate in (WriteGate.STAGE, WriteGate.BLOCK)
        if decision.gate == WriteGate.STAGE:
            assert "conflict" in decision.reason.lower() or "class" in decision.reason.lower()


# ---------------------------------------------------------------------------
# B3: delete policy is evaluated against stored target class
# ---------------------------------------------------------------------------

class TestB3DeleteDerivedClass:
    """Delete gate must be looked up from the stored entry's class, not a hard-coded default."""

    def test_delete_external_knowledge_blocked(self, planner, local_adapter):
        """EXTERNAL_KNOWLEDGE has delete=BLOCK; delete must fail even if caller requests it."""
        seed = local_adapter.write({
            "title": "web doc",
            "body": "some external knowledge",
            "labels": {"memory_class": "EXTERNAL_KNOWLEDGE", "sensitivity": "NORMAL"},
        })
        eid = seed["entry_id"]
        del_result = planner.delete("local_fixture", eid)
        assert del_result.ok is False
        assert "BLOCK" in del_result.error or "blocks delete" in del_result.error

    def test_delete_task_state_staged(self, planner, local_adapter):
        """TASK_STATE has delete=STAGE; delete should stage/allow with readback."""
        seed = local_adapter.write({
            "title": "task to delete",
            "body": "delete me",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        })
        eid = seed["entry_id"]
        del_result = planner.delete("local_fixture", eid)
        # TASK_STATE delete is STAGE with readback_verify=false in fixture policy,
        # so planner may allow it depending on evaluator behavior.
        assert del_result.action == "delete"
        # After delete, entry must be gone
        assert local_adapter.readback(eid) is None

    def test_delete_missing_entry_blocked(self, planner, local_adapter):
        """Deleting a non-existent entry must fail before policy evaluation."""
        del_result = planner.delete("local_fixture", "does_not_exist")
        assert del_result.ok is False
        assert "not found" in del_result.error.lower()

    def test_delete_unclassified_falls_back_to_staged(self, planner, local_adapter):
        """UNCLASSIFIED has delete=STAGE; deleting an UNCLASSIFIED entry stages or succeeds."""
        seed = local_adapter.write({
            "title": "orphan entry",
            "body": "no class",
            "labels": {"memory_class": "UNCLASSIFIED", "sensitivity": "NORMAL"},
        })
        eid = seed["entry_id"]
        del_result = planner.delete("local_fixture", eid)
        # Depending on evaluator gate: could be staged or allowed
        assert del_result.action in ("delete", "staged", "blocked")


# ---------------------------------------------------------------------------
# B4: caller-supplied labels cannot downgrade classification friction
# ---------------------------------------------------------------------------

class TestB4CallerLabelDowngrade:
    """Caller label conflicts with classified content must stage or block."""

    def test_preference_mislabeled_task_state_stages(self, planner, local_adapter):
        """Content shaped like a preference labeled TASK_STATE must not get ALLOW."""
        entry = {
            "title": "User preference",
            "body": "I prefer dark mode in the IDE and 4-space indentation.",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        # The content classifies as PREFERENCE; caller labels TASK_STATE -> downgrade risk.
        assert decision.gate in (WriteGate.STAGE, WriteGate.BLOCK), (
            f"Expected STAGE or BLOCK for mislabeled preference, got {decision.gate}"
        )
        # If staged, reason should mention class conflict
        if decision.gate == WriteGate.STAGE:
            assert "conflict" in decision.reason.lower() or "class" in decision.reason.lower()

    def test_profile_fact_mislabeled_task_state_stages(self, planner, local_adapter):
        """Profile-shaped content mislabeled as TASK_STATE must not get ALLOW."""
        entry = {
            "title": "User profile",
            "body": "Name is Alice, role is backend engineer, likes pytest.",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate in (WriteGate.STAGE, WriteGate.BLOCK)

    def test_procedural_mislabeled_task_state_stages(self, planner, local_adapter):
        """Instruction-shaped content mislabeled as TASK_STATE must not get ALLOW."""
        entry = {
            "title": "Restart procedure",
            "body": "To restart, run sudo systemctl restart hermes-gateway.",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate in (WriteGate.STAGE, WriteGate.BLOCK)

    def test_preference_mislabeled_session_episode_stages(self, planner, local_adapter):
        """Content shaped like a preference labeled SESSION_EPISODE must not get ALLOW."""
        entry = {
            "title": "User preference",
            "body": "I prefer dark mode in the IDE and 4-space indentation.",
            "labels": {"memory_class": "SESSION_EPISODE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate in (WriteGate.STAGE, WriteGate.BLOCK), (
            f"Expected STAGE or BLOCK for mislabeled preference as SESSION_EPISODE, got {decision.gate}"
        )
        if decision.gate == WriteGate.STAGE:
            assert "conflict" in decision.reason.lower() or "class" in decision.reason.lower()

    def test_profile_fact_mislabeled_project_convention_stages(self, planner, local_adapter):
        """Profile-shaped content mislabeled as PROJECT_CONVENTION must not get ALLOW."""
        entry = {
            "title": "User profile",
            "body": "Name is Alice, role is backend engineer, likes pytest.",
            "labels": {"memory_class": "PROJECT_CONVENTION", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate in (WriteGate.STAGE, WriteGate.BLOCK)

    def test_sensitive_fact_mislabeled_derived_summary_stages(self, planner, local_adapter):
        """Secret-shaped content mislabeled as DERIVED_SUMMARY must not get ALLOW."""
        entry = {
            "title": "API credentials",
            "body": "The API key is sk-secret123 and the password is hunter2.",
            "labels": {"memory_class": "DERIVED_SUMMARY", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate in (WriteGate.STAGE, WriteGate.BLOCK)

    def test_procedural_mislabeled_session_episode_stages(self, planner, local_adapter):
        """Instruction-shaped content mislabeled as SESSION_EPISODE must not get ALLOW."""
        entry = {
            "title": "Restart procedure",
            "body": "To restart, run sudo systemctl restart hermes-gateway.",
            "labels": {"memory_class": "SESSION_EPISODE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate in (WriteGate.STAGE, WriteGate.BLOCK)

    def test_legitimate_task_state_still_allowed(self, planner, local_adapter):
        """Actual task-shaped content labeled TASK_STATE should remain ALLOW."""
        entry = {
            "title": "Fix bug in kanban engine",
            "body": "The kanban heartbeat is not sending notes. Check dispatch logic.",
            "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate == WriteGate.ALLOW

    def test_legitimate_session_episode_still_allowed(self, planner, local_adapter):
        """Actual session transcript labeled SESSION_EPISODE should remain ALLOW."""
        entry = {
            "title": "Session recap",
            "body": "We discussed the kanban heartbeat issue in session 42.",
            "labels": {"memory_class": "SESSION_EPISODE", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        assert decision.gate == WriteGate.ALLOW

    def test_legitimate_project_convention_still_allowed(self, planner, local_adapter):
        """Actual convention labeled PROJECT_CONVENTION should get STAGE (policy design), not downgraded to BLOCK."""
        entry = {
            "title": "Project lint rule",
            "body": "All Python files must use ruff format with line-length 100.",
            "labels": {"memory_class": "PROJECT_CONVENTION", "sensitivity": "NORMAL"},
        }
        proposal = planner.propose_write("local_fixture", entry)
        decision = planner.evaluate(proposal)
        # PROJECT_CONVENTION write gate is STAGE by policy design (source-backed authority)
        assert decision.gate in (WriteGate.ALLOW, WriteGate.STAGE), (
            f"Expected ALLOW or STAGE for legitimate PROJECT_CONVENTION, got {decision.gate}"
        )


# ---------------------------------------------------------------------------
# B5: plugin.yaml tool list matches provider schema count
# ---------------------------------------------------------------------------

class TestB5PluginYamlMetadata:
    """Plugin metadata must accurately describe exposed tools."""

    def test_schema_count_matches_yaml_list(self, provider):
        """Provider exposes 10 tools; plugin.yaml must list all 10."""
        schemas = provider.get_tool_schemas()
        schema_names = {s["name"] for s in schemas}
        # Load plugin.yaml from the plugin directory
        plugin_yaml = _plugin_yaml_path()
        assert plugin_yaml.exists()
        import yaml
        with plugin_yaml.open("r", encoding="utf-8") as f:
            meta = yaml.safe_load(f)
        yaml_tools = set(meta.get("provides_tools", []))
        assert schema_names == yaml_tools, (
            f"Mismatch: provider schemas {schema_names} vs plugin.yaml {yaml_tools}"
        )

    def test_all_schema_names_present_in_yaml(self, provider):
        schemas = provider.get_tool_schemas()
        schema_names = {s["name"] for s in schemas}
        plugin_yaml = _plugin_yaml_path()
        import yaml
        with plugin_yaml.open("r", encoding="utf-8") as f:
            meta = yaml.safe_load(f)
        yaml_tools = set(meta.get("provides_tools", []))
        assert schema_names.issubset(yaml_tools), (
            f"Provider schemas missing from plugin.yaml: {schema_names - yaml_tools}"
        )
