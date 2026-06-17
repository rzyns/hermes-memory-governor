"""memory_governor/tests/test_adapters.py — adapter layer tests (MGOV-03).

Covers:
- BuiltinMemoryAdapter: safe read of MEMORY.md/USER.md, blocked writes
- LocalFixtureAdapter: deterministic search/list/write/readback/persist
- ProviderCapabilityRegistry: quarantine, routing, source listing
- Provider integration: search, list_sources, readback, write_entry tools
- Source authority, sensitivity/exportability routing defaults
- Provider capability quarantine enforcement
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile
from typing import Any, Dict

import pytest

_PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from memory_governor.adapters import (
    BuiltinMemoryAdapter,
    LocalFixtureAdapter,
    ProviderCapabilityRegistry,
)
from memory_governor.provider import MemoryGovernorProvider


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_hermes_home():
    d = tempfile.mkdtemp(prefix="mgov_test_")
    yield pathlib.Path(d)
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def hermes_home_with_builtin(temp_hermes_home):
    """Create a fake profile dir with MEMORY.md and USER.md."""
    memories = temp_hermes_home / "memories"
    memories.mkdir(parents=True, exist_ok=True)
    (memories / "MEMORY.md").write_text(
        "🔴 PRINCIPLES\nAlways be kind.\n\n"
        "📌 PROJECTS\nProject Alpha: ML pipeline.\n\n"
        "## Notes\nSome extra notes here.\n",
        encoding="utf-8",
    )
    (memories / "USER.md").write_text(
        "**Name:** Test User\n\n"
        "Work: Developer\n\n"
        "Style Preferences: concise\n",
        encoding="utf-8",
    )
    return temp_hermes_home


# ---------------------------------------------------------------------------
# BuiltinMemoryAdapter
# ---------------------------------------------------------------------------

class TestBuiltinMemoryAdapter:
    """Built-in adapter reads profile-local memory safely; blocks writes."""

    def test_source_id_and_display_name(self):
        adapter = BuiltinMemoryAdapter()
        assert adapter.source_id == "builtin"
        assert "Hermes Built-in" in adapter.display_name

    def test_initialize_no_hermes_home(self):
        adapter = BuiltinMemoryAdapter()
        assert adapter.initialize() is False
        assert adapter.is_available() is False

    def test_initialize_missing_memories_dir(self, temp_hermes_home):
        adapter = BuiltinMemoryAdapter(hermes_home=temp_hermes_home)
        assert adapter.initialize() is False

    def test_initialize_reads_entries(self, hermes_home_with_builtin):
        adapter = BuiltinMemoryAdapter(hermes_home=hermes_home_with_builtin)
        assert adapter.initialize() is True
        assert adapter.is_available() is True
        entries = adapter.list_entries()
        assert len(entries) >= 3

    def test_list_entries_filter_by_type(self, hermes_home_with_builtin):
        adapter = BuiltinMemoryAdapter(hermes_home=hermes_home_with_builtin)
        adapter.initialize()
        mem = adapter.list_entries(entry_type="memory")
        user = adapter.list_entries(entry_type="user")
        assert all(e["source_file"] == "MEMORY.md" for e in mem)
        assert all(e["source_file"] == "USER.md" for e in user)

    def test_search_finds_keyword(self, hermes_home_with_builtin):
        adapter = BuiltinMemoryAdapter(hermes_home=hermes_home_with_builtin)
        adapter.initialize()
        results = adapter.search("kind")
        assert len(results) >= 1
        assert any("kind" in r["body"] for r in results)

    def test_search_respects_limit(self, hermes_home_with_builtin):
        adapter = BuiltinMemoryAdapter(hermes_home=hermes_home_with_builtin)
        adapter.initialize()
        results = adapter.search("the", limit=1)
        assert len(results) <= 1

    def test_readback_existing_entry(self, hermes_home_with_builtin):
        adapter = BuiltinMemoryAdapter(hermes_home=hermes_home_with_builtin)
        adapter.initialize()
        entry = adapter.list_entries(limit=1)[0]
        read = adapter.readback(entry["entry_id"])
        assert read is not None
        assert read["entry_id"] == entry["entry_id"]

    def test_readback_missing_entry(self, hermes_home_with_builtin):
        adapter = BuiltinMemoryAdapter(hermes_home=hermes_home_with_builtin)
        adapter.initialize()
        assert adapter.readback("builtin:MEMORY.md:99999") is None

    def test_write_is_blocked(self, hermes_home_with_builtin):
        adapter = BuiltinMemoryAdapter(hermes_home=hermes_home_with_builtin)
        adapter.initialize()
        result = adapter.write({"body": "test"})
        assert result["ok"] is False
        assert "read-only" in result["error"].lower()

    def test_capability_write_gate_is_block(self, hermes_home_with_builtin):
        adapter = BuiltinMemoryAdapter(hermes_home=hermes_home_with_builtin)
        adapter.initialize()
        cap = adapter.capability
        assert cap.source.write_gate.name == "BLOCK"

    def test_capability_locality_is_local_only(self, hermes_home_with_builtin):
        adapter = BuiltinMemoryAdapter(hermes_home=hermes_home_with_builtin)
        adapter.initialize()
        cap = adapter.capability
        assert cap.source.locality.name == "LOCAL_ONLY"

    def test_extract_title_from_heading(self):
        assert BuiltinMemoryAdapter._extract_title("# Hello\nworld") == "Hello"

    def test_extract_title_from_bold(self):
        # _extract_title extracts the first bold-like segment but stops at first '**'.
        assert BuiltinMemoryAdapter._extract_title("**Name:** Janusz") == "Name:"

    def test_extract_tags_from_emoji(self):
        tags = BuiltinMemoryAdapter._extract_tags("\n🔴 PRINCIPLES\nAlways be kind.\n")
        assert any("PRINCIPLES" in t for t in tags)


# ---------------------------------------------------------------------------
# LocalFixtureAdapter
# ---------------------------------------------------------------------------

class TestLocalFixtureAdapter:
    """Deterministic local adapter with write, readback, and optional persistence."""

    def test_source_id_and_display_name(self):
        adapter = LocalFixtureAdapter()
        assert adapter.source_id == "local_fixture"
        assert "Local Fixture" in adapter.display_name

    def test_initialize_without_hermes_home(self):
        adapter = LocalFixtureAdapter()
        assert adapter.initialize() is True
        assert adapter.is_available() is True

    def test_write_and_readback(self, temp_hermes_home):
        adapter = LocalFixtureAdapter(hermes_home=temp_hermes_home)
        adapter.initialize()
        result = adapter.write({"title": "Entry A", "body": "Hello world"})
        assert result["ok"] is True
        assert result["action"] == "add"
        entry_id = result["entry_id"]
        read = adapter.readback(entry_id)
        assert read is not None
        assert read["title"] == "Entry A"
        assert read["body"] == "Hello world"

    def test_write_replace_existing(self, temp_hermes_home):
        adapter = LocalFixtureAdapter(hermes_home=temp_hermes_home)
        adapter.initialize()
        r1 = adapter.write({"title": "T", "body": "B1"})
        eid = r1["entry_id"]
        r2 = adapter.write({"entry_id": eid, "title": "T", "body": "B2"})
        assert r2["action"] == "replace"
        assert adapter.readback(eid)["body"] == "B2"

    def test_delete(self, temp_hermes_home):
        adapter = LocalFixtureAdapter(hermes_home=temp_hermes_home)
        adapter.initialize()
        r = adapter.write({"body": "tmp"})
        eid = r["entry_id"]
        dr = adapter.delete(eid)
        assert dr["ok"] is True
        assert adapter.readback(eid) is None

    def test_search(self, temp_hermes_home):
        adapter = LocalFixtureAdapter(hermes_home=temp_hermes_home)
        adapter.initialize()
        adapter.write({"title": "Alpha", "body": "alpha content"})
        adapter.write({"title": "Beta", "body": "beta content"})
        results = adapter.search("alpha")
        assert len(results) == 1
        assert results[0]["title"] == "Alpha"

    def test_list_entries_filtered_by_type(self, temp_hermes_home):
        adapter = LocalFixtureAdapter(hermes_home=temp_hermes_home)
        adapter.initialize()
        adapter.write({"entry_type": "note", "body": "n1"})
        adapter.write({"entry_type": "task", "body": "t1"})
        notes = adapter.list_entries(entry_type="note")
        assert len(notes) == 1
        assert notes[0]["entry_type"] == "note"

    def test_persistence(self, temp_hermes_home):
        path = temp_hermes_home / "memory_governor" / "local_fixture" / "entries.jsonl"
        a1 = LocalFixtureAdapter(hermes_home=temp_hermes_home, config={"persist": True})
        a1.initialize()
        a1.write({"body": "persist me"})
        assert path.exists()
        # Re-load in a fresh adapter
        a2 = LocalFixtureAdapter(hermes_home=temp_hermes_home, config={"persist": True})
        a2.initialize()
        assert len(a2.list_entries()) >= 1

    def test_capability_write_gate_is_allow(self):
        adapter = LocalFixtureAdapter()
        assert adapter.capability.source.write_gate.name == "ALLOW"


# ---------------------------------------------------------------------------
# ProviderCapabilityRegistry
# ---------------------------------------------------------------------------

class TestProviderCapabilityRegistry:
    """Registry enforces quarantine and exposes source metadata."""

    def test_register_and_get(self):
        reg = ProviderCapabilityRegistry()
        adapter = LocalFixtureAdapter()
        adapter.initialize()
        reg.register(adapter)
        assert reg.get("local_fixture") is adapter

    def test_unregister(self):
        reg = ProviderCapabilityRegistry()
        adapter = LocalFixtureAdapter()
        adapter.initialize()
        reg.register(adapter)
        reg.unregister("local_fixture")
        assert reg.get("local_fixture") is None

    def test_list_adapters(self):
        reg = ProviderCapabilityRegistry()
        reg.register(BuiltinMemoryAdapter())
        reg.register(LocalFixtureAdapter())
        lst = reg.list_adapters()
        assert len(lst) == 2
        ids = {i["source_id"] for i in lst}
        assert ids == {"builtin", "local_fixture"}

    def test_can_write_builtin_is_false(self):
        reg = ProviderCapabilityRegistry()
        reg.register(BuiltinMemoryAdapter())
        assert reg.can_write("builtin") is False

    def test_can_write_local_fixture_is_true(self):
        reg = ProviderCapabilityRegistry()
        reg.register(LocalFixtureAdapter())
        assert reg.can_write("local_fixture") is True

    def test_quarantine_info_known(self):
        reg = ProviderCapabilityRegistry()
        reg.register(LocalFixtureAdapter())
        info = reg.quarantine_info("local_fixture")
        assert info["known"] is True
        assert info["write_allowed"] is True
        assert info["write_gate"] == "ALLOW"

    def test_quarantine_info_unknown(self):
        reg = ProviderCapabilityRegistry()
        info = reg.quarantine_info("honcho")
        assert info["known"] is False
        assert info["write_allowed"] is False
        assert info["write_gate"] == "BLOCK"

    def test_overwrite_warns(self, caplog):
        reg = ProviderCapabilityRegistry()
        reg.register(LocalFixtureAdapter())
        reg.register(LocalFixtureAdapter())
        assert "Overwriting" in caplog.text


# ---------------------------------------------------------------------------
# Provider integration — MGOV-03 tools
# ---------------------------------------------------------------------------

class TestProviderIntegration:
    """Provider-level tests for MGOV-03 search, list_sources, readback, write_entry."""

    @pytest.fixture
    def initialized_provider(self, temp_hermes_home):
        """Provide a fresh provider initialized with a temp hermes_home."""
        p = MemoryGovernorProvider()
        p.initialize(
            session_id="sess_integ_1",
            hermes_home=str(temp_hermes_home),
            agent_identity="backend-eng",
            platform="cli",
        )
        yield p
        p.shutdown()

    def _parse(self, raw: str) -> Dict[str, Any]:
        return json.loads(raw)

    # ---------------------------------------------------------------
    # Tool schemas
    # ---------------------------------------------------------------

    def test_status_includes_sources(self, initialized_provider):
        raw = initialized_provider.handle_tool_call("mgov_status", {})
        result = self._parse(raw)
        assert result["ok"] is True
        assert "sources" in result
        srcs = result["sources"]
        assert any(s["source_id"] == "builtin" for s in srcs)
        assert any(s["source_id"] == "local_fixture" for s in srcs)

    # ---------------------------------------------------------------
    # Search
    # ---------------------------------------------------------------

    def test_search_builtin_missing(self, initialized_provider, temp_hermes_home):
        # No memories dir -> builtin unavailable
        raw = initialized_provider.handle_tool_call(
            "mgov_search", {"query": "hello"}
        )
        result = self._parse(raw)
        assert result["ok"] is True
        # builtin unavailable, local_fixture empty but responsive
        # should return 0 results because no entries exist
        assert result["count"] == 0

    def test_search_local_fixture(self, initialized_provider, temp_hermes_home):
        # Seed local_fixture
        local = LocalFixtureAdapter(hermes_home=temp_hermes_home)
        local.initialize()
        local.write({"title": "Test Entry", "body": "hello world"})
        # Re-init provider to pick up adapter (adapters are snapshotted at init)
        p2 = MemoryGovernorProvider()
        p2.initialize(
            session_id="sess_integ_2",
            hermes_home=str(temp_hermes_home),
        )
        raw = p2.handle_tool_call("mgov_search", {"query": "hello"})
        result = self._parse(raw)
        assert result["ok"] is True
        assert result["count"] >= 1
        assert any("hello world" in r.get("body", "") for r in result["results"])
        p2.shutdown()

    def test_search_source_filter(self, initialized_provider, temp_hermes_home):
        local = LocalFixtureAdapter(hermes_home=temp_hermes_home)
        local.initialize()
        local.write({"body": "filter-me"})
        p2 = MemoryGovernorProvider()
        p2.initialize(
            session_id="sess_integ_3",
            hermes_home=str(temp_hermes_home),
        )
        raw = p2.handle_tool_call(
            "mgov_search", {"query": "filter-me", "source_id": "local_fixture"}
        )
        result = self._parse(raw)
        assert result["ok"] is True
        assert all(r["_source_id"] == "local_fixture" for r in result["results"])
        p2.shutdown()

    def test_search_limit(self, initialized_provider, temp_hermes_home):
        local = LocalFixtureAdapter(hermes_home=temp_hermes_home)
        local.initialize()
        for i in range(20):
            local.write({"body": f"item {i}"})
        p2 = MemoryGovernorProvider()
        p2.initialize(session_id="sess_integ_4", hermes_home=str(temp_hermes_home))
        raw = p2.handle_tool_call("mgov_search", {"query": "item", "limit": 5})
        result = self._parse(raw)
        assert result["count"] <= 5
        p2.shutdown()

    # ---------------------------------------------------------------
    # list_sources
    # ---------------------------------------------------------------

    def test_list_sources_tool(self, initialized_provider):
        raw = initialized_provider.handle_tool_call("mgov_list_sources", {})
        result = self._parse(raw)
        assert result["ok"] is True
        assert result["count"] == 2
        ids = {s["source_id"] for s in result["sources"]}
        assert ids == {"builtin", "local_fixture"}

    # ---------------------------------------------------------------
    # readback
    # ---------------------------------------------------------------

    def test_readback_local_fixture(self, initialized_provider, temp_hermes_home):
        # Seed fixture in a fresh provider after writing
        local = LocalFixtureAdapter(hermes_home=temp_hermes_home)
        local.initialize()
        res = local.write({"body": "rb-test"})
        eid = res["entry_id"]
        # The provider initialized earlier has its own adapter snapshot.
        # Re-init to pick up the seeded fixture.
        p2 = MemoryGovernorProvider()
        p2.initialize(
            session_id="sess_rb_1",
            hermes_home=str(temp_hermes_home),
        )
        raw = p2.handle_tool_call(
            "mgov_readback", {"source_id": "local_fixture", "entry_id": eid}
        )
        result = self._parse(raw)
        assert result["ok"] is True
        assert result["entry"]["body"] == "rb-test"
        p2.shutdown()

    def test_readback_unknown_source(self, initialized_provider):
        raw = initialized_provider.handle_tool_call(
            "mgov_readback", {"source_id": "honcho", "entry_id": "x"}
        )
        result = self._parse(raw)
        assert result["ok"] is False

    def test_readback_missing_entry(self, initialized_provider):
        raw = initialized_provider.handle_tool_call(
            "mgov_readback", {"source_id": "local_fixture", "entry_id": "nope"}
        )
        result = self._parse(raw)
        assert result["ok"] is False

    # ---------------------------------------------------------------
    # write_entry
    # ---------------------------------------------------------------

    def test_write_entry_to_local_fixture(self, initialized_provider):
        raw = initialized_provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "local_fixture",
                "entry": {"title": "W1", "body": "write test"},
            },
        )
        result = self._parse(raw)
        assert result["ok"] is True
        assert result["entry_id"].startswith("local_fixture")

    def test_write_entry_builtin_blocked(self, initialized_provider):
        raw = initialized_provider.handle_tool_call(
            "mgov_write_entry",
            {
                "source_id": "builtin",
                "entry": {"body": "should not work"},
            },
        )
        result = self._parse(raw)
        assert result["ok"] is False
        assert "quarantine" in result or "read-only" in result.get("error", "").lower()

    def test_write_entry_unknown_source_blocked(self, initialized_provider):
        raw = initialized_provider.handle_tool_call(
            "mgov_write_entry",
            {"source_id": "honcho", "entry": {"body": "cloud"}},
        )
        result = self._parse(raw)
        assert result["ok"] is False
        assert "quarantine" in result or "Unknown" in result.get("error", "")

    def test_write_entry_missing_body(self, initialized_provider):
        raw = initialized_provider.handle_tool_call(
            "mgov_write_entry",
            {"source_id": "local_fixture", "entry": {"title": "No body"}},
        )
        result = self._parse(raw)
        # body is optional in the contract — write succeeds with empty body
        assert result["ok"] is True


# ---------------------------------------------------------------------------
# Source authority & routing defaults
# ---------------------------------------------------------------------------

class TestSourceAuthority:
    """Verify source authority, sensitivity routing, and capability quarantine."""

    def test_builtin_has_higher_authority_than_fixture(self):
        builtin = BuiltinMemoryAdapter()
        local = LocalFixtureAdapter()
        # Priority: builtin (0) < local_fixture (1) meaning builtin is higher-priority
        assert builtin.capability.source.adapter_priority < local.capability.source.adapter_priority

    def test_builtin_local_only(self):
        builtin = BuiltinMemoryAdapter()
        assert builtin.capability.source.locality.name == "LOCAL_ONLY"

    def test_local_fixture_local_only(self):
        local = LocalFixtureAdapter()
        assert local.capability.source.locality.name == "LOCAL_ONLY"

    def test_cloud_provider_not_auto_registered(self, temp_hermes_home):
        """Cloud providers are NOT automatically registered on provider init."""
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_auth_1",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call("mgov_list_sources", {})
        result = json.loads(raw)
        ids = {s["source_id"] for s in result["sources"]}
        assert "honcho" not in ids
        assert "generic" not in ids
        provider.shutdown()

    def test_builtin_write_blocked_at_registry_and_adapter(self, temp_hermes_home):
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_auth_2",
            hermes_home=str(temp_hermes_home),
        )
        # At registry level
        assert provider._registry.can_write("builtin") is False
        # At adapter level
        adapter = provider._registry.get("builtin")
        assert adapter is not None
        assert adapter.write({"body": "x"})["ok"] is False
        provider.shutdown()

    def test_sensitivity_routing_defaults_normal(self, temp_hermes_home):
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_auth_3",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            {"memory_class": "TASK_STATE", "proposed_action": "write", "sensitivity": "NORMAL"},
        )
        result = json.loads(raw)
        assert result["ok"] is True
        assert result["decision"]["gate"] == "ALLOW"
        provider.shutdown()

    def test_sensitivity_routing_secret_escalates(self, temp_hermes_home):
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_auth_4",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            {"memory_class": "TASK_STATE", "proposed_action": "write", "sensitivity": "SECRET"},
        )
        result = json.loads(raw)
        assert result["ok"] is True
        assert result["decision"]["gate"] in ("STAGE", "BLOCK")
        provider.shutdown()

    # --- R03 regression: source-specific policy enforcement at provider tool level ---

    def test_policy_evaluate_honcho_write_task_state_blocked(self, temp_hermes_home):
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_src_1",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            {"memory_class": "TASK_STATE", "proposed_action": "write", "source_id": "honcho"},
        )
        result = json.loads(raw)
        assert result["ok"] is True
        assert result["decision"]["gate"] == "BLOCK"
        assert "honcho" in result["decision"]["reason"]
        assert "not in allowed_sources" in result["decision"]["reason"]
        provider.shutdown()

    def test_policy_evaluate_generic_write_task_state_blocked(self, temp_hermes_home):
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_src_2",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            {"memory_class": "TASK_STATE", "proposed_action": "write", "source_id": "generic"},
        )
        result = json.loads(raw)
        assert result["ok"] is True
        assert result["decision"]["gate"] == "BLOCK"
        assert "generic" in result["decision"]["reason"]
        provider.shutdown()

    def test_policy_evaluate_local_fixture_write_task_state_blocked(self, temp_hermes_home):
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_src_3",
            hermes_home=str(temp_hermes_home),
        )
        # EXTERNAL_KNOWLEDGE write has allowed_sources: [] so any source is blocked
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            {"memory_class": "EXTERNAL_KNOWLEDGE", "proposed_action": "write", "source_id": "local_fixture"},
        )
        result = json.loads(raw)
        assert result["ok"] is True
        assert result["decision"]["gate"] == "BLOCK"
        assert "local_fixture" in result["decision"]["reason"] or "not in allowed_sources" in result["decision"]["reason"]
        provider.shutdown()

    def test_policy_evaluate_builtin_write_task_state_allowed(self, temp_hermes_home):
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_src_4",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            {"memory_class": "TASK_STATE", "proposed_action": "write", "source_id": "builtin"},
        )
        result = json.loads(raw)
        assert result["ok"] is True
        assert result["decision"]["gate"] == "ALLOW"
        provider.shutdown()

    def test_write_entry_unknown_source_still_blocked(self, temp_hermes_home):
        """mgov_write_entry remains blocked for unknown/unregistered sources."""
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_src_5",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_write_entry",
            {"source_id": "honcho", "entry": {"body": "cloud"}},
        )
        result = json.loads(raw)
        assert result["ok"] is False
        provider.shutdown()

    def test_read_routing_denied_source_blocked(self, temp_hermes_home):
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_src_6",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            {
                "memory_class": "PROCEDURAL_INSTRUCTION",
                "proposed_action": "read",
                "source_id": "honcho",
            },
        )
        result = json.loads(raw)
        assert result["ok"] is True
        assert result["decision"]["gate"] == "BLOCK"
        assert "explicitly denied" in result["decision"]["reason"]
        provider.shutdown()

    def test_exportability_routing_defaults(self, temp_hermes_home):
        provider = MemoryGovernorProvider()
        provider.initialize(
            session_id="sess_auth_5",
            hermes_home=str(temp_hermes_home),
        )
        raw = provider.handle_tool_call(
            "mgov_policy_evaluate",
            {"memory_class": "PROFILE_FACT", "proposed_action": "export"},
        )
        result = json.loads(raw)
        assert result["ok"] is True
        # export action is not explicitly defined in most rules, so it falls
        # through to the rule's write gate or default BLOCK. We just verify
        # it returns a structured decision.
        assert "gate" in result["decision"]
        provider.shutdown()


# ---------------------------------------------------------------------------
# Adapter parsing edge cases
# ---------------------------------------------------------------------------

class TestAdapterEdgeCases:
    """Edge cases for adapter behavior."""

    def test_builtin_with_empty_memory_dir(self, temp_hermes_home):
        memories = temp_hermes_home / "memories"
        memories.mkdir()
        adapter = BuiltinMemoryAdapter(hermes_home=temp_hermes_home)
        assert adapter.initialize() is True
        assert adapter.list_entries() == []

    def test_local_fixture_write_no_hermes_home(self):
        adapter = LocalFixtureAdapter()
        adapter.initialize()
        res = adapter.write({"body": "orphan"})
        assert res["ok"] is True
        assert adapter.readback(res["entry_id"]) is not None

    def test_local_fixture_seq_increments(self, temp_hermes_home):
        adapter = LocalFixtureAdapter(hermes_home=temp_hermes_home)
        adapter.initialize()
        r1 = adapter.write({"body": "a"})
        r2 = adapter.write({"body": "b"})
        id1 = r1["entry_id"]
        id2 = r2["entry_id"]
        assert id1 != id2
        seq1 = int(id1.split(":")[1])
        seq2 = int(id2.split(":")[1])
        assert seq2 > seq1
