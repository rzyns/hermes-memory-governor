"""Holographic adapter tests.

The first Holographic adapter is a clean-room local SQLite implementation. It
must be profile-local by default and must not use any global ~/.hermes fallback.
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

import pytest

_PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from memory_governor.adapters.holographic import HolographicAdapter
from memory_governor.schemas.capability import MaintenanceCapability


@pytest.fixture
def temp_hermes_home():
    d = tempfile.mkdtemp(prefix="mgov_test_")
    yield pathlib.Path(d)
    shutil.rmtree(d, ignore_errors=True)


def test_holographic_adapter_initializes_profile_local_db(temp_hermes_home):
    adapter = HolographicAdapter(hermes_home=temp_hermes_home, config={})

    assert adapter.initialize() is True
    assert adapter.is_available() is True
    assert (temp_hermes_home / "memory_governor" / "holographic" / "holographic.db").exists()


def test_holographic_write_readback_roundtrip(temp_hermes_home):
    adapter = HolographicAdapter(hermes_home=temp_hermes_home, config={})
    adapter.initialize()

    result = adapter.write({
        "entry_type": "task_state",
        "title": "Dana build status",
        "body": "Dana's build passed on fixture branch.",
        "labels": {"evidence_session_id": "s1"},
    })

    assert result["ok"] is True
    stored = adapter.readback(result["entry_id"])
    assert stored is not None
    assert stored["source_id"] == "holographic"
    assert stored["body"] == "Dana's build passed on fixture branch."
    assert stored["labels"]["evidence_session_id"] == "s1"


def test_holographic_search_returns_matching_entries_in_deterministic_order(temp_hermes_home):
    adapter = HolographicAdapter(hermes_home=temp_hermes_home, config={})
    adapter.initialize()
    first = adapter.write({"title": "Concise", "body": "Dana prefers concise answers."})["entry_id"]
    adapter.write({"title": "Verbose", "body": "Dana dislikes overly long recaps."})

    results = adapter.search("concise", limit=10)

    assert [result["entry_id"] for result in results] == [first]
    assert results[0]["source_id"] == "holographic"


def test_holographic_list_entries_filters_by_entry_type(temp_hermes_home):
    adapter = HolographicAdapter(hermes_home=temp_hermes_home, config={})
    adapter.initialize()
    adapter.write({"entry_type": "task_state", "body": "temporary task"})
    adapter.write({"entry_type": "preference", "body": "durable preference"})

    results = adapter.list_entries(entry_type="preference")

    assert len(results) == 1
    assert results[0]["entry_type"] == "preference"
    assert results[0]["source_id"] == "holographic"


def test_holographic_delete_removes_entry_and_readback_returns_none(temp_hermes_home):
    adapter = HolographicAdapter(hermes_home=temp_hermes_home, config={})
    adapter.initialize()
    entry_id = adapter.write({"body": "delete me"})["entry_id"]

    result = adapter.delete(entry_id)

    assert result == {"ok": True, "entry_id": entry_id, "action": "delete"}
    assert adapter.readback(entry_id) is None


def test_holographic_delete_missing_returns_structured_failure(temp_hermes_home):
    adapter = HolographicAdapter(hermes_home=temp_hermes_home, config={})
    adapter.initialize()

    result = adapter.delete("holographic:missing")

    assert result["ok"] is False
    assert result["entry_id"] == "holographic:missing"
    assert "not found" in result["error"]


def test_holographic_capability_is_local_and_write_allowed_for_low_risk_classes(temp_hermes_home):
    adapter = HolographicAdapter(hermes_home=temp_hermes_home, config={})
    adapter.initialize()

    cap = adapter.capability

    assert cap.source.source_id == "holographic"
    assert cap.source.write_gate.name == "ALLOW"
    assert cap.source.locality.name == "LOCAL_ONLY"


def test_holographic_rejects_configured_db_path_outside_profile_home(tmp_path):
    hermes_home = tmp_path / "profile-home"
    outside_db = tmp_path / "outside" / "holographic.db"
    adapter = HolographicAdapter(hermes_home=hermes_home, config={"db_path": str(outside_db)})

    with pytest.raises(ValueError, match="db_path.*under hermes_home"):
        adapter.initialize()

    assert not outside_db.exists()


def test_holographic_search_treats_like_wildcards_as_literal_text(temp_hermes_home):
    adapter = HolographicAdapter(hermes_home=temp_hermes_home, config={})
    adapter.initialize()
    percent_entry = adapter.write({"title": "Percent", "body": "Literal 100% marker."})["entry_id"]
    adapter.write({"title": "Plain", "body": "Plain note without wildcard marker."})

    results = adapter.search("%", limit=10)

    assert [result["entry_id"] for result in results] == [percent_entry]


def test_holographic_capability_does_not_advertise_unimplemented_features(temp_hermes_home):
    adapter = HolographicAdapter(hermes_home=temp_hermes_home, config={})
    adapter.initialize()

    cap = adapter.capability

    assert MaintenanceCapability.SUPERSEDE not in cap.source.maintenance
    assert "fts" not in cap.config_optional
