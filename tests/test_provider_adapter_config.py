"""Provider adapter registration config tests.

These tests cover the adapter allowlist seam before provider-specific adapters
are added. They intentionally exercise the provider/tool boundary because
``mgov_list_sources`` is the observable contract for exact source registration.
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

from memory_governor.adapters import LocalFixtureAdapter
from memory_governor.provider import MemoryGovernorProvider


@pytest.fixture
def temp_hermes_home():
    d = tempfile.mkdtemp(prefix="mgov_test_")
    yield pathlib.Path(d)
    shutil.rmtree(d, ignore_errors=True)


def initialized_provider(
    temp_hermes_home: pathlib.Path,
    *,
    config: Dict[str, Any] | None = None,
    adapter_factories: Dict[str, Any] | None = None,
) -> MemoryGovernorProvider:
    provider = MemoryGovernorProvider(adapter_factories=adapter_factories)
    provider.initialize(
        session_id="sess_adapter_config",
        hermes_home=str(temp_hermes_home),
        config=config or {},
        agent_identity="adapter-config-test",
        platform="pytest",
    )
    return provider


def list_source_ids(provider: MemoryGovernorProvider) -> list[str]:
    raw = provider.handle_tool_call("mgov_list_sources", {})
    result = json.loads(raw)
    assert result["ok"] is True
    return [source["source_id"] for source in result["sources"]]


class CapturingAdapterFactory:
    def __init__(self, source_id: str = "local_fixture") -> None:
        self.source_id = source_id
        self.seen_config: Dict[str, Any] | None = None

    def __call__(self, *, hermes_home: pathlib.Path, config: Dict[str, Any]) -> LocalFixtureAdapter:
        self.seen_config = dict(config)
        return LocalFixtureAdapter(hermes_home=hermes_home, config=config)


def test_default_adapter_registration_preserves_existing_sources(temp_hermes_home):
    provider = initialized_provider(temp_hermes_home, config={})
    try:
        assert list_source_ids(provider) == ["builtin", "local_fixture"]
    finally:
        provider.shutdown()


def test_enabled_adapter_allowlist_registers_exactly_requested_sources(temp_hermes_home):
    provider = initialized_provider(
        temp_hermes_home,
        config={"memory_governor": {"adapters": {"enabled": ["local_fixture"]}}},
    )
    try:
        sources = list_source_ids(provider)
        assert sources == ["local_fixture"]
        assert "builtin" not in sources
        assert "honcho" not in sources
    finally:
        provider.shutdown()


def test_unknown_enabled_adapter_fails_closed(temp_hermes_home):
    from memory_governor.provider import ConfigError

    with pytest.raises(ConfigError, match="unknown memory_governor adapter"):
        initialized_provider(
            temp_hermes_home,
            config={"memory_governor": {"adapters": {"enabled": ["not_a_provider"]}}},
        )


def test_adapter_receives_only_its_own_config(temp_hermes_home):
    factory = CapturingAdapterFactory(source_id="local_fixture")
    provider = initialized_provider(
        temp_hermes_home,
        config={
            "memory_governor": {
                "adapters": {
                    "enabled": ["local_fixture"],
                    "local_fixture": {"persist": False},
                    "honcho": {"workspace": "must-not-leak"},
                }
            }
        },
        adapter_factories={"local_fixture": factory},
    )
    try:
        assert list_source_ids(provider) == ["local_fixture"]
        assert factory.seen_config == {"persist": False}
        assert "workspace" not in factory.seen_config
    finally:
        provider.shutdown()


def test_mgov_list_entries_refuses_builtin_raw_memory_enumeration(temp_hermes_home):
    memories_dir = temp_hermes_home / "memories"
    memories_dir.mkdir(parents=True)
    (memories_dir / "MEMORY.md").write_text("private project body\n", encoding="utf-8")

    provider = initialized_provider(temp_hermes_home, config={})
    try:
        result = json.loads(provider.handle_tool_call("mgov_list_entries", {"source_id": "builtin"}))

        assert result["ok"] is False
        assert result["source_id"] == "builtin"
        assert result["action"] == "refuse"
        assert result["reason"] == "builtin_bulk_list_not_allowed_by_memory_governor_v1"
        assert "entries" not in result
    finally:
        provider.shutdown()
