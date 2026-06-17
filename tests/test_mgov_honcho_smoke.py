"""Honcho-only memory governor provider smoke tests."""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile

import pytest

_PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from memory_governor.adapters.honcho import HonchoAdapter
from memory_governor.provider import MemoryGovernorProvider


class FakeHonchoClient:
    def __init__(self) -> None:
        self.write_calls = []

    def search(
        self,
        query: str,
        *,
        limit: int,
        workspace: str,
        user_peer_id: str,
        assistant_peer_id: str,
    ):
        return [
            {
                "id": "h-1",
                "content": f"Honcho result for {query}",
                "metadata": {"session_id": "s1"},
            }
        ][:limit]


@pytest.fixture
def temp_hermes_home():
    d = tempfile.mkdtemp(prefix="mgov_test_")
    yield pathlib.Path(d)
    shutil.rmtree(d, ignore_errors=True)


def call_tool_json(provider: MemoryGovernorProvider, tool_name: str, args: dict) -> dict:
    return json.loads(provider.handle_tool_call(tool_name, args))


def initialized_mgov_honcho(temp_hermes_home: pathlib.Path) -> tuple[MemoryGovernorProvider, FakeHonchoClient]:
    fake_honcho = FakeHonchoClient()

    def honcho_factory(*, hermes_home: pathlib.Path, config: dict) -> HonchoAdapter:
        return HonchoAdapter(hermes_home=hermes_home, config=config, client=fake_honcho)

    provider = MemoryGovernorProvider(adapter_factories={"honcho": honcho_factory})
    provider.initialize(
        session_id="sess_mgov_honcho",
        hermes_home=str(temp_hermes_home),
        config={
            "memory_governor": {
                "adapters": {
                    "enabled": ["honcho"],
                    "honcho": {
                        "mode": "read_only",
                        "workspace": "bench-ws",
                        "user_peer_id": "bench-user",
                        "assistant_peer_id": "bench-assistant",
                    },
                }
            }
        },
        platform="pytest",
    )
    return provider, fake_honcho


def test_mgov_honcho_registers_exact_source(temp_hermes_home):
    provider, _fake = initialized_mgov_honcho(temp_hermes_home)
    try:
        data = call_tool_json(provider, "mgov_list_sources", {})
        assert [source["source_id"] for source in data["sources"]] == ["honcho"]
    finally:
        provider.shutdown()


def test_mgov_honcho_search_returns_source_labeled_result(temp_hermes_home):
    provider, _fake = initialized_mgov_honcho(temp_hermes_home)
    try:
        data = call_tool_json(provider, "mgov_search", {"query": "concise", "limit": 5})
        assert data["ok"] is True
        assert data["results"]
        assert {result["source_id"] for result in data["results"]} == {"honcho"}
        assert all("entry_id" in result for result in data["results"])
    finally:
        provider.shutdown()


def test_mgov_honcho_write_does_not_commit_by_default(temp_hermes_home):
    provider, fake_honcho = initialized_mgov_honcho(temp_hermes_home)
    try:
        data = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "honcho",
            "entry": {"entry_type": "preference", "body": "Dana prefers concise answers."},
        })
        assert data["ok"] is False
        gate = data.get("decision", {}).get("gate") or data.get("quarantine", {}).get("write_gate")
        assert gate in {"STAGE", "BLOCK"}
        assert fake_honcho.write_calls == []
    finally:
        provider.shutdown()
