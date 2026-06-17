"""Combined mgov_honcho_holographic provider smokes."""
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
    def __init__(self, *, results=None) -> None:
        self.results = list(results or [])
        self.calls = []
        self.write_calls = []
        self.create_workspace_calls = []
        self.create_peer_calls = []

    def search(
        self,
        query: str,
        *,
        limit: int,
        workspace: str,
        user_peer_id: str,
        assistant_peer_id: str,
    ):
        self.calls.append(("search", query, limit))
        return self.results[:limit]


@pytest.fixture
def temp_hermes_home():
    d = tempfile.mkdtemp(prefix="mgov_test_")
    yield pathlib.Path(d)
    shutil.rmtree(d, ignore_errors=True)


def call_tool_json(provider: MemoryGovernorProvider, tool_name: str, args: dict) -> dict:
    result = json.loads(provider.handle_tool_call(tool_name, args))
    assert "ok" in result
    return result


def honcho_config() -> dict:
    return {
        "mode": "read_only",
        "workspace": "bench-ws",
        "user_peer_id": "bench-user",
        "assistant_peer_id": "bench-assistant",
    }


def initialized_mgov_honcho_holographic(
    temp_hermes_home: pathlib.Path,
    *,
    fake_honcho: FakeHonchoClient | None = None,
) -> tuple[MemoryGovernorProvider, FakeHonchoClient]:
    fake_honcho = fake_honcho or FakeHonchoClient()

    def honcho_factory(*, hermes_home: pathlib.Path, config: dict) -> HonchoAdapter:
        return HonchoAdapter(hermes_home=hermes_home, config=config, client=fake_honcho)

    provider = MemoryGovernorProvider(adapter_factories={"honcho": honcho_factory})
    provider.initialize(
        session_id="sess_mgov_combined",
        hermes_home=str(temp_hermes_home),
        config={
            "memory_governor": {
                "adapters": {
                    "enabled": ["honcho", "holographic"],
                    "honcho": honcho_config(),
                    "holographic": {},
                }
            }
        },
        platform="pytest",
    )
    return provider, fake_honcho


def test_mgov_honcho_holographic_registers_exact_sources(temp_hermes_home):
    provider, _fake = initialized_mgov_honcho_holographic(temp_hermes_home)
    try:
        data = call_tool_json(provider, "mgov_list_sources", {})
        assert [source["source_id"] for source in data["sources"]] == ["honcho", "holographic"]
    finally:
        provider.shutdown()


def test_mgov_combined_stack_writes_low_risk_entry_to_holographic(temp_hermes_home):
    provider, _fake = initialized_mgov_honcho_holographic(temp_hermes_home)
    try:
        data = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "holographic",
            "entry": {
                "entry_type": "task_state",
                "title": "fixture task",
                "body": "Fixture task is ready for review.",
                "labels": {"memory_class": "TASK_STATE", "evidence_session_id": "s1"},
            },
        })
        assert data["ok"] is True
        assert data["decision"]["gate"] == "ALLOW"

        readback = call_tool_json(provider, "mgov_readback", {
            "source_id": "holographic",
            "entry_id": data["entry_id"],
        })
        assert readback["entry"]["body"] == "Fixture task is ready for review."
    finally:
        provider.shutdown()


def test_mgov_combined_stack_does_not_commit_honcho_write_by_default(temp_hermes_home):
    provider, fake_honcho = initialized_mgov_honcho_holographic(temp_hermes_home)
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


def test_mgov_combined_search_returns_source_labeled_results(temp_hermes_home):
    fake_honcho = FakeHonchoClient(results=[
        {"id": "h-1", "content": "Dana prefers concise answers", "metadata": {"session_id": "s1"}},
    ])
    provider, _fake = initialized_mgov_honcho_holographic(temp_hermes_home, fake_honcho=fake_honcho)
    try:
        write = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "holographic",
            "entry": {
                "entry_type": "preference",
                "title": "Concise local note",
                "body": "Dana prefers concise implementation summaries.",
                "labels": {"memory_class": "PREFERENCE"},
            },
        })
        assert write["ok"] is True

        data = call_tool_json(provider, "mgov_search", {"query": "concise", "limit": 10})
        source_ids = {result["source_id"] for result in data["results"]}
        assert source_ids == {"honcho", "holographic"}
        assert all("entry_id" in result for result in data["results"])
    finally:
        provider.shutdown()
