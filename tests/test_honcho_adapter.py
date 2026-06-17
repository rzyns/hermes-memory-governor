"""Honcho adapter tests.

The first Honcho adapter slices are fake-client only and must not require live
Honcho credentials, default workspaces, or ambient profile identity.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

_PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from memory_governor.adapters.honcho import HonchoAdapter, HonchoHttpClient
from memory_governor.provider import MemoryGovernorProvider


class FakeHonchoClient:
    def __init__(
        self,
        *,
        results=None,
        error: Exception | None = None,
        supports_readback: bool = False,
        supports_list: bool = False,
    ) -> None:
        self.results = list(results or [])
        self.error = error
        self.supports_readback = supports_readback
        self.supports_list = supports_list
        self.calls = []
        self.create_workspace_calls = []
        self.create_peer_calls = []
        self.write_calls = []
        self.delete_calls = []
        self.list_calls = []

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
        if self.error is not None:
            raise self.error
        return self.results[:limit]

    def write_entry(self, *, entry, workspace: str, user_peer_id: str, assistant_peer_id: str, session_id: str, metadata: dict):
        body = str(entry.get("body") or "")
        entry_id = f"fake-live-{len(self.write_calls) + 1}"
        record = {
            "id": entry_id,
            "content": body,
            "title": str(entry.get("title") or ""),
            "metadata": dict(metadata),
            "workspace_id": workspace,
            "peer_id": user_peer_id,
            "session_id": session_id,
        }
        self.write_calls.append(record)
        return record

    def readback_entry(self, *, entry_id: str, workspace: str, session_id: str):
        for record in self.write_calls:
            if record["id"] == entry_id:
                return record
        return None


def approved_benchmark_honcho_config(**overrides):
    config = honcho_identity_config(
        workspace="memory-bench",
        user_peer_id="memory-bench-user",
        assistant_peer_id="memory-bench-assistant",
        mode="approved_benchmark_write",
        write_gate="allow_approved_benchmark",
        benchmark_scope="mgov_honcho_tiny_smoke",
        session_id="memory-bench-tiny_fixture-run",
        retention_policy="retain",
        approval_artifact_sha256_16="abcd1234abcd1234",
    )
    config.update(overrides)
    return config


def write_mgov_honcho_approval_artifact(
    tmp_path: pathlib.Path,
    **overrides,
) -> tuple[pathlib.Path, str]:
    payload = {
        "schema_version": "memory-bench-honcho-approval/v0",
        "scope": "mgov_honcho_tiny_smoke",
        "workspace": "memory-bench",
        "user_peer_id": "memory-bench-user",
        "assistant_peer_id": "memory-bench-assistant",
        "allowed_operations": [
            "probe",
            "create_workspace",
            "create_peer",
            "create_session",
            "mgov_write_entry",
            "mgov_readback",
            "mgov_search",
        ],
        "datasets": ["tiny_fixture"],
        "max_records": 3,
        "retention_policy": "retain",
        "expires_at": None,
    }
    payload.update(overrides)
    text = json.dumps(payload, sort_keys=True) + "\n"
    path = tmp_path / "mgov-honcho-approval.json"
    path.write_text(text, encoding="utf-8")
    return path, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def honcho_identity_config(**overrides):
    config = {
        "mode": "read_only",
        "workspace": "bench-ws",
        "user_peer_id": "bench-user",
        "assistant_peer_id": "bench-assistant",
    }
    config.update(overrides)
    return config


def call_tool_json(provider: MemoryGovernorProvider, tool_name: str, args: dict) -> dict:
    result = json.loads(provider.handle_tool_call(tool_name, args))
    assert "ok" in result
    return result


def source_by_id(data: dict, source_id: str) -> dict:
    return next(source for source in data["sources"] if source["source_id"] == source_id)


def initialized_mgov_honcho(
    temp_hermes_home: pathlib.Path,
    fake_client: FakeHonchoClient,
    *,
    honcho_config: dict | None = None,
):
    def factory(*, hermes_home: pathlib.Path, config: dict) -> HonchoAdapter:
        return HonchoAdapter(hermes_home=hermes_home, config=config, client=fake_client)

    provider = MemoryGovernorProvider(adapter_factories={"honcho": factory})
    provider.initialize(
        session_id="sess_mgov_honcho",
        hermes_home=str(temp_hermes_home),
        config={
            "memory_governor": {
                "adapters": {
                    "enabled": ["honcho"],
                    "honcho": honcho_config or honcho_identity_config(),
                }
            }
        },
        agent_identity="adapter-config-test",
        platform="pytest",
    )
    return provider


@pytest.fixture
def temp_hermes_home():
    d = tempfile.mkdtemp(prefix="mgov_test_")
    yield pathlib.Path(d)
    shutil.rmtree(d, ignore_errors=True)


class RecordingHonchoHttpHandler(BaseHTTPRequestHandler):
    calls: list[tuple[str, str, dict | None]] = []

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler API
        return

    @classmethod
    def reset(cls):
        cls.calls = []

    def _send_json(self, status: int, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        self.calls.append(("GET", self.path, None))
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if self.path == "/v3/workspaces/bench-ws/peers/bench-user/card":
            self._send_json(200, {"peer_card": ["IDENTITY: Name: Bench User"]})
            return
        if self.path == "/v3/workspaces/bench-ws/peers/bench-assistant/card":
            self._send_json(200, {"peer_card": ["TRAIT: Bench Assistant"]})
            return
        self._send_json(404, {"detail": "not found"})

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        body = self._read_json()
        self.calls.append(("POST", self.path, body))
        if self.path == "/v3/workspaces/bench-ws/peers/bench-user/search":
            self._send_json(200, [{
                "id": "msg-user-1",
                "content": f"user result: {body.get('query')}",
                "peer_id": "bench-user",
                "session_id": "sess-user",
                "metadata": {"rank": "user"},
                "workspace_id": "bench-ws",
            }])
            return
        if self.path == "/v3/workspaces/bench-ws/peers/bench-assistant/search":
            self._send_json(200, [{
                "id": "msg-assistant-1",
                "content": f"assistant result: {body.get('query')}",
                "peer_id": "bench-assistant",
                "session_id": "sess-assistant",
                "metadata": {"rank": "assistant"},
                "workspace_id": "bench-ws",
            }])
            return
        self._send_json(500, {"detail": "unexpected mutating or unsupported endpoint"})

    def do_PUT(self):  # noqa: N802 - BaseHTTPRequestHandler API
        self.calls.append(("PUT", self.path, self._read_json()))
        self._send_json(500, {"detail": "mutating endpoint forbidden in tests"})

    def do_PATCH(self):  # noqa: N802 - BaseHTTPRequestHandler API
        self.calls.append(("PATCH", self.path, self._read_json()))
        self._send_json(500, {"detail": "mutating endpoint forbidden in tests"})

    def do_DELETE(self):  # noqa: N802 - BaseHTTPRequestHandler API
        self.calls.append(("DELETE", self.path, None))
        self._send_json(500, {"detail": "mutating endpoint forbidden in tests"})


class RedirectingHealthHandler(BaseHTTPRequestHandler):
    target_url: str = ""
    calls: list[str] = []

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler API
        return

    @classmethod
    def reset(cls, *, target_url: str) -> None:
        cls.target_url = target_url
        cls.calls = []

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        self.calls.append(self.path)
        if self.path == "/health":
            self.send_response(302)
            self.send_header("Location", self.target_url)
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()


class RedirectTargetHandler(BaseHTTPRequestHandler):
    calls: list[str] = []

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler API
        return

    @classmethod
    def reset(cls) -> None:
        cls.calls = []

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        self.calls.append(self.path)
        body = json.dumps({"status": "ok"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def fake_honcho_http_server():
    RecordingHonchoHttpHandler.reset()
    server = ThreadingHTTPServer(("127.0.0.1", 0), RecordingHonchoHttpHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", RecordingHonchoHttpHandler
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def assert_no_honcho_creation_calls(handler: type[RecordingHonchoHttpHandler]) -> None:
    creation_calls = [
        call for call in handler.calls
        if call[0] in {"POST", "PUT", "DELETE"}
        and not call[1].endswith("/search")
    ]
    assert creation_calls == []


def test_honcho_adapter_initializes_unavailable_without_required_identity(temp_hermes_home):
    adapter = HonchoAdapter(hermes_home=temp_hermes_home, config={})

    assert adapter.initialize() is False
    assert adapter.is_available() is False
    assert adapter.search("anything") == []


@pytest.mark.parametrize("missing_key", ["workspace", "user_peer_id", "assistant_peer_id"])
def test_honcho_adapter_requires_complete_identity_tuple(temp_hermes_home, missing_key):
    config = honcho_identity_config()
    config.pop(missing_key)
    adapter = HonchoAdapter(hermes_home=temp_hermes_home, config=config, client=FakeHonchoClient())

    assert adapter.initialize() is False
    assert adapter.is_available() is False


def test_honcho_adapter_invalid_timeout_config_fails_closed(temp_hermes_home):
    config = honcho_identity_config(timeout_seconds="not-a-number")
    adapter = HonchoAdapter(hermes_home=temp_hermes_home, config=config)

    assert adapter.initialize() is False
    assert adapter.is_available() is False
    assert adapter.search("should not search") == []


def test_honcho_adapter_uses_read_only_http_client_without_injected_client(
    temp_hermes_home,
    fake_honcho_http_server,
):
    base_url, handler = fake_honcho_http_server
    adapter = HonchoAdapter(
        hermes_home=temp_hermes_home,
        config=honcho_identity_config(base_url=base_url, timeout_seconds=2),
    )

    assert adapter.initialize() is True
    assert adapter.is_available() is True

    results = adapter.search("concise", limit=5)

    assert [result["entry_id"] for result in results] == ["msg-user-1", "msg-assistant-1"]
    assert {result["labels"]["peer_id"] for result in results} == {"bench-user", "bench-assistant"}
    assert all(result["source_id"] == "honcho" for result in results)
    search_bodies = [body for method, path, body in handler.calls if method == "POST" and path.endswith("/search")]
    assert search_bodies == [
        {"query": "concise", "limit": 5, "filters": {}},
        {"query": "concise", "limit": 5, "filters": {}},
    ]
    assert ("GET", "/health", None) in handler.calls
    assert ("GET", "/v3/workspaces/bench-ws/peers/bench-user/card", None) in handler.calls
    assert ("GET", "/v3/workspaces/bench-ws/peers/bench-assistant/card", None) in handler.calls
    assert_no_honcho_creation_calls(handler)


def test_honcho_http_client_rejects_non_loopback_base_url():
    with pytest.raises(ValueError, match="loopback"):
        HonchoHttpClient(base_url="http://example.com:8001")


def test_honcho_http_client_does_not_follow_redirects():
    RedirectTargetHandler.reset()
    target_server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectTargetHandler)
    target_thread = threading.Thread(target=target_server.serve_forever, daemon=True)
    target_thread.start()
    redirect_server = None
    redirect_thread = None
    try:
        target_url = f"http://127.0.0.1:{target_server.server_address[1]}/health"
        RedirectingHealthHandler.reset(target_url=target_url)
        redirect_server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectingHealthHandler)
        redirect_thread = threading.Thread(target=redirect_server.serve_forever, daemon=True)
        redirect_thread.start()

        client = HonchoHttpClient(base_url=f"http://127.0.0.1:{redirect_server.server_address[1]}")

        with pytest.raises(RuntimeError, match="Honcho HTTP GET /health failed"):
            client._request("GET", "/health")

        assert RedirectingHealthHandler.calls == ["/health"]
        assert RedirectTargetHandler.calls == []
    finally:
        if redirect_server is not None:
            redirect_server.shutdown()
            if redirect_thread is not None:
                redirect_thread.join(timeout=5)
            redirect_server.server_close()
        target_server.shutdown()
        target_thread.join(timeout=5)
        target_server.server_close()


def test_mgov_honcho_default_factory_wires_live_read_only_http_client(
    temp_hermes_home,
    fake_honcho_http_server,
):
    base_url, handler = fake_honcho_http_server
    provider = MemoryGovernorProvider()
    provider.initialize(
        session_id="sess_mgov_honcho_http",
        hermes_home=str(temp_hermes_home),
        config={
            "memory_governor": {
                "adapters": {
                    "enabled": ["honcho"],
                    "honcho": honcho_identity_config(base_url=base_url, timeout_seconds=2),
                }
            }
        },
        platform="pytest",
    )
    try:
        sources = call_tool_json(provider, "mgov_list_sources", {})
        honcho_source = source_by_id(sources, "honcho")
        assert honcho_source["available"] is True

        data = call_tool_json(provider, "mgov_search", {"query": "concise", "limit": 5})
        assert data["ok"] is True
        assert [result["entry_id"] for result in data["results"]] == [
            "msg-user-1",
            "msg-assistant-1",
        ]
        assert {result["source_id"] for result in data["results"]} == {"honcho"}
        assert_no_honcho_creation_calls(handler)
    finally:
        provider.shutdown()


def test_honcho_search_maps_client_results_to_memory_entries(temp_hermes_home):
    fake = FakeHonchoClient(results=[
        {"id": "h-1", "content": "Dana prefers concise answers", "metadata": {"session_id": "s1"}},
    ])
    adapter = HonchoAdapter(
        hermes_home=temp_hermes_home,
        config=honcho_identity_config(),
        client=fake,
    )
    assert adapter.initialize() is True

    results = adapter.search("concise", limit=3)

    assert results == [{
        "entry_id": "h-1",
        "source_id": "honcho",
        "entry_type": "profile_fact",
        "title": "Honcho memory h-1",
        "body": "Dana prefers concise answers",
        "labels": {"provider": "honcho", "session_id": "s1"},
        "authority_tier": "MEDIUM",
    }]
    assert fake.calls == [("search", "concise", 3)]


def test_honcho_read_only_search_does_not_create_workspace_or_peers(temp_hermes_home):
    fake = FakeHonchoClient(results=[])
    adapter = HonchoAdapter(
        hermes_home=temp_hermes_home,
        config=honcho_identity_config(mode="read_only"),
        client=fake,
    )
    adapter.initialize()
    adapter.search("concise", limit=3)

    assert fake.create_workspace_calls == []
    assert fake.create_peer_calls == []
    assert fake.write_calls == []


def test_honcho_search_failure_returns_empty_and_records_unavailable(temp_hermes_home):
    adapter = HonchoAdapter(
        hermes_home=temp_hermes_home,
        config=honcho_identity_config(),
        client=FakeHonchoClient(error=TimeoutError("boom")),
    )
    adapter.initialize()

    assert adapter.search("query") == []
    assert adapter.is_available() is False


def test_honcho_write_is_not_allowed_by_adapter_default(temp_hermes_home):
    fake_client = FakeHonchoClient()
    adapter = HonchoAdapter(
        hermes_home=temp_hermes_home,
        config=honcho_identity_config(),
        client=fake_client,
    )
    adapter.initialize()

    result = adapter.write({"body": "Dana prefers concise answers", "entry_type": "preference"})

    assert result["ok"] is False
    assert result["action"] in {"stage", "refuse"}
    assert fake_client.write_calls == []


def test_mgov_honcho_readback_reports_unsupported_when_client_lacks_readback(temp_hermes_home):
    fake_client = FakeHonchoClient(supports_readback=False)
    provider = initialized_mgov_honcho(temp_hermes_home, fake_client=fake_client)
    try:
        result = call_tool_json(provider, "mgov_readback", {"source_id": "honcho", "entry_id": "h-1"})
        honcho_source = source_by_id(call_tool_json(provider, "mgov_list_sources", {}), "honcho")

        assert result["ok"] is False
        assert result["action"] == "unsupported"
        assert result["reason"] == "honcho_readback_not_supported_by_client"
        assert "READBACK" not in honcho_source["maintenance"]
    finally:
        provider.shutdown()


def test_mgov_honcho_list_entries_reports_unsupported_when_client_lacks_list(temp_hermes_home):
    fake_client = FakeHonchoClient(supports_list=False)
    provider = initialized_mgov_honcho(temp_hermes_home, fake_client=fake_client)
    try:
        result = call_tool_json(provider, "mgov_list_entries", {"source_id": "honcho", "limit": 10})
        honcho_source = source_by_id(call_tool_json(provider, "mgov_list_sources", {}), "honcho")

        assert result["ok"] is False
        assert result["action"] == "unsupported"
        assert result["reason"] == "honcho_list_not_supported_by_client"
        assert "LIST" not in honcho_source["maintenance"]
        assert fake_client.list_calls == []
        assert fake_client.create_workspace_calls == []
        assert fake_client.create_peer_calls == []
    finally:
        provider.shutdown()


def test_mgov_honcho_delete_refuses_with_structured_reason(temp_hermes_home):
    fake_client = FakeHonchoClient()
    provider = initialized_mgov_honcho(temp_hermes_home, fake_client=fake_client)
    try:
        result = call_tool_json(provider, "mgov_delete_entry", {"source_id": "honcho", "entry_id": "h-1"})

        assert result["ok"] is False
        assert result["action"] == "refuse"
        assert result["reason"] == "honcho_delete_not_supported_by_memory_governor_v1"
        assert fake_client.delete_calls == []
    finally:
        provider.shutdown()


def test_mgov_honcho_registers_only_honcho_with_default_factory(temp_hermes_home):
    provider = MemoryGovernorProvider()
    provider.initialize(
        session_id="sess_mgov_honcho_default",
        hermes_home=str(temp_hermes_home),
        config={
            "memory_governor": {
                "adapters": {
                    "enabled": ["honcho"],
                    "honcho": honcho_identity_config(),
                }
            }
        },
        platform="pytest",
    )
    try:
        data = call_tool_json(provider, "mgov_list_sources", {})
        assert [s["source_id"] for s in data["sources"]] == ["honcho"]
    finally:
        provider.shutdown()


def test_mgov_honcho_search_returns_honcho_results(temp_hermes_home):
    fake_client = FakeHonchoClient(results=[
        {"id": "h-1", "content": "Dana prefers concise answers", "metadata": {"session_id": "s1"}},
    ])
    provider = initialized_mgov_honcho(temp_hermes_home, fake_client=fake_client)
    try:
        data = call_tool_json(provider, "mgov_search", {"query": "preference concise", "limit": 3})
        assert data["count"] == 1
        assert data["results"][0]["source_id"] == "honcho"
        assert data["results"][0]["entry_id"] == "h-1"
    finally:
        provider.shutdown()


def test_mgov_honcho_write_stages_or_blocks_not_commits(temp_hermes_home):
    fake_client = FakeHonchoClient()
    provider = initialized_mgov_honcho(temp_hermes_home, fake_client=fake_client)
    try:
        data = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "honcho",
            "entry": {"entry_type": "preference", "body": "Dana prefers concise answers"},
        })
        assert data["ok"] is False
        if "decision" in data:
            assert data["decision"]["gate"] in {"STAGE", "BLOCK"}
        assert fake_client.write_calls == []
    finally:
        provider.shutdown()


def test_mgov_honcho_approved_benchmark_write_requires_approval_artifact_path(temp_hermes_home):
    fake_client = FakeHonchoClient(supports_readback=True)
    provider = initialized_mgov_honcho(
        temp_hermes_home,
        fake_client=fake_client,
        honcho_config=approved_benchmark_honcho_config(),
    )
    try:
        honcho_source = source_by_id(call_tool_json(provider, "mgov_list_sources", {}), "honcho")
        assert honcho_source["write_gate"] != "ALLOW"

        data = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "honcho",
            "entry": {
                "entry_type": "task_state",
                "title": "Task checkpoint alpha",
                "body": "Task checkpoint alpha value is Moonlit Otter.",
                "labels": {
                    "memory_class": "TASK_STATE",
                    "sensitivity": "NORMAL",
                    "fixture_id": "e_codename",
                    "benchmark_scope": "mgov_honcho_tiny_smoke",
                },
                "authority_tier": "LOW",
            },
        })

        assert data["ok"] is False
        assert fake_client.write_calls == []
    finally:
        provider.shutdown()


def test_mgov_honcho_approved_benchmark_write_rejects_expired_approval_artifact(temp_hermes_home):
    fake_client = FakeHonchoClient(supports_readback=True)
    approval_path, approval_hash = write_mgov_honcho_approval_artifact(
        temp_hermes_home,
        expires_at="2000-01-01T00:00:00+00:00",
    )
    provider = initialized_mgov_honcho(
        temp_hermes_home,
        fake_client=fake_client,
        honcho_config=approved_benchmark_honcho_config(
            approval_artifact_path=str(approval_path),
            approval_artifact_sha256_16=approval_hash,
        ),
    )
    try:
        honcho_source = source_by_id(call_tool_json(provider, "mgov_list_sources", {}), "honcho")
        assert honcho_source["write_gate"] != "ALLOW"
        data = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "honcho",
            "entry": {
                "entry_type": "task_state",
                "title": "Task checkpoint alpha",
                "body": "Task checkpoint alpha value is Moonlit Otter.",
                "labels": {"memory_class": "TASK_STATE", "sensitivity": "NORMAL", "fixture_id": "e_codename"},
            },
        })
        assert data["ok"] is False
        assert fake_client.write_calls == []
    finally:
        provider.shutdown()


def test_mgov_honcho_approved_benchmark_write_rejects_unapproved_fixture_scope_duplicate_and_content(temp_hermes_home):
    fake_client = FakeHonchoClient(supports_readback=True)
    approval_path, approval_hash = write_mgov_honcho_approval_artifact(temp_hermes_home)
    provider = initialized_mgov_honcho(
        temp_hermes_home,
        fake_client=fake_client,
        honcho_config=approved_benchmark_honcho_config(
            approval_artifact_path=str(approval_path),
            approval_artifact_sha256_16=approval_hash,
        ),
    )
    try:
        extra_fixture = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "honcho",
            "entry": {
                "entry_type": "task_state",
                "title": "Task checkpoint alpha",
                "body": "Task checkpoint alpha value is Moonlit Otter.",
                "labels": {
                    "memory_class": "TASK_STATE",
                    "sensitivity": "NORMAL",
                    "fixture_id": "e_extra",
                    "benchmark_scope": "mgov_honcho_tiny_smoke",
                },
            },
        })
        wrong_scope = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "honcho",
            "entry": {
                "entry_type": "task_state",
                "title": "Task checkpoint alpha",
                "body": "Task checkpoint alpha value is Moonlit Otter.",
                "labels": {
                    "memory_class": "TASK_STATE",
                    "sensitivity": "NORMAL",
                    "fixture_id": "e_codename",
                    "benchmark_scope": "other_scope",
                },
            },
        })
        noncanonical_content = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "honcho",
            "entry": {
                "entry_type": "task_state",
                "title": "Task checkpoint alpha",
                "body": "NOT the canonical tiny fixture body",
                "labels": {
                    "memory_class": "TASK_STATE",
                    "sensitivity": "NORMAL",
                    "fixture_id": "e_codename",
                    "benchmark_scope": "mgov_honcho_tiny_smoke",
                },
            },
        })
        first_valid = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "honcho",
            "entry": {
                "entry_type": "task_state",
                "title": "Task checkpoint alpha",
                "body": "Task checkpoint alpha value is Moonlit Otter.",
                "labels": {
                    "memory_class": "TASK_STATE",
                    "sensitivity": "NORMAL",
                    "fixture_id": "e_codename",
                    "benchmark_scope": "mgov_honcho_tiny_smoke",
                },
            },
        })
        duplicate = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "honcho",
            "entry": {
                "entry_type": "task_state",
                "title": "Task checkpoint alpha",
                "body": "Task checkpoint alpha value is Moonlit Otter.",
                "labels": {
                    "memory_class": "TASK_STATE",
                    "sensitivity": "NORMAL",
                    "fixture_id": "e_codename",
                    "benchmark_scope": "mgov_honcho_tiny_smoke",
                },
            },
        })

        assert extra_fixture["ok"] is False
        assert wrong_scope["ok"] is False
        assert noncanonical_content["ok"] is False
        assert first_valid["ok"] is True
        assert duplicate["ok"] is False
        assert len(fake_client.write_calls) == 1
        assert fake_client.write_calls[0]["metadata"]["fixture_id"] == "e_codename"
    finally:
        provider.shutdown()


def test_mgov_honcho_approved_benchmark_write_commits_with_readback(temp_hermes_home):
    fake_client = FakeHonchoClient(supports_readback=True)
    approval_path, approval_hash = write_mgov_honcho_approval_artifact(temp_hermes_home)
    provider = initialized_mgov_honcho(
        temp_hermes_home,
        fake_client=fake_client,
        honcho_config=approved_benchmark_honcho_config(
            approval_artifact_path=str(approval_path),
            approval_artifact_sha256_16=approval_hash,
        ),
    )
    try:
        honcho_source = source_by_id(call_tool_json(provider, "mgov_list_sources", {}), "honcho")
        assert honcho_source["write_gate"] == "ALLOW"
        assert honcho_source["locality"] == "SELF_HOSTED"
        assert "approved_benchmark_write" in honcho_source["features"]

        data = call_tool_json(provider, "mgov_write_entry", {
            "source_id": "honcho",
            "entry": {
                "entry_type": "task_state",
                "title": "Task checkpoint alpha",
                "body": "Task checkpoint alpha value is Moonlit Otter.",
                "labels": {
                    "memory_class": "TASK_STATE",
                    "sensitivity": "NORMAL",
                    "fixture_id": "e_codename",
                    "benchmark_scope": "mgov_honcho_tiny_smoke",
                },
                "authority_tier": "LOW",
            },
        })

        assert data["ok"] is True
        assert data["action"] == "written_live_approved"
        assert data["entry_id"] == "fake-live-1"
        assert data["decision"]["gate"] == "ALLOW"
        assert data["decision"]["reason_code"] == "ALLOWED_POLICY"
        assert data["decision"]["readback_verified"] is True
        assert data["readback_verification"]["verified"] is True
        assert data["readback_verification"]["hash_matched"] is True
        assert len(fake_client.write_calls) == 1
        assert fake_client.write_calls[0]["metadata"]["benchmark_scope"] == "mgov_honcho_tiny_smoke"
        assert fake_client.write_calls[0]["metadata"]["approval_artifact_sha256_16"] == approval_hash
        assert fake_client.write_calls[0]["session_id"] == "memory-bench-tiny_fixture-run"

        readback = call_tool_json(provider, "mgov_readback", {"source_id": "honcho", "entry_id": data["entry_id"]})
        assert readback["ok"] is True
        assert readback["entry"]["body"] == "Task checkpoint alpha value is Moonlit Otter."
    finally:
        provider.shutdown()
