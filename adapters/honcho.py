"""memory_governor/adapters/honcho.py — conservative Honcho adapter.

The v1 adapter is deliberately read-only by default. It never assumes a live/default
workspace or peers: an explicit identity tuple is required, and the default HTTP
client only probes existing local Honcho resources before enabling search.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from memory_governor.adapters import BaseMemoryAdapter
from memory_governor.schemas.capability import (
    MemorySource,
    ProvenanceShape,
    ProviderCapability,
    RecallMode,
    StorageLocality,
    WriteGate,
)

logger = logging.getLogger(__name__)


class _NoRedirectHandler(HTTPRedirectHandler):
    """urllib handler that fails closed instead of following redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, D401 - urllib API
        return None


def _validate_loopback_base_url(base_url: str) -> str:
    raw_base_url = str(base_url or "").strip()
    parsed = urlparse(raw_base_url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Honcho base_url must use HTTP(S)")
    if (
        "@" in parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Honcho base_url must not include userinfo, path, query, or fragment")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Honcho base_url must include a loopback host")
    if host != "localhost":
        try:
            address = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError("Honcho base_url must use a loopback host") from exc
        if not address.is_loopback:
            raise ValueError("Honcho base_url must use a loopback host")
    return raw_base_url.rstrip("/")


class HonchoHttpClient:
    """Minimal read-only HTTP client for local/self-hosted Honcho v3."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8001",
        api_prefix: str = "/v3",
        timeout_seconds: float = 10.0,
    ) -> None:
        self._base_url = _validate_loopback_base_url(str(base_url or "http://127.0.0.1:8001"))
        prefix = str(api_prefix or "/v3").strip()
        if not prefix.startswith("/"):
            prefix = "/" + prefix
        self._api_prefix = prefix.rstrip("/")
        self._timeout_seconds = max(0.1, float(timeout_seconds))
        self._opener = build_opener(ProxyHandler({}), _NoRedirectHandler())
        self.requests: List[Dict[str, Any]] = []

    def _url(self, path: str, query: Optional[Dict[str, str]] = None) -> str:
        url = self._base_url + path
        if query:
            url += "?" + urlencode(query)
        return url

    def _request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        body = None
        headers = {"Accept": "application/json"}
        request_record: Dict[str, Any] = {"method": method, "path": path}
        if payload is not None:
            body_text = json.dumps(payload, sort_keys=True)
            body = body_text.encode("utf-8")
            headers["Content-Type"] = "application/json"
            request_record["body_keys"] = sorted(str(key) for key in payload.keys())
            request_record["body_sha256_16"] = hashlib.sha256(body_text.encode("utf-8")).hexdigest()[:16]
        self.requests.append(request_record)
        request = Request(self._url(path), data=body, headers=headers, method=method)
        try:
            with self._opener.open(request, timeout=self._timeout_seconds) as response:
                raw = response.read()
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"Honcho HTTP {method} {path} failed: {exc}") from exc
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Honcho HTTP {method} {path} returned non-JSON") from exc

    @staticmethod
    def _quote_path(value: str) -> str:
        return quote(str(value), safe="")

    def _api_path(self, workspace: str, *parts: str) -> str:
        quoted = [self._quote_path(workspace), *(self._quote_path(part) for part in parts)]
        return "/".join([self._api_prefix, "workspaces", *quoted])

    def _peer_card(self, *, workspace: str, peer_id: str) -> Optional[List[str]]:
        payload = self._request(
            "GET",
            self._api_path(workspace, "peers", peer_id, "card"),
        )
        if not isinstance(payload, dict):
            return None
        peer_card = payload.get("peer_card")
        if peer_card is None:
            return None
        if not isinstance(peer_card, list) or not all(isinstance(item, str) for item in peer_card):
            return None
        return peer_card

    def probe_identity(self, *, workspace: str, user_peer_id: str, assistant_peer_id: str) -> None:
        health = self._request("GET", "/health")
        if not isinstance(health, dict) or health.get("status") != "ok":
            raise RuntimeError("Honcho health check did not return status=ok")
        missing_cards = [
            peer_id
            for peer_id in (user_peer_id, assistant_peer_id)
            if self._peer_card(workspace=workspace, peer_id=peer_id) is None
        ]
        if missing_cards:
            raise RuntimeError("Honcho peer card probe failed for: " + ", ".join(missing_cards))

    def search(
        self,
        query: str,
        *,
        limit: int,
        workspace: str,
        user_peer_id: str,
        assistant_peer_id: str,
    ) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        results: List[Dict[str, Any]] = []
        for peer_id in (user_peer_id, assistant_peer_id):
            payload = self._request(
                "POST",
                self._api_path(workspace, "peers", peer_id, "search"),
                {"query": str(query), "limit": limit, "filters": {}},
            )
            if not isinstance(payload, list):
                continue
            for item in payload:
                if not isinstance(item, dict):
                    continue
                metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
                merged = dict(item)
                merged_metadata = dict(metadata)
                merged_metadata.setdefault("peer_id", item.get("peer_id", peer_id))
                merged_metadata.setdefault("workspace_id", item.get("workspace_id", workspace))
                if item.get("session_id") is not None:
                    merged_metadata.setdefault("session_id", item.get("session_id"))
                merged["metadata"] = merged_metadata
                results.append(merged)
        return results[:limit]

    def prepare_benchmark_session(
        self,
        *,
        workspace: str,
        user_peer_id: str,
        assistant_peer_id: str,
        session_id: str,
        metadata: Dict[str, Any],
    ) -> None:
        disabled_configuration = {
            "reasoning": {"enabled": False},
            "peer_card": {"use": False, "create": False},
            "summary": {"enabled": False},
            "dream": {"enabled": False},
        }
        self._request(
            "GET",
            "/health",
        )
        self._request(
            "POST",
            self._api_collection_path("workspaces"),
            {"id": workspace, "metadata": {**metadata, "resource": "workspace"}, "configuration": disabled_configuration},
        )
        for role, peer_id in (("user", user_peer_id), ("assistant", assistant_peer_id)):
            self._request(
                "POST",
                self._api_path(workspace, "peers"),
                {"id": peer_id, "metadata": {**metadata, "resource": "peer", "peer_role": role}, "configuration": {}},
            )
        self._request(
            "POST",
            self._api_path(workspace, "sessions"),
            {
                "id": session_id,
                "metadata": {**metadata, "resource": "session"},
                "peers": {
                    user_peer_id: {"observe_me": False, "observe_others": False},
                    assistant_peer_id: {"observe_me": False, "observe_others": False},
                },
                "configuration": disabled_configuration,
            },
        )

    def write_entry(
        self,
        *,
        entry: Dict[str, Any],
        workspace: str,
        user_peer_id: str,
        assistant_peer_id: str,
        session_id: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        labels = entry.get("labels") if isinstance(entry.get("labels"), dict) else {}
        # Accept body_sha256 (from redaction pipeline) as a stand-in for body.
        # This lets the benchmark pipeline write a SHA-256 digest to Honcho so the
        # raw original text never leaves the benchmark process.
        body = str(entry.get("body") or "")
        if not body and "body_sha256" in entry:
            body = str(entry["body_sha256"])
        messages = [{
            "content": body,
            "peer_id": user_peer_id,
            "metadata": {
                **metadata,
                **labels,
                "entry_type": str(entry.get("entry_type") or labels.get("entry_type") or "task_state"),
                "title": str(entry.get("title") or ""),
            },
            "configuration": {"reasoning": {"enabled": False}},
        }]
        payload = self._request(
            "POST",
            self._api_path(workspace, "sessions", session_id, "messages"),
            {"messages": messages},
        )
        if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
            raise RuntimeError("Honcho message create did not return a created message")
        return payload[0]

    def readback_entry(self, *, entry_id: str, workspace: str, session_id: str) -> Optional[Dict[str, Any]]:
        payload = self._request(
            "GET",
            self._api_path(workspace, "sessions", session_id, "messages", entry_id),
        )
        return payload if isinstance(payload, dict) else None

    def search_session(
        self,
        *,
        workspace: str,
        session_id: str,
        query: str,
        limit: int,
    ) -> List[Dict[str, Any]]:
        payload = self._request(
            "POST",
            self._api_path(workspace, "sessions", session_id, "search"),
            {"query": str(query), "limit": max(1, min(int(limit), 100)), "filters": {}},
        )
        if not isinstance(payload, list):
            return []
        return [item for item in payload if isinstance(item, dict)]

    def _api_collection_path(self, *parts: str) -> str:
        quoted = [self._quote_path(part) for part in parts]
        return "/".join([self._api_prefix, *quoted])


class HonchoAdapter(BaseMemoryAdapter):
    """Conservative Honcho memory adapter.

    Requires an explicit ``workspace`` + ``user_peer_id`` +
    ``assistant_peer_id`` identity tuple. Without all three, initialization
    fails closed and search returns no results. A dependency-injected client is
    accepted for tests and future real-client parity work; no ambient client is
    created by default.
    """

    SOURCE_ID = "honcho"
    _REQUIRED_IDENTITY_KEYS = ("workspace", "user_peer_id", "assistant_peer_id")
    _APPROVED_BENCHMARK_CANONICAL_ENTRIES = {
        "e_codename": {
            "entry_type": "task_state",
            "authority_tier": "LOW",
            "title_sha256": "16063e1c3502fbb56f208b36b82ac482a5ef76b88480190300cb1cc57e766522",
            "body_sha256": "b6b584264f042a225c1720353c9947d8f23ceee286d13f56568e6e166077e4d1",
        },
        "e_snack": {
            "entry_type": "task_state",
            "authority_tier": "LOW",
            "title_sha256": "9e83c98b4ae31b6d09c420a71df1e26ab0da56c2017034ef33b41c443d25c9f8",
            "body_sha256": "cfde257edba0bdab2272bff3fa0b9abcf2a9cbc4fb2d1c74cc5538ab180271be",
        },
    }

    def __init__(
        self,
        *,
        hermes_home: Optional[Path] = None,
        config: Optional[Dict[str, Any]] = None,
        client: Optional[Any] = None,
    ) -> None:
        super().__init__(hermes_home=hermes_home, config=config)
        self._client = client
        self._last_error = ""
        self._approved_benchmark_fixture_ids = set(self._APPROVED_BENCHMARK_CANONICAL_ENTRIES)
        self._approved_benchmark_written_fixture_ids: set[str] = set()
        self._approved_benchmark_max_records = 0
        self._approved_benchmark_write = self._is_approved_benchmark_write_config()
        features = [
            "explicit_identity",
            "fake_client_tested",
            "read_only_default",
            "read_only_http_client",
        ]
        config_optional: Dict[str, Any] = {
            "mode": "read_only",
            "base_url": "http://127.0.0.1:8001",
            "api_prefix": "/v3",
            "timeout_seconds": 10,
        }
        if self._approved_benchmark_write:
            features.extend([
                "approved_benchmark_write",
                "readback_verified_writes",
                "isolated_benchmark_session",
            ])
            config_optional.update({
                "write_gate": "allow_approved_benchmark",
                "benchmark_scope": "mgov_honcho_tiny_smoke | mgov_honcho_holographic_tiny_smoke",
                "retention_policy": "retain",
                "approval_artifact_sha256_16": "<16 hex chars>",
                "approval_artifact_path": "<path to approval artifact>",
                "session_id": "memory-bench-...",
            })
        self._source = MemorySource(
            source_id=self.SOURCE_ID,
            display_name="Honcho",
            locality=StorageLocality.SELF_HOSTED if self._approved_benchmark_write else StorageLocality.CLOUD,
            identity_scope=["workspace", "user", "assistant", "session"],
            recall_modes=[
                RecallMode.TOOL_SEARCH,
                RecallMode.TOOL_PROFILE,
                RecallMode.PREFETCH,
            ],
            write_classes=["TASK_STATE"] if self._approved_benchmark_write else [],
            maintenance=[],
            provenance_shape=ProvenanceShape.MESSAGES_AND_SESSION_CONTEXT,
            secret_refs=False,
            adapter_priority=10,
            write_gate=WriteGate.ALLOW if self._approved_benchmark_write else WriteGate.STAGE,
            notes=(
                "Approved benchmark write mode: explicit H4 tiny-smoke identity, "
                "operator approval hash, isolated session, and readback verification required."
                if self._approved_benchmark_write
                else "Conservative Honcho adapter: explicit identity required; "
                "writes staged/refused by default; unsupported maintenance is not advertised."
            ),
        )
        self._capability = ProviderCapability(
            provider_id=self.SOURCE_ID,
            version="1",
            source=self._source,
            features=features,
            config_required=list(self._REQUIRED_IDENTITY_KEYS),
            config_optional=config_optional,
        )

    def _is_approved_benchmark_write_config(self) -> bool:
        approval_hash = str(self._config.get("approval_artifact_sha256_16") or "").lower()
        base_url = str(self._config.get("base_url") or "http://127.0.0.1:8001")
        try:
            _validate_loopback_base_url(base_url)
        except ValueError:
            return False
        return (
            str(self._config.get("mode") or "") == "approved_benchmark_write"
            and str(self._config.get("write_gate") or "") == "allow_approved_benchmark"
            and str(self._config.get("benchmark_scope") or "")
            in {"mgov_honcho_tiny_smoke", "mgov_honcho_holographic_tiny_smoke"}
            and str(self._config.get("retention_policy") or "") == "retain"
            and str(self._config.get("workspace") or "") == "memory-bench"
            and str(self._config.get("user_peer_id") or "") == "memory-bench-user"
            and str(self._config.get("assistant_peer_id") or "") == "memory-bench-assistant"
            and str(self._config.get("session_id") or "").startswith("memory-bench-")
            and len(approval_hash) == 16
            and all(ch in "0123456789abcdef" for ch in approval_hash)
            and self._approval_artifact_matches_config(approval_hash)
        )

    def _approval_artifact_matches_config(self, approval_hash: str) -> bool:
        raw_path = str(self._config.get("approval_artifact_path") or "").strip()
        if not raw_path:
            return False
        try:
            path = Path(raw_path).expanduser().resolve()
            text = path.read_text(encoding="utf-8")
            payload = json.loads(text)
        except (OSError, json.JSONDecodeError, RuntimeError):
            return False
        if not isinstance(payload, dict):
            return False
        if hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] != approval_hash:
            return False
        expected = {
            "schema_version": "memory-bench-honcho-approval/v0",
            "scope": str(self._config.get("benchmark_scope") or ""),
            "workspace": "memory-bench",
            "user_peer_id": "memory-bench-user",
            "assistant_peer_id": "memory-bench-assistant",
            "retention_policy": "retain",
        }
        if any(payload.get(key) != value for key, value in expected.items()):
            return False
        datasets = payload.get("datasets")
        if not isinstance(datasets, list) or "tiny_fixture" not in {str(item) for item in datasets}:
            return False
        max_records = payload.get("max_records")
        if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 3:
            return False
        expires_at = payload.get("expires_at")
        if expires_at is not None:
            if not isinstance(expires_at, str) or not expires_at.strip():
                return False
            try:
                expires = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            except ValueError:
                return False
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if expires <= datetime.now(timezone.utc):
                return False
        self._approved_benchmark_max_records = max_records
        allowed_operations = payload.get("allowed_operations")
        required_operations = {
            "probe",
            "create_workspace",
            "create_peer",
            "create_session",
            "mgov_write_entry",
            "mgov_readback",
            "mgov_search",
        }
        if not isinstance(allowed_operations, list):
            return False
        if required_operations.difference({str(item) for item in allowed_operations}):
            return False
        return True

    def _approved_benchmark_labels_allowed(self, labels: Dict[str, Any], *, sensitivity: str) -> tuple[bool, str, str]:
        fixture_id = str(labels.get("fixture_id") or "").strip()
        max_writes = min(self._approved_benchmark_max_records, len(self._approved_benchmark_fixture_ids))
        if str(labels.get("memory_class") or "").upper() != "TASK_STATE":
            return False, fixture_id, "honcho_approved_benchmark_requires_task_state"
        if str(sensitivity or "NORMAL").upper() != "NORMAL":
            return False, fixture_id, "honcho_approved_benchmark_requires_normal_sensitivity"
        if str(labels.get("benchmark_scope") or "") != str(self._config.get("benchmark_scope") or ""):
            return False, fixture_id, "honcho_approved_benchmark_scope_mismatch"
        if fixture_id not in self._approved_benchmark_fixture_ids:
            return False, fixture_id, "honcho_approved_benchmark_fixture_not_allowed"
        if fixture_id in self._approved_benchmark_written_fixture_ids:
            return False, fixture_id, "honcho_approved_benchmark_fixture_already_written"
        if max_writes < 1 or len(self._approved_benchmark_written_fixture_ids) >= max_writes:
            return False, fixture_id, "honcho_approved_benchmark_record_limit_exceeded"
        return True, fixture_id, ""

    def _approved_benchmark_entry_allowed(
        self,
        entry: Dict[str, Any],
        labels: Dict[str, Any],
        *,
        sensitivity: str,
    ) -> tuple[bool, str, str]:
        allowed, fixture_id, reason = self._approved_benchmark_labels_allowed(labels, sensitivity=sensitivity)
        if not allowed:
            return allowed, fixture_id, reason
        expected = self._APPROVED_BENCHMARK_CANONICAL_ENTRIES.get(fixture_id)
        if expected is None:
            return False, fixture_id, "honcho_approved_benchmark_fixture_not_allowed"
        if str(entry.get("entry_type") or "").lower() != str(expected["entry_type"]):
            return False, fixture_id, "honcho_approved_benchmark_entry_type_mismatch"
        if str(entry.get("authority_tier") or "").upper() != str(expected["authority_tier"]):
            return False, fixture_id, "honcho_approved_benchmark_authority_tier_mismatch"
        title_sha256 = hashlib.sha256(str(entry.get("title") or "").encode("utf-8")).hexdigest()
        if title_sha256 != str(expected["title_sha256"]):
            return False, fixture_id, "honcho_approved_benchmark_title_hash_mismatch"
        # When the redaction pipeline ran, body was removed (or empty) and body_sha256
        # was stored in labels as _bench_body_sha256. Check labels first, then fall back
        # to entry-level body_sha256, then compute from body.
        body_sha256_from_labels = str(labels.get("_bench_body_sha256") or labels.get("body_sha256") or "")
        if body_sha256_from_labels:
            body_sha256 = body_sha256_from_labels
        elif "body_sha256" in entry:
            body_sha256 = str(entry["body_sha256"])
        else:
            body_sha256 = hashlib.sha256(str(entry.get("body") or "").encode("utf-8")).hexdigest()
        if body_sha256 != str(expected["body_sha256"]):
            return False, fixture_id, "honcho_approved_benchmark_body_hash_mismatch"
        return True, fixture_id, ""

    def allows_approved_benchmark_write(self, proposal: Any) -> bool:
        """Return whether a proposal is inside the explicitly approved tiny smoke."""
        if not self._approved_benchmark_write:
            return False
        labels = getattr(proposal, "labels", {})
        if not isinstance(labels, dict):
            return False
        entry = {
            "entry_type": getattr(proposal, "entry_type", ""),
            "title": getattr(proposal, "title", ""),
            "body": getattr(proposal, "body", ""),
            "authority_tier": getattr(proposal, "authority_tier", ""),
        }
        # When the redaction pipeline ran, body was removed and body_sha256
        # was stored in labels. Surface it here so _approved_benchmark_entry_allowed
        # can verify the hash without recomputing from an empty body.
        for key in ("body_sha256", "_bench_body_sha256"):
            if key in labels:
                entry["body_sha256"] = labels[key]
                break
        allowed, _fixture_id, _reason = self._approved_benchmark_entry_allowed(
            entry,
            labels,
            sensitivity=str(getattr(proposal, "sensitivity", "NORMAL") or "NORMAL"),
        )
        return allowed

    def _benchmark_metadata(self) -> Dict[str, Any]:
        benchmark_scope = str(self._config.get("benchmark_scope") or "")
        return {
            "scope": benchmark_scope,
            "benchmark_scope": benchmark_scope,
            "retention_policy": "retain",
            "approval_artifact_sha256_16": str(self._config.get("approval_artifact_sha256_16") or ""),
            "session_id": str(self._config.get("session_id") or ""),
            "provider": "memory_governor",
        }

    @property
    def source_id(self) -> str:
        return self.SOURCE_ID

    @property
    def display_name(self) -> str:
        return self._source.display_name

    @property
    def capability(self) -> ProviderCapability:
        return self._capability

    def initialize(self) -> bool:
        missing = [key for key in self._REQUIRED_IDENTITY_KEYS if not self._config.get(key)]
        if missing:
            self._last_error = "missing required Honcho identity: " + ", ".join(missing)
            self._available = False
            return False
        if self._client is None:
            try:
                timeout_seconds = float(self._config.get("timeout_seconds", 10))
            except (TypeError, ValueError) as exc:
                self._last_error = f"invalid Honcho timeout_seconds: {exc}"
                self._available = False
                return False
            self._client = HonchoHttpClient(
                base_url=str(self._config.get("base_url") or "http://127.0.0.1:8001"),
                api_prefix=str(self._config.get("api_prefix") or "/v3"),
                timeout_seconds=timeout_seconds,
            )
        probe = getattr(self._client, "probe_identity", None)
        if self._approved_benchmark_write:
            prepare = getattr(self._client, "prepare_benchmark_session", None)
            if callable(prepare):
                try:
                    prepare(
                        workspace=str(self._config["workspace"]),
                        user_peer_id=str(self._config["user_peer_id"]),
                        assistant_peer_id=str(self._config["assistant_peer_id"]),
                        session_id=str(self._config["session_id"]),
                        metadata=self._benchmark_metadata(),
                    )
                except Exception as exc:
                    self._last_error = f"honcho approved benchmark session prepare failed: {exc}"
                    self._available = False
                    return False
        elif callable(probe):
            try:
                probe(
                    workspace=str(self._config["workspace"]),
                    user_peer_id=str(self._config["user_peer_id"]),
                    assistant_peer_id=str(self._config["assistant_peer_id"]),
                )
            except Exception as exc:
                self._last_error = f"honcho read-only probe failed: {exc}"
                self._available = False
                return False
        self._available = True
        self._last_error = ""
        return True

    def supports_readback(self) -> bool:
        """Return whether adapter-level readback is supported by this v1 client."""
        if not self._approved_benchmark_write or self._client is None:
            return False
        client_flag = getattr(self._client, "supports_readback", None)
        if client_flag is False:
            return False
        return callable(getattr(self._client, "readback_entry", None))

    def search(self, query: str, *, limit: int = 10) -> List[Dict[str, Any]]:
        if not self._available or self._client is None:
            return []
        try:
            if self._approved_benchmark_write and callable(getattr(self._client, "search_session", None)):
                raw_results = self._client.search_session(
                    workspace=str(self._config["workspace"]),
                    session_id=str(self._config["session_id"]),
                    query=query,
                    limit=limit,
                )
            else:
                raw_results = self._client.search(
                    query,
                    limit=limit,
                    workspace=str(self._config["workspace"]),
                    user_peer_id=str(self._config["user_peer_id"]),
                    assistant_peer_id=str(self._config["assistant_peer_id"]),
                )
        except Exception as exc:
            self._available = False
            self._last_error = f"honcho search failed: {exc}"
            logger.warning("Honcho search failed; marking adapter unavailable: %s", exc)
            return []
        return [self._normalize_search_result(item, index=i) for i, item in enumerate(raw_results or [])]

    def _normalize_search_result(self, item: Any, *, index: int) -> Dict[str, Any]:
        if isinstance(item, dict):
            raw = item
        else:
            raw = {
                "id": getattr(item, "id", ""),
                "content": getattr(item, "content", getattr(item, "body", "")),
                "metadata": getattr(item, "metadata", {}),
            }
        metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        entry_id = str(
            raw.get("id")
            or raw.get("entry_id")
            or raw.get("memory_id")
            or f"honcho:{index}"
        )
        body = str(raw.get("content") or raw.get("body") or raw.get("text") or "")
        labels = {"provider": "honcho"}
        labels.update(metadata)
        return {
            "entry_id": entry_id,
            "source_id": self.SOURCE_ID,
            "entry_type": str(raw.get("entry_type") or metadata.get("entry_type") or "profile_fact"),
            "title": str(raw.get("title") or metadata.get("title") or f"Honcho memory {entry_id}"),
            "body": body,
            "labels": labels,
            "authority_tier": str(raw.get("authority_tier") or "MEDIUM"),
        }

    def list_entries(self, *, limit: int = 100, entry_type: Optional[str] = None) -> List[Dict[str, Any]]:
        return []

    def write(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        if not self._approved_benchmark_write:
            return {
                "ok": False,
                "entry_id": None,
                "action": "refuse",
                "reason": "honcho_write_not_enabled_by_memory_governor_v1",
            }
        if not self._available or self._client is None:
            return {
                "ok": False,
                "entry_id": None,
                "action": "refuse",
                "reason": "honcho_adapter_not_available",
            }
        write_entry = getattr(self._client, "write_entry", None)
        if not callable(write_entry):
            return {
                "ok": False,
                "entry_id": None,
                "action": "refuse",
                "reason": "honcho_client_write_entry_not_supported",
            }
        entry_labels = entry.get("labels") if isinstance(entry.get("labels"), dict) else {}
        allowed, fixture_id, reason = self._approved_benchmark_entry_allowed(
            entry,
            entry_labels,
            sensitivity=str(entry_labels.get("sensitivity") or entry.get("sensitivity") or "NORMAL"),
        )
        if not allowed:
            return {
                "ok": False,
                "entry_id": None,
                "action": "refuse",
                "reason": reason,
            }
        try:
            created = write_entry(
                entry=entry,
                workspace=str(self._config["workspace"]),
                user_peer_id=str(self._config["user_peer_id"]),
                assistant_peer_id=str(self._config["assistant_peer_id"]),
                session_id=str(self._config["session_id"]),
                metadata={
                    **self._benchmark_metadata(),
                    **(entry.get("labels") if isinstance(entry.get("labels"), dict) else {}),
                },
            )
        except Exception as exc:
            self._last_error = f"honcho approved benchmark write failed: {exc}"
            return {
                "ok": False,
                "entry_id": None,
                "action": "refuse",
                "reason": self._last_error,
            }
        if not isinstance(created, dict):
            created = {}
        entry_id = str(created.get("id") or created.get("entry_id") or created.get("message_id") or "")
        if not entry_id:
            return {
                "ok": False,
                "entry_id": None,
                "action": "refuse",
                "reason": "honcho_approved_benchmark_write_missing_entry_id",
            }
        self._approved_benchmark_written_fixture_ids.add(fixture_id)
        return {
            "ok": True,
            "entry_id": entry_id,
            "action": "written_live_approved",
        }

    def delete(self, entry_id: str) -> Dict[str, Any]:
        return {
            "ok": False,
            "entry_id": entry_id,
            "action": "refuse",
            "reason": "honcho_delete_not_supported_by_memory_governor_v1",
        }

    def readback(self, entry_id: str) -> Optional[Dict[str, Any]]:
        if not self.supports_readback() or self._client is None:
            return None
        readback_entry = getattr(self._client, "readback_entry", None)
        if not callable(readback_entry):
            return None
        raw = readback_entry(
            entry_id=entry_id,
            workspace=str(self._config["workspace"]),
            session_id=str(self._config["session_id"]),
        )
        if raw is None:
            return None
        return self._normalize_search_result(raw, index=0)
