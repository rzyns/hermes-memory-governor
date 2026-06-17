"""memory_governor/adapters/local_fixture.py — deterministic local adapter.

A test-friendly memory adapter that stores entries in an in-memory dict with
optional JSONL persistence. No external dependencies; deterministic search,
list, write, and readback suitable for fixture-based tests.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from memory_governor.adapters import BaseMemoryAdapter
from memory_governor.schemas.capability import (
    MaintenanceCapability,
    MemorySource,
    ProvenanceShape,
    ProviderCapability,
    RecallMode,
    StorageLocality,
    WriteGate,
)

logger = logging.getLogger(__name__)


@dataclass
class _FixtureEntry:
    """Internal entry record for the fixture adapter."""
    entry_id: str
    entry_type: str = ""
    title: str = ""
    body: str = ""
    labels: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    source_id: str = "local_fixture"
    authority_tier: str = "LOW"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "entry_type": self.entry_type,
            "title": self.title,
            "body": self.body,
            "labels": self.labels,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "source_id": self.source_id,
            "authority_tier": self.authority_tier,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "_FixtureEntry":
        return cls(
            entry_id=d["entry_id"],
            entry_type=d.get("entry_type", ""),
            title=d.get("title", ""),
            body=d.get("body", ""),
            labels=dict(d.get("labels", {})),
            created_at=d.get("created_at", ""),
            updated_at=d.get("updated_at", ""),
            source_id=d.get("source_id", "local_fixture"),
            authority_tier=d.get("authority_tier", "LOW"),
        )


class LocalFixtureAdapter(BaseMemoryAdapter):
    """In-memory + optional JSONL fixture adapter.

    Designed for deterministic tests and local-only use. Supports full
    CRUD-like operations (search, list, write, readback) with optional
    persistence to a JSONL file under ``hermes_home``.
    """

    SOURCE_ID: str = "local_fixture"

    def __init__(
        self, *,
        hermes_home: Optional[Path] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(hermes_home=hermes_home, config=config)
        self._store: Dict[str, _FixtureEntry] = {}
        self._lock = threading.Lock()
        self._seq = 0
        self._persist_path: Optional[Path] = None
        self._source = MemorySource(
            source_id=self.SOURCE_ID,
            display_name="Local Fixture Store",
            locality=StorageLocality.LOCAL_ONLY,
            identity_scope=["session"],
            recall_modes=[
                RecallMode.PREFETCH,
                RecallMode.TOOL_SEARCH,
                RecallMode.TOOL_PROFILE,
            ],
            write_classes=["add", "replace", "remove"],
            maintenance=[
                MaintenanceCapability.DELETE,
                MaintenanceCapability.SUPERSEDE,
                MaintenanceCapability.LIST,
                MaintenanceCapability.EXPLAIN,
            ],
            provenance_shape=ProvenanceShape.UNKNOWN,
            secret_refs=False,
            adapter_priority=1,
            write_gate=WriteGate.ALLOW,
            notes="Deterministic in-memory fixture store for tests; optional JSONL persistence.",
        )
        self._capability = ProviderCapability(
            provider_id=self.SOURCE_ID,
            version="1",
            source=self._source,
            features=["deterministic", "jsonl_persistence", "thread_safe"],
            config_required=[],
            config_optional={"persist": True},
        )

    @property
    def source_id(self) -> str:
        return self.SOURCE_ID

    @property
    def display_name(self) -> str:
        return self._source.display_name

    @property
    def capability(self) -> ProviderCapability:
        return self._capability

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> bool:
        """Set up store and optional persistence path."""
        if self._hermes_home is not None:
            persist = self._config.get("persist", True)
            if persist:
                self._persist_path = (
                    self._hermes_home
                    / "memory_governor"
                    / "local_fixture"
                    / "entries.jsonl"
                )
                self._persist_path.parent.mkdir(parents=True, exist_ok=True)
                self._load_from_disk()
        self._available = True
        return True

    # ------------------------------------------------------------------
    # Search / List
    # ------------------------------------------------------------------

    def search(self, query: str, *, limit: int = 10) -> List[Dict[str, Any]]:
        if not self._available:
            return []
        query_lower = query.lower()
        results: List[_FixtureEntry] = []
        with self._lock:
            for entry in self._store.values():
                haystack = f"{entry.title} {entry.body}".lower()
                if query_lower in haystack:
                    results.append(entry)
                if len(results) >= limit:
                    break
        return [e.to_dict() for e in results]

    def list_entries(self, *, limit: int = 100, entry_type: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self._available:
            return []
        with self._lock:
            values = list(self._store.values())
        if entry_type is not None:
            values = [e for e in values if e.entry_type == entry_type]
        values = values[:limit]
        return [e.to_dict() for e in values]

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def write(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Write or replace an entry. Returns ok=True and entry_id."""
        if not self._available:
            return {"ok": False, "error": "Adapter not available", "entry_id": None}

        now = _iso_now()
        with self._lock:
            explicit_id = entry.get("entry_id")
            if explicit_id and explicit_id in self._store:
                # update existing
                existing = self._store[explicit_id]
                updated = _FixtureEntry(
                    entry_id=explicit_id,
                    entry_type=entry.get("entry_type", existing.entry_type),
                    title=entry.get("title", existing.title),
                    body=entry.get("body", existing.body),
                    labels={**existing.labels, **entry.get("labels", {})},
                    created_at=existing.created_at,
                    updated_at=now,
                    source_id=self.SOURCE_ID,
                    authority_tier=entry.get("authority_tier", existing.authority_tier),
                )
                self._store[explicit_id] = updated
                self._maybe_persist()
                return {"ok": True, "entry_id": explicit_id, "action": "replace"}

            # create new
            self._seq += 1
            new_id = explicit_id or f"local_fixture:{self._seq}"
            new_entry = _FixtureEntry(
                entry_id=new_id,
                entry_type=entry.get("entry_type", ""),
                title=entry.get("title", ""),
                body=entry.get("body", ""),
                labels=dict(entry.get("labels", {})),
                created_at=now,
                updated_at=now,
                source_id=self.SOURCE_ID,
                authority_tier=entry.get("authority_tier", "LOW"),
            )
            self._store[new_id] = new_entry
            self._maybe_persist()
            return {"ok": True, "entry_id": new_id, "action": "add"}

    def readback(self, entry_id: str) -> Optional[Dict[str, Any]]:
        if not self._available:
            return None
        with self._lock:
            entry = self._store.get(entry_id)
        return entry.to_dict() if entry else None

    def delete(self, entry_id: str) -> Dict[str, Any]:
        """Remove an entry by id."""
        if not self._available:
            return {"ok": False, "error": "Adapter not available"}
        with self._lock:
            if entry_id in self._store:
                del self._store[entry_id]
                self._maybe_persist()
                return {"ok": True, "entry_id": entry_id, "action": "delete"}
            return {"ok": False, "error": "entry_id not found", "entry_id": entry_id}

    def atomic_supersede(self, old_entry_id: str, new_entry: Dict[str, Any]) -> Dict[str, Any]:
        """Atomically replace old_entry_id with new_entry under the adapter lock.

        This implementation guarantees fail-closed semantics:
        1. Snapshot the old entry before any mutation.
        2. Replace the old entry with the new entry.
        3. Read back the entry and verify it matches the expected content.
        4. If verification fails, restore the old snapshot under the same lock.
        5. Return ok=True ONLY if verification passes; otherwise ok=False.

        This means callers that receive ok=False can safely assume the old
        content is preserved (restored) and no replacement survives.
        """
        if not self._available:
            return {"ok": False, "error": "Adapter not available", "entry_id": None}
        now = _iso_now()
        with self._lock:
            old = self._store.get(old_entry_id)
            if old is None:
                # No old entry — treat as a fresh write
                self._seq += 1
                new_id = new_entry.get("entry_id") or f"local_fixture:{self._seq}"
                entry = _FixtureEntry(
                    entry_id=new_id,
                    entry_type=new_entry.get("entry_type", ""),
                    title=new_entry.get("title", ""),
                    body=new_entry.get("body", ""),
                    labels=dict(new_entry.get("labels", {})),
                    created_at=now,
                    updated_at=now,
                    source_id=self.SOURCE_ID,
                    authority_tier=new_entry.get("authority_tier", "LOW"),
                )
                self._store[new_id] = entry
                self._maybe_persist()
                # Readback verify the new entry
                if not self._verify_entry(entry):
                    del self._store[new_id]
                    self._maybe_persist()
                    return {
                        "ok": False,
                        "error": "Post-write readback verification failed for new entry",
                        "entry_id": None,
                    }
                return {"ok": True, "entry_id": new_id, "action": "add"}

            # Atomic replace: with snapshot + post-write readback verification + auto-restore
            try:
                # Snapshot old entry data for potential restore
                old_snapshot = _FixtureEntry(
                    entry_id=old.entry_id,
                    entry_type=old.entry_type,
                    title=old.title,
                    body=old.body,
                    labels=dict(old.labels),
                    created_at=old.created_at,
                    updated_at=old.updated_at,
                    source_id=old.source_id,
                    authority_tier=old.authority_tier,
                )
                new_id = new_entry.get("entry_id", old_entry_id)
                updated = _FixtureEntry(
                    entry_id=new_id,
                    entry_type=new_entry.get("entry_type", old.entry_type),
                    title=new_entry.get("title", old.title),
                    body=new_entry.get("body", old.body),
                    labels={**old.labels, **new_entry.get("labels", {})},
                    created_at=old.created_at,
                    updated_at=now,
                    source_id=self.SOURCE_ID,
                    authority_tier=new_entry.get("authority_tier", old.authority_tier),
                )
                self._store[new_id] = updated
                # If the new id differs, remove the old entry in the same lock scope
                if new_id != old_entry_id:
                    self._store.pop(old_entry_id, None)
                self._maybe_persist()

                # Post-write readback verification under the same lock
                if self._verify_entry(updated):
                    return {"ok": True, "entry_id": new_id, "action": "supersede"}

                # Verification FAILED — remove the replacement slot and restore only the
                # original entry id. When callers supplied an explicit new entry_id, leaving
                # old_snapshot under that new id would make a failed supersede visibly mutate
                # adapter state by duplicating the old entry.
                if new_id != old_entry_id:
                    self._store.pop(new_id, None)
                self._store[old_entry_id] = old_snapshot
                self._maybe_persist()
                return {
                    "ok": False,
                    "error": "Post-write readback verification failed; restored old entry.",
                    "entry_id": old_entry_id,
                }
            except Exception as exc:
                logger.warning("atomic_supersede failed for %s: %s", old_entry_id, exc)
                return {
                    "ok": False,
                    "error": f"atomic_supersede failed: {exc}",
                    "entry_id": old_entry_id,
                }

    def _verify_entry(self, expected: _FixtureEntry) -> bool:
        """Internal readback verification: check the entry exists in the store and matches expectations."""
        entry = self._store.get(expected.entry_id)
        if entry is None:
            return False
        if entry.body != expected.body:
            return False
        if entry.title != expected.title:
            return False
        return True

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_from_disk(self) -> None:
        if self._persist_path is None or not self._persist_path.exists():
            return
        try:
            with self._persist_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        entry = _FixtureEntry.from_dict(rec)
                        self._store[entry.entry_id] = entry
                        # track highest numeric seq from ids like local_fixture:42
                        m = re.match(r"^local_fixture:(\d+)$", entry.entry_id)
                        if m:
                            self._seq = max(self._seq, int(m.group(1)))
                    except Exception:
                        continue
        except Exception as exc:
            logger.warning("LocalFixtureAdapter load failed: %s", exc)

    def _maybe_persist(self) -> None:
        if self._persist_path is None:
            return
        try:
            with self._persist_path.open("w", encoding="utf-8") as f:
                for entry in self._store.values():
                    f.write(json.dumps(entry.to_dict(), ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            logger.warning("LocalFixtureAdapter persist failed: %s", exc)


def _iso_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
