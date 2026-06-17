"""memory_governor/adapters/holographic.py — clean-room local SQLite adapter.

This adapter intentionally does not copy the existing HRR/numpy Holographic
implementation. V1 is a small profile-local SQLite store that satisfies the
memory_governor adapter contract and can be benchmarked before richer vector
semantics are considered.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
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


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS holographic_entries (
    entry_id TEXT PRIMARY KEY,
    entry_type TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL,
    labels_json TEXT NOT NULL DEFAULT '{}',
    authority_tier TEXT NOT NULL DEFAULT 'LOW',
    trust_score REAL NOT NULL DEFAULT 0.5,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class HolographicAdapter(BaseMemoryAdapter):
    """Profile-local SQLite memory adapter for Holographic experiments."""

    SOURCE_ID = "holographic"

    def __init__(
        self,
        *,
        hermes_home: Optional[Path] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(hermes_home=hermes_home, config=config)
        self._db_path: Optional[Path] = None
        self._source = MemorySource(
            source_id=self.SOURCE_ID,
            display_name="Holographic SQLite Memory",
            locality=StorageLocality.LOCAL_ONLY,
            identity_scope=["profile", "workspace", "session"],
            recall_modes=[RecallMode.TOOL_SEARCH, RecallMode.TOOL_PROFILE],
            write_classes=["add", "replace", "remove"],
            maintenance=[
                MaintenanceCapability.LIST,
                MaintenanceCapability.DELETE,
                MaintenanceCapability.EXPLAIN,
            ],
            provenance_shape=ProvenanceShape.UNKNOWN,
            secret_refs=False,
            adapter_priority=5,
            write_gate=WriteGate.ALLOW,
            notes="Clean-room local SQLite adapter; no HRR/vector/FTS code in v1.",
        )
        self._capability = ProviderCapability(
            provider_id=self.SOURCE_ID,
            version="1",
            source=self._source,
            features=["sqlite", "profile_local", "deterministic_order"],
            config_required=[],
            config_optional={"db_path": None, "default_trust": 0.5},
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

    def _resolve_db_path(self) -> Optional[Path]:
        if self._hermes_home is None:
            return None
        root = Path(self._hermes_home).expanduser().resolve()
        configured_db_path = self._config.get("db_path")
        if configured_db_path:
            raw = Path(str(configured_db_path)).expanduser()
            candidate = raw if raw.is_absolute() else root / raw
        else:
            candidate = root / "memory_governor" / "holographic" / "holographic.db"
        resolved = candidate.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError("holographic db_path must resolve under hermes_home") from exc
        return resolved

    @staticmethod
    def _escape_like_literal(text: str) -> str:
        return (
            text
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )

    def initialize(self) -> bool:
        self._db_path = self._resolve_db_path()
        if self._db_path is None:
            self._available = False
            return False

        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._db_path) as conn:
            conn.executescript(_SCHEMA)
            conn.commit()
        self._available = True
        return True

    def _connect(self) -> sqlite3.Connection:
        if self._db_path is None:
            raise RuntimeError("HolographicAdapter is not initialized")
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _row_to_entry(self, row: sqlite3.Row) -> Dict[str, Any]:
        labels_raw = row["labels_json"] or "{}"
        try:
            labels = json.loads(labels_raw)
        except json.JSONDecodeError:
            labels = {}
        if not isinstance(labels, dict):
            labels = {}
        return {
            "entry_id": row["entry_id"],
            "entry_type": row["entry_type"],
            "title": row["title"],
            "body": row["body"],
            "labels": labels,
            "authority_tier": row["authority_tier"],
            "trust_score": row["trust_score"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "source_id": self.SOURCE_ID,
        }

    def search(self, query: str, *, limit: int = 10) -> List[Dict[str, Any]]:
        if not self._available:
            return []
        query = str(query).strip().lower()
        if not query:
            return []
        limit = max(1, min(int(limit), 500))
        pattern = f"%{self._escape_like_literal(query)}%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM holographic_entries
                WHERE lower(title) LIKE ? ESCAPE '\\' OR lower(body) LIKE ? ESCAPE '\\'
                ORDER BY created_at ASC, entry_id ASC
                LIMIT ?
                """,
                (pattern, pattern, limit),
            ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def list_entries(self, *, limit: int = 100, entry_type: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self._available:
            return []
        limit = max(1, min(int(limit), 500))
        with self._connect() as conn:
            if entry_type is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM holographic_entries
                    WHERE entry_type = ?
                    ORDER BY created_at ASC, entry_id ASC
                    LIMIT ?
                    """,
                    (str(entry_type), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM holographic_entries
                    ORDER BY created_at ASC, entry_id ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def write(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        if not self._available:
            return {"ok": False, "error": "Adapter not available", "entry_id": None}
        body = str(entry.get("body", ""))
        entry_id = str(entry.get("entry_id") or f"holographic:{uuid.uuid4().hex[:12]}")
        now = _iso_now()
        labels = entry.get("labels", {})
        if not isinstance(labels, dict):
            labels = {}
        default_trust = float(self._config.get("default_trust", 0.5))
        trust_score = float(entry.get("trust_score", default_trust))
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at FROM holographic_entries WHERE entry_id = ?",
                (entry_id,),
            ).fetchone()
            created_at = existing["created_at"] if existing else now
            conn.execute(
                """
                INSERT OR REPLACE INTO holographic_entries (
                    entry_id, entry_type, title, body, labels_json,
                    authority_tier, trust_score, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    str(entry.get("entry_type", "")),
                    str(entry.get("title", "")),
                    body,
                    json.dumps(labels, sort_keys=True),
                    str(entry.get("authority_tier", "LOW")),
                    trust_score,
                    created_at,
                    now,
                ),
            )
            conn.commit()
        return {"ok": True, "entry_id": entry_id, "action": "replace" if existing else "add"}

    def delete(self, entry_id: str) -> Dict[str, Any]:
        if not self._available:
            return {"ok": False, "error": "Adapter not available", "entry_id": entry_id}
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM holographic_entries WHERE entry_id = ?",
                (entry_id,),
            )
            conn.commit()
            deleted = cur.rowcount
        if deleted:
            return {"ok": True, "entry_id": entry_id, "action": "delete"}
        return {"ok": False, "error": "entry_id not found", "entry_id": entry_id}

    def readback(self, entry_id: str) -> Optional[Dict[str, Any]]:
        if not self._available:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM holographic_entries WHERE entry_id = ?",
                (entry_id,),
            ).fetchone()
        return self._row_to_entry(row) if row else None
