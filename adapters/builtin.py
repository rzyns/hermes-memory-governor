"""memory_governor/adapters/builtin.py — Hermes built-in memory adapter.

Reads profile-local MEMORY.md and USER.md — high-authority, local-only
sources — and exposes them as structured entry records suitable for the
governor's search/list/readback pipeline.
"""
from __future__ import annotations

import logging
import re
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
class _BuiltinEntry:
    """Internal representation of a parsed built-in memory entry."""
    entry_id: str
    source_file: str  # "MEMORY.md" | "USER.md"
    title: str
    body: str
    tags: List[str] = field(default_factory=list)
    line_start: int = 0
    line_end: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "source_file": self.source_file,
            "title": self.title,
            "body": self.body,
            "tags": self.tags,
            "line_start": self.line_start,
            "line_end": self.line_end,
        }


class BuiltinMemoryAdapter(BaseMemoryAdapter):
    """Adapter for Hermes built-in local memory files (MEMORY.md, USER.md).

    Treats these files as **high-authority, local-only, curated** sources.
    The adapter is read-only from the governor perspective: writes to
    built-in memory are managed by the Hermes memory tool itself, not by
    this adapter, but the adapter still exposes a ``write`` method that
    returns a BLOCK result to satisfy the contract.
    """

    SOURCE_ID: str = "builtin"

    def __init__(
        self, *,
        hermes_home: Optional[Path] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(hermes_home=hermes_home, config=config)
        self._entries: List[_BuiltinEntry] = []
        self._source = MemorySource(
            source_id=self.SOURCE_ID,
            display_name="Hermes Built-in Memory",
            locality=StorageLocality.LOCAL_ONLY,
            identity_scope=["profile"],
            recall_modes=[
                RecallMode.SYSTEM_PROMPT_BLOCK,
                RecallMode.PREFETCH,
            ],
            write_classes=[],
            maintenance=[
                MaintenanceCapability.LIST,
            ],
            provenance_shape=ProvenanceShape.UNKNOWN,
            secret_refs=False,
            adapter_priority=0,
            write_gate=WriteGate.BLOCK,
            notes="Read-only from governor; writes are Hermes memory tool responsibility.",
        )
        self._capability = ProviderCapability(
            provider_id=self.SOURCE_ID,
            version="1",
            source=self._source,
            features=["prompt_snapshot", "bounded_store", "duplicate_prevention"],
            config_required=[],
            config_optional={"memory_cap": 2200, "user_cap": 1375},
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
        if self._hermes_home is None:
            # Fail soft: if no hermes_home we just become unavailable
            self._available = False
            return False
        memories_dir = self._hermes_home / "memories"
        if not memories_dir.is_dir():
            self._available = False
            return False

        # Parse both files into entries
        self._entries = []
        for fname in ("MEMORY.md", "USER.md"):
            fpath = memories_dir / fname
            if fpath.exists():
                try:
                    self._parse_file(fpath)
                except Exception as exc:
                    logger.warning("BuiltinMemoryAdapter failed to parse %s: %s", fpath, exc)
        self._available = True
        return True

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, *, limit: int = 10) -> List[Dict[str, Any]]:
        if not self._available:
            return []
        query_lower = query.lower()
        results: List[_BuiltinEntry] = []
        for entry in self._entries:
            # Simple keyword match across title, body, and tags
            haystack = f"{entry.title} {entry.body} {' '.join(entry.tags)}".lower()
            if query_lower in haystack:
                results.append(entry)
            if len(results) >= limit:
                break
        return [e.to_dict() for e in results]

    def list_entries(self, *, limit: int = 100, entry_type: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self._available:
            return []
        results = list(self._entries)
        if entry_type is not None:
            # entry_type maps to source_file filter for built-in
            results = [e for e in results if e.source_file.lower().replace(".md", "") == entry_type.lower()]
        results = results[:limit]
        return [e.to_dict() for e in results]

    # ------------------------------------------------------------------
    # Write (contract method — always BLOCK for built-in)
    # ------------------------------------------------------------------

    def write(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Built-in memory is read-only for the governor adapter."""
        return {
            "ok": False,
            "error": "Built-in memory is read-only at the adapter layer. Use Hermes memory tool directly.",
            "entry_id": None,
            "blocked_by": "capability",
        }

    def delete(self, entry_id: str) -> Dict[str, Any]:
        """Built-in memory is read-only for the governor adapter."""
        return {
            "ok": False,
            "error": "Built-in memory is read-only at the adapter layer. Use Hermes memory tool directly.",
            "entry_id": entry_id,
            "blocked_by": "capability",
        }

    def readback(self, entry_id: str) -> Optional[Dict[str, Any]]:
        if not self._available:
            return None
        for entry in self._entries:
            if entry.entry_id == entry_id:
                return entry.to_dict()
        return None

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def _parse_file(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        source_file = path.name
        # Heuristic: split by paragraph blocks (double-newline).
        # Each block becomes an entry with a stable id based on position.
        blocks: List[tuple[int, int, str]] = []  # line_start, line_end, content
        current_start = 0
        buffer_lines: List[str] = []
        for idx, line in enumerate(lines):
            if line.strip() == "":
                if buffer_lines:
                    blocks.append(
                        (current_start, idx, "\n".join(buffer_lines))
                    )
                    buffer_lines = []
                current_start = idx + 1
            else:
                buffer_lines.append(line)
        if buffer_lines:
            blocks.append((current_start, len(lines), "\n".join(buffer_lines)))

        for b_start, b_end, content in blocks:
            title = self._extract_title(content) or f"entry-{b_start}"
            tags = self._extract_tags(content)
            entry_id = f"builtin:{source_file}:{b_start}"
            self._entries.append(
                _BuiltinEntry(
                    entry_id=entry_id,
                    source_file=source_file,
                    title=title,
                    body=content,
                    tags=tags,
                    line_start=b_start,
                    line_end=b_end,
                )
            )

    @staticmethod
    def _extract_title(text: str) -> str:
        # First line that looks like a heading or key line
        for line in text.splitlines()[:3]:
            line = line.strip()
            if line.startswith("#"):
                return line.lstrip("# ").strip()
            if line.startswith(("**", "*")):
                m = re.match(r"\*+([^*]+)\*+", line)
                if m:
                    return m.group(1).strip()
        return ""

    @staticmethod
    def _extract_tags(text: str) -> List[str]:
        """Pull out section markers like 🔴 PRINCIPLES."""
        tags: List[str] = []
        for line in text.splitlines():
            stripped = line.lstrip()
            # Look for lines starting with section indicator emoji(s)
            if stripped and stripped[0] in ("🔴", "📌", "📝", "⚠️"):
                clean = stripped[1:].strip()
                if clean:
                    tags.append(f"section:{clean}")
        return tags
