"""memory_governor/adapters/base.py — adapter base class.

Every governor adapter must subclass BaseMemoryAdapter and implement the
contract methods below. The provider uses adapter_priority from the
capability record to order adapters and enforce write_gate quarantine.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

from memory_governor.schemas.capability import ProviderCapability

logger = logging.getLogger(__name__)


class BaseMemoryAdapter(ABC):
    """Abstract adapter interface for the memory governor provider."""

    def __init__(self, *, hermes_home: Optional[Path] = None, config: Optional[Dict[str, Any]] = None) -> None:
        self._hermes_home = hermes_home
        self._config = config or {}
        self._available = False

    @property
    @abstractmethod
    def source_id(self) -> str:
        ...

    @property
    @abstractmethod
    def display_name(self) -> str:
        ...

    @property
    @abstractmethod
    def capability(self) -> ProviderCapability:
        ...

    def is_available(self) -> bool:
        """Runtime availability (sources may come and go)."""
        return self._available

    @abstractmethod
    def initialize(self) -> bool:
        """Prepare the adapter for use; return True if ready."""
        ...

    @abstractmethod
    def search(self, query: str, *, limit: int = 10) -> List[Dict[str, Any]]:
        """Return a list of candidate memory entries for ``query``."""
        ...

    @abstractmethod
    def list_entries(self, *, limit: int = 100, entry_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """List stored entries, optionally filtered by entry_type."""
        ...

    @abstractmethod
    def write(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Write an entry. Returns a result dict with ok, entry_id, and/or error."""
        ...

    @abstractmethod
    def delete(self, entry_id: str) -> Dict[str, Any]:
        """Delete an entry. Returns a result dict with ok, entry_id, and/or error."""
        ...

    @abstractmethod
    def readback(self, entry_id: str) -> Optional[Dict[str, Any]]:
        """Read back a single entry by its adapter-native entry_id."""
        ...

    def atomic_supersede(self, old_entry_id: str, new_entry: Dict[str, Any]) -> Dict[str, Any]:
        """Atomically replace an entry. Default raises NotImplementedError.

        Contract for adapters that implement this method:

        1. In-memory atomicity: the replace operation must be logically atomic
           (all effects visible or none). If the operation fails for any reason
           before returning, the old entry MUST remain intact.

        2. Persistence atomicity (if the adapter persists): the on-disk state
           must stay consistent with the in-memory state on failure.

        3. Post-write verification (strongly recommended, required for
           fail-closed semantics): after writing the replacement, the adapter
           SHOULD verify the entry matches the intended content — e.g. by
           reading back from its own store and comparing. If verification fails,
           the adapter MUST restore the old entry snapshot or roll back the
           transaction, then return ok=False.

        4. Return value: on success, return {"ok": True, "entry_id": entry_id,
           "action": "supersede"}. On failure, return {"ok": False,
           "error": "...", "entry_id": old_entry_id}.

        5. Adapters that cannot satisfy items 1–3 should refuse by raising
           NotImplementedError so the caller can fall back to non-atomic
           delete-then-write or refuse the operation entirely.

        The default implementation signals that atomic/transactional
        supersede semantics are unavailable.
        """
        raise NotImplementedError(
            f"Adapter {self.source_id} does not support atomic_supersede"
        )

    def shutdown(self) -> None:
        """Release resources. Subclasses should call super()."""
        self._available = False
