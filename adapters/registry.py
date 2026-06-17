"""memory_governor/adapters/registry.py — ProviderCapabilityRegistry.

Manages adapters, enforces provider quarantine (write_gate), and routes
calls to the correct adapter based on source_id.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from memory_governor.adapters import BaseMemoryAdapter
from memory_governor.schemas.capability import WriteGate

logger = logging.getLogger(__name__)


class ProviderCapabilityRegistry:
    """Registry of loaded adapters with quarantine-enforced routing."""

    def __init__(self) -> None:
        self._adapters: Dict[str, BaseMemoryAdapter] = {}

    def register(self, adapter: BaseMemoryAdapter) -> None:
        sid = adapter.source_id
        if sid in self._adapters:
            logger.warning("Overwriting adapter for source_id=%s", sid)
        self._adapters[sid] = adapter
        logger.debug("Registered adapter %s (available=%s)", sid, adapter.is_available())

    def unregister(self, source_id: str) -> None:
        self._adapters.pop(source_id, None)

    def get(self, source_id: str) -> Optional[BaseMemoryAdapter]:
        return self._adapters.get(source_id)

    def list_adapters(self) -> List[Dict[str, Any]]:
        """Return capability summaries for all registered adapters."""
        out: List[Dict[str, Any]] = []
        for sid, adapter in self._adapters.items():
            cap = adapter.capability
            out.append({
                "source_id": sid,
                "display_name": adapter.display_name,
                "available": adapter.is_available(),
                "locality": cap.source.locality.name,
                "write_gate": cap.source.write_gate.name,
                "adapter_priority": cap.source.adapter_priority,
                "recall_modes": [mode.name for mode in cap.source.recall_modes],
                "write_classes": list(cap.source.write_classes),
                "maintenance": [capability.name for capability in cap.source.maintenance],
                "provenance_shape": cap.source.provenance_shape.name,
                "features": cap.features,
            })
        return out

    def can_write(self, source_id: str) -> bool:
        """Return True if the adapter's capability allows writes."""
        adapter = self._adapters.get(source_id)
        if adapter is None:
            return False
        return adapter.capability.source.write_gate == WriteGate.ALLOW

    def quarantine_info(self, source_id: str) -> Dict[str, Any]:
        """Return quarantine status for a source."""
        adapter = self._adapters.get(source_id)
        if adapter is None:
            return {
                "source_id": source_id,
                "known": False,
                "write_allowed": False,
                "write_gate": "BLOCK",
                "reason": "Source not registered in capability registry.",
            }
        gate = adapter.capability.source.write_gate
        return {
            "source_id": source_id,
            "known": True,
            "write_allowed": gate == WriteGate.ALLOW,
            "write_gate": gate.name,
            "reason": (
                "Writes allowed."
                if gate == WriteGate.ALLOW
                else "Writes staged; requires explicit capability fixture or operator review."
                if gate == WriteGate.STAGE
                else "Writes blocked by capability quarantine."
            ),
        }
