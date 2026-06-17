"""memory_governor — Hermes MemoryProvider plugin shell.

This plugin exposes the MemoryGovernorProvider as a Hermes memory provider.
It is discovered via plugins.memory.discover_memory_providers() when
config.yaml sets ``memory.provider: memory_governor``.
"""

from __future__ import annotations

from memory_governor.provider import MemoryGovernorProvider


def register(ctx) -> None:
    """Register the memory governor provider with the plugin context."""
    ctx.register_memory_provider(MemoryGovernorProvider())
