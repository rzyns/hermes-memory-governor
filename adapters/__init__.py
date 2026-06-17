"""memory_governor/adapters/__init__.py — adapter package exports.
"""
from __future__ import annotations

from memory_governor.adapters.base import BaseMemoryAdapter
from memory_governor.adapters.builtin import BuiltinMemoryAdapter
from memory_governor.adapters.holographic import HolographicAdapter
from memory_governor.adapters.honcho import HonchoAdapter
from memory_governor.adapters.local_fixture import LocalFixtureAdapter
from memory_governor.adapters.registry import ProviderCapabilityRegistry

__all__ = [
    "BaseMemoryAdapter",
    "BuiltinMemoryAdapter",
    "HolographicAdapter",
    "HonchoAdapter",
    "LocalFixtureAdapter",
    "ProviderCapabilityRegistry",
]
