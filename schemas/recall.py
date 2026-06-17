"""memory_governor/schemas/recall.py — recall pipeline data structures for MGOV-04.

Primitives for query classification, candidate selection, source skip tracking,
token-budget enforcement, and cited brief formatting with fence sanitation.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


# ---------------------------------------------------------------------------
# Query classification
# ---------------------------------------------------------------------------

class QueryClass(Enum):
    """Memory classes a recall query may target."""
    TASK_STATE = auto()
    SESSION_EPISODE = auto()
    PROFILE_FACT = auto()
    PREFERENCE = auto()
    PROJECT_CONVENTION = auto()
    DERIVED_SUMMARY = auto()
    PROCEDURAL_INSTRUCTION = auto()
    SENSITIVE_FACT = auto()
    EXTERNAL_KNOWLEDGE = auto()
    CHECKABLE_CLAIM = auto()
    UNCLASSIFIED = auto()


# Simple heuristic keywords mapped to classes for v1 classification.
# A query containing any of these keywords (case-insensitive) triggers the class.
_CLASS_KEYWORDS: dict[QueryClass, list[str]] = {
    QueryClass.TASK_STATE: ["task", "todo", "plan", "kanban", "milestone", "checkpoint"],
    QueryClass.SESSION_EPISODE: ["session", "transcript", "conversation", "turn", "episode"],
    QueryClass.PROFILE_FACT: ["profile", "fact", "identity", "name", "role", "user"],
    QueryClass.PREFERENCE: ["preference", "like", "dislike", "prefer", "style", "tone"],
    QueryClass.PROJECT_CONVENTION: ["project", "repo", "convention", "rule", "lint", "standard"],
    QueryClass.DERIVED_SUMMARY: ["summary", "synthesis", "overview", "derived"],
    QueryClass.PROCEDURAL_INSTRUCTION: ["instruction", "procedure", "how to", "workflow", "process"],
    QueryClass.SENSITIVE_FACT: ["secret", "credential", "password", "api key", "token", "pii"],
    QueryClass.EXTERNAL_KNOWLEDGE: ["web", "wiki", "doc", "documentation", "external", "article"],
    QueryClass.CHECKABLE_CLAIM: ["check", "test", "proof", "verify", "formal", "evidence"],
}


def classify_query(query: str) -> list[QueryClass]:
    """Keyword-based query classification for v1.

    Returns relevant QueryClasses ordered by match strength (keyword count).
    Always includes UNCLASSIFIED as a fallback.
    """
    qlower = query.lower()
    scored: dict[QueryClass, int] = {}
    for qc, keywords in _CLASS_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in qlower)
        if hits:
            scored[qc] = hits
    if scored:
        return [qc for qc, _ in sorted(scored.items(), key=lambda x: x[1], reverse=True)]
    return [QueryClass.UNCLASSIFIED]


# ---------------------------------------------------------------------------
# Recall candidate + skip tracking
# ---------------------------------------------------------------------------

class SkipReasonCode(Enum):
    """Canonical reason codes for why a source was skipped during recall."""
    NOT_IN_ALLOWED_SOURCES = auto()
    EXPLICITLY_DENIED = auto()
    SOURCE_UNAVAILABLE = auto()
    SENSITIVITY_EXCEEDED = auto()
    POLICY_BLOCKED = auto()
    EMPTY_RESULTS = auto()
    TOKEN_BUDGET = auto()


@dataclass(frozen=True)
class SourceSkipRecord:
    """One skipped source with a canonical reason code."""
    source_id: str
    memory_class: str  # canonical enum name
    reason_code: SkipReasonCode
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "memory_class": self.memory_class,
            "reason_code": self.reason_code.name,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RecallCandidate:
    """One memory entry selected for inclusion in a recall brief."""
    entry_id: str
    source_id: str
    title: str
    body: str
    tags: list[str] = field(default_factory=list)
    line_start: int = 0
    line_end: int = 0
    authority_tier: str = ""
    entry_type: str = ""
    labels: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "source_id": self.source_id,
            "title": self.title,
            "body": self.body,
            "tags": self.tags,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "authority_tier": self.authority_tier,
            "entry_type": self.entry_type,
            "labels": self.labels,
        }

    def estimate_tokens(self, chars_per_token: float = 3.5) -> float:
        """Rough token estimate for body + title."""
        return len(self.body) / chars_per_token + len(self.title) / chars_per_token


# ---------------------------------------------------------------------------
# Fence sanitation
# ---------------------------------------------------------------------------

# Patterns that could break memory-context fencing or inject instructions.
_DANGER_PATTERNS: list[tuple[str, str]] = [
    (r"<\s*/?\s*memory-context\s*>", "[memory-context-tag-removed]"),
    (r"<\s*/?\s*system\s*>", "[system-tag-removed]"),
    (r"<\s*/?\s*user\s*>", "[user-tag-removed]"),
    (r"\[\s*OUT-OF-BAND\s*", "[oob-removed]"),
]


def sanitize_for_memory_fence(text: str) -> str:
    """Strip dangerous XML/HTML-like tags from entry bodies before recall injection."""
    for pattern, replacement in _DANGER_PATTERNS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


# ---------------------------------------------------------------------------
# Brief formatting
# ---------------------------------------------------------------------------

@dataclass
class RecallBrief:
    """Structured recall brief suitable for prefetch() return value."""
    sections: list[tuple[str, list[RecallCandidate]]] = field(default_factory=list)
    skipped: list[SourceSkipRecord] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    policy_id: str = ""
    query_hash: str = ""
    output_hash: str = ""
    total_tokens_estimate: float = 0.0
    truncated: bool = False

    @property
    def selected_count(self) -> int:
        return sum(len(cands) for _, cands in self.sections)

    def to_text(self) -> str:
        """Render a human+parser friendly cited brief.

        Does NOT include <memory-context> tags — those are added by Hermes core.
        """
        lines: list[str] = []
        if self.conflicts:
            lines.append("")
            lines.append("⚠ CONFLICT DETECTED")
            for cf in self.conflicts:
                title = cf.get("title", "(untitled)")
                srcs = ", ".join(cf.get("sources", []))
                lines.append(f"  - '{title}' appears from multiple sources ({srcs}) with different content.")
            lines.append("")
        if self.sections:
            lines.append("")  # blank for formatting
            for source_id, cands in self.sections:
                lines.append(f"Source: {source_id} [{len(cands)} entr{'y' if len(cands) == 1 else 'ies'}]")
                for c in cands:
                    title = c.title or "(untitled)"
                    # Sanitize body before emitting
                    body = sanitize_for_memory_fence(c.body)
                    # Truncate very long bodies inline for readability
                    if len(body) > 800:
                        body = body[:797] + "..."
                    lines.append(f"  - entry_id: {c.entry_id} | title: {title}")
                    for para in body.splitlines():
                        lines.append(f"    {para}")
                lines.append("")
        if self.skipped:
            lines.append("Skipped sources:")
            seen = set()
            for sk in self.skipped:
                key = (sk.source_id, sk.memory_class, sk.reason_code.name)
                if key not in seen:
                    seen.add(key)
                    lines.append(f"  - {sk.source_id} ({sk.memory_class}): {sk.reason}")
            lines.append("")
        if self.truncated:
            lines.append("[Brief truncated due to token budget.]")
            lines.append("")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "query_hash": self.query_hash,
            "output_hash": self.output_hash,
            "selected_count": self.selected_count,
            "skipped_count": len(self.skipped),
            "conflict_count": len(self.conflicts),
            "total_tokens_estimate": self.total_tokens_estimate,
            "truncated": self.truncated,
        }


def compute_query_hash(query: str) -> str:
    """Blake2b truncated hash for audit."""
    return hashlib.blake2b(query.encode("utf-8"), digest_size=16).hexdigest()


def compute_output_hash(text: str) -> str:
    """Blake2b truncated hash for non-repudiation."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()
