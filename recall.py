"""memory_governor/recall.py — policy-filtered recall pipeline for MGOV-04.

Classification → source eligibility → search → merge → token-budget brief → audit.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from memory_governor.adapters import BaseMemoryAdapter
from memory_governor.schemas.recall import (
    RecallBrief,
    RecallCandidate,
    SkipReasonCode,
    SourceSkipRecord,
    classify_query,
    compute_output_hash,
    compute_query_hash,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Policy-driven source selection
# ---------------------------------------------------------------------------

def select_sources_for_read(
    query_classes: list,
    evaluator: Any,  # PolicyEvaluator
    adapters: list[BaseMemoryAdapter],
) -> Tuple[List[BaseMemoryAdapter], List[SourceSkipRecord]]:
    """Evaluate each adapter against the read policy for the query classes.

    For v1, we use the *most restrictive* class that has a rule.  If any
    classified class blocks a source, the source is skipped for that class.
    """
    selected: List[BaseMemoryAdapter] = []
    skipped: List[SourceSkipRecord] = []
    # Track which sources we've seen so we add at most one reason per source
    seen: set[str] = set()

    for adapter in adapters:
        sid = adapter.source_id
        if sid in seen:
            continue
        seen.add(sid)

        # Determine the class to evaluate.  We use the first classified class
        # that has a rule, or UNCLASSIFIED if none match.
        target_class = None
        for qc in query_classes:
            cname = qc.name
            # Check if there's a rule for this class; PolicyEvaluator will
            # return BLOCK if not.
            probe = evaluator.evaluate(cname, "read", sensitivity="NORMAL", source_id=sid)
            # If not the default-fallback, this class has a rule.
            if probe.get("rule_id") != "default-fallback":
                target_class = cname
                break
        if target_class is None:
            target_class = "UNCLASSIFIED"

        decision = evaluator.evaluate(target_class, "read", sensitivity="NORMAL", source_id=sid)
        gate = decision.get("gate")

        if gate == "BLOCK":
            reason = decision.get("reason", "Policy BLOCK")
            # Distinguish source-level blocks from rule-level blocks
            if "allowed_sources" in reason or "allowed_sources" in str(decision):
                code = SkipReasonCode.NOT_IN_ALLOWED_SOURCES
            elif "denied" in reason.lower():
                code = SkipReasonCode.EXPLICITLY_DENIED
            else:
                code = SkipReasonCode.POLICY_BLOCKED
            skipped.append(SourceSkipRecord(
                source_id=sid,
                memory_class=target_class,
                reason_code=code,
                reason=reason,
            ))
            continue
        if not adapter.is_available():
            skipped.append(SourceSkipRecord(
                source_id=sid,
                memory_class=target_class,
                reason_code=SkipReasonCode.SOURCE_UNAVAILABLE,
                reason=f"Adapter {sid} reports unavailable.",
            ))
            continue

        selected.append(adapter)

    return selected, skipped


# ---------------------------------------------------------------------------
# Search + candidate extraction
# ---------------------------------------------------------------------------

def search_selected(
    adapters: List[BaseMemoryAdapter],
    query: str,
    limit_per_source: int = 10,
) -> List[RecallCandidate]:
    """Run search across selected adapters and return unified candidates."""
    candidates: List[RecallCandidate] = []
    for adapter in adapters:
        try:
            entries = adapter.search(query, limit=limit_per_source)
        except Exception as exc:
            logger.warning("search failed for %s: %s", adapter.source_id, exc)
            continue
        for e in entries:
            # Normalize entry dict into RecallCandidate
            candidates.append(RecallCandidate(
                entry_id=e.get("entry_id", ""),
                source_id=adapter.source_id,
                title=e.get("title", ""),
                body=e.get("body", "(no body)"),
                tags=e.get("tags", []),
                line_start=e.get("line_start", 0),
                line_end=e.get("line_end", 0),
                authority_tier=e.get("authority_tier", ""),
                entry_type=e.get("entry_type", e.get("source_file", "")),
                labels=e.get("labels", {}),
            ))
    return candidates


# ---------------------------------------------------------------------------
# Conflict detection (simple heuristic for v1)
# ---------------------------------------------------------------------------

def detect_conflicts(candidates: List[RecallCandidate]) -> List[Dict[str, Any]]:
    """Detect potential conflicts: same title from different sources.

    Returns conflict dicts for the brief banner.  For MGOV-04 this is a
    lightweight heuristic; full conflict resolution arrives in MGOV-06.
    """
    # Group by normalized title
    groups: Dict[str, List[RecallCandidate]] = {}
    for c in candidates:
        key = c.title.strip().lower() if c.title else c.entry_id
        groups.setdefault(key, []).append(c)

    conflicts: List[Dict[str, Any]] = []
    for key, items in groups.items():
        if len(items) < 2:
            continue
        sids = {c.source_id for c in items}
        if len(sids) < 2:
            continue
        # Only flag if bodies differ (otherwise it's just duplication)
        bodies = {c.body.strip() for c in items}
        if len(bodies) < 2:
            continue
        conflicts.append({
            "title": items[0].title or key,
            "sources": sorted(sids),
            "count": len(items),
            "note": "Multiple sources have different entries for this topic.",
        })
    return conflicts


# ---------------------------------------------------------------------------
# Token budget
# ---------------------------------------------------------------------------

def apply_token_budget(
    candidates: List[RecallCandidate],
    token_limit: float = 400.0,  # default ~400 tokens
) -> Tuple[List[RecallCandidate], bool, List[SourceSkipRecord], List[str]]:
    """Trim candidates to fit within token_limit.

    Returns (kept, truncated, skipped_records, conflict_banner_reasons).
    """
    kept: List[RecallCandidate] = []
    total = 0.0
    truncated = False
    skipped: List[SourceSkipRecord] = []
    # Conflict banner tracking
    conflicts = detect_conflicts(candidates)
    conflict_reasons: List[str] = [c["note"] for c in conflicts] if conflicts else []

    for c in candidates:
        est = c.estimate_tokens()
        if total + est <= token_limit:
            kept.append(c)
            total += est
        else:
            truncated = True
            skipped.append(SourceSkipRecord(
                source_id=c.source_id,
                memory_class="_budget_",
                reason_code=SkipReasonCode.TOKEN_BUDGET,
                reason=f"Token budget exceeded ({total:.1f} + {est:.1f} > {token_limit}).",
            ))
            # Stop adding more candidates once budget exceeded
            break

    return kept, truncated, skipped, conflict_reasons


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run_recall(
    query: str,
    evaluator: Any,
    adapters: List[BaseMemoryAdapter],
    *,
    token_limit: float = 400.0,
    limit_per_source: int = 10,
) -> RecallBrief:
    """Execute the full recall pipeline.

    Returns a RecallBrief with sections, skipped records, and hashes.
    """
    # 1. classify
    qclasses = classify_query(query)

    # 2. select eligible sources
    selected_adapters, skipped = select_sources_for_read(qclasses, evaluator, adapters)

    # 3. search
    candidates = search_selected(selected_adapters, query, limit_per_source)

    # 4. group candidates by source for presentation
    by_source: Dict[str, List[RecallCandidate]] = {}
    for c in candidates:
        by_source.setdefault(c.source_id, []).append(c)

    sections: List[Tuple[str, List[RecallCandidate]]] = []
    for sid in sorted(by_source):
        sections.append((sid, by_source[sid]))

    # 5. apply token budget across sections (reorder candidates globally)
    flat = [c for _, cands in sections for c in cands]
    # Sort by adapter_priority of source? For v1, keep source order but enforce budget.
    kept, truncated, budget_skipped, conflict_reasons = apply_token_budget(flat, token_limit)
    # Full conflict metadata for the brief (avoid re-computing bodies)
    conflicts = detect_conflicts(candidates)

    # Rebuild sections from kept
    kept_by_source: Dict[str, List[RecallCandidate]] = {}
    for c in kept:
        kept_by_source.setdefault(c.source_id, []).append(c)
    kept_sections = [(sid, kept_by_source[sid]) for sid in sorted(kept_by_source)]

    # Rebuild skipped with budget entries
    all_skipped = skipped + budget_skipped

    # 6. compute hashes — build the *final* brief including conflicts first,
    # then compute output_hash over its actual rendered text so the audit
    # hash matches the text returned by prefetch().
    brief = RecallBrief(
        sections=kept_sections,
        skipped=all_skipped,
        conflicts=conflicts,
        policy_id=evaluator.summary.get("policy_id", ""),
        query_hash=compute_query_hash(query),
        output_hash="",  # set after to_text()
        total_tokens_estimate=sum(c.estimate_tokens() for _, cands in kept_sections for c in cands),
        truncated=truncated,
    )
    brief.output_hash = compute_output_hash(brief.to_text())
    return brief
