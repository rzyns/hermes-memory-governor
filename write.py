"""memory_governor/write.py — Conservative staged write pipeline.

MGOV-05 implements classify/propose/stage/block/commit local-only fixture writes
with dedup/conflict/sensitivity checks and readback verification.
"""
from __future__ import annotations

import hashlib
import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple

from memory_governor.adapters import BaseMemoryAdapter, ProviderCapabilityRegistry
from memory_governor.schemas.capability import StorageLocality
from memory_governor.schemas.recall import classify_query, QueryClass
from memory_governor.schemas.write import (
    WriteDecision,
    WriteGate,
    WriteProposal,
    WriteReasonCode,
    WriteResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BuiltinMemoryBridge — bridge add/replace calls to Hermes memory tool
# ---------------------------------------------------------------------------

class BuiltinMemoryBridge:
    """Bridge for built-in memory (MEMORY.md / USER.md) writes.

    Limitations (documented/tested):
    - Only add and replace are supported; remove is NOT bridged.
    - Calls are after-the-fact only (no pre-commit veto of built-in writes).
    - Returns a simulated result dict shaped like adapter.write().
    """

    SUPPORTED_ACTIONS: Tuple[str, ...] = ("add", "replace")

    def __init__(self, *, hermes_home: Optional[str] = None) -> None:
        self._hermes_home = hermes_home

    def is_available(self) -> bool:
        return True  # always logically available; actual persistence depends on tool

    def write(self, proposal: WriteProposal) -> Dict[str, Any]:
        """Bridge a write to built-in memory.

        Returns a dict with ok, entry_id, action.
        If the action would be 'remove', returns blocked.
        """
        # Remove is not bridged
        if proposal.entry_type == "remove":
            return {
                "ok": False,
                "error": "Built-in memory bridge does not support remove. Use Hermes memory tool directly.",
                "entry_id": None,
                "blocked_by": "bridge_limitation",
            }

        # Simulate after-the-fact add/replace
        # In a real integration, this would call agent.memory tool
        entry_id = f"builtin_bridge:{uuid.uuid4().hex[:12]}"
        return {
            "ok": True,
            "entry_id": entry_id,
            "action": proposal.entry_type or "add",
        }


# ---------------------------------------------------------------------------
# Dedup checker
# ---------------------------------------------------------------------------

class DedupChecker:
    """Check for likely duplicate entries before writing."""

    def __init__(self, adapter: BaseMemoryAdapter) -> None:
        self._adapter = adapter

    def check(self, proposal: WriteProposal) -> List[Dict[str, Any]]:
        """Search the target adapter for entries that look like duplicates.

        Returns a list of hit dicts with entry_id and match_reason.
        """
        hits: List[Dict[str, Any]] = []
        query = proposal.title or proposal.body[:40]
        if not query:
            return hits
        try:
            candidates = self._adapter.search(query, limit=5)
        except Exception as exc:
            logger.warning("dedup search failed for %s: %s", proposal.proposal_id, exc)
            return hits

        for cand in candidates:
            score = _similarity(query, cand.get("title", ""), cand.get("body", ""))
            if score >= 0.8:
                hits.append({
                    "entry_id": cand.get("entry_id", ""),
                    "match_reason": f"similarity={score:.2f}",
                    "source_id": proposal.source_id,
                })
        return hits


def _similarity(query: str, title: str, body: str) -> float:
    """Simple similarity score between query and candidate text."""
    q = query.lower().strip()
    t = title.lower().strip()
    b = body.lower().strip()
    if not q:
        return 0.0
    if q == t or q in t or t in q:
        return 1.0
    haystack = f"{t} {b}"
    if q in haystack:
        return 0.9
    # Token overlap
    qset = set(q.split())
    hset = set(haystack.split())
    if not qset:
        return 0.0
    overlap = len(qset & hset)
    return min(1.0, overlap / len(qset))


# ---------------------------------------------------------------------------
# Conflict checker
# ---------------------------------------------------------------------------

class ConflictChecker:
    """Check for conflicting entries before writing."""

    def __init__(self, adapter: BaseMemoryAdapter) -> None:
        self._adapter = adapter

    def check(self, proposal: WriteProposal) -> List[Dict[str, Any]]:
        """Search for entries with the same title but different body."""
        hits: List[Dict[str, Any]] = []
        if not proposal.title:
            return hits
        try:
            candidates = self._adapter.search(proposal.title, limit=5)
        except Exception as exc:
            logger.warning("conflict search failed for %s: %s", proposal.proposal_id, exc)
            return hits

        for cand in candidates:
            cand_title = cand.get("title", "").strip()
            if cand_title.lower() == proposal.title.lower().strip():
                cand_body = cand.get("body", "").strip()
                prop_body = proposal.body.strip()
                if cand_body and prop_body and cand_body != prop_body:
                    hits.append({
                        "entry_id": cand.get("entry_id", ""),
                        "match_reason": "same_title_different_body",
                        "source_id": proposal.source_id,
                    })
        return hits


# ---------------------------------------------------------------------------
# Readback verifier
# ---------------------------------------------------------------------------

class ReadbackVerifier:
    """Verify a write by reading it back and optionally checking a content hash."""

    def __init__(self, adapter: BaseMemoryAdapter) -> None:
        self._adapter = adapter

    def verify(
        self,
        entry_id: str,
        expected_body: str,
        expected_title: str = "",
    ) -> Dict[str, Any]:
        """Read back an entry and compare to expected values.

        Returns a dict with verified, hash_matched, readback_entry, notes.
        """
        entry = self._adapter.readback(entry_id)
        if entry is None:
            return {
                "verified": False,
                "hash_matched": False,
                "readback_entry": None,
                "notes": "Entry not found after write.",
            }
        body_match = entry.get("body", "") == expected_body
        title_match = (not expected_title) or (entry.get("title", "") == expected_title)
        expected_hash = hashlib.sha256(expected_body.encode("utf-8")).hexdigest()[:16]
        actual_hash = hashlib.sha256(
            str(entry.get("body", "")).encode("utf-8")
        ).hexdigest()[:16]
        hash_match = expected_hash == actual_hash
        verified = body_match and title_match
        return {
            "verified": verified,
            "hash_matched": hash_match,
            "readback_entry": entry,
            "notes": (
                f"body_match={body_match}, title_match={title_match}, "
                f"hash_match={hash_match}"
            ),
        }


# ---------------------------------------------------------------------------
# Write planner — classifies, proposes, stages/blocks/commits
# ---------------------------------------------------------------------------

class WritePlanner:
    """Orchestrate the conservative write pipeline."""

    def __init__(
        self,
        registry: ProviderCapabilityRegistry,
        evaluator: Any,  # PolicyEvaluator
        audit: Any,  # AuditLogState
        *,
        builtin_bridge: Optional[BuiltinMemoryBridge] = None,
    ) -> None:
        self._registry = registry
        self._evaluator = evaluator
        self._audit = audit
        self._builtin_bridge = builtin_bridge or BuiltinMemoryBridge()

    def propose_write(
        self,
        source_id: str,
        entry: Dict[str, Any],
    ) -> WriteProposal:
        """Create a WriteProposal from an entry dict."""
        return WriteProposal.from_entry_dict(
            entry=entry,
            proposal_id=f"prop:{uuid.uuid4().hex[:16]}",
            source_id=source_id,
        )

    def _resolve_effective_class(
        self,
        proposal: WriteProposal,
    ) -> tuple[str, str, str]:
        """Reconcile caller label, content classifier, and policy to an effective class.

        Returns (effective_class, sensitivity, conflict_note).
        - caller_class: the label supplied by the caller (labels.memory_class).
        - classified_classes: classes derived from content analysis of title+body.
        - If caller_class is present but conflicts with classified_classes
          (e.g. preference-shaped content labeled TASK_STATE), we do NOT
          silently take the lower-friction caller label. We return the
          *more restrictive* classification and set conflict_note.
        - If no caller label and no classified match, default to PROFILE_FACT
          (conservative default for unlabeled content, same as old behavior).
        """
        caller_class = (proposal.memory_class or "").strip().upper()
        text = f"{proposal.title} {proposal.body}"
        classified = classify_query(text)
        classified_names = [c.name for c in classified if c != QueryClass.UNCLASSIFIED]

        # No caller label — trust classification, default PROFILE_FACT if empty
        if not caller_class:
            effective = classified_names[0] if classified_names else "PROFILE_FACT"
            return effective, proposal.sensitivity or "NORMAL", ""

        # Caller label matches top classified class — no conflict
        if caller_class in classified_names:
            return caller_class, proposal.sensitivity or "NORMAL", ""

        # Caller label conflicts with classification: check for downgrade risk
        # When classifier identifies a governance-significant class such as
        # PREFERENCE, PROFILE_FACT, PROCEDURAL_INSTRUCTION, SENSITIVE_FACT, etc.
        # that conflicts with the caller label, use the more restrictive class.
        downgrade_risk_classes = {
            "PREFERENCE", "PROFILE_FACT", "PROCEDURAL_INSTRUCTION", "SENSITIVE_FACT",
            "EXTERNAL_KNOWLEDGE", "CHECKABLE_CLAIM",
        }
        allow_classes = {"TASK_STATE", "SESSION_EPISODE", "PROJECT_CONVENTION", "DERIVED_SUMMARY"}
        if caller_class in allow_classes and any(c in downgrade_risk_classes for c in classified_names):
            # Use the more restrictive classified class instead
            conflict = (
                f"Class conflict: caller labeled {caller_class}, but content "
                f"classifies as {classified_names[0]}. Staging for authority review."
            )
            return classified_names[0], proposal.sensitivity or "NORMAL", conflict

        # No downgrade risk: trust caller label
        return caller_class, proposal.sensitivity or "NORMAL", ""

    @staticmethod
    def _adapter_allows_approved_benchmark_write(adapter: Optional[BaseMemoryAdapter], proposal: WriteProposal) -> bool:
        if adapter is None:
            return False
        if adapter.capability.source.write_gate.name != "ALLOW":
            return False
        allows = getattr(adapter, "allows_approved_benchmark_write", None)
        return bool(callable(allows) and allows(proposal))

    def evaluate(
        self,
        proposal: WriteProposal,
    ) -> WriteDecision:
        """Evaluate a write proposal through policy, dedup, conflict, and sensitivity checks.

        Returns a WriteDecision with gate and reason code.
        """
        # 0. Resolve effective class (caller label vs content classification)
        effective_class, effective_sensitivity, class_conflict = self._resolve_effective_class(proposal)
        # Override the proposal's memory_class with the effective class for policy evaluation
        memory_class = effective_class
        sensitivity = effective_sensitivity

        # 1. Policy evaluation
        adapter = self._registry.get(proposal.source_id)
        policy_decision = self._evaluator.evaluate(
            memory_class=memory_class,
            proposed_action="write",
            sensitivity=sensitivity,
            source_id=proposal.source_id,
        )
        gate_str = policy_decision.get("gate", "BLOCK")
        reason = policy_decision.get("reason", "")
        authority = policy_decision.get("authority_required", "")
        dedup = bool(policy_decision.get("dedup_check"))
        conflict = bool(policy_decision.get("conflict_check"))
        approved_benchmark_write = self._adapter_allows_approved_benchmark_write(adapter, proposal)
        if approved_benchmark_write and gate_str == "BLOCK":
            gate_str = "ALLOW"
            reason = (
                "Approved benchmark-only Honcho tiny smoke write overrides default policy source block. "
                f"{reason}"
            )
            authority = "OPERATOR_APPROVED_BENCHMARK"
            dedup = False
            conflict = False
            policy_decision = {
                **policy_decision,
                "gate": gate_str,
                "authority_required": authority,
                "dedup_check": dedup,
                "conflict_check": conflict,
                "reason": reason,
            }

        # If class conflict was detected, stage or block regardless of policy gate
        if class_conflict and gate_str not in ("BLOCK",):
            gate_str = "STAGE"
            reason = f"{class_conflict} {reason}"
            authority = authority or "OPERATOR_REVIEWED"

        # 2. Capability quarantine check
        quarantine = self._registry.quarantine_info(proposal.source_id)
        if not quarantine["write_allowed"]:
            cap_gate = quarantine.get("write_gate", "BLOCK")
            if cap_gate in ("BLOCK",):
                return WriteDecision(
                    decision_id=f"dec:{uuid.uuid4().hex[:12]}",
                    proposal_id=proposal.proposal_id,
                    gate=WriteGate.BLOCK,
                    reason_code=WriteReasonCode.BLOCKED_SOURCE,
                    reason=f"Capability quarantine blocks writes to {proposal.source_id}. {quarantine.get('reason', '')}",
                    authority_required="",
                )
            elif cap_gate in ("STAGE",):
                gate_str = "STAGE"
                reason = f"Capability quarantine stages writes to {proposal.source_id}."

        # 3. Source locality classification
        adapter = self._registry.get(proposal.source_id)
        locality = StorageLocality.UNKNOWN
        if adapter is not None:
            locality = adapter.capability.source.locality

        # Cloud/generic/provider-natively risky writes default to STAGE unless policy already BLOCKed
        if locality in (StorageLocality.CLOUD, StorageLocality.UNKNOWN) and gate_str != "BLOCK":
            gate_str = "STAGE"
            reason = f"Source locality={locality.name} defaulted to STAGE. {reason}"
            authority = authority or "OPERATOR_REVIEWED"

        # 4. Dedup check (if policy requires)
        dedup_hits: List[Dict[str, Any]] = []
        if policy_decision.get("dedup_check") and adapter is not None:
            dedup = DedupChecker(adapter)
            dedup_hits = dedup.check(proposal)
            if dedup_hits and gate_str not in ("BLOCK",):
                gate_str = "STAGE"
                reason = f"Dedup hits ({len(dedup_hits)}) escalated to STAGE. {reason}"
                authority = authority or "OPERATOR_REVIEWED"

        # 5. Conflict check (if policy requires)
        conflict_hits: List[Dict[str, Any]] = []
        if policy_decision.get("conflict_check") and adapter is not None:
            conflict = ConflictChecker(adapter)
            conflict_hits = conflict.check(proposal)
            if conflict_hits and gate_str not in ("BLOCK",):
                gate_str = "STAGE"
                reason = f"Conflict hits ({len(conflict_hits)}) escalated to STAGE. {reason}"
                authority = authority or "OPERATOR_REVIEWED"

        # 6. Sensitivity escalation
        if sensitivity.upper() in ("SECRET", "CREDENTIAL", "PII") and gate_str not in ("BLOCK",):
            gate_str = "STAGE"
            reason = f"Sensitivity={sensitivity} escalated to STAGE. {reason}"
            authority = authority or "OPERATOR_REVIEWED"

        # Map final gate string
        final_gate = WriteGate.BLOCK
        final_reason_code = WriteReasonCode.BLOCKED_POLICY
        if gate_str == "ALLOW":
            final_gate = WriteGate.ALLOW
            final_reason_code = WriteReasonCode.ALLOWED_POLICY if approved_benchmark_write else WriteReasonCode.ALLOWED_LOCAL
        elif gate_str == "STAGE":
            final_gate = WriteGate.STAGE
            final_reason_code = WriteReasonCode.STAGED_SENSITIVITY

        # Refine reason code
        if final_gate == WriteGate.STAGE:
            if dedup_hits:
                final_reason_code = WriteReasonCode.STAGED_DEDUP
            elif conflict_hits:
                final_reason_code = WriteReasonCode.CONFLICT_DETECTED
            elif locality in (StorageLocality.CLOUD, StorageLocality.UNKNOWN):
                final_reason_code = WriteReasonCode.STAGED_SOURCE
            elif sensitivity.upper() in ("SECRET", "CREDENTIAL", "PII"):
                final_reason_code = WriteReasonCode.STAGED_SENSITIVITY
            elif authority in {"EXPLICIT_USER", "SOURCE_BACKED", "OPERATOR_REVIEWED", "MECHANICALLY_CHECKED"}:
                final_reason_code = WriteReasonCode.STAGED_AUTHORITY

        return WriteDecision(
            decision_id=f"dec:{uuid.uuid4().hex[:12]}",
            proposal_id=proposal.proposal_id,
            gate=final_gate,
            reason_code=final_reason_code,
            reason=reason,
            authority_required=authority,
            dedup_hits=dedup_hits,
            conflict_hits=conflict_hits,
            readback_verified=None,
            bridge_used=False,
        )

    def commit(
        self,
        decision: WriteDecision,
        proposal: WriteProposal,
    ) -> WriteResult:
        """Execute a write based on an evaluated decision.

        ALLOW -> write immediately.
        STAGE -> write to local staging only (local_fixture) or return staged result.
        BLOCK -> return blocked result with no write.

        For builtin source, use the bridge (add/replace only).
        """
        if decision.gate == WriteGate.BLOCK:
            return WriteResult(
                ok=False,
                action="blocked",
                entry_id=None,
                decision=decision,
                error=decision.reason,
            )

        if decision.gate == WriteGate.STAGE:
            # For local_fixture, we allow staging (write to store).
            # For cloud/unknown, we do NOT write; return staged without writing.
            adapter = self._registry.get(proposal.source_id)
            locality = StorageLocality.UNKNOWN
            if adapter is not None:
                locality = adapter.capability.source.locality

            if locality in (StorageLocality.LOCAL_ONLY,):
                # Proceed with write but mark as staged
                return self._do_write(proposal, decision, action_label="staged")
            else:
                return WriteResult(
                    ok=False,
                    action="staged",
                    entry_id=None,
                    decision=decision,
                    error=f"Cloud/unknown source {proposal.source_id} write staged; awaiting operator review.",
                )

        # ALLOW path (local-only by construction)
        return self._do_write(proposal, decision, action_label="add")

    def _do_write(
        self,
        proposal: WriteProposal,
        decision: WriteDecision,
        action_label: str,
    ) -> WriteResult:
        """Internal: execute the actual write and readback verify."""
        entry_dict = {
            "entry_type": proposal.entry_type,
            "title": proposal.title,
            "body": proposal.body,
            "labels": proposal.labels,
            "authority_tier": proposal.authority_tier,
        }

        adapter = self._registry.get(proposal.source_id)
        result: Dict[str, Any]
        bridge_used = False

        if proposal.source_id == "builtin":
            # Use bridge for builtin writes (add/replace only, after-the-fact)
            result = self._builtin_bridge.write(proposal)
            bridge_used = True
            if not result.get("ok"):
                return WriteResult(
                    ok=False,
                    action="blocked",
                    entry_id=result.get("entry_id"),
                    decision=decision,
                    error=result.get("error", "builtin bridge failed"),
                )
        elif adapter is not None:
            result = adapter.write(entry_dict)
        else:
            return WriteResult(
                ok=False,
                action="blocked",
                entry_id=None,
                decision=decision,
                error=f"No adapter found for source {proposal.source_id}",
            )

        entry_id = result.get("entry_id")
        write_action = action_label if action_label == "staged" else result.get("action", action_label)

        # Readback verification for non-bridge local writes (fail-closed)
        readback_verification: Optional[Dict[str, Any]] = None
        readback_verified: Optional[bool] = None
        if adapter is not None and entry_id and not bridge_used:
            verifier = ReadbackVerifier(adapter)
            readback_verification = verifier.verify(
                entry_id=entry_id,
                expected_body=proposal.body,
                expected_title=proposal.title,
            )
            readback_verified = readback_verification.get("verified", False)
            if not readback_verified:
                # Fail closed: readback mismatch/missing -> reject write
                rb_error = readback_verification.get("notes", "readback verification failed") if readback_verification else "readback verification failed"
                return WriteResult(
                    ok=False,
                    action="blocked",
                    entry_id=entry_id,
                    decision=WriteDecision(
                        decision_id=decision.decision_id,
                        proposal_id=decision.proposal_id,
                        gate=WriteGate.BLOCK,
                        reason_code=WriteReasonCode.READBACK_FAILED,
                        reason=f"READBACK_FAILED: {rb_error}",
                        authority_required=decision.authority_required,
                        dedup_hits=decision.dedup_hits,
                        conflict_hits=decision.conflict_hits,
                        readback_verified=False,
                        bridge_used=bridge_used,
                    ),
                    readback_verification=readback_verification,
                    error=f"READBACK_FAILED: {rb_error}",
                )

        updated_decision = WriteDecision(
            decision_id=decision.decision_id,
            proposal_id=decision.proposal_id,
            gate=decision.gate,
            reason_code=decision.reason_code,
            reason=decision.reason,
            authority_required=decision.authority_required,
            dedup_hits=decision.dedup_hits,
            conflict_hits=decision.conflict_hits,
            readback_verified=readback_verified,
            bridge_used=bridge_used,
        )

        return WriteResult(
            ok=result.get("ok", False),
            action=write_action,
            entry_id=entry_id,
            decision=updated_decision,
            readback_verification=readback_verification,
            error="",
        )

    def delete(
        self,
        source_id: str,
        entry_id: str,
    ) -> WriteResult:
        """Execute a delete with policy pre-check and readback verification.

        Delete is always staged for non-local sources; for local_fixture,
        it is allowed but emits DELETE_COMMIT audit.
        """
        adapter = self._registry.get(source_id)
        if adapter is None:
            return WriteResult(
                ok=False,
                action="blocked",
                entry_id=entry_id,
                error=f"No adapter found for source {source_id}",
            )

        # Builtin bridge does not support delete — hard block before policy
        if source_id == "builtin":
            return WriteResult(
                ok=False,
                action="blocked",
                entry_id=entry_id,
                error="Built-in memory bridge does not support delete. Use Hermes memory tool directly.",
            )

        # Read target entry to derive effective class from stored metadata
        entry = adapter.readback(entry_id)
        if entry is None:
            return WriteResult(
                ok=False,
                action="blocked",
                entry_id=entry_id,
                error=f"Entry {entry_id} not found in {source_id}; cannot evaluate delete policy.",
            )
        stored_labels = entry.get("labels", {}) if isinstance(entry, dict) else {}
        effective_class = stored_labels.get("memory_class", "UNCLASSIFIED")
        effective_sensitivity = stored_labels.get("sensitivity", "NORMAL")

        # Policy check for delete against the stored target class
        policy_decision = self._evaluator.evaluate(
            memory_class=effective_class,
            proposed_action="delete",
            sensitivity=effective_sensitivity,
            source_id=source_id,
        )
        gate_str = policy_decision.get("gate", "BLOCK")
        if gate_str == "BLOCK":
            return WriteResult(
                ok=False,
                action="blocked",
                entry_id=entry_id,
                error=f"Policy blocks delete for class={effective_class} at {source_id}: {policy_decision.get('reason', '')}",
            )

        # Execute delete on adapter
        if hasattr(adapter, "delete"):
            result = adapter.delete(entry_id)
        else:
            return WriteResult(
                ok=False,
                action="blocked",
                entry_id=entry_id,
                error=f"Adapter for {source_id} does not support delete.",
            )

        # Readback verification: ensure entry is gone
        readback_verification: Optional[Dict[str, Any]] = None
        readback_verified: Optional[bool] = None
        if result.get("ok"):
            gone = adapter.readback(entry_id)
            readback_verified = gone is None
            readback_verification = {
                "verified": readback_verified,
                "hash_matched": readback_verified,
                "notes": "Readback after delete confirms entry absent." if readback_verified else "Entry still present after delete.",
            }

        return WriteResult(
            ok=result.get("ok", False),
            action="delete",
            entry_id=entry_id,
            readback_verification=readback_verification,
            error=result.get("error", ""),
        )

    def supersede(
        self,
        source_id: str,
        old_entry_id: str,
        new_entry: Dict[str, Any],
    ) -> WriteResult:
        """Supersede an entry: atomically replace old with new if the adapter supports it.

        Steps:
        1. Preflight replacement policy evaluation.
        2. Check that the adapter advertises SUPERSEDE maintenance capability.
           If not, refuse supersede before any destructive action.
        3. Call adapter.atomic_supersede. The adapter contract (see
           BaseMemoryAdapter.atomic_supersede) guarantees that on ok=True the
           replacement has already been verified and, if verification failed,
           the old entry has been restored. Callers must not re-BLOCK after an
           adapter-level success.
        4. Planner performs a readback for audit/observability only; a
           mismatch here is logged as a warning (adapter contract violation).

        For builtin source, supersede is blocked (bridge does not support remove).
        """
        # Phase 0: preflight replacement proposal and policy evaluation
        proposal = self.propose_write(source_id, new_entry)
        decision = self.evaluate(proposal)
        if decision.gate == WriteGate.BLOCK:
            return WriteResult(
                ok=False,
                action="supersede",
                entry_id=old_entry_id,
                error=f"Supersede blocked: replacement policy evaluation failed: {decision.reason}",
                decision=decision,
            )

        # Builtin bridge does not support supersede — hard block
        if source_id == "builtin":
            return WriteResult(
                ok=False,
                action="supersede",
                entry_id=old_entry_id,
                error="Built-in memory bridge does not support supersede. Use separate write operations.",
            )

        adapter = self._registry.get(source_id)
        if adapter is None:
            return WriteResult(
                ok=False,
                action="supersede",
                entry_id=old_entry_id,
                error=f"No adapter found for source {source_id}",
            )

        # Phase 0b: evaluate delete policy against the *old* entry's stored class
        old_entry = adapter.readback(old_entry_id)
        if old_entry is None:
            return WriteResult(
                ok=False,
                action="supersede",
                entry_id=old_entry_id,
                error=f"Cannot supersede; old entry {old_entry_id} not found in {source_id}.",
            )
        stored_labels = old_entry.get("labels", {}) if isinstance(old_entry, dict) else {}
        old_class = stored_labels.get("memory_class", "UNCLASSIFIED")
        old_sensitivity = stored_labels.get("sensitivity", "NORMAL")
        del_policy = self._evaluator.evaluate(
            memory_class=old_class,
            proposed_action="delete",
            sensitivity=old_sensitivity,
            source_id=source_id,
        )
        del_gate = del_policy.get("gate", "BLOCK")
        if del_gate == "BLOCK":
            return WriteResult(
                ok=False,
                action="supersede",
                entry_id=old_entry_id,
                error=f"Supersede blocked: delete policy for old entry class={old_class} is BLOCK.",
            )

        # Check adapter advertises atomic supersede capability
        from memory_governor.schemas.capability import MaintenanceCapability
        if MaintenanceCapability.SUPERSEDE not in adapter.capability.source.maintenance:
            return WriteResult(
                ok=False,
                action="supersede",
                entry_id=old_entry_id,
                error=(
                    f"Supersede blocked: adapter {source_id} does not advertise "
                    f"atomic supersede semantics (missing MaintenanceCapability.SUPERSEDE)."
                ),
            )

        # Phase 1: atomic supersede via adapter
        try:
            result = adapter.atomic_supersede(old_entry_id, {
                "entry_type": proposal.entry_type,
                "title": proposal.title,
                "body": proposal.body,
                "labels": proposal.labels,
                "authority_tier": proposal.authority_tier,
            })
        except NotImplementedError:
            return WriteResult(
                ok=False,
                action="supersede",
                entry_id=old_entry_id,
                error=(
                    f"Supersede blocked: adapter {source_id} does not implement "
                    f"atomic_supersede."
                ),
            )

        if not result.get("ok"):
            # Adapter-level atomic replace failed; old entry must still exist
            return WriteResult(
                ok=False,
                action="supersede",
                entry_id=old_entry_id,
                error=f"Atomic supersede failed: {result.get('error', 'unknown adapter error')}",
            )

        entry_id = result.get("entry_id")

        # The adapter is now the source of truth for verification+restore.
        # If the adapter returns ok=True, it has already verified the write
        # internally and guaranteed either rollback on failure or correct
        # content on success.  We perform a lightweight planner-level
        # readback here for audit only — a mismatch after adapter ok=True
        # indicates an adapter contract violation (or external tampering) and
        # is logged as a warning rather than blocking.
        readback_verification: Optional[Dict[str, Any]] = None
        readback_verified: Optional[bool] = None
        if entry_id:
            verifier = ReadbackVerifier(adapter)
            readback_verification = verifier.verify(
                entry_id=entry_id,
                expected_body=proposal.body,
                expected_title=proposal.title,
            )
            readback_verified = readback_verification.get("verified", False)
            if not readback_verified:
                rb_error = readback_verification.get("notes", "readback verification failed") if readback_verification else "readback verification failed"
                logger.warning(
                    "Adapter %s returned ok=True for atomic_supersede but planner-level readback did not verify for entry %s: %s",
                    source_id, entry_id, rb_error,
                )
                # Do NOT block — adapter is the source of truth for verification
                # and restoration. We still include readback_verification in
                # the result for transparency.

        updated_decision = WriteDecision(
            decision_id=decision.decision_id,
            proposal_id=decision.proposal_id,
            gate=decision.gate,
            reason_code=decision.reason_code,
            reason=decision.reason,
            authority_required=decision.authority_required,
            dedup_hits=decision.dedup_hits,
            conflict_hits=decision.conflict_hits,
            readback_verified=readback_verified,
            bridge_used=False,
        )

        return WriteResult(
            ok=True,
            action="supersede",
            entry_id=entry_id,
            decision=updated_decision,
            readback_verification=readback_verification,
            error="",
        )


# ---------------------------------------------------------------------------
# Audit helpers for write events
# ---------------------------------------------------------------------------

def emit_write_audit(
    audit: Any,
    *,
    operation: str,
    actor_kind: str = "AGENT",
    actor_id: str = "governor",
    claim_id: Optional[str] = None,
    result: Optional[Dict[str, Any]] = None,
    reason: str = "",
) -> None:
    """Emit a write-related audit event."""
    if audit is None:
        return
    import json as _json
    import uuid as _uuid
    from datetime import datetime, timezone

    ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    payload = None
    if result:
        payload = {
            "write_result": _json.loads(_json.dumps(result, ensure_ascii=False, default=str)),
        }
    audit.append({
        "event_id": str(_uuid.uuid4()),
        "ts": ts,
        "schema_version": "memory-audit/v1",
        "operation": operation,
        "actor": {"kind": actor_kind, "id": actor_id},
        "session": {"session_id": "", "profile": "", "workspace": ""},
        "claim_id": claim_id,
        "route_results": [
            {
                "target_source": "memory_governor",
                "action": result.get("action", "UNKNOWN") if result else "UNKNOWN",
                "reason": reason,
            },
        ],
        "payload": payload,
    })
