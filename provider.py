"""memory_governor/provider.py — MemoryProvider shell with local audit substrate.

This module implements the Hermes MemoryProvider ABC for the memory_governor
plugin. It exposes a small normalized tool surface and stores all audit/prototype
state under the active ``hermes_home`` directory (profile-scoped), never
hardcoded ``~/.hermes``.

MGOV-03 adds built-in and local-fixture adapters with capability-quarantine routing.
"""
from __future__ import annotations

import json
import logging
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Conditional import: works under full Hermes runtime or standalone tests.
try:
    from agent.memory_provider import MemoryProvider
except Exception:  # pragma: no cover
    from abc import ABC, abstractmethod

    class MemoryProvider(ABC):  # type: ignore[no-redef]
        """Minimal stub for isolated test environments."""

        @property
        @abstractmethod
        def name(self) -> str:
            ...

        @abstractmethod
        def is_available(self) -> bool:
            ...

        @abstractmethod
        def initialize(self, session_id: str, **kwargs) -> None:
            ...

        def system_prompt_block(self) -> str:
            return ""

        def prefetch(self, query: str, *, session_id: str = "") -> str:
            return ""

        def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
            pass

        def sync_turn(
            self,
            user_content: str,
            assistant_content: str,
            *,
            session_id: str = "",
        ) -> None:
            pass

        @abstractmethod
        def get_tool_schemas(self) -> List[Dict[str, Any]]:
            ...

        def handle_tool_call(
            self,
            tool_name: str,
            args: Dict[str, Any],
            **kwargs: Any,
        ) -> str:
            raise NotImplementedError(
                f"Provider does not handle tool {tool_name}"
            )

        def shutdown(self) -> None:
            pass


# ---------------------------------------------------------------------------
# Imports for adapter layer (MGOV-03)
# ---------------------------------------------------------------------------
from memory_governor.adapters import (
    BaseMemoryAdapter,
    BuiltinMemoryAdapter,
    LocalFixtureAdapter,
    ProviderCapabilityRegistry,
)
from memory_governor.adapters.holographic import HolographicAdapter
from memory_governor.adapters.honcho import HonchoAdapter

# MGOV-04: recall pipeline
from memory_governor.recall import run_recall
from memory_governor.schemas.capability import MaintenanceCapability
from memory_governor.schemas.recall import classify_query

# MGOV-05: write pipeline
from memory_governor.write import WritePlanner

# MGOV-06: checkable evidence lane
from memory_governor.checks.executor import CheckExecutor


# ---------------------------------------------------------------------------
# Adapter config plumbing
# ---------------------------------------------------------------------------

class ConfigError(ValueError):
    """Raised when memory_governor configuration is invalid."""


AdapterFactory = Callable[..., BaseMemoryAdapter]


def _default_adapter_factories() -> Dict[str, AdapterFactory]:
    return {
        "builtin": BuiltinMemoryAdapter,
        "local_fixture": LocalFixtureAdapter,
        "honcho": HonchoAdapter,
        "holographic": HolographicAdapter,
    }


# ---------------------------------------------------------------------------
# Tool schemas — small normalized surface, no raw backend fanout
# ---------------------------------------------------------------------------

_MGOV_STATUS_SCHEMA: Dict[str, Any] = {
    "name": "mgov_status",
    "description": (
        "Return the memory governor status: provider name, "
        "availability, initialization state, audit summary, and "
        "loaded policy/capability summaries."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}

_MGOV_AUDIT_QUERY_SCHEMA: Dict[str, Any] = {
    "name": "mgov_audit_query",
    "description": (
        "Query the local governor audit log. Returns recent events "
        "filtered by operation, actor kind, or claim_id."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "description": "Filter by operation name (e.g. RECALL, STAGE, WRITE_COMMIT).",
            },
            "actor_kind": {
                "type": "string",
                "description": "Filter by actor kind (USER, AGENT, OPERATOR, SYSTEM).",
            },
            "claim_id": {
                "type": "string",
                "description": "Filter by claim_id.",
            },
            "limit": {
                "type": "integer",
                "description": "Max events to return (default 20, max 100).",
            },
        },
        "required": [],
    },
}

_MGOV_POLICY_EVAL_SCHEMA: Dict[str, Any] = {
    "name": "mgov_policy_evaluate",
    "description": (
        "Evaluate a memory claim against the loaded policy matrix. "
        "Returns a PolicyDecision with gate, authority_required, and "
        "reason. Does NOT write to any backend."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "memory_class": {
                "type": "string",
                "description": "Memory class string (e.g. PREFERENCE, PROFILE_FACT, TASK_STATE).",
            },
            "sensitivity": {
                "type": "string",
                "description": "Sensitivity label string (e.g. NORMAL, PII, SECRET).",
            },
            "proposed_action": {
                "type": "string",
                "description": "Action to evaluate: read, write, delete, export.",
            },
            "source_id": {
                "type": "string",
                "description": "Proposed source/provider id (e.g. builtin, local_fixture, honcho).",
            },
        },
        "required": ["memory_class", "proposed_action"],
    },
}

_MGOV_SEARCH_SCHEMA: Dict[str, Any] = {
    "name": "mgov_search",
    "description": (
        "Search memory entries across registered adapters. "
        "Returns candidate entries from allowed sources."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query string.",
            },
            "source_id": {
                "type": "string",
                "description": "Optional source filter (e.g. builtin, local_fixture). If omitted, searches all.",
            },
            "limit": {
                "type": "integer",
                "description": "Max results per source (default 10, max 50).",
            },
        },
        "required": ["query"],
    },
}

_MGOV_LIST_SOURCES_SCHEMA: Dict[str, Any] = {
    "name": "mgov_list_sources",
    "description": (
        "List registered memory sources, their availability, "
        "capability summaries, and write quarantine status."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}

_MGOV_LIST_ENTRIES_SCHEMA: Dict[str, Any] = {
    "name": "mgov_list_entries",
    "description": (
        "List entries from one registered memory source when that adapter "
        "advertises LIST maintenance support."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source_id": {
                "type": "string",
                "description": "Source adapter id (e.g. builtin, local_fixture, honcho).",
            },
            "limit": {
                "type": "integer",
                "description": "Max entries to return (default 100, max 500).",
            },
            "entry_type": {
                "type": "string",
                "description": "Optional adapter-native entry_type filter.",
            },
        },
        "required": ["source_id"],
    },
}

_MGOV_READBACK_SCHEMA: Dict[str, Any] = {
    "name": "mgov_readback",
    "description": (
        "Read back a single memory entry by entry_id from a specific source. "
        "Requires source_id and entry_id."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source_id": {
                "type": "string",
                "description": "Source adapter id (e.g. builtin, local_fixture).",
            },
            "entry_id": {
                "type": "string",
                "description": "Adapter-native entry id to read back.",
            },
        },
        "required": ["source_id", "entry_id"],
    },
}

_MGOV_WRITE_ENTRY_SCHEMA: Dict[str, Any] = {
    "name": "mgov_write_entry",
    "description": (
        "Write a memory entry to a specific source. Subject to capability "
        "quarantine: only sources with write_gate=ALLOW succeed. "
        "Sensitive entries may be staged or blocked by policy."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source_id": {
                "type": "string",
                "description": "Target source adapter id (e.g. local_fixture).",
            },
            "entry": {
                "type": "object",
                "description": (
                    "Entry payload dict. Must include at least 'body'. "
                    "Optional: 'title', 'entry_type', 'labels', 'authority_tier'."
                ),
            },
        },
        "required": ["source_id", "entry"],
    },
}

_MGOV_DELETE_ENTRY_SCHEMA: Dict[str, Any] = {
    "name": "mgov_delete_entry",
    "description": (
        "Delete a memory entry from a specific source. Subject to policy "
        "and capability quarantine. Returns readback-verified result."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source_id": {
                "type": "string",
                "description": "Target source adapter id.",
            },
            "entry_id": {
                "type": "string",
                "description": "Adapter-native entry id to delete.",
            },
        },
        "required": ["source_id", "entry_id"],
    },
}

_MGOV_SUPERSEDE_ENTRY_SCHEMA: Dict[str, Any] = {
    "name": "mgov_supersede_entry",
    "description": (
        "Supersede an entry: delete the old entry and write a new one. "
        "Subject to full policy and readback verification pipeline."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source_id": {
                "type": "string",
                "description": "Target source adapter id.",
            },
            "old_entry_id": {
                "type": "string",
                "description": "Entry id to delete.",
            },
            "new_entry": {
                "type": "object",
                "description": "New entry payload dict (same shape as mgov_write_entry entry).",
            },
        },
        "required": ["source_id", "old_entry_id", "new_entry"],
    },
}

# MGOV-06: checkable evidence tool
_MGOV_CHECK_EVIDENCE_SCHEMA: Dict[str, Any] = {
    "name": "mgov_check_evidence",
    "description": (
        "Execute a checkable evidence check and return a scoped CheckArtifact. "
        "Supported check_types: HASH, COMMAND, SCHEMA, SOURCE_OBSERVATION, "
        "POLICY_SAT, TEST. Results are scoped (e.g. schema-valid, policy-unsat) "
        "and never claim natural-language truth."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "check_type": {
                "type": "string",
                "description": "Check type: HASH, COMMAND, SCHEMA, SOURCE_OBSERVATION, POLICY_SAT, TEST, DIFF.",
            },
            "original_nl_claim": {
                "type": "string",
                "description": "The natural-language claim being checked.",
            },
            "formalized_claim": {
                "type": "string",
                "description": "Narrowed executable or formalized subclaim.",
            },
            "assumptions": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Explicit assumptions under which the check is valid.",
            },
            "command": {
                "type": "string",
                "description": "Command or tool invocation string (for COMMAND, TEST).",
            },
            "inputs": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Input file paths for the check.",
            },
            "timeout_seconds": {
                "type": "integer",
                "description": "Timeout in seconds (default 30).",
            },
            "caveats": {
                "type": "array",
                "items": {"type": "string"},
                "description": "What the result does NOT prove.",
            },
        },
        "required": ["check_type", "original_nl_claim"],
    },
}

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Audit log substrate
# ---------------------------------------------------------------------------

@dataclass
class AuditLogState:
    """Runtime state for the local audit log substrate."""
    path: Path
    lock: threading.Lock = field(default_factory=threading.Lock)
    seq: int = 0

    def append(self, record: Dict[str, Any]) -> None:
        """Thread-safe JSONL append."""
        with self.lock:
            self.seq += 1
            record["seq"] = self.seq
            line = json.dumps(record, ensure_ascii=False, default=str)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def query(
        self,
        *,
        operation: Optional[str] = None,
        actor_kind: Optional[str] = None,
        claim_id: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Read back recent events with optional filters."""
        if not self.path.exists():
            return []
        results: List[Dict[str, Any]] = []
        with self.lock:
            try:
                with self.path.open("r", encoding="utf-8") as f:
                    lines = f.readlines()
            except OSError:
                return []
        # Process newest-first, apply filters
        for line in reversed(lines):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if operation and rec.get("operation") != operation:
                continue
            if actor_kind and rec.get("actor", {}).get("kind") != actor_kind:
                continue
            if claim_id and rec.get("claim_id") != claim_id:
                continue
            results.append(rec)
            if len(results) >= limit:
                break
        return results


# ---------------------------------------------------------------------------
# Policy evaluator — uses MGOV-01 schemas, lightweight lookup
# ---------------------------------------------------------------------------

class PolicyEvaluator:
    """Lightweight policy evaluator using loaded YAML fixtures."""

    def __init__(self, policy_path: Optional[Path] = None):
        self._rules: List[Dict[str, Any]] = []
        self._policy_id = "default-v1"
        if policy_path is None:
            # Default to bundled fixture relative to this module
            policy_path = Path(__file__).parent / "policy" / "fixtures" / "default_policy.yaml"
        if policy_path.exists():
            try:
                import yaml
                data = yaml.safe_load(policy_path.read_text()) or {}
                self._policy_id = data.get("policy_id", "default-v1")
                self._rules = list(data.get("rules", []))
            except Exception:
                logger.warning("Failed to load policy from %s", policy_path)
        else:
            logger.warning("Default policy fixture not found at %s", policy_path)

    def evaluate(
        self,
        memory_class: str,
        proposed_action: str,
        sensitivity: str = "NORMAL",
        source_id: str = "builtin",
    ) -> Dict[str, Any]:
        """Evaluate a claim against the loaded policy.

        Returns a dict shaped like PolicyDecision.to_dict().
        """
        # Find matching rule by memory_class
        rule = None
        for r in self._rules:
            if r.get("memory_class") == memory_class:
                rule = r
                break

        if rule is None:
            return {
                "decision_id": str(uuid.uuid4()),
                "rule_id": "default-fallback",
                "memory_class": memory_class,
                "gate": "BLOCK",
                "authority_required": "",
                "dedup_check": False,
                "conflict_check": False,
                "reason": f"No rule for memory_class={memory_class}; fail-closed default BLOCK.",
            }

        action_key = proposed_action.lower()
        action_policy = rule.get(action_key) or rule.get("write")
        if not isinstance(action_policy, dict):
            action_policy = {}

        # Determine default gate
        if action_key == "read" and rule.get("read") is not None:
            # Read with explicit read policy defaults to ALLOW; restrictions
            # come from allowed_sources / denied_sources / max_sensitivity.
            gate = action_policy.get("gate", "ALLOW")
        else:
            gate = action_policy.get("gate", "BLOCK")
        authority = action_policy.get("authority_required", "")
        dedup = bool(action_policy.get("dedup_check", False))
        conflict = bool(action_policy.get("conflict_check", False))

        # Source-specific policy checks: fail closed when source is denied or
        # absent from allowed_sources for this action.
        allowed_sources = action_policy.get("allowed_sources")
        denied_sources = action_policy.get("denied_sources")
        if denied_sources is not None and source_id in denied_sources:
            gate = "BLOCK"
            reason = (
                f"Source '{source_id}' is explicitly denied for "
                f"{memory_class}/{proposed_action}."
            )
            return {
                "decision_id": str(uuid.uuid4()),
                "rule_id": rule.get("rule_id", "unknown"),
                "memory_class": memory_class,
                "gate": gate,
                "authority_required": authority or "",
                "dedup_check": dedup,
                "conflict_check": conflict,
                "reason": reason,
            }
        if allowed_sources is not None and source_id not in allowed_sources:
            gate = "BLOCK"
            reason = (
                f"Source '{source_id}' not in allowed_sources for "
                f"{memory_class}/{proposed_action}. Allowed: {allowed_sources}."
            )
            return {
                "decision_id": str(uuid.uuid4()),
                "rule_id": rule.get("rule_id", "unknown"),
                "memory_class": memory_class,
                "gate": gate,
                "authority_required": authority or "",
                "dedup_check": dedup,
                "conflict_check": conflict,
                "reason": reason,
            }

        # Sensitivity escalation: SECRET/CREDENTIAL on write -> BLOCK unless explicitly allowed
        if proposed_action.lower() in ("write", "delete") and sensitivity.upper() in ("SECRET", "CREDENTIAL", "PII"):
            if gate != "BLOCK":
                gate = "STAGE"
                authority = authority or "OPERATOR_REVIEWED"
                reason = (
                    f"Sensitivity={sensitivity} escalated to STAGE for {proposed_action}. "
                    f"Rule gate was {action_policy.get('gate', 'BLOCK')}."
                )
                return {
                    "decision_id": str(uuid.uuid4()),
                    "rule_id": rule.get("rule_id", "unknown"),
                    "memory_class": memory_class,
                    "gate": gate,
                    "authority_required": authority,
                    "dedup_check": dedup,
                    "conflict_check": conflict,
                    "reason": reason,
                }

        return {
            "decision_id": str(uuid.uuid4()),
            "rule_id": rule.get("rule_id", "unknown"),
            "memory_class": memory_class,
            "gate": gate,
            "authority_required": authority,
            "dedup_check": dedup,
            "conflict_check": conflict,
            "reason": f"Matched rule {rule.get('rule_id', 'unknown')} for action={proposed_action}.",
        }

    @property
    def summary(self) -> Dict[str, Any]:
        return {
            "policy_id": self._policy_id,
            "rule_count": len(self._rules),
            "memory_classes": list({r.get("memory_class") for r in self._rules if r.get("memory_class")}),
        }


# ---------------------------------------------------------------------------
# MemoryProvider implementation
# ---------------------------------------------------------------------------

class MemoryGovernorProvider(MemoryProvider):
    """Memory governor provider shell with local audit substrate."""

    def __init__(self, *, adapter_factories: Optional[Dict[str, AdapterFactory]] = None) -> None:
        self._hermes_home: Optional[Path] = None
        self._session_id: str = ""
        self._profile: str = ""
        self._workspace: str = ""
        self._platform: str = ""
        self._config: Dict[str, Any] = {}
        self._audit: Optional[AuditLogState] = None
        self._evaluator: Optional[PolicyEvaluator] = None
        self._initialized: bool = False
        self._lock = threading.Lock()
        # MGOV-03: adapter layer
        self._registry = ProviderCapabilityRegistry()
        self._adapters: List[BaseMemoryAdapter] = []
        self._adapter_factories: Dict[str, AdapterFactory] = _default_adapter_factories()
        if adapter_factories:
            self._adapter_factories.update(adapter_factories)
        # MGOV-05: write planner
        self._planner: Optional[WritePlanner] = None

    @property
    def name(self) -> str:
        return "memory_governor"

    def is_available(self) -> bool:
        """Always available for local governance; no external credentials."""
        return True

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        """Set up profile-scoped audit log, policy evaluator, and adapters.

        kwargs must include ``hermes_home`` (str). All other kwargs are
        optional but stored for audit context.
        """
        hermes_home = kwargs.get("hermes_home")
        if not hermes_home:
            raise ValueError("memory_governor initialize() requires hermes_home")
        self._hermes_home = Path(str(hermes_home)).expanduser().resolve()
        self._session_id = str(session_id)
        self._profile = str(kwargs.get("agent_identity", "default"))
        self._workspace = str(kwargs.get("agent_workspace", ""))
        self._platform = str(kwargs.get("platform", "cli"))
        raw_config = kwargs.get("config") or {}
        if not isinstance(raw_config, dict):
            raise ConfigError("memory_governor config must be a mapping")
        self._config = dict(raw_config)

        # Audit log under active hermes_home (profile-scoped)
        audit_dir = self._hermes_home / "memory_governor" / "audit"
        audit_path = audit_dir / "audit.jsonl"
        self._audit = AuditLogState(path=audit_path)

        # Load default policy fixture if present
        policy_path = Path(__file__).parent / "policy" / "fixtures" / "default_policy.yaml"
        self._evaluator = PolicyEvaluator(policy_path)

        # MGOV-03: initialize adapters
        self._init_adapters()

        # MGOV-05: initialize write planner after adapters/registry are ready
        self._planner = WritePlanner(
            registry=self._registry,
            evaluator=self._evaluator,
            audit=self._audit,
        )

        # Bootstrap audit: initialization event
        self._audit.append({
            "event_id": str(uuid.uuid4()),
            "ts": _iso_now(),
            "schema_version": "memory-audit/v1",
            "operation": "RECALL",
            "actor": {"kind": "SYSTEM", "id": "governor"},
            "session": {
                "session_id": self._session_id,
                "profile": self._profile,
                "workspace": self._workspace,
            },
            "policy": {
                "policy_id": self._evaluator.summary["policy_id"],
                "rule_id": "init",
                "rule_version": "1",
            },
            "claim_id": None,
            "route_results": [
                {
                    "target_source": "memory_governor",
                    "action": "ALLOW",
                    "reason": "provider initialized",
                },
            ],
            "payload": None,
        })

        self._initialized = True
        logger.info(
            "MemoryGovernor initialized: hermes_home=%s session=%s profile=%s adapters=%s",
            self._hermes_home,
            self._session_id,
            self._profile,
            len(self._adapters),
        )

    def _memory_governor_config(self) -> Dict[str, Any]:
        """Return the memory_governor subsection, accepting direct-section config too."""
        if "memory_governor" in self._config:
            section = self._config.get("memory_governor")
            if not isinstance(section, dict):
                raise ConfigError("memory_governor config must be a mapping")
            return section
        return self._config

    def _adapter_config(self) -> Dict[str, Any]:
        section = self._memory_governor_config().get("adapters", {})
        if section is None:
            return {}
        if not isinstance(section, dict):
            raise ConfigError("memory_governor.adapters must be a mapping")
        return section

    def _enabled_adapter_ids(self, adapters_config: Dict[str, Any]) -> List[str]:
        enabled = adapters_config.get("enabled")
        if enabled is None:
            return ["builtin", "local_fixture"]
        if not isinstance(enabled, list) or not all(isinstance(item, str) for item in enabled):
            raise ConfigError("memory_governor.adapters.enabled must be a list of adapter ids")
        unknown = [adapter_id for adapter_id in enabled if adapter_id not in self._adapter_factories]
        if unknown:
            raise ConfigError(
                "unknown memory_governor adapter(s) in memory_governor.adapters.enabled: "
                + ", ".join(unknown)
            )
        return list(enabled)

    def _init_adapters(self) -> None:
        """Register and initialize configured adapters."""
        adapters_config = self._adapter_config()
        enabled_ids = self._enabled_adapter_ids(adapters_config)

        # Validate adapter-local configs before registration so invalid config
        # cannot leave a partially registered source set behind.
        local_configs: Dict[str, Dict[str, Any]] = {}
        for adapter_id in enabled_ids:
            adapter_config = adapters_config.get(adapter_id, {})
            if adapter_config is None:
                adapter_config = {}
            if not isinstance(adapter_config, dict):
                raise ConfigError(f"memory_governor.adapters.{adapter_id} must be a mapping")
            local_configs[adapter_id] = dict(adapter_config)

        self._registry = ProviderCapabilityRegistry()
        self._adapters = []
        for adapter_id in enabled_ids:
            factory = self._adapter_factories[adapter_id]
            adapter = factory(hermes_home=self._hermes_home, config=local_configs[adapter_id])
            adapter.initialize()
            self._adapters.append(adapter)
            self._registry.register(adapter)

        # Cloud adapters are NOT auto-registered; they require explicit
        # capability fixtures or operator opt-in to avoid accidental writes.

    def system_prompt_block(self) -> str:
        if not self._initialized or not self._evaluator:
            return ""
        summary = self._evaluator.summary
        audit_ok = self._audit is not None and self._audit.path.exists() if self._audit else False
        # MGOV-03: show adapter summary
        adapter_lines: List[str] = []
        for info in self._registry.list_adapters():
            status = "ready" if info["available"] else "offline"
            adapter_lines.append(
                f"  - {info['display_name']} ({info['source_id']}) [{status}]"
            )
        adapters_str = "\n".join(adapter_lines) if adapter_lines else "  (none)"
        return (
            f"# Memory Governor\n"
            f"Active (local governance shell). Policy: {summary['policy_id']} "
            f"({summary['rule_count']} rules). "
            f"Audit: {'configured' if audit_ok else 'none'}.\n"
            f"Registered sources:\n{adapters_str}"
        )

    # ------------------------------------------------------------------
    # MGOV-04: policy-filtered recall with cited brief
    # ------------------------------------------------------------------

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Run the recall pipeline and return a cited memory brief.

        Emits a replayable audit event capturing candidate sources,
        selected/skipped reasons, and output hash.
        """
        if not self._initialized or not self._evaluator:
            return ""

        brief = run_recall(
            query=query,
            evaluator=self._evaluator,
            adapters=self._adapters,
            token_limit=400.0,
            limit_per_source=10,
        )

        # Build canonical skip list for audit
        selected_sources = {sid for sid, _ in brief.sections}
        skipped_sources = {}
        for sk in brief.skipped:
            if sk.source_id not in skipped_sources:
                skipped_sources[sk.source_id] = {
                    "reason_code": sk.reason_code.name,
                    "reason": sk.reason,
                    "memory_class": sk.memory_class,
                }

        self._log_recall_audit(
            query=query,
            selected_sources=list(selected_sources),
            skipped_sources=skipped_sources,
            brief=brief,
        )

        return brief.to_text()

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """V1: execute immediately; background queue deferred."""
        # V1 runs synchronously; future iterations may queue and debounce.
        self.prefetch(query, session_id=session_id)

    # ------------------------------------------------------------------
    # Tool schemas
    # ------------------------------------------------------------------

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        # MGOV-03: add search, list_sources, readback, write_entry
        # MGOV-05: add delete, supersede
        return [
            _MGOV_STATUS_SCHEMA,
            _MGOV_AUDIT_QUERY_SCHEMA,
            _MGOV_POLICY_EVAL_SCHEMA,
            _MGOV_SEARCH_SCHEMA,
            _MGOV_LIST_SOURCES_SCHEMA,
            _MGOV_LIST_ENTRIES_SCHEMA,
            _MGOV_READBACK_SCHEMA,
            _MGOV_WRITE_ENTRY_SCHEMA,
            _MGOV_DELETE_ENTRY_SCHEMA,
            _MGOV_SUPERSEDE_ENTRY_SCHEMA,
            _MGOV_CHECK_EVIDENCE_SCHEMA,
        ]

    def handle_tool_call(
        self,
        tool_name: str,
        args: Any,
        **kwargs: Any,
    ) -> str:
        if not self._initialized:
            return _tool_error("MemoryGovernor not initialized")

        args = _normalize_args(args)
        if isinstance(args, str):
            # _normalize_args returned a pre-serialized error JSON string
            return args

        try:
            if tool_name == "mgov_status":
                return self._tool_status()
            if tool_name == "mgov_audit_query":
                return self._tool_audit_query(args)
            if tool_name == "mgov_policy_evaluate":
                return self._tool_policy_evaluate(args)
            # MGOV-03 new tools
            if tool_name == "mgov_search":
                return self._tool_search(args)
            if tool_name == "mgov_list_sources":
                return self._tool_list_sources()
            if tool_name == "mgov_list_entries":
                return self._tool_list_entries(args)
            if tool_name == "mgov_readback":
                return self._tool_readback(args)
            if tool_name == "mgov_write_entry":
                return self._tool_write_entry(args)
            # MGOV-05 new tools
            if tool_name == "mgov_delete_entry":
                return self._tool_delete_entry(args)
            if tool_name == "mgov_supersede_entry":
                return self._tool_supersede_entry(args)
            # MGOV-06 new tool
            if tool_name == "mgov_check_evidence":
                return self._tool_check_evidence(args)
        except Exception as e:
            logger.warning("mgov tool %s failed: %s", tool_name, e, exc_info=True)
            return _tool_error(f"{tool_name} failed: {e}")

        return _tool_error(f"Unknown tool: {tool_name}")

    # ------------------------------------------------------------------
    # Existing tools (MGOV-02)
    # ------------------------------------------------------------------

    def _tool_status(self) -> str:
        summary = self._evaluator.summary if self._evaluator else {}
        audit_event_count = 0
        if self._audit and self._audit.path.exists():
            try:
                with self._audit.path.open("r", encoding="utf-8") as f:
                    audit_event_count = sum(1 for _ in f if _.strip())
            except Exception:
                pass
        # MGOV-03: include adapter summaries
        adapter_summaries = self._registry.list_adapters()
        result = {
            "ok": True,
            "provider": self.name,
            "available": self.is_available(),
            "initialized": self._initialized,
            "session_id": self._session_id,
            "profile": self._profile,
            "platform": self._platform,
            "audit_configured": self._audit is not None and self._audit.path.exists() if self._audit else False,
            "audit_scope": "profile",
            "audit_event_count": audit_event_count,
            "policy": summary,
            "sources": adapter_summaries,
        }
        self._log_audit("RECALL", claim_id=None, reason="status queried")
        return json.dumps(result)

    def _tool_audit_query(self, args: Dict[str, Any]) -> str:
        limit = int(args.get("limit", 20))
        limit = max(1, min(limit, 100))
        results = self._audit.query(
            operation=args.get("operation"),
            actor_kind=args.get("actor_kind"),
            claim_id=args.get("claim_id"),
            limit=limit,
        )
        self._log_audit("RECALL", claim_id=args.get("claim_id"), reason="audit queried")
        return json.dumps({"ok": True, "count": len(results), "events": results})

    def _tool_policy_evaluate(self, args: Dict[str, Any]) -> str:
        memory_class = str(args.get("memory_class", ""))
        proposed_action = str(args.get("proposed_action", ""))
        sensitivity = str(args.get("sensitivity", "NORMAL"))
        source_id = str(args.get("source_id", "builtin"))
        if not memory_class or not proposed_action:
            return _tool_error("memory_class and proposed_action are required")
        decision = self._evaluator.evaluate(
            memory_class=memory_class,
            proposed_action=proposed_action,
            sensitivity=sensitivity,
            source_id=source_id,
        )
        self._log_audit(
            "WRITE_PROPOSE",
            claim_id=None,
            reason=f"policy evaluated {memory_class}/{proposed_action} -> {decision['gate']}",
        )
        return json.dumps({"ok": True, "decision": decision})

    # ------------------------------------------------------------------
    # New tools (MGOV-03)
    # ------------------------------------------------------------------

    def _tool_search(self, args: Dict[str, Any]) -> str:
        query = str(args.get("query", ""))
        source_filter = args.get("source_id")
        limit = int(args.get("limit", 10))
        limit = max(1, min(limit, 50))
        if not query:
            return _tool_error("query is required")

        if not self._evaluator:
            return _tool_error("Policy evaluator not initialized")

        # MGOV-R08 B1: route search through the same policy-filtered path as prefetch
        from memory_governor.recall import select_sources_for_read
        from memory_governor.schemas.recall import classify_query

        qclasses = classify_query(query)
        selected_adapters, skipped = select_sources_for_read(qclasses, self._evaluator, self._adapters)

        # Apply optional source filter post-policy-selection
        if source_filter is not None:
            selected_adapters = [a for a in selected_adapters if a.source_id == source_filter]
            # Also note skipped ones that don't match the filter
            skipped = [s for s in skipped if s.source_id == source_filter]

        results: List[Dict[str, Any]] = []
        searched_sources: List[str] = []
        for adapter in selected_adapters:
            if not adapter.is_available():
                continue
            try:
                entries = adapter.search(query, limit=limit)
                for e in entries:
                    e["_source_id"] = adapter.source_id
                results.extend(entries)
                searched_sources.append(adapter.source_id)
            except Exception as exc:
                logger.warning("search failed for %s: %s", adapter.source_id, exc)

        self._log_audit(
            "RECALL",
            claim_id=None,
            reason=f"search '{query}' in {searched_sources} (skipped: {[s.source_id for s in skipped]})",
        )
        return json.dumps({
            "ok": True,
            "count": len(results),
            "results": results,
            "skipped_sources": [s.to_dict() for s in skipped],
        })

    def _tool_list_sources(self) -> str:
        sources = self._registry.list_adapters()
        self._log_audit("RECALL", claim_id=None, reason="sources listed")
        return json.dumps({"ok": True, "count": len(sources), "sources": sources})

    @staticmethod
    def _adapter_supports_readback(adapter: BaseMemoryAdapter) -> bool:
        supports = getattr(adapter, "supports_readback", None)
        if callable(supports):
            return bool(supports())
        return True

    @staticmethod
    def _adapter_has_maintenance(adapter: BaseMemoryAdapter, capability: MaintenanceCapability) -> bool:
        return capability in adapter.capability.source.maintenance

    def _tool_list_entries(self, args: Dict[str, Any]) -> str:
        source_id = str(args.get("source_id", ""))
        if not source_id:
            return _tool_error("source_id is required")
        limit = int(args.get("limit", 100))
        limit = max(1, min(limit, 500))
        entry_type = args.get("entry_type")
        if entry_type is not None:
            entry_type = str(entry_type)
        adapter = self._registry.get(source_id)
        if adapter is None:
            return _tool_error(f"Unknown source: {source_id}")
        if not adapter.is_available():
            return _tool_error(f"Source {source_id} is not available")
        if not self._adapter_has_maintenance(adapter, MaintenanceCapability.LIST):
            reason = (
                "honcho_list_not_supported_by_client"
                if source_id == "honcho"
                else f"{source_id}_list_not_supported_by_adapter"
            )
            return json.dumps({
                "ok": False,
                "source_id": source_id,
                "action": "unsupported",
                "reason": reason,
            })
        if source_id not in {"holographic", "local_fixture"}:
            return json.dumps({
                "ok": False,
                "source_id": source_id,
                "action": "refuse",
                "reason": f"{source_id}_bulk_list_not_allowed_by_memory_governor_v1",
            })
        entries = adapter.list_entries(limit=limit, entry_type=entry_type)
        self._log_audit("RECALL", claim_id=None, reason=f"list_entries {source_id}")
        return json.dumps({"ok": True, "source_id": source_id, "count": len(entries), "entries": entries})

    def _tool_readback(self, args: Dict[str, Any]) -> str:
        source_id = str(args.get("source_id", ""))
        entry_id = str(args.get("entry_id", ""))
        if not source_id or not entry_id:
            return _tool_error("source_id and entry_id are required")
        adapter = self._registry.get(source_id)
        if adapter is None:
            return _tool_error(f"Unknown source: {source_id}")
        if not adapter.is_available():
            return _tool_error(f"Source {source_id} is not available")
        if not self._adapter_supports_readback(adapter):
            reason = (
                "honcho_readback_not_supported_by_client"
                if source_id == "honcho"
                else f"{source_id}_readback_not_supported_by_adapter"
            )
            return json.dumps({
                "ok": False,
                "source_id": source_id,
                "entry_id": entry_id,
                "action": "unsupported",
                "reason": reason,
            })
        entry = adapter.readback(entry_id)
        if entry is None:
            return _tool_error(f"Entry {entry_id} not found in {source_id}")
        self._log_audit("RECALL", claim_id=None, reason=f"readback {source_id}/{entry_id}")
        return json.dumps({"ok": True, "entry": entry})

    def _tool_write_entry(self, args: Dict[str, Any]) -> str:
        source_id = str(args.get("source_id", ""))
        entry = args.get("entry")
        if not source_id:
            return _tool_error("source_id is required")
        if not isinstance(entry, dict):
            return _tool_error("entry must be an object/dict")
        if self._planner is None:
            return _tool_error("Write planner not initialized")

        # Capability quarantine pre-check (fast fail before planner)
        quarantine = self._registry.quarantine_info(source_id)
        if not quarantine["write_allowed"]:
            self._log_audit(
                "REJECT",
                claim_id=None,
                reason=f"QUARANTINE: write to {source_id} blocked: {quarantine.get('reason', '')}",
            )
            return json.dumps({
                "ok": False,
                "error": quarantine["reason"],
                "quarantine": quarantine,
            })

        # Route through WritePlanner: propose -> evaluate -> commit
        proposal = self._planner.propose_write(source_id, entry)
        decision = self._planner.evaluate(proposal)
        result = self._planner.commit(decision, proposal)
        result_dict = result.to_dict()

        # Audit decision metadata only (never raw body text from result)
        if result.ok:
            audit_op = "WRITE_COMMIT"
            gate = decision.gate.name if decision else "UNKNOWN"
            reason_code = decision.reason_code.name if decision else "UNKNOWN"
            audit_reason = (
                f"{result.action} to {source_id} ok={result.ok} "
                f"gate={gate} reason_code={reason_code} "
                f"entry_id={result.entry_id}"
            )
        else:
            audit_op = "REJECT"
            gate = decision.gate.name if decision else "UNKNOWN"
            reason_code = decision.reason_code.name if decision else "UNKNOWN"
            audit_reason = (
                f"{result.action} at {source_id} ok={result.ok} "
                f"gate={gate} reason_code={reason_code} "
                f"error={result.error}"
            )
        self._log_audit(audit_op, claim_id=result.entry_id, reason=audit_reason)
        return json.dumps(result_dict)

    def _tool_delete_entry(self, args: Dict[str, Any]) -> str:
        source_id = str(args.get("source_id", ""))
        entry_id = str(args.get("entry_id", ""))
        if not source_id or not entry_id:
            return _tool_error("source_id and entry_id are required")
        adapter = self._registry.get(source_id)
        if adapter is not None and not self._adapter_has_maintenance(adapter, MaintenanceCapability.DELETE):
            reason = (
                "honcho_delete_not_supported_by_memory_governor_v1"
                if source_id == "honcho"
                else f"{source_id}_delete_not_supported_by_adapter"
            )
            self._log_audit("REJECT", claim_id=entry_id, reason=f"delete {source_id}/{entry_id} refused: {reason}")
            return json.dumps({
                "ok": False,
                "source_id": source_id,
                "entry_id": entry_id,
                "action": "refuse",
                "reason": reason,
            })
        if self._planner is None:
            return _tool_error("Write planner not initialized")

        result = self._planner.delete(source_id, entry_id)
        audit_op = "DELETE_COMMIT" if result.ok else "REJECT"
        notes = ""
        if result.readback_verification:
            notes = result.readback_verification.get("notes", "")
        self._log_audit(
            audit_op,
            claim_id=entry_id,
            reason=f"delete {source_id}/{entry_id} ok={result.ok} notes={notes}",
        )
        return json.dumps(result.to_dict())

    def _tool_supersede_entry(self, args: Dict[str, Any]) -> str:
        source_id = str(args.get("source_id", ""))
        old_entry_id = str(args.get("old_entry_id", ""))
        new_entry = args.get("new_entry")
        if not source_id or not old_entry_id:
            return _tool_error("source_id and old_entry_id are required")
        if not isinstance(new_entry, dict):
            return _tool_error("new_entry must be an object/dict")
        if self._planner is None:
            return _tool_error("Write planner not initialized")

        result = self._planner.supersede(source_id, old_entry_id, new_entry)
        audit_op = "WRITE_COMMIT" if result.ok else "REJECT"
        self._log_audit(
            audit_op,
            claim_id=result.entry_id or old_entry_id,
            reason=f"supersede {source_id}/{old_entry_id} ok={result.ok}",
        )
        return json.dumps(result.to_dict())

    # ------------------------------------------------------------------
    # Checkable evidence tool (MGOV-06)
    # ------------------------------------------------------------------

    def _tool_check_evidence(self, args: Dict[str, Any]) -> str:
        from memory_governor.checks.artifact_builder import CheckArtifactBuilder
        from memory_governor.schemas.check import (
            CheckType,
            BackendKind,
        )

        check_type_str = str(args.get("check_type", "")).upper()
        original_nl_claim = str(args.get("original_nl_claim", ""))
        formalized_claim = str(args.get("formalized_claim", ""))
        assumptions = args.get("assumptions") or []
        command = str(args.get("command", ""))
        inputs = args.get("inputs") or []
        timeout_seconds = int(args.get("timeout_seconds", 30))
        caveats = args.get("caveats") or []

        if not original_nl_claim:
            return _tool_error("original_nl_claim is required")

        try:
            ct = CheckType[check_type_str]
        except KeyError:
            valid = ", ".join(t.name for t in CheckType)
            return _tool_error(f"Unknown check_type='{check_type_str}'. Valid: {valid}")

        builder = CheckArtifactBuilder()
        builder.check_type(ct)
        builder.original_claim(original_nl_claim)
        builder.formalized_claim(formalized_claim)
        for a in assumptions:
            builder.assumption(a)
        for c in caveats:
            builder.caveat(c)

        for p in inputs:
            builder.input_path(str(p))

        if command:
            builder.backend(BackendKind.SHELL, "cmd", command=command, timeout_seconds=timeout_seconds)

        artifact = builder.build()
        executor = CheckExecutor()
        result = executor.execute(artifact)
        rdict = result.to_dict()

        self._log_audit(
            "CHECK",
            claim_id=result.artifact_id,
            reason=(
                f"check_evidence {ct.name} artifact_id={result.artifact_id} "
                f"status={result.check_status.name}"
            ),
        )
        return json.dumps({"ok": True, "artifact": rdict})

    # ------------------------------------------------------------------
    # Audit helpers
    # ------------------------------------------------------------------

    def _log_recall_audit(
        self,
        *,
        query: str,
        selected_sources: list[str],
        skipped_sources: dict[str, dict[str, str]],
        brief: Any,  # RecallBrief
    ) -> None:
        """Emit a replayable RECALL event for the prefetch pipeline.

        Records query hash/redacted excerpt, selected/skipped reasons,
        source refs, output hash, and policy hash/reason codes.
        Sensitive raw content is not placed in audit logs.
        """
        if self._audit is None or self._evaluator is None:
            return
        policy_summary = self._evaluator.summary
        route_results: list[dict[str, Any]] = []
        for sid in selected_sources:
            route_results.append({
                "target_source": sid,
                "action": "ALLOW",
                "reason": "selected by recall pipeline",
            })
        for sid, info in skipped_sources.items():
            route_results.append({
                "target_source": sid,
                "action": "BLOCK",
                "reason": f"{info['reason_code']}: {info['reason']}",
            })

        def _redact_excerpt(text: str, max_len: int = 60) -> str:
            import re
            if not text:
                return ""
            # Redact common secret/credential/token/password patterns
            redacted = re.sub(
                r"(?i)(password|secret|token|api[_\-]?key|credential|pass)\s*[:=\s]+\S+",
                lambda m: m.group(0).split("=", 1)[0] + "=" if "=" in m.group(0) else m.group(0).split(":", 1)[0] + ":" + "[REDACTED]",
                text,
            )
            # If redaction leaves something that still looks like a secret literal, force full redaction
            if re.search(r"(?i)(password|secret|token)\s*[:=]\s*[^\s]{4,}", redacted):
                redacted = "[QUERY_REDACTED]"
            # Also redact long alphanumeric sequences that look like keys/tokens
            if re.search(r"\b[A-Za-z0-9_\-]{20,}\b", redacted):
                redacted = re.sub(r"\b[A-Za-z0-9_\-]{20,}\b", "[REDACTED]", redacted)
            return redacted[:max_len]

        # Sensitivity-aware handling: if query classification suggests sensitive content, omit excerpt entirely
        qclasses = classify_query(query) if query else []
        has_sensitive_class = any(qc.name == "SENSITIVE_FACT" for qc in qclasses)
        query_excerpt = "[OMITTED_FOR_SENSITIVITY]" if has_sensitive_class else _redact_excerpt(query)

        self._audit.append({
            "event_id": str(uuid.uuid4()),
            "ts": _iso_now(),
            "schema_version": "memory-audit/v1",
            "operation": "RECALL",
            "actor": {"kind": "AGENT", "id": self._profile or "governor"},
            "session": {
                "session_id": self._session_id,
                "profile": self._profile,
                "workspace": self._workspace,
            },
            "policy": {
                "policy_id": policy_summary.get("policy_id", "unknown"),
                "rule_id": "prefetch",
                "rule_version": "1",
            },
            "claim_id": None,
            "route_results": route_results,
            "payload": {
                "recall": {
                    "query_hash": brief.query_hash if brief else "",
                    "query_excerpt": query_excerpt,
                    "output_hash": brief.output_hash if brief else "",
                    "selected_sources": selected_sources,
                    "skipped_sources": dict(skipped_sources),
                    "total_tokens_estimate": brief.total_tokens_estimate if brief else 0.0,  # type:ignore
                    "truncated": brief.truncated if brief else False,
                    "conflict_count": len(brief.conflicts) if brief else 0,
                    **(
                        {"conflicts": brief.conflicts}
                        if brief and brief.conflicts
                        else {}
                    ),
                },
            },
        })

    def _log_audit(
        self,
        operation: str,
        *,
        claim_id: str | None = None,
        reason: str = "",
    ) -> None:
        if self._audit is None:
            return
        self._audit.append({
            "event_id": str(uuid.uuid4()),
            "ts": _iso_now(),
            "schema_version": "memory-audit/v1",
            "operation": operation,
            "actor": {"kind": "AGENT", "id": self._profile or "governor"},
            "session": {
                "session_id": self._session_id,
                "profile": self._profile,
                "workspace": self._workspace,
            },
            "claim_id": claim_id,
            "route_results": [
                {
                    "target_source": "memory_governor",
                    "action": "ALLOW",
                    "reason": reason,
                },
            ],
            "payload": None,
        })

    def shutdown(self) -> None:
        with self._lock:
            # Shut down adapters first
            for adapter in self._adapters:
                try:
                    adapter.shutdown()
                except Exception:
                    pass
            self._adapters.clear()

            if self._audit and self._initialized:
                try:
                    self._audit.append({
                        "event_id": str(uuid.uuid4()),
                        "ts": _iso_now(),
                        "schema_version": "memory-audit/v1",
                        "operation": "REDACT",
                        "actor": {"kind": "SYSTEM", "id": "governor"},
                        "session": {
                            "session_id": self._session_id,
                            "profile": self._profile,
                            "workspace": self._workspace,
                        },
                        "claim_id": None,
                        "route_results": [
                            {
                                "target_source": "memory_governor",
                                "action": "ALLOW",
                                "reason": "provider shutdown",
                            },
                        ],
                        "payload": None,
                    })
                except Exception:
                    pass
            self._initialized = False
            logger.info("MemoryGovernor shutdown: session=%s", self._session_id)


def _iso_now() -> str:
    """UTC ISO-8601 with Z suffix."""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_args(args: Any) -> Any:
    """Normalize tool-call args so JSON-string inputs become dicts.

    - If ``args`` is already a dict, return it unchanged.
    - If ``args`` is a string, parse it as JSON.  On parse failure or
      if the parsed value is not a dict, return a pre-serialized
      ``{"ok": false, "error": ...}`` JSON string so the caller can
      return it directly.
    - Otherwise, return a pre-serialized error JSON string.
    """
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError as exc:
            return _tool_error(f"Tool args string is not valid JSON: {exc}")
        if not isinstance(parsed, dict):
            return _tool_error(f"Tool args JSON parsed to {type(parsed).__name__}, expected object")
        return parsed
    return _tool_error(f"Tool args type {type(args).__name__} is not supported")


def _tool_error(message: str) -> str:
    return json.dumps({"ok": False, "error": message})
