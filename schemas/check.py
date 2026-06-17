"""memory_governor/schemas/check.py — CheckArtifact, ReadbackVerification, and check lane types.

MGOV-06: Expanded CheckArtifact schema preserves original NL claim, narrowed
executable/formalized claim, assumptions, backend/tool, inputs/outputs,
status, artifact hashes, interpretation, and caveats.  Statuses are scoped
(e.g.  `readback-verified`, `schema-valid`, `policy-unsat`) and never claim
natural-language truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from memory_governor.schemas import validators as V
from memory_governor.schemas.payload import SafePayload, safe_payload_to_dict


class CheckStatus(Enum):
    """Scoped check statuses — never claim natural-language truth."""
    PENDING = auto()
    PASS = auto()
    FAIL = auto()
    ERROR = auto()
    TIMEOUT = auto()
    UNKNOWN = auto()
    READBACK_VERIFIED = auto()
    READBACK_MISMATCH = auto()
    SOURCE_OBSERVED = auto()
    SOURCE_ABSENT = auto()
    SCHEMA_VALID = auto()
    SCHEMA_INVALID = auto()
    POLICY_SAT = auto()
    POLICY_UNSAT = auto()
    POLICY_UNKNOWN = auto()


class CheckType(Enum):
    """Types of executable checks."""
    COMMAND = auto()
    HASH = auto()
    SCHEMA = auto()
    POLICY_SAT = auto()
    DIFF = auto()
    TEST = auto()
    SOURCE_OBSERVATION = auto()
    READBACK = auto()


class BackendKind(Enum):
    """Kind of checking backend/tool."""
    PYTHON = auto()
    SHELL = auto()
    PYTEST = auto()
    MYPY = auto()
    Z3 = auto()
    CVC5 = auto()
    LEAN = auto()
    DAFNY = auto()
    TLA = auto()
    CUSTOM_PROVIDER_READBACK = auto()


@dataclass(frozen=True)
class CheckInput:
    """Named input to a check with optional content hash."""
    path: str
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"path": self.path}
        if self.sha256 is not None:
            d["sha256"] = self.sha256
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CheckInput:
        return cls(
            path=V.require_str(d, "path", "CheckInput"),
            sha256=d.get("sha256"),
        )


@dataclass(frozen=True)
class CheckBackend:
    """Backend / tool used to run the check."""
    kind: BackendKind
    name: str
    version: str = ""
    command: str = ""
    timeout_seconds: int = 30

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.name,
            "name": self.name,
            "version": self.version,
            "command": self.command,
            "timeout_seconds": self.timeout_seconds,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CheckBackend:
        return cls(
            kind=V.parse_enum(BackendKind, d.get("kind", ""), "CheckBackend.kind"),
            name=V.require_str(d, "name", "CheckBackend"),
            version=V.optional_str(d, "version", ""),
            command=V.optional_str(d, "command", ""),
            timeout_seconds=int(d.get("timeout_seconds", 30)),
        )


@dataclass(frozen=True)
class CheckOutputs:
    """Structured outputs of a check run."""
    status: CheckStatus
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "status": self.status.name,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": self.duration_ms,
        }
        if self.exit_code is not None:
            d["exit_code"] = self.exit_code
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CheckOutputs:
        return cls(
            status=V.parse_enum(CheckStatus, d.get("status", ""), "CheckOutputs.status"),
            stdout=V.optional_str(d, "stdout", ""),
            stderr=V.optional_str(d, "stderr", ""),
            exit_code=d.get("exit_code"),
            duration_ms=int(d.get("duration_ms", 0)),
        )


@dataclass(frozen=True)
class CheckArtifact:
    """Executable/testable evidence tied to a checkable claim.

    MGOV-06 fields:
    - original_nl_claim:    the natural-language claim being checked
    - formalized_claim:     narrowed executable or formalized subclaim
    - assumptions:          explicit assumptions under which the check is valid
    - backend:              tool / version / command / timeout
    - inputs:               named input artifacts with hashes
    - outputs:              structured run result (status, stdout, exit_code, …)
    - artifact:             path + sha256 of the preserved check artifact
    - interpretation:       what the result means for the narrowed claim
    - caveats:              what the result does NOT prove
    - check_status:         final scoped status ( CheckStatus )
    """
    artifact_id: str
    check_type: CheckType
    original_nl_claim: str = ""
    formalized_claim: str = ""
    assumptions: list[str] = field(default_factory=list)
    backend: CheckBackend | None = None
    inputs: list[CheckInput] = field(default_factory=list)
    outputs: CheckOutputs | None = None
    artifact: CheckInput | None = None
    interpretation: str = ""
    caveats: list[str] = field(default_factory=list)
    check_status: CheckStatus = CheckStatus.PENDING
    checked_at: str = ""

    # Deprecated / backward-compat from MGOV-05
    command: str | None = None
    expected_pattern: str | None = None
    observed_output: SafePayload = None
    observed_hash: str | None = None
    passed: bool | None = None
    # Test-only non-serializable raw output
    _observed_output_test_only: Any = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "artifact_id": self.artifact_id,
            "check_type": self.check_type.name,
            "original_nl_claim": self.original_nl_claim,
            "formalized_claim": self.formalized_claim,
            "assumptions": self.assumptions,
            "interpretation": self.interpretation,
            "caveats": self.caveats,
            "check_status": self.check_status.name,
            "checked_at": self.checked_at,
            # backward-compat
            "command": self.command,
            "expected_pattern": self.expected_pattern,
            "observed_hash": self.observed_hash,
            "passed": self.passed,
        }
        if self.backend is not None:
            d["backend"] = self.backend.to_dict()
        if self.inputs:
            d["inputs"] = [i.to_dict() for i in self.inputs]
        if self.outputs is not None:
            d["outputs"] = self.outputs.to_dict()
        if self.artifact is not None:
            d["artifact"] = self.artifact.to_dict()
        out = safe_payload_to_dict(self.observed_output)
        if out is not None:
            d["observed_output"] = out
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CheckArtifact:
        backend = None
        if "backend" in d:
            backend = CheckBackend.from_dict(V.require_dict(d, "backend"))
        outputs = None
        if "outputs" in d:
            outputs = CheckOutputs.from_dict(V.require_dict(d, "outputs"))
        artifact = None
        if "artifact" in d:
            artifact = CheckInput.from_dict(V.require_dict(d, "artifact"))
        inputs_raw = d.get("inputs", [])
        inputs = [CheckInput.from_dict(x) for x in inputs_raw] if inputs_raw else []
        return cls(
            artifact_id=V.require_str(d, "artifact_id", "CheckArtifact"),
            check_type=V.parse_enum(CheckType, d.get("check_type", ""), "CheckArtifact.check_type"),
            original_nl_claim=V.optional_str(d, "original_nl_claim", ""),
            formalized_claim=V.optional_str(d, "formalized_claim", ""),
            assumptions=V.require_list(d, "assumptions"),
            backend=backend,
            inputs=inputs,
            outputs=outputs,
            artifact=artifact,
            interpretation=V.optional_str(d, "interpretation", ""),
            caveats=V.require_list(d, "caveats"),
            check_status=V.parse_enum(CheckStatus, d.get("check_status", "PENDING"), "CheckArtifact.check_status"),
            checked_at=V.optional_str(d, "checked_at"),
            # backward-compat
            command=d.get("command"),
            expected_pattern=d.get("expected_pattern"),
            observed_output=None,
            observed_hash=d.get("observed_hash"),
            passed=d.get("passed"),
        )


@dataclass(frozen=True)
class ReadbackVerification:
    """Readback result after a write or delete."""
    verification_id: str
    claim_id: str
    provider_id: str
    readback_query: str = ""
    readback_result: SafePayload = None
    hash_matched: bool | None = None
    verified_at: str = ""
    notes: str = ""
    # Test-only non-serializable raw result
    _readback_result_test_only: Any = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "verification_id": self.verification_id,
            "claim_id": self.claim_id,
            "provider_id": self.provider_id,
            "readback_query": self.readback_query,
            "hash_matched": self.hash_matched,
            "verified_at": self.verified_at,
            "notes": self.notes,
        }
        out = safe_payload_to_dict(self.readback_result)
        if out is not None:
            d["readback_result"] = out
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReadbackVerification:
        return cls(
            verification_id=V.require_str(d, "verification_id", "ReadbackVerification"),
            claim_id=V.require_str(d, "claim_id", "ReadbackVerification"),
            provider_id=V.require_str(d, "provider_id", "ReadbackVerification"),
            readback_query=V.optional_str(d, "readback_query"),
            readback_result=None,
            hash_matched=d.get("hash_matched"),
            verified_at=V.optional_str(d, "verified_at"),
            notes=V.optional_str(d, "notes"),
        )
