"""memory_governor/checks/artifact_builder.py — Fluent builder for CheckArtifact.

Produces structured, scoped check artifacts that can be persisted and audited.
"""
from __future__ import annotations

import uuid
from typing import Any

from memory_governor.schemas.check import (
    CheckArtifact,
    CheckBackend,
    CheckInput,
    CheckOutputs,
    CheckStatus,
    CheckType,
)


class CheckArtifactBuilder:
    """Builder to construct a CheckArtifact incrementally.

    Usage:
        artifact = (
            CheckArtifactBuilder()
            .check_type(CheckType.HASH)
            .original_claim("User said they deleted entry E.")
            .formalized_claim("Entry E is absent from provider P after delete.")
            .assumption("Readback query uses exact entry_id.")
            .backend(BackendKind.CUSTOM_PROVIDER_READBACK, "readback", version="v1")
            .output_status(CheckStatus.READBACK_VERIFIED)
            .interpretation("Entry was not found via adapter.readback; deletion appears confirmed.")
            .caveat("Does not prove provider purged the entry from all replicas.")
            .build()
        )
    """

    def __init__(self, artifact_id: str | None = None) -> None:
        self._artifact_id = artifact_id or f"chk:{uuid.uuid4().hex[:16]}"
        self._check_type: CheckType = CheckType.COMMAND
        self._original_nl_claim: str = ""
        self._formalized_claim: str = ""
        self._assumptions: list[str] = []
        self._backend: CheckBackend | None = None
        self._inputs: list[CheckInput] = []
        self._outputs: CheckOutputs | None = None
        self._artifact: CheckInput | None = None
        self._interpretation: str = ""
        self._caveats: list[str] = []
        self._check_status: CheckStatus = CheckStatus.PENDING
        self._checked_at: str = ""

    # -- fluent setters ------------------------------------------------

    def check_type(self, ct: CheckType) -> CheckArtifactBuilder:
        self._check_type = ct
        return self

    def original_claim(self, text: str) -> CheckArtifactBuilder:
        self._original_nl_claim = text
        return self

    def formalized_claim(self, text: str) -> CheckArtifactBuilder:
        self._formalized_claim = text
        return self

    def assumption(self, text: str) -> CheckArtifactBuilder:
        self._assumptions.append(text)
        return self

    def backend(
        self,
        kind: Any,  # BackendKind
        name: str,
        version: str = "",
        command: str = "",
        timeout_seconds: int = 30,
    ) -> CheckArtifactBuilder:
        from memory_governor.schemas.check import BackendKind
        self._backend = CheckBackend(
            kind=kind if isinstance(kind, BackendKind) else BackendKind.CUSTOM_PROVIDER_READBACK,
            name=name,
            version=version,
            command=command,
            timeout_seconds=timeout_seconds,
        )
        return self

    def input_path(self, path: str, sha256: str | None = None) -> CheckArtifactBuilder:
        self._inputs.append(CheckInput(path=path, sha256=sha256))
        return self

    def output_status(
        self,
        status: CheckStatus,
        stdout: str = "",
        stderr: str = "",
        exit_code: int | None = None,
        duration_ms: int = 0,
    ) -> CheckArtifactBuilder:
        self._outputs = CheckOutputs(
            status=status,
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            duration_ms=duration_ms,
        )
        self._check_status = status
        return self

    def artifact(self, path: str, sha256: str | None = None) -> CheckArtifactBuilder:
        self._artifact = CheckInput(path=path, sha256=sha256)
        return self

    def interpretation(self, text: str) -> CheckArtifactBuilder:
        self._interpretation = text
        return self

    def caveat(self, text: str) -> CheckArtifactBuilder:
        self._caveats.append(text)
        return self

    def checked_at(self, iso: str) -> CheckArtifactBuilder:
        self._checked_at = iso
        return self

    # -- build --------------------------------------------------------

    def build(self) -> CheckArtifact:
        return CheckArtifact(
            artifact_id=self._artifact_id,
            check_type=self._check_type,
            original_nl_claim=self._original_nl_claim,
            formalized_claim=self._formalized_claim,
            assumptions=self._assumptions,
            backend=self._backend,
            inputs=self._inputs,
            outputs=self._outputs,
            artifact=self._artifact,
            interpretation=self._interpretation,
            caveats=self._caveats,
            check_status=self._check_status,
            checked_at=self._checked_at,
        )
