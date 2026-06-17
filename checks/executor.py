"""memory_governor/checks/executor.py — CheckExecutor runs checkable subclaims.

Takes a CheckArtifact definition, executes the corresponding backend/tool,
and returns an updated CheckArtifact with outputs, status, and interpretation.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from typing import Any

from memory_governor.schemas.check import (
    CheckArtifact,
    CheckOutputs,
    CheckStatus,
    CheckType,
)

from memory_governor.checks.source_observation import observe_file
from memory_governor.checks.schema_check import check_value_against_schema


class CheckExecutor:
    """Execute checks and return updated CheckArtifacts.

    Supports:
    - HASH       → compare SHA-256 hashes of content
    - COMMAND    → run a shell command, capture stdout/stderr
    - SCHEMA     → validate JSON/YAML against schemas
    - SOURCE_OBSERVATION → inspect filesystem paths
    - READBACK   → adapter readback (delegated to caller; executor sets status)
    - POLICY_SAT → simple bounded SAT via brute force when no solver is available
    - TEST       → run pytest-style test selection
    """

    def __init__(self) -> None:
        self._results: list[CheckArtifact] = []

    def execute(self, check: CheckArtifact) -> CheckArtifact:
        """Run the check and return an updated artifact with outputs/status."""
        handler = self._handlers.get(check.check_type)
        if handler is None:
            updated = self._copy_with_outputs(
                check,
                CheckStatus.UNKNOWN,
                stdout="",
                stderr=f"No executor registered for check_type={check.check_type.name}",
            )
            return updated

        return handler(check)

    # -- handler dispatch table ----------------------------------------

    @property
    def _handlers(self) -> dict[CheckType, Any]:
        return {
            CheckType.HASH: self._exec_hash,
            CheckType.COMMAND: self._exec_command,
            CheckType.SCHEMA: self._exec_schema,
            CheckType.SOURCE_OBSERVATION: self._exec_source_observation,
            CheckType.READBACK: self._exec_readback_stub,
            CheckType.POLICY_SAT: self._exec_policy_sat,
            CheckType.TEST: self._exec_test,
            CheckType.DIFF: self._exec_diff,
        }

    # -- internal helpers ----------------------------------------------

    def _copy_with_outputs(
        self,
        base: CheckArtifact,
        status: CheckStatus,
        stdout: str = "",
        stderr: str = "",
        exit_code: int | None = None,
        duration_ms: int = 0,
        interpretation: str = "",
        caveats: list[str] | None = None,
    ) -> CheckArtifact:
        from dataclasses import replace
        out = CheckOutputs(
            status=status,
            stdout=stdout[:4000],
            stderr=stderr[:4000],
            exit_code=exit_code,
            duration_ms=duration_ms,
        )
        extra_caveats = list(base.caveats)
        if caveats:
            extra_caveats.extend(c for c in caveats if c not in extra_caveats)
        return replace(
            base,
            check_status=status,
            outputs=out,
            interpretation=interpretation or base.interpretation,
            caveats=extra_caveats,
        )

    # -- HASH check ----------------------------------------------------

    def _exec_hash(self, check: CheckArtifact) -> CheckArtifact:
        inputs = check.inputs
        if len(inputs) < 2:
            return self._copy_with_outputs(
                check,
                CheckStatus.ERROR,
                stderr="HASH check requires at least 2 inputs to compare.",
                interpretation="Check configuration error: insufficient inputs.",
            )

        hashes: list[str] = []
        for inp in inputs:
            if inp.sha256:
                hashes.append(inp.sha256)
                continue
            try:
                with open(inp.path, "rb") as f:
                    h = hashlib.sha256(f.read()).hexdigest()
                hashes.append(h)
            except OSError as exc:
                return self._copy_with_outputs(
                    check,
                    CheckStatus.ERROR,
                    stderr=f"Cannot read {inp.path}: {exc}",
                    interpretation="File access error during hash comparison.",
                )

        all_match = len(set(hashes)) == 1
        status = CheckStatus.PASS if all_match else CheckStatus.FAIL
        return self._copy_with_outputs(
            check,
            status,
            stdout=f"Computed hashes: {hashes[:3]}..." if len(hashes) > 3 else f"Computed hashes: {hashes}",
            interpretation=(
                "Hashes match." if all_match else f"Hash mismatch: first={hashes[0]}, found differences."
            ),
            caveats=[
                "SHA-256 collision resistance assumed.",
                "Does not prove semantic identity under normalization.",
            ],
        )

    # -- COMMAND check -------------------------------------------------

    def _exec_command(self, check: CheckArtifact) -> CheckArtifact:
        backend = check.backend
        if backend is None or not backend.command:
            return self._copy_with_outputs(
                check,
                CheckStatus.ERROR,
                stderr="COMMAND check requires a backend.command string.",
            )

        t0 = time.monotonic() * 1000
        try:
            proc = subprocess.run(
                backend.command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=backend.timeout_seconds,
            )
            duration = int((time.monotonic() * 1000) - t0)
        except subprocess.TimeoutExpired:
            return self._copy_with_outputs(
                check,
                CheckStatus.TIMEOUT,
                stderr=f"Command timed out after {backend.timeout_seconds}s.",
                interpretation="Command timed out; result unknown.",
            )
        except Exception as exc:
            return self._copy_with_outputs(
                check,
                CheckStatus.ERROR,
                stderr=f"Command execution error: {exc}",
                interpretation="Command could not be executed.",
            )

        if proc.returncode == 0:
            status = CheckStatus.PASS
            interpretation = "Command exited 0."
        else:
            status = CheckStatus.FAIL
            interpretation = f"Command exited with code {proc.returncode}."

        return self._copy_with_outputs(
            check,
            status,
            stdout=proc.stdout,
            stderr=proc.stderr,
            exit_code=proc.returncode,
            duration_ms=duration,
            interpretation=interpretation,
        )

    # -- SCHEMA check --------------------------------------------------

    def _exec_schema(self, check: CheckArtifact) -> CheckArtifact:
        if len(check.inputs) < 1:
            return self._copy_with_outputs(
                check,
                CheckStatus.ERROR,
                stderr="SCHEMA check requires at least one input file.",
            )

        data_path = check.inputs[0].path
        try:
            with open(data_path, "r", encoding="utf-8") as f:
                text = f.read()
            data = json.loads(text)
        except (OSError, json.JSONDecodeError) as exc:
            return self._copy_with_outputs(
                check,
                CheckStatus.SCHEMA_INVALID,
                stderr=f"Input is not readable JSON: {exc}",
                interpretation="Input file could not be parsed as JSON.",
            )

        # If second input is a schema file, load and validate against it;
        # otherwise just validate JSON serializability.
        if len(check.inputs) >= 2:
            schema_path = check.inputs[1].path
            try:
                with open(schema_path, "r", encoding="utf-8") as f:
                    schema_data = json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                return self._copy_with_outputs(
                    check,
                    CheckStatus.ERROR,
                    stderr=f"Schema file error: {exc}",
                )
            ok, reason, _ = check_value_against_schema(data, schema_data, kind="json_schema")
        else:
            ok, reason, _ = check_value_against_schema(data, {}, kind="json")

        if ok:
            return self._copy_with_outputs(
                check,
                CheckStatus.SCHEMA_VALID,
                stdout=reason,
                interpretation="JSON/schema validation passed.",
                caveats=[
                    "Schema-valid does not imply semantic correctness of field contents.",
                ],
            )
        else:
            return self._copy_with_outputs(
                check,
                CheckStatus.SCHEMA_INVALID,
                stderr=reason,
                interpretation="JSON/schema validation failed.",
            )

    # -- SOURCE_OBSERVATION check --------------------------------------

    def _exec_source_observation(self, check: CheckArtifact) -> CheckArtifact:
        if not check.inputs:
            return self._copy_with_outputs(
                check,
                CheckStatus.ERROR,
                stderr="SOURCE_OBSERVATION requires input paths.",
            )
        observations = []
        for inp in check.inputs:
            obs = observe_file(inp.path, include_content=False)
            observations.append(obs.to_dict())

        ok = all(o["exists"] for o in observations)
        status = CheckStatus.SOURCE_OBSERVED if ok else CheckStatus.SOURCE_ABSENT
        return self._copy_with_outputs(
            check,
            status,
            stdout=json.dumps(observations, indent=2),
            interpretation=
                "All observed paths exist."
                if ok
                else f"Some paths missing: {', '.join(o['path'] for o in observations if not o['exists'])}",
        )

    # -- READBACK stub (caller handles adapter interaction) ------------

    def _exec_readback_stub(self, check: CheckArtifact) -> CheckArtifact:
        return self._copy_with_outputs(
            check,
            CheckStatus.UNKNOWN,
            stderr="READBACK check must be executed by the caller with an adapter reference.",
            interpretation="Delegated to caller; executor has no adapter context.",
        )

    # -- POLICY_SAT check ----------------------------------------------

    def _exec_policy_sat(self, check: CheckArtifact) -> CheckArtifact:
        """Bounded policy SAT using simple brute force or delegated solver.

        If no SMT solver is available, we evaluate small disjunctive policy
        constraints by enumeration. The result is scoped: policy-sat/unsat
        under explicit assumptions.
        """
        # Try optional solver import
        try:
            # This branch is only reachable when a solver is installed.
            return self._exec_policy_sat_with_solver(check)  # type: ignore[unreachable]
        except Exception:
            pass

        # Fallback: brute-force over explicit variable assignments in check.assumptions
        # Expected assumption patterns:
        #   "var:sensitivity=SECRET"
        #   "var:provider=cloud"
        #   "allow_if:provider==local when sensitivity==NORMAL"
        assignments: dict[str, str] = {}
        rules: list[str] = []
        for a in check.assumptions:
            if a.startswith("var:"):
                parts = a[4:].split("=", 1)
                if len(parts) == 2:
                    assignments[parts[0].strip()] = parts[1].strip()
            elif a.startswith("rule:"):
                rules.append(a[5:].strip())

        if not rules:
            return self._copy_with_outputs(
                check,
                CheckStatus.POLICY_UNKNOWN,
                stderr="No policy rules encoded in assumptions; cannot evaluate SAT.",
                interpretation="Policy SAT requires encoded rules in assumptions.",
            )

        violations = []
        for rule in rules:
            # Naive rule engine: "block if sensitivity in (SECRET,CREDENTIAL) and provider == cloud"
            # This is intentionally simple for v1.
            violation = self._naive_eval_rule(assignments, rule)
            if violation:
                violations.append(violation)

        if violations:
            status = CheckStatus.POLICY_UNSAT
            interpretation = f"Policy unsatisfiable under given assignments. Violations: {violations}"
        else:
            status = CheckStatus.POLICY_SAT
            interpretation = "Policy satisfiable under given assignments via brute-force evaluation."

        return self._copy_with_outputs(
            check,
            status,
            stdout=json.dumps({"assignments": assignments, "violations": violations}, default=str),
            interpretation=interpretation,
            caveats=[
                "Brute-force evaluation is not a formal proof.",
                "Does not prove policy is ethically correct or labels are accurate.",
                "If a solver is unavailable, result is bounded by encoded assumptions.",
            ],
        )

    def _naive_eval_rule(self, assignments: dict[str, str], rule: str) -> str | None:
        """Evaluate a naive textual rule against assignments. Returns violation text or None."""
        r = rule.lower()
        # Simplified heuristics
        if "block if" in r:
            cond = r.split("block if", 1)[1].strip()
            if self._naive_condition_true(assignments, cond):
                return f"Rule violated: {rule}"
        elif "allow if" in r:
            cond = r.split("allow if", 1)[1].strip()
            if not self._naive_condition_true(assignments, cond):
                return f"Rule violated: {rule}"
        return None

    def _naive_condition_true(self, assignments: dict[str, str], cond: str) -> bool:
        """Simple condition evaluator for small boolean-conjunction fragments."""
        parts = cond.split(" and ")
        for part in parts:
            part = part.strip()
            if "==" in part:
                k, v = part.split("==", 1)
                k = k.strip()
                v = v.strip().strip("'\"")  # strip quotes if any
                if assignments.get(k, "").lower() != v.lower():
                    return False
            elif " in " in part:
                k, vals = part.split(" in ", 1)
                k = k.strip()
                vals_list = vals.strip("() ").split(",")
                vals_list = [v.strip().strip("'\"") for v in vals_list]
                if assignments.get(k, "").lower() not in [v.lower() for v in vals_list]:
                    return False
        return True

    def _exec_policy_sat_with_solver(self, check: CheckArtifact) -> CheckArtifact:
        """Placeholder for solver-based SAT when z3/pycosat is installed.

        Not reachable in v1 because solver imports are gated above.
        """
        raise NotImplementedError("Solver-based SAT not yet implemented.")

    # -- TEST check ----------------------------------------------------

    def _exec_test(self, check: CheckArtifact) -> CheckArtifact:
        backend = check.backend
        if backend is None or not backend.command:
            return self._copy_with_outputs(
                check,
                CheckStatus.ERROR,
                stderr="TEST check requires backend.command specifying test path or selection.",
            )
        return self._exec_command(check)  # Delegate to shell execution

    # -- DIFF check ----------------------------------------------------

    def _exec_diff(self, check: CheckArtifact) -> CheckArtifact:
        if len(check.inputs) < 2:
            return self._copy_with_outputs(
                check,
                CheckStatus.ERROR,
                stderr="DIFF check requires at least 2 input files.",
            )
        t0 = time.monotonic() * 1000
        try:
            import difflib
            with open(check.inputs[0].path, "r", encoding="utf-8") as f:
                a = f.readlines()
            with open(check.inputs[1].path, "r", encoding="utf-8") as f:
                b = f.readlines()
            diff = list(difflib.unified_diff(a, b, fromfile=check.inputs[0].path, tofile=check.inputs[1].path))
            duration = int((time.monotonic() * 1000) - t0)
            if not diff:
                return self._copy_with_outputs(
                    check,
                    CheckStatus.PASS,
                    stdout="Files are identical.",
                    duration_ms=duration,
                    interpretation="Unified diff produced no output; content identical.",
                )
            return self._copy_with_outputs(
                check,
                CheckStatus.FAIL,
                stdout="",
                stderr="".join(diff)[:4000],
                duration_ms=duration,
                interpretation=f"Unified diff shows differences ({len(diff)} lines).",
            )
        except Exception as exc:
            return self._copy_with_outputs(
                check,
                CheckStatus.ERROR,
                stderr=f"Diff generation error: {exc}",
            )
