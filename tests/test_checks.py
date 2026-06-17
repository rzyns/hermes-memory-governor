"""tests/test_checks.py — MGOV-06 checkable-evidence lane tests.

Covers: CheckArtifact schema, builder, executor (HASH, COMMAND, SCHEMA,
SOURCE_OBSERVATION, POLICY_SAT, DIFF), and negative/error/timeout cases.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory_governor.checks.artifact_builder import CheckArtifactBuilder
from memory_governor.checks.executor import CheckExecutor
from memory_governor.checks.source_observation import observe_file, observe_filesystem
from memory_governor.checks.schema_check import check_value_against_schema, check_dict_keys_required
from memory_governor.schemas.check import (
    CheckArtifact,
    CheckBackend,
    CheckInput,
    CheckOutputs,
    CheckStatus,
    CheckType,
    BackendKind,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_path_fixture(tmp_path: Path):
    return tmp_path


# ---------------------------------------------------------------------------
# Schema round-trip
# ---------------------------------------------------------------------------

class TestCheckArtifactRoundTrip:
    def test_minimal_roundtrip(self):
        ca = CheckArtifact(
            artifact_id="chk:abc123",
            check_type=CheckType.HASH,
            check_status=CheckStatus.PENDING,
        )
        d = ca.to_dict()
        restored = CheckArtifact.from_dict(d)
        assert restored.artifact_id == ca.artifact_id
        assert restored.check_type == ca.check_type
        assert restored.check_status == ca.check_status

    def test_full_roundtrip(self):
        ca = CheckArtifact(
            artifact_id="chk:full",
            check_type=CheckType.SOURCE_OBSERVATION,
            original_nl_claim="Repo uses pnpm.",
            formalized_claim="pnpm-lock.yaml exists in repo root.",
            assumptions=["Observing current working tree."],
            backend=CheckBackend(
                kind=BackendKind.PYTHON,
                name="observe_file",
                version="v1",
            ),
            inputs=[CheckInput(path="/tmp/pnpm-lock.yaml", sha256="deadbeef")],
            outputs=CheckOutputs(
                status=CheckStatus.SOURCE_OBSERVED,
                stdout="file found",
                duration_ms=12,
            ),
            artifact=CheckInput(path="/tmp/artifact.json", sha256="cafebabe"),
            interpretation="File exists; supports narrowed claim.",
            caveats=["Does not prove user preference."],
            check_status=CheckStatus.SOURCE_OBSERVED,
            checked_at="2026-06-06T17:00:00Z",
        )
        d = ca.to_dict()
        restored = CheckArtifact.from_dict(d)
        assert restored.original_nl_claim == "Repo uses pnpm."
        assert restored.backend is not None
        assert restored.backend.name == "observe_file"
        assert len(restored.inputs) == 1
        assert restored.inputs[0].path == "/tmp/pnpm-lock.yaml"
        assert restored.outputs is not None
        assert restored.outputs.status == CheckStatus.SOURCE_OBSERVED
        assert restored.artifact is not None
        assert restored.artifact.sha256 == "cafebabe"


# ---------------------------------------------------------------------------
# Builder coverage
# ---------------------------------------------------------------------------

class TestCheckArtifactBuilder:
    def test_build_hash(self):
        artifact = (
            CheckArtifactBuilder()
            .check_type(CheckType.HASH)
            .original_claim("User deleted entry E.")
            .formalized_claim("Entry E is absent from provider P.")
            .assumption("Readback uses exact entry_id.")
            .backend(BackendKind.CUSTOM_PROVIDER_READBACK, "readback")
            .output_status(CheckStatus.READBACK_VERIFIED)
            .interpretation("Entry not found via readback.")
            .caveat("Does not prove purged from all replicas.")
            .build()
        )
        assert artifact.check_type == CheckType.HASH
        assert artifact.original_nl_claim == "User deleted entry E."
        assert artifact.backend is not None
        assert artifact.check_status == CheckStatus.READBACK_VERIFIED
        assert "replicas" in artifact.caveats[0]


# ---------------------------------------------------------------------------
# Executor — HASH
# ---------------------------------------------------------------------------

class TestExecutorHash:
    def test_hash_match(self, tmp_path_fixture: Path):
        a = tmp_path_fixture / "a.txt"
        b = tmp_path_fixture / "b.txt"
        a.write_text("hello")
        b.write_text("hello")
        check = CheckArtifact(
            artifact_id="chk:hash1",
            check_type=CheckType.HASH,
            inputs=[
                CheckInput(path=str(a)),
                CheckInput(path=str(b)),
            ],
        )
        executor = CheckExecutor()
        result = executor.execute(check)
        assert result.check_status == CheckStatus.PASS
        assert result.outputs is not None
        assert result.outputs.status == CheckStatus.PASS

    def test_hash_mismatch(self, tmp_path_fixture: Path):
        a = tmp_path_fixture / "a.txt"
        b = tmp_path_fixture / "b.txt"
        a.write_text("hello")
        b.write_text("world")
        check = CheckArtifact(
            artifact_id="chk:hash2",
            check_type=CheckType.HASH,
            inputs=[
                CheckInput(path=str(a)),
                CheckInput(path=str(b)),
            ],
        )
        executor = CheckExecutor()
        result = executor.execute(check)
        assert result.check_status == CheckStatus.FAIL

    def test_hash_insufficient_inputs(self):
        check = CheckArtifact(
            artifact_id="chk:hash3",
            check_type=CheckType.HASH,
            inputs=[CheckInput(path="/tmp/one")],
        )
        result = CheckExecutor().execute(check)
        assert result.check_status == CheckStatus.ERROR
        assert "requires at least 2 inputs" in (result.outputs.stderr or "").lower()

    def test_hash_file_not_found(self, tmp_path_fixture: Path):
        a = tmp_path_fixture / "a.txt"
        a.write_text("x")
        check = CheckArtifact(
            artifact_id="chk:hash4",
            check_type=CheckType.HASH,
            inputs=[
                CheckInput(path=str(a)),
                CheckInput(path=str(tmp_path_fixture / "missing")),
            ],
        )
        result = CheckExecutor().execute(check)
        assert result.check_status == CheckStatus.ERROR
        assert "cannot read" in (result.outputs.stderr or "").lower()


# ---------------------------------------------------------------------------
# Executor — COMMAND
# ---------------------------------------------------------------------------

class TestExecutorCommand:
    def test_command_pass(self):
        artifact = (
            CheckArtifactBuilder()
            .check_type(CheckType.COMMAND)
            .original_claim("echo works.")
            .backend(BackendKind.SHELL, "sh", command="echo 'hello'")
            .build()
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.PASS
        assert "hello" in (result.outputs.stdout or "")

    def test_command_fail(self):
        artifact = (
            CheckArtifactBuilder()
            .check_type(CheckType.COMMAND)
            .original_claim("false always fails.")
            .backend(BackendKind.SHELL, "sh", command="exit 1")
            .build()
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.FAIL
        assert result.outputs.exit_code == 1

    def test_command_timeout(self):
        artifact = (
            CheckArtifactBuilder()
            .check_type(CheckType.COMMAND)
            .original_claim("sleep should time out.")
            .backend(BackendKind.SHELL, "sh", command="sleep 10", timeout_seconds=1)
            .build()
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.TIMEOUT

    def test_command_missing_backend(self):
        artifact = CheckArtifact(
            artifact_id="chk:cmd-nobe",
            check_type=CheckType.COMMAND,
            original_nl_claim="No command.",
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.ERROR
        assert "requires" in (result.outputs.stderr or "").lower()


# ---------------------------------------------------------------------------
# Executor — SCHEMA
# ---------------------------------------------------------------------------

class TestExecutorSchema:
    def test_schema_valid_json(self, tmp_path_fixture: Path):
        data = tmp_path_fixture / "data.json"
        data.write_text(json.dumps({"name": "test", "count": 42}))
        artifact = CheckArtifact(
            artifact_id="chk:schema1",
            check_type=CheckType.SCHEMA,
            inputs=[CheckInput(path=str(data))],
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.SCHEMA_VALID

    def test_schema_with_jsonschema(self, tmp_path_fixture: Path):
        data = tmp_path_fixture / "data.json"
        schema = tmp_path_fixture / "schema.json"
        data.write_text(json.dumps({"name": "x"}))
        schema.write_text(json.dumps({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
            },
            "required": ["name"],
        }))
        artifact = CheckArtifact(
            artifact_id="chk:schema2",
            check_type=CheckType.SCHEMA,
            inputs=[
                CheckInput(path=str(data)),
                CheckInput(path=str(schema)),
            ],
        )
        result = CheckExecutor().execute(artifact)
        # jsonschema may not be installed in the environment; allow both outcomes
        assert result.check_status in (CheckStatus.SCHEMA_VALID, CheckStatus.SCHEMA_INVALID)
        if result.check_status == CheckStatus.SCHEMA_INVALID:
            assert "jsonschema" in (result.outputs.stderr or "").lower()

    def test_schema_invalid(self, tmp_path_fixture: Path):
        data = tmp_path_fixture / "bad.json"
        # Write invalid JSON
        data.write_text("{not json}")
        artifact = CheckArtifact(
            artifact_id="chk:schema3",
            check_type=CheckType.SCHEMA,
            inputs=[CheckInput(path=str(data))],
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.SCHEMA_INVALID

    def test_schema_missing_input(self):
        artifact = CheckArtifact(
            artifact_id="chk:schema4",
            check_type=CheckType.SCHEMA,
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.ERROR


# ---------------------------------------------------------------------------
# Executor — SOURCE_OBSERVATION
# ---------------------------------------------------------------------------

class TestExecutorSourceObservation:
    def test_source_observed_existing(self, tmp_path_fixture: Path):
        f = tmp_path_fixture / "exists.txt"
        f.write_text("hello")
        artifact = CheckArtifact(
            artifact_id="chk:obs1",
            check_type=CheckType.SOURCE_OBSERVATION,
            inputs=[CheckInput(path=str(f))],
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.SOURCE_OBSERVED

    def test_source_absent(self, tmp_path_fixture: Path):
        artifact = CheckArtifact(
            artifact_id="chk:obs2",
            check_type=CheckType.SOURCE_OBSERVATION,
            inputs=[CheckInput(path=str(tmp_path_fixture / "missing.txt"))],
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.SOURCE_ABSENT

    def test_source_no_inputs(self):
        artifact = CheckArtifact(
            artifact_id="chk:obs3",
            check_type=CheckType.SOURCE_OBSERVATION,
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.ERROR


# ---------------------------------------------------------------------------
# Executor — POLICY_SAT
# ---------------------------------------------------------------------------

class TestExecutorPolicySat:
    def test_policy_sat(self):
        artifact = (
            CheckArtifactBuilder()
            .check_type(CheckType.POLICY_SAT)
            .original_claim("Can write NORMAL to local.")
            .formalized_claim("Policy allows local-only for NORMAL sensitivity.")
            .assumption("var:sensitivity=NORMAL")
            .assumption("var:provider=local_fixture")
            .assumption("rule:allow if provider==local_fixture")
            .build()
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.POLICY_SAT

    def test_policy_unsat(self):
        artifact = (
            CheckArtifactBuilder()
            .check_type(CheckType.POLICY_SAT)
            .original_claim("Can write SECRET to cloud.")
            .formalized_claim("Policy blocks SECRET on cloud providers.")
            .assumption("var:sensitivity=SECRET")
            .assumption("var:provider=cloud")
            .assumption("rule:block if sensitivity in (SECRET,CREDENTIAL) and provider==cloud")
            .build()
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.POLICY_UNSAT

    def test_policy_unknown_no_rules(self):
        artifact = CheckArtifact(
            artifact_id="chk:sat3",
            check_type=CheckType.POLICY_SAT,
            original_nl_claim="Claim.",
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.POLICY_UNKNOWN


# ---------------------------------------------------------------------------
# Executor — DIFF
# ---------------------------------------------------------------------------

class TestExecutorDiff:
    def test_diff_identical(self, tmp_path_fixture: Path):
        a = tmp_path_fixture / "a.txt"
        b = tmp_path_fixture / "b.txt"
        a.write_text("line1\nline2\n")
        b.write_text("line1\nline2\n")
        artifact = CheckArtifact(
            artifact_id="chk:diff1",
            check_type=CheckType.DIFF,
            inputs=[CheckInput(path=str(a)), CheckInput(path=str(b))],
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.PASS
        assert "identical" in result.interpretation.lower()

    def test_diff_different(self, tmp_path_fixture: Path):
        a = tmp_path_fixture / "a.txt"
        b = tmp_path_fixture / "b.txt"
        a.write_text("line1\n")
        b.write_text("line2\n")
        artifact = CheckArtifact(
            artifact_id="chk:diff2",
            check_type=CheckType.DIFF,
            inputs=[CheckInput(path=str(a)), CheckInput(path=str(b))],
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.FAIL
        assert "differences" in result.interpretation.lower()

    def test_diff_insufficient_inputs(self):
        artifact = CheckArtifact(
            artifact_id="chk:diff3",
            check_type=CheckType.DIFF,
            inputs=[CheckInput(path="/tmp/one")],
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.ERROR


# ---------------------------------------------------------------------------
# Executor — unknown check type
# ---------------------------------------------------------------------------

class TestExecutorUnknown:
    def test_readback_stub(self):
        artifact = CheckArtifact(
            artifact_id="chk:rb",
            check_type=CheckType.READBACK,
            original_nl_claim="Readback.",
        )
        result = CheckExecutor().execute(artifact)
        assert result.check_status == CheckStatus.UNKNOWN
        assert "caller" in (result.outputs.stderr or "").lower()


# ---------------------------------------------------------------------------
# Source observation direct helpers
# ---------------------------------------------------------------------------

class TestDirectSourceObservation:
    def test_observe_file_exists(self, tmp_path_fixture: Path):
        p = tmp_path_fixture / "test.json"
        p.write_text(json.dumps({"a": 1}))
        obs = observe_file(p, include_content=True)
        assert obs.exists
        assert obs.kind == "file"
        assert obs.sha256 is not None
        assert obs.parse_status == "ok"
        assert obs.parse_result == {"a": 1}

    def test_observe_file_missing(self, tmp_path_fixture: Path):
        p = tmp_path_fixture / "no_such_file"
        obs = observe_file(p)
        assert not obs.exists
        assert obs.kind == "missing"

    def test_observe_directory(self, tmp_path_fixture: Path):
        d = tmp_path_fixture / "subdir"
        d.mkdir()
        obs = observe_file(d)
        assert obs.exists
        assert obs.kind == "directory"
        assert "entries" in " ".join(obs.notes).lower()

    def test_observe_filesystem_patterns(self, tmp_path_fixture: Path):
        pkg = tmp_path_fixture / "package.json"
        pkg.write_text(json.dumps({"name": "demo"}))
        results = observe_filesystem(tmp_path_fixture, patterns=["package.json"])
        assert len(results) == 1
        assert results[0].exists


# ---------------------------------------------------------------------------
# Schema check direct helpers
# ---------------------------------------------------------------------------

class TestDirectSchemaCheck:
    def test_json_validate(self):
        ok, reason, details = check_value_against_schema({"a": 1}, {}, kind="json")
        assert ok
        assert "serializable" in reason

    def test_dict_keys_required(self):
        ok, reason, missing = check_dict_keys_required({"a": 1}, {"a", "b"})
        assert not ok
        assert "b" in missing

    def test_dict_keys_all_present(self):
        ok, reason, missing = check_dict_keys_required({"a": 1, "b": 2}, {"a", "b"})
        assert ok
        assert missing == set()
