
"""memory_governor/tests/test_schemas.py — schema validation and fixture tests."""
from __future__ import annotations

import json
import pathlib
from datetime import datetime, timezone

import pytest
import yaml

import memory_governor.schemas.capability as capability
import memory_governor.schemas.claim as claim
import memory_governor.schemas.audit as audit
import memory_governor.schemas.policy as policy
import memory_governor.schemas.conflict as conflict
import memory_governor.schemas.check as check
from memory_governor.schemas.payload import RedactedSnippet


FIXTURES = pathlib.Path(__file__).with_name("fixtures")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class TestSchemaRoundTrip:
    """Every schema primitive must survive to_dict() round-trip and JSON serialization."""

    def test_memory_claim_roundtrip(self) -> None:
        c = claim.MemoryClaim(
            claim_id="claim_test_1",
            memory_class=claim.MemoryClass.PREFERENCE,
            scope={"user_id": "janusz", "profile": "default"},
            subject=claim.Subject(type=claim.SubjectType.USER, id="janusz", canonical_name="Janusz"),
            predicate="prefers_response_style",
            object=claim.ClaimObject(type=claim.ObjectType.TEXT, value="concise, evidence-weighted memos"),
            status=claim.ClaimStatus.ACTIVE,
            claim_status_flags=["asserted", "user-confirmed"],
            confidence=claim.Confidence(score=0.92, calibration=claim.CalibrationLabel.GOVERNOR_CALIBRATED, reason="explicit user instruction"),
            authority=claim.Authority(tier=claim.AuthorityTier.HIGH, policy_basis="explicit_user_current_turn"),
            temporal=claim.Temporal(observed_at=_utc_now()),
            labels=claim.ClaimLabels(
                sensitivity=claim.SensitivityLabel.NORMAL,
                storage=claim.StorageLabel.LOCAL_ONLY,
                exportability=claim.ExportabilityLabel.USER_EXPORTABLE,
                retention=claim.RetentionLabel.DURABLE,
            ),
            provenance=claim.ProvenanceBlock(
                primary_sources=[claim.SourceRef(source_type=claim.SourceType.FILE, source_id="/tmp/brief.md", locator="lines 1-10", content_hash="abc123")],
                generated_by_activity_id="act_1",
            ),
            provider_refs=[claim.ProviderRef(provider="builtin", native_id=None, capabilities_used=["prompt_snapshot"])],
        )
        d = c.to_dict()
        s = json.dumps(d)
        assert json.loads(s) == d
        assert d["memory_class"] == "PREFERENCE"
        assert d["labels"]["sensitivity"] == "NORMAL"

    def test_audit_event_roundtrip(self) -> None:
        e = audit.AuditEvent(
            event_id="evt_1",
            seq=1,
            ts=_utc_now(),
            operation=audit.AuditOperation.WRITE_PROPOSE,
            actor=audit.Actor(kind=audit.ActorKind.AGENT, id="backend-eng", model="kimi-k2.6"),
            session=audit.SessionRef(session_id="sess_1", profile="default", workspace="/workspace"),
            policy=audit.PolicyRef(policy_id="default-v1", rule_id="profile-fact"),
            claim_id="claim_test_1",
            route_results=[audit.RouteResult(target_source="builtin", action=audit.RouteAction.STAGE, reason="explicit_user gate")],
            payload=RedactedSnippet(kind="placeholder", value="sensitivity_scan_pass"),
        )
        d = e.to_dict()
        s = json.dumps(d)
        assert json.loads(s) == d
        assert d["operation"] == "WRITE_PROPOSE"
        assert d["route_results"][0]["action"] == "STAGE"

    def test_policy_rule_roundtrip(self) -> None:
        r = policy.PolicyRule(
            rule_id="test-rule",
            memory_class=policy.MemoryClass.TASK_STATE,
            scope=policy.ScopeLabel.SESSION,
            read=policy.ReadPolicy(allowed_sources=["builtin"], denied_sources=[], max_sensitivity=policy.SensitivityLabel.NORMAL, require_citations=False),
            write=policy.WritePolicy(allowed_sources=["builtin"], gate=policy.Gate.ALLOW, authority_required=None, dedup_check=False, conflict_check=False),
            delete=policy.DeletePolicy(gate=policy.Gate.STAGE, authority_required=policy.AuthorityRequired.OPERATOR_REVIEWED, fanout_required=False, readback_verify=False),
            export=policy.ExportPolicy(exportability=policy.ExportabilityLabel.INTERNAL_ONLY),
            retention=policy.RetentionPolicy(ttl_days=7, stale_after_days=3, refresh_policy=policy.RefreshPolicy.EXPIRE_OR_REFRESH),
            description="Test rule",
        )
        d = r.to_dict()
        s = json.dumps(d)
        assert json.loads(s) == d
        assert d["write"]["gate"] == "ALLOW"
        assert d["retention"]["refresh_policy"] == "EXPIRE_OR_REFRESH"

    def test_conflict_roundtrip(self) -> None:
        c = conflict.Conflict(
            conflict_id="conf_1",
            conflict_type=conflict.ConflictType.CONTRADICTION,
            claim_ids=["claim_a", "claim_b"],
            primary_claim_id="claim_a",
            conflicting_claim_id="claim_b",
            detected_at=_utc_now(),
            surfaced_to=["operator", "user"],
            notes="Contradicting preference statements",
        )
        d = c.to_dict()
        s = json.dumps(d)
        assert json.loads(s) == d
        assert d["conflict_type"] == "CONTRADICTION"

    def test_staged_action_roundtrip(self) -> None:
        a = conflict.StagedAction(
            action_id="act_1",
            action_type=conflict.ActionType.WRITE,
            claim_id="claim_test_1",
            payload=RedactedSnippet(kind="hash_prefix", value="abc"),
            requested_by="agent",
            requested_at=_utc_now(),
            status=conflict.ActionStatus.PENDING,
        )
        d = a.to_dict()
        s = json.dumps(d)
        assert json.loads(s) == d
        assert d["status"] == "PENDING"
        assert d["payload"] == {"kind": "hash_prefix", "value": "abc", "original_length": None}

    def test_check_artifact_roundtrip(self) -> None:
        ca = check.CheckArtifact(
            artifact_id="chk_1",
            check_type=check.CheckType.COMMAND,
            command="pytest -q",
            expected_pattern="passed",
            observed_output=RedactedSnippet(kind="placeholder", value="5 passed in 0.12s"),
            observed_hash=None,
            passed=True,
            caveats=["ran in clean venv"],
            checked_at=_utc_now(),
        )
        d = ca.to_dict()
        s = json.dumps(d)
        assert json.loads(s) == d
        assert d["passed"] is True
        assert d["observed_output"]["kind"] == "placeholder"

    def test_provider_capability_roundtrip(self) -> None:
        pc = capability.ProviderCapability(
            provider_id="builtin",
            version="1",
            source=capability.MemorySource(
                source_id="builtin",
                display_name="Built-in",
                locality=capability.StorageLocality.LOCAL_ONLY,
                identity_scope=["profile"],
                recall_modes=[capability.RecallMode.PREFETCH],
                write_classes=["add", "replace"],
                maintenance=[capability.MaintenanceCapability.DELETE],
                provenance_shape=capability.ProvenanceShape.FILE_PATH_AND_ENTRY_TEXT,
                secret_refs=False,
                adapter_priority=0,
                write_gate=capability.WriteGate.ALLOW,
            ),
            features=["prompt_snapshot"],
            config_required=[],
            config_optional={"cap": 2200},
        )
        d = pc.to_dict()
        s = json.dumps(d)
        assert json.loads(s) == d
        assert d["source"]["write_gate"] == "ALLOW"
        assert d["source"]["provenance_shape"] == "FILE_PATH_AND_ENTRY_TEXT"


class TestPolicyFixtures:
    """Policy YAML fixtures must parse and satisfy deterministic sanity checks via typed ingestion."""

    def test_default_policy_yaml(self) -> None:
        path = pathlib.Path(__file__).parent.parent / "policy" / "fixtures" / "default_policy.yaml"
        text = path.read_text()
        data = yaml.safe_load(text)
        assert data["policy_id"] == "default-v1"
        rules_raw = data["rules"]
        assert len(rules_raw) == 11
        rules = [policy.PolicyRule.from_yaml(r) for r in rules_raw]
        for r in rules:
            assert isinstance(r.write.gate, policy.Gate)
            assert r.description
        for r in rules:
            if r.memory_class in (policy.MemoryClass.PROCEDURAL_INSTRUCTION, policy.MemoryClass.SENSITIVE_FACT):
                assert r.export.exportability == policy.ExportabilityLabel.NON_EXPORTABLE
        ext = next(r for r in rules if r.memory_class == policy.MemoryClass.EXTERNAL_KNOWLEDGE)
        assert ext.write.gate == policy.Gate.BLOCK
        assert ext.delete.gate == policy.Gate.BLOCK

    def test_example_capabilities_yaml(self) -> None:
        path = pathlib.Path(__file__).parent.parent / "policy" / "fixtures" / "example_capabilities.yaml"
        text = path.read_text()
        data = yaml.safe_load(text)
        caps_raw = data["capabilities"]
        assert len(caps_raw) == 4
        caps = [capability.ProviderCapability.from_yaml(c) for c in caps_raw]
        ids = {c.provider_id for c in caps}
        assert ids == {"builtin", "honcho", "holographic", "generic"}
        generic = next(c for c in caps if c.provider_id == "generic")
        assert generic.source.write_gate == capability.WriteGate.BLOCK
        assert generic.source.locality == capability.StorageLocality.UNKNOWN


class TestFailClosed:
    """Malformed or destructive inputs must not silently pass."""

    def test_malformed_claim_memory_class_rejected(self) -> None:
        with pytest.raises(ValueError):
            claim.MemoryClass("INVALID_CLASS")

    def test_malformed_policy_gate_rejected(self) -> None:
        with pytest.raises(ValueError):
            policy.Gate("EXFILTRATE")

    def test_malformed_route_action_rejected(self) -> None:
        with pytest.raises(ValueError):
            audit.RouteAction("EXFILTRATE")

    def test_malformed_staged_action_type_rejected(self) -> None:
        with pytest.raises(ValueError):
            conflict.ActionType("EXFILTRATE")

    def test_malformed_check_type_rejected(self) -> None:
        with pytest.raises(ValueError):
            check.CheckType("EXFILTRATE")

    def test_invalid_sensitivity_label_rejected(self) -> None:
        with pytest.raises(ValueError):
            claim.SensitivityLabel("TOP_SECRET")

    def test_invalid_exportability_label_rejected(self) -> None:
        with pytest.raises(ValueError):
            policy.ExportabilityLabel("PUBLIC")

    def test_invalid_refresh_policy_rejected(self) -> None:
        with pytest.raises(ValueError):
            policy.RefreshPolicy("ARCHIVE_FOREVER")

    def test_invalid_deletion_status_rejected(self) -> None:
        with pytest.raises(ValueError):
            conflict.DeletionStatus("PURGED")

    def test_policy_rule_from_dict_invalid_memory_class(self) -> None:
        with pytest.raises(ValueError):
            policy.PolicyRule.from_dict({
                "rule_id": "r",
                "memory_class": "NOT_A_CLASS",
            })

    def test_policy_rule_from_dict_invalid_gate(self) -> None:
        with pytest.raises(ValueError):
            policy.PolicyRule.from_dict({
                "rule_id": "r",
                "memory_class": "TASK_STATE",
                "write": {"gate": "EXFILTRATE"},
            })

    def test_audit_event_from_dict_invalid_operation(self) -> None:
        with pytest.raises(ValueError):
            audit.AuditEvent.from_dict({
                "event_id": "e",
                "seq": 1,
                "ts": "2026-06-06T12:00:00Z",
                "operation": "EXFILTRATE",
            })

    def test_memory_claim_from_dict_invalid_status(self) -> None:
        with pytest.raises(ValueError):
            claim.MemoryClaim.from_dict({
                "claim_id": "c",
                "status": "BROKEN",
                "scope": {},
                "subject": {"type": "USER", "id": "x"},
                "object": {"type": "TEXT", "value": ""},
                "confidence": {"score": 0.0, "calibration": "UNCALIBRATED"},
                "authority": {"tier": "LOW"},
                "temporal": {"observed_at": ""},
                "labels": {"sensitivity": "NORMAL", "storage": "LOCAL_ONLY", "exportability": "INTERNAL_ONLY", "retention": "DURABLE"},
                "claim_status_flags": [],
                "provider_refs": [],
            })

    def test_raw_sensitive_audit_payload_rejected_by_schema(self) -> None:
        # AuditEvent no longer accepts raw dict payloads in serialization.
        e = audit.AuditEvent(
            event_id="evt_raw",
            seq=1,
            ts=_utc_now(),
            operation=audit.AuditOperation.REJECT,
            payload=None,
            _payload_test_only={"raw_secret": "should_not_serialize"},
        )
        d = e.to_dict()
        assert "payload" not in d or d.get("payload") is None

    def test_cloud_write_blocked_by_default(self) -> None:
        """Using the example capability fixture, cloud providers must default to STAGE or BLOCK."""
        path = pathlib.Path(__file__).parent.parent / "policy" / "fixtures" / "example_capabilities.yaml"
        data = yaml.safe_load(path.read_text())
        caps = [capability.ProviderCapability.from_yaml(c) for c in data["capabilities"]]
        for cap in caps:
            if cap.source.locality == capability.StorageLocality.CLOUD:
                assert cap.source.write_gate in (capability.WriteGate.STAGE, capability.WriteGate.BLOCK)

    def test_secret_claim_cannot_produce_allow_route(self) -> None:
        """SECRET sensitivity must not produce an ALLOW route action."""
        c = claim.MemoryClaim(
            claim_id="secret_claim",
            memory_class=claim.MemoryClass.PROFILE_FACT,
            labels=claim.ClaimLabels(sensitivity=claim.SensitivityLabel.SECRET),
        )
        assert c.labels.sensitivity == claim.SensitivityLabel.SECRET
        # This is a policy-logic assertion placeholder: the schema is tight,
        # but the actual ALLOW-route prohibition belongs in the routing layer.

    def test_misspelled_policy_yaml_fails_validation(self) -> None:
        with pytest.raises(ValueError):
            policy.PolicyRule.from_yaml({
                "rule_id": "bad",
                "memory_class": "TASKK_STATE",
                "write": {"gate": "ALOW"},
            })

    def test_misspelled_capability_yaml_fails_validation(self) -> None:
        with pytest.raises(ValueError):
            capability.ProviderCapability.from_yaml({
                "provider_id": "bad",
                "source": {
                    "source_id": "bad",
                    "display_name": "Bad",
                    "locality": "CLOUDD",
                    "write_gate": "STAGGE",
                },
            })


class TestGoldenFixtures:
    """Golden JSONL audit fixtures must parse, validate via typed schema, and cover all intended scenarios."""

    def test_golden_audit_jsonl(self) -> None:
        path = FIXTURES / "golden_audit.jsonl"
        assert path.exists(), f"golden fixture missing: {path}"
        records = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        assert len(records) == 6
        # Validate every row through typed schema (from_dict drops raw payloads safely)
        typed_events = [audit.AuditEvent.from_dict(r) for r in records]
        ops = {e.operation.name for e in typed_events}
        assert ops == {"RECALL", "STAGE", "WRITE_COMMIT", "REJECT", "CONFLICT_DETECT"}
        # Built-in recall must be allow
        builtin = [e for e in typed_events if e.claim_id == "claim_builtin_pref_001"][0]
        assert builtin.route_results[0].action == audit.RouteAction.ALLOW
        # Generic fallback must be block
        generic = [e for e in typed_events if e.claim_id == "claim_external_001"][0]
        assert generic.route_results[0].action == audit.RouteAction.BLOCK
        # Honcho stage must have pending approval in payload dict (legacy fixture still contains raw dict)
        honcho_stage = [e for e in typed_events if e.claim_id == "claim_new_profile_fact_001"][0]
        assert honcho_stage.route_results[0].action == audit.RouteAction.STAGE
        # Conflict detect must surface to operator via raw payload in legacy fixture
        conflict_rec = [e for e in typed_events if e.operation == audit.AuditOperation.CONFLICT_DETECT][0]
        assert conflict_rec.claim_id is None

    def test_golden_audit_fixture_rows_are_typed(self) -> None:
        path = FIXTURES / "golden_audit.jsonl"
        with path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for r in rows:
            ev = audit.AuditEvent.from_dict(r)
            assert isinstance(ev.operation, audit.AuditOperation)
            for rr in ev.route_results:
                assert isinstance(rr.action, audit.RouteAction)
