import json
import pathlib
import sys
import tempfile

import pytest

_PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from memory_governor.provider import MemoryGovernorProvider
from memory_governor.schemas.recall import (
    RecallBrief,
    RecallCandidate,
    compute_output_hash,
)


@pytest.fixture
def temp_hermes_home():
    d = tempfile.mkdtemp(prefix="mgov_recall_test_")
    yield pathlib.Path(d)
    import shutil
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def initialized_provider(temp_hermes_home):
    """A fully initialized provider with builtin + local_fixture adapters."""
    # Make builtin adapter available by creating memories dir + files
    memories_dir = temp_hermes_home / "memories"
    memories_dir.mkdir(parents=True, exist_ok=True)
    (memories_dir / "MEMORY.md").write_text("# Test memory\n\nSome content for builtin adapter.\n")
    (memories_dir / "USER.md").write_text("# User\n\nUser profile data.\n")

    p = MemoryGovernorProvider()
    p.initialize(
        session_id="sess_recall_1",
        hermes_home=str(temp_hermes_home),
        agent_identity="backend-eng",
        platform="cli",
    )
    yield p
    p.shutdown()


# ---------------------------------------------------------------------------
# R04R-B1 regression: conflict metadata in audit + output_hash matches returned text
# ---------------------------------------------------------------------------

class TestConflictAuditAndHashRegression:
    def test_conflict_prefetch_audit_includes_conflict_count(self, initialized_provider):

        p = initialized_provider
        brief = RecallBrief(
            sections=[("builtin", [
                RecallCandidate(entry_id="e1", source_id="builtin", title="Same Topic", body="Use black.")
            ]), ("local_fixture", [
                RecallCandidate(entry_id="e2", source_id="local_fixture", title="Same Topic", body="Use ruff.")
            ])],
            skipped=[],
            conflicts=[{"title": "Same Topic", "sources": ["builtin", "local_fixture"], "count": 2, "note": "n"}],
            query_hash="qh",
            output_hash="",
        )
        brief.output_hash = compute_output_hash(brief.to_text())

        p._log_recall_audit(
            query="Same Topic",
            selected_sources=["builtin", "local_fixture"],
            skipped_sources={},
            brief=brief,
        )

        audit_path = p._hermes_home / "memory_governor" / "audit" / "audit.jsonl"
        lines = [line.strip() for line in audit_path.read_text().splitlines() if line.strip()]
        found = False
        for line in reversed(lines):
            rec = json.loads(line)
            payload = rec.get("payload", {})
            recall_info = payload.get("recall") if isinstance(payload, dict) else None
            if recall_info is not None:
                assert "conflict_count" in recall_info, "RECALL audit must contain conflict_count"
                assert recall_info["conflict_count"] == 1
                assert "conflicts" in recall_info, "RECALL audit must contain conflicts metadata"
                assert len(recall_info["conflicts"]) == 1
                assert recall_info["conflicts"][0]["title"] == "Same Topic"
                found = True
                break
        assert found, "Expected RECALL audit entry with conflict metadata"

    def test_conflict_output_hash_matches_returned_text(self, initialized_provider):
        from memory_governor.recall import run_recall

        class MockAdapter:
            source_id = "builtin"
            def is_available(self):
                return True
            def search(self, query, limit=10):
                return [{"entry_id": "e1", "title": "Same Topic", "body": "Use black."}]
            def shutdown(self):
                pass

        class MockAdapterLocal:
            source_id = "local_fixture"
            def is_available(self):
                return True
            def search(self, query, limit=10):
                return [{"entry_id": "e2", "title": "Same Topic", "body": "Use ruff."}]
            def shutdown(self):
                pass

        class MockEvaluator:
            summary = {"policy_id": "mock"}
            def evaluate(self, cname, action, **kwargs):
                return {"gate": "ALLOW", "reason": "mock"}

        brief = run_recall(
            query="Same Topic",
            evaluator=MockEvaluator(),
            adapters=[MockAdapter(), MockAdapterLocal()],
            token_limit=400,
            limit_per_source=10,
        )
        returned_text = brief.to_text()
        expected_hash = compute_output_hash(returned_text)
        assert brief.output_hash == expected_hash, (
            f"output_hash mismatch:\n  brief.output_hash={brief.output_hash}\n"
            f"  expected = compute_output_hash(returned_text) = {expected_hash}\n"
            f"  returned_text[:80]={returned_text[:80]!r}"
        )

    def test_conflict_prefetch_audit_hash_matches_returned_text(self, initialized_provider):

        p = initialized_provider
        brief = RecallBrief(
            sections=[("builtin", [
                RecallCandidate(entry_id="e1", source_id="builtin", title="Same Topic", body="Use black.")
            ]), ("local_fixture", [
                RecallCandidate(entry_id="e2", source_id="local_fixture", title="Same Topic", body="Use ruff.")
            ])],
            skipped=[],
            conflicts=[{"title": "Same Topic", "sources": ["builtin", "local_fixture"], "count": 2, "note": "n"}],
            query_hash="qh",
            output_hash="",
        )
        brief.output_hash = compute_output_hash(brief.to_text())
        returned_text = brief.to_text()

        p._log_recall_audit(
            query="Same Topic",
            selected_sources=["builtin", "local_fixture"],
            skipped_sources={},
            brief=brief,
        )

        audit_path = p._hermes_home / "memory_governor" / "audit" / "audit.jsonl"
        lines = [line.strip() for line in audit_path.read_text().splitlines() if line.strip()]
        found = False
        for line in reversed(lines):
            rec = json.loads(line)
            payload = rec.get("payload", {})
            recall_info = payload.get("recall") if isinstance(payload, dict) else None
            if recall_info is not None:
                audit_hash = recall_info.get("output_hash")
                assert audit_hash == brief.output_hash, (
                    f"Audit output_hash != brief.output_hash:\n"
                    f"  audit_hash={audit_hash}\n  brief.output_hash={brief.output_hash}\n"
                    f"  returned_text[:80]={returned_text[:80]!r}"
                )
                assert audit_hash == compute_output_hash(returned_text), (
                    f"Audit output_hash != hash(returned_text):\n"
                    f"  audit_hash={audit_hash}\n  expected={compute_output_hash(returned_text)}"
                )
                found = True
                break
        assert found, "Expected RECALL audit entry with output_hash matching returned text"
