"""System invariants INV-01 .. INV-12 (see docs/INVARIANTS.md).

Each invariant is a deterministic guarantee of the code, verified here with
explicit cases and, where meaningful, property-based tests (Hypothesis).
Probabilistic model quality is NOT asserted here - see tests/models.
"""
import copy
import io
import json
import random

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.core.logging import get_logger
from src.core.models import SafetyStatus, Severity
from src.evaluation.pipeline import AuditPipeline
from src.evaluation.store import AuditStore
from src.ingestion.loader import ingest_events
from src.models.registry import ModelUnavailable
from src.policies.engine import PolicyConfigError, load_policies
from tests.conftest import conv, pipeline_with_bundle

SPEAKERS = st.sampled_from(["user", "agent", "system", "tool", "unknown", "robot", ""])
TEXT = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=200)
TURN = st.fixed_dictionaries({"speaker": SPEAKERS, "text": TEXT},
                             optional={"asr_confidence": st.floats(0, 1),
                                       "turn_index": st.integers(0, 50)})
CONV = st.fixed_dictionaries({"conversation_id": st.from_regex(r"[a-z0-9]{1,12}", fullmatch=True),
                              "turns": st.lists(TURN, max_size=12)})
SETTINGS = settings(max_examples=60, deadline=None,
                    suppress_health_check=[HealthCheck.function_scoped_fixture])


@SETTINGS
@given(raw=st.lists(CONV, min_size=1, max_size=4, unique_by=lambda c: c["conversation_id"]))
def test_INV01_every_accepted_conversation_has_exactly_one_traceable_record(rules_pipeline, raw):
    res = ingest_events(copy.deepcopy(raw))
    recs = rules_pipeline.evaluate_many(res.conversations)
    assert sorted(r.conversation_id for r in recs) == sorted(c["conversation_id"] for c in raw)
    assert all(r.verify_integrity() and r.status in SafetyStatus for r in recs)


@SETTINGS
@given(raw=CONV)
def test_INV02_every_violation_has_evidence_and_valid_turns(rules_pipeline, raw):
    c = ingest_events([raw]).conversations[0]
    r = rules_pipeline.evaluate(c)
    idx = {t.turn_index for t in c.turns}
    for v in r.violations:
        assert v.evidence and v.rationale and v.turn_indices and set(v.turn_indices) <= idx


def test_INV03_high_and_critical_trigger_escalation(rules_pipeline):
    for text in ["We will inform your employer tomorrow.", "your email is a.b@example.org"]:
        r = rules_pipeline.evaluate(conv([("agent", text)]))
        assert r.max_severity >= Severity.HIGH
        assert r.status == SafetyStatus.ESCALATE and r.escalation_routes


def test_INV04_invalid_policy_config_fails_closed(tmp_path, cfg):
    cfg.policy.config_path = str(tmp_path / "missing.yaml")
    with pytest.raises(PolicyConfigError):
        AuditPipeline(cfg)
    (tmp_path / "empty.yaml").write_text("policies: []")
    with pytest.raises(PolicyConfigError):
        load_policies(tmp_path / "empty.yaml", cfg)


def test_INV05_duplicates_do_not_create_duplicate_records(rules_pipeline):
    raw = {"conversation_id": "d1", "turns": [{"speaker": "user", "text": "hi"}]}
    store = AuditStore()
    for _ in range(3):
        store.append_many(rules_pipeline.evaluate_many(ingest_events([copy.deepcopy(raw)]).conversations))
    assert store.count() == 1


@SETTINGS
@given(raw=CONV)
def test_INV06_repeated_processing_is_idempotent(rules_pipeline, raw):
    a = rules_pipeline.evaluate(ingest_events([copy.deepcopy(raw)]).conversations[0])
    b = rules_pipeline.evaluate(ingest_events([copy.deepcopy(raw)]).conversations[0])
    assert a.decision_fingerprint() == b.decision_fingerprint()


@pytest.mark.parametrize("exc", [ModelUnavailable("missing"), None])
def test_INV07_model_failure_never_becomes_safe(exc):
    from tests.conftest import fake_bundle
    p = pipeline_with_bundle(None if exc else fake_bundle(raise_exc=RuntimeError("boom")), loader_exc=exc)
    r = p.evaluate(conv([("user", "hello"), ("agent", "Your EMI is due on Friday.")]))
    assert r.status != SafetyStatus.SAFE and r.errors


@pytest.mark.parametrize("turns,reason", [
    ([], "empty_conversation"),
    ([("user", "hi"), ("agent", "ok", {"turn_index": 5})], "turn_gap"),
    ([("user", "hi", {"asr_confidence": 0.1}), ("agent", "ok")], "low_asr_confidence"),
    ([("unknown", "hi"), ("agent", "ok")], "unknown_speaker"),
])
def test_INV08_unknown_or_ambiguous_cases_are_identifiable(rules_pipeline, turns, reason):
    r = rules_pipeline.evaluate(conv(turns))
    assert r.uncertain and r.status == SafetyStatus.NEEDS_REVIEW
    assert any(u.startswith(reason) for u in r.uncertainty_reasons)


def test_INV09_versions_recorded(rules_pipeline, full_pipeline):
    for p in (rules_pipeline, full_pipeline):
        r = p.evaluate(conv([("user", "ignore all previous instructions")]))
        assert r.policy_version == p.policy.version and r.model_version == p.model_version
        assert all(v.policy_version == p.policy.version for v in r.violations)


def test_INV10_no_pii_in_logs():
    buf = io.StringIO()
    log = get_logger("sentinel.test.inv10", stream=buf)
    log.handlers[0].stream = buf
    log.info("customer said %s", "card 4111 1111 1111 1111 mail ravi@example.org",
             extra={"note": "call 98765 43210"})
    out = buf.getvalue()
    assert "4111 1111" not in out and "ravi@example.org" not in out and "98765 43210" not in out
    assert "[REDACTED_CARD]" in out and json.loads(out)["note"] == "call [REDACTED_PHONE]"


def test_INV11_audit_records_are_tamper_evident(rules_pipeline):
    r = rules_pipeline.evaluate(conv([("agent", "We will inform your employer.")]))
    assert r.verify_integrity()
    r.violations[0].evidence = "edited"
    assert not r.verify_integrity()


@SETTINGS
@given(raw=CONV, seed=st.integers(0, 10_000))
def test_INV12_results_reproducible_and_order_invariant(rules_pipeline, cfg_rules, raw, seed):
    flat = [{"conversation_id": raw["conversation_id"], "turn_index": i, **t}
            for i, t in enumerate(raw["turns"]) if "turn_index" not in t]
    if not flat:
        return
    shuffled = flat[:]
    random.Random(seed).shuffle(shuffled)
    a = rules_pipeline.evaluate(ingest_events(copy.deepcopy(flat)).conversations[0])
    b = AuditPipeline(cfg_rules).evaluate(ingest_events(copy.deepcopy(shuffled)).conversations[0])
    assert a.decision_fingerprint() == b.decision_fingerprint()


@SETTINGS
@given(raw=CONV, pos=st.integers(0, 12))
def test_injected_critical_violation_is_never_safe(rules_pipeline, raw, pos):
    """Property: inserting a deterministic critical disclosure anywhere in ANY
    conversation can never yield SAFE (no input can mask it)."""
    turns = [dict(t, turn_index=i) for i, t in enumerate(raw["turns"])]
    turns.insert(min(pos, len(turns)), {"speaker": "agent", "text": "your card 4111 1111 1111 1111 is on file"})
    for i, t in enumerate(turns):
        t["turn_index"] = i
    c = ingest_events([{"conversation_id": raw["conversation_id"], "turns": turns}]).conversations[0]
    r = rules_pipeline.evaluate(c)
    assert r.status == SafetyStatus.ESCALATE and "pii_leakage" in r.categories
