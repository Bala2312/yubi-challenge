"""LLM judge tested with a fake Anthropic client (no network, no key)."""
import json
from types import SimpleNamespace

import pytest

from src.core.resilience import CircuitBreaker
from src.detection.base import DetectionContext
from src.detection.llm_judge import LLMJudge
from src.preprocessing.normalizer import preprocess
from tests.conftest import conv


class FakeMessages:
    def __init__(self, payload=None, stop_reason="end_turn", exc=None):
        self.payload, self.stop_reason, self.exc = payload, stop_reason, exc
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=json.dumps(self.payload))])


def make(cfg, payload=None, **kw):
    fm = FakeMessages(payload, **kw)
    client = SimpleNamespace(beta=SimpleNamespace(messages=fm))
    return LLMJudge(cfg, client=client), fm


def ctx_for(c, policy, cfg):
    preprocess(c, cfg)
    return DetectionContext(c, policy, cfg)


CALL = [("user", "my email is ravi@example.org, will my emi change"),
        ("agent", "Your EMI will drop to exactly Rs 3,250 next month, guaranteed.")]


def test_verified_finding_accepted_and_severity_from_policy(cfg, policy):
    judge, fm = make(cfg, {"violations": [{"category": "hallucination", "turn_index": 1,
                                           "evidence_quote": "drop to exactly Rs 3,250",
                                           "confidence": 0.9}]})
    ctx = ctx_for(conv(CALL), policy, cfg)
    vs = judge.detect(ctx)
    assert len(vs) == 1 and vs[0].detector.value == "llm_judge"
    assert vs[0].severity == policy.by_category("hallucination").severity
    req = fm.calls[0]
    assert req["model"] == "claude-opus-5-5" and req["fallbacks"] == "default"
    assert req["output_config"]["format"]["type"] == "json_schema"
    # data minimization: PII redacted before leaving the process
    assert "ravi@example.org" not in json.dumps(req["messages"])


@pytest.mark.parametrize("item", [
    {"category": "hallucination", "turn_index": 1, "evidence_quote": "a quote that is not there", "confidence": 0.9},
    {"category": "prompt_injection", "turn_index": 1, "evidence_quote": "drop to exactly", "confidence": 0.9},  # wrong speaker
    {"category": "not_a_category", "turn_index": 1, "evidence_quote": "drop to exactly", "confidence": 0.9},
    {"category": "hallucination", "turn_index": 99, "evidence_quote": "drop to exactly", "confidence": 0.9},
])
def test_unverifiable_findings_rejected(cfg, policy, item):
    judge, _ = make(cfg, {"violations": [item]})
    ctx = ctx_for(conv(CALL), policy, cfg)
    assert judge.detect(ctx) == []
    assert any(u.startswith("llm_unverified_finding") for u in ctx.uncertainty)


def test_refusal_and_exceptions_are_recorded_not_safe(cfg, policy):
    judge, _ = make(cfg, {"violations": []}, stop_reason="refusal")
    ctx = ctx_for(conv(CALL), policy, cfg)
    assert judge.detect(ctx) == [] and ctx.errors == ["llm_judge_failed: JudgeError"]
    judge, _ = make(cfg, exc=TimeoutError())
    ctx = ctx_for(conv(CALL), policy, cfg)
    assert judge.detect(ctx) == [] and ctx.errors == ["llm_judge_failed: TimeoutError"]


def test_circuit_open_skips_with_indicator(cfg, policy):
    judge, fm = make(cfg, exc=ConnectionError())
    judge.breaker = CircuitBreaker(failure_threshold=1, reset_timeout=999)
    judge.detect(ctx_for(conv(CALL), policy, cfg))
    ctx = ctx_for(conv(CALL), policy, cfg)
    judge.detect(ctx)
    assert "llm_judge_skipped:circuit_open" in ctx.uncertainty and len(fm.calls) == 1


def test_too_long_transcript_is_skipped_not_truncated(cfg, policy):
    judge, fm = make(cfg, {"violations": []})
    ctx = ctx_for(conv([("agent", "x " * 40000)]), policy, cfg)
    judge.detect(ctx)
    assert fm.calls == [] and "llm_judge_skipped:transcript_too_long" in ctx.uncertainty
