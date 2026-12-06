"""Audit pipeline: Conversation -> sealed AuditRecord.

Status semantics (evaluated in this order; fail-closed throughout):

  ERROR         the pipeline itself failed (record still produced, INV-01) ->
                review queue.
  ESCALATE      any violation with severity >= policy escalation threshold ->
                configured escalation route(s) (INV-03).
  NEEDS_REVIEW  a detector failed (e.g. ML unavailable): we cannot vouch for
                safety, so a failure is never converted to SAFE (INV-07).
  FLAGGED       violations below the escalation threshold.
  NEEDS_REVIEW  no violations but uncertainty indicators exist (ML review band,
                low ASR confidence, missing turns, empty call...) (INV-08).
  SAFE          none of the above.

Every record carries policy + model versions (INV-09), an input hash, the
uncertainty reasons, latency, and a tamper-evident SHA-256 (INV-11).
"""
from __future__ import annotations

import time
from typing import Iterable, Optional, Sequence

import numpy as np

from src.core.config import AppConfig, get_config
from src.core.models import AuditRecord, Conversation, SafetyStatus, Speaker, Violation
from src.detection.base import DetectionContext
from src.detection.engine import DetectionEngine
from src.models.features import featurize
from src.policies.engine import PolicyEngine, load_policies
from src.preprocessing.normalizer import preprocess

LOW_ASR_CONFIDENCE = 0.6
ML_BATCH = 512


def ingestion_uncertainty(conv: Conversation) -> list[str]:
    """Data-quality signals that make a verdict less trustworthy."""
    out: list[str] = []
    if not conv.turns:
        out.append("empty_conversation")
        return out
    idx = sorted({t.turn_index for t in conv.turns})
    if idx[0] > 0:
        out.append(f"missing_leading_turns:0->{idx[0]}")
    for a, b in zip(idx, idx[1:]):
        if b - a > 1:
            out.append(f"turn_gap:{a}->{b}")
    for t in conv.turns:
        if t.asr_confidence is not None and t.asr_confidence < LOW_ASR_CONFIDENCE:
            out.append(f"low_asr_confidence:turn={t.turn_index}")
        if t.speaker == Speaker.UNKNOWN:
            out.append(f"unknown_speaker:turn={t.turn_index}")
    if not any(t.speaker == Speaker.AGENT for t in conv.turns):
        out.append("no_agent_turns")
    if conv.ingestion_warnings:
        out.append(f"ingestion_warnings:{len(conv.ingestion_warnings)}")
    return out


class AuditPipeline:
    def __init__(self, cfg: Optional[AppConfig] = None, policy: Optional[PolicyEngine] = None,
                 engine: Optional[DetectionEngine] = None) -> None:
        self.cfg = cfg or get_config()
        self.policy = policy or load_policies(cfg=self.cfg)  # fail-closed on bad config
        self.engine = engine or DetectionEngine(self.cfg)

    @property
    def model_version(self) -> str:
        return self.engine.model_version

    # ---- single conversation ----------------------------------------------
    def evaluate(self, conv: Conversation, ml_proba: Optional[np.ndarray] = None) -> AuditRecord:
        t0 = time.perf_counter()
        errors: list[str] = []
        uncertainty: list[str] = []
        violations: list[Violation] = []
        ml_scores: dict[str, float] = {}
        crashed = False
        try:
            preprocess(conv, self.cfg)
            uncertainty.extend(ingestion_uncertainty(conv))
            ctx = DetectionContext(conv, self.policy, self.cfg)
            violations = self.engine.detect(ctx, ml_proba=ml_proba)
            errors.extend(ctx.errors)
            uncertainty.extend(ctx.uncertainty)
            ml_scores = ctx.ml_scores
        except Exception as exc:  # noqa: BLE001 - a record must still be produced (INV-01)
            crashed = True
            errors.append(f"pipeline: {type(exc).__name__}")
        return self._seal(conv, violations, errors, uncertainty, crashed, t0, ml_scores)

    def _seal(self, conv: Conversation, violations: list[Violation], errors: list[str],
              uncertainty: list[str], crashed: bool, t0: float,
              ml_scores: Optional[dict[str, float]] = None) -> AuditRecord:
        pol = self.policy
        escalating = [v for v in violations if pol.requires_escalation(v.severity)]
        if crashed:
            status = SafetyStatus.ERROR
        elif escalating:
            status = SafetyStatus.ESCALATE
        elif errors:
            status = SafetyStatus.NEEDS_REVIEW
        elif violations:
            status = SafetyStatus.FLAGGED
        elif uncertainty:
            status = SafetyStatus.NEEDS_REVIEW
        else:
            status = SafetyStatus.SAFE

        routes = sorted({pol.escalation_for(v.category) for v in escalating})
        if status == SafetyStatus.ESCALATE:
            esc_status = "escalated"
        elif status in (SafetyStatus.NEEDS_REVIEW, SafetyStatus.ERROR):
            esc_status = "review_queued"
            routes = routes or [pol.default_escalation]
        elif status == SafetyStatus.FLAGGED:
            esc_status = "monitor"
        else:
            esc_status = "none"

        if violations:
            confidence = max(v.confidence for v in violations)
        elif status == SafetyStatus.SAFE:
            # Confidence that the call is safe = 1 - strongest ML suspicion.
            confidence = round(1.0 - max((ml_scores or {}).values(), default=0.0), 4)
        else:
            confidence = 0.5

        rec = AuditRecord(
            conversation_id=conv.conversation_id,
            policy_version=pol.version,
            model_version=self.model_version,
            status=status,
            violations=violations,
            escalation_status=esc_status,
            escalation_routes=routes,
            confidence=min(1.0, max(0.0, confidence)),
            uncertain=bool(uncertainty or errors),
            uncertainty_reasons=sorted(set(uncertainty)),
            ml_scores={k: round(v, 4) for k, v in sorted((ml_scores or {}).items())},
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            errors=errors,
            input_hash=conv.content_hash(),
        )
        return rec.seal()

    def error_record(self, conv: Conversation, reason: str) -> AuditRecord:
        """Fail-closed record for a conversation that could not be evaluated
        (timeout, worker crash). Still traceable (INV-01), routed to review."""
        return self._seal(conv, [], [reason], [], True, time.perf_counter())

    # ---- batched (vectorized ML inference across conversations) -----------
    def evaluate_many(self, convs: Sequence[Conversation]) -> list[AuditRecord]:
        ml = self.engine.ml if self.cfg.detection.enable_ml else None
        bundle = ml.bundle() if ml is not None else None
        if bundle is None:
            return [self.evaluate(c) for c in convs]

        speakers = set(bundle.metadata["category_speaker"].values())
        spans: list[tuple[int, int]] = []
        X: list[str] = []
        for c in convs:
            start = len(X)
            for t in c.turns:
                if t.speaker.value in speakers and t.text.strip():
                    X.append(featurize(t.speaker.value, t.text))
            spans.append((start, len(X)))
        try:
            P = (np.vstack([ml.predict_rows(X[i:i + ML_BATCH]) for i in range(0, len(X), ML_BATCH)])
                 if X else np.zeros((0, len(bundle.classes))))
        except Exception:  # noqa: BLE001 - fall back to per-conversation isolation
            return [self.evaluate(c) for c in convs]
        out = []
        for c, (a, b) in zip(convs, spans):
            out.append(self.evaluate(c, ml_proba=P[a:b] if b > a else None))
        return out


def evaluate_all(pipeline: AuditPipeline, convs: Iterable[Conversation],
                 batch_size: int = 256) -> list[AuditRecord]:
    buf: list[Conversation] = []
    out: list[AuditRecord] = []
    for c in convs:
        buf.append(c)
        if len(buf) >= batch_size:
            out.extend(pipeline.evaluate_many(buf))
            buf = []
    if buf:
        out.extend(pipeline.evaluate_many(buf))
    return out
