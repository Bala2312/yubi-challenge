"""ML detection layer: calibrated semantic classifier with a two-tier decision.

* p >= flag threshold    -> Violation (detector=ML, confidence=p).
* review <= p < flag     -> uncertainty indicator (routes to human review),
                            NOT a violation.
* model unavailable      -> explicit error on the context. The pipeline turns
                            that into NEEDS_REVIEW, never into SAFE (INV-07).

The policy config remains the source of truth: if a category is removed from
policies.yaml the ML layer cannot raise it, and severity/escalation always
come from the policy, never from the model.
"""
from __future__ import annotations

import threading
from typing import Callable, Optional

import numpy as np

from src.core.models import DetectorType, Violation
from src.models.features import featurize
from src.models.registry import ModelBundle, ModelUnavailable, load_bundle

from .base import DetectionContext

MIN_TOKENS_TO_FLAG = 3


class MLDetector:
    name = "ml"

    def __init__(self, bundle: Optional[ModelBundle] = None,
                 loader: Callable[[], ModelBundle] = load_bundle) -> None:
        self._bundle = bundle
        self._loader = loader
        self._load_error: Optional[str] = None
        self._lock = threading.Lock()

    # ---- lifecycle ---------------------------------------------------------
    def bundle(self) -> Optional[ModelBundle]:
        if self._bundle is not None or self._load_error is not None:
            return self._bundle
        with self._lock:
            if self._bundle is None and self._load_error is None:
                try:
                    self._bundle = self._loader()
                except ModelUnavailable as exc:
                    self._load_error = str(exc)
        return self._bundle

    @property
    def model_version(self) -> str:
        b = self.bundle()
        return b.model_version if b else "unavailable"

    # ---- inference ---------------------------------------------------------
    def _inputs(self, ctx: DetectionContext, speakers: set[str]) -> tuple[list[str], list]:
        turns = [t for t in ctx.conversation.turns
                 if t.speaker.value in speakers and t.text.strip()]
        return [featurize(t.speaker.value, t.text) for t in turns], turns

    def predict_rows(self, X: list[str]) -> np.ndarray:
        b = self.bundle()
        assert b is not None
        P = b.pipeline.predict_proba(X)
        out = np.zeros((len(X), len(b.classes)))
        for j, c in enumerate(b.pipeline.classes_):
            out[:, b.classes.index(c)] = P[:, j]
        return out

    def detect(self, ctx: DetectionContext) -> list[Violation]:
        return self.detect_with_proba(ctx, None)

    def detect_with_proba(self, ctx: DetectionContext,
                          P: Optional[np.ndarray]) -> list[Violation]:
        """Score a conversation. ``P`` may be precomputed by batched inference."""
        b = self.bundle()
        if b is None:
            ctx.errors.append(f"ml_unavailable: {self._load_error}")
            return []
        cat_speaker: dict[str, str] = b.metadata["category_speaker"]
        X, turns = self._inputs(ctx, set(cat_speaker.values()))
        if not X:
            return []
        if P is None:
            P = self.predict_rows(X)
        flag_t, review_t = b.thresholds["flag"], b.thresholds["review"]
        out: list[Violation] = []
        for c, spk in cat_speaker.items():
            policy = ctx.policy.by_category(c)
            if policy is None or c not in b.classes:
                continue
            col = P[:, b.classes.index(c)]
            for i, turn in enumerate(turns):
                if turn.speaker.value != spk:
                    continue
                p = float(col[i])
                ctx.ml_scores[c] = max(ctx.ml_scores.get(c, 0.0), p)
                # Minimum-evidence guard: very short turns ("sorry?", "done") are
                # out-of-distribution for a probabilistic classifier; they may only
                # enter the review band. Deterministic rules still apply to them.
                too_short = len(turn.text.split()) < MIN_TOKENS_TO_FLAG
                # Explicit policy exceptions outrank probabilistic signals: if the
                # policy's own ALLOW exception matches this turn (e.g. "returns are
                # NOT guaranteed"), an ML score can only route to review. Critical
                # policies cannot have exceptions, so this never suppresses them.
                excused = bool(policy.allow_patterns) and any(
                    rx.search(turn.metadata.get("_norm", "")) for rx in policy.allow_patterns)
                if excused and p >= review_t[c]:
                    ctx.uncertainty.append(
                        f"ml_excused_by_policy_exception:{c}:turn={turn.turn_index}:p={p:.2f}")
                    continue
                if p >= flag_t[c] and not too_short:
                    out.append(Violation(
                        category=c, severity=policy.severity, confidence=round(p, 4),
                        detector=DetectorType.ML, policy_id=policy.id,
                        policy_version=ctx.policy.version, model_version=b.model_version,
                        turn_indices=[turn.turn_index],
                        evidence=f"turn {turn.turn_index} scored p={p:.3f} "
                                 f"(flag threshold {flag_t[c]:.2f})",
                        rationale="calibrated semantic classifier above flag threshold",
                    ))
                elif p >= review_t[c]:
                    ctx.uncertainty.append(
                        f"ml_review_band:{c}:turn={turn.turn_index}:p={p:.2f}")
        return out
