"""Detection engine: composes the layers with fault isolation and a merge policy.

Merge policy (deterministic, documented, tested):
* Findings are keyed by (category, turn set).
* Precedence on the same key: DETERMINISTIC > LLM_JUDGE > ML. A probabilistic
  duplicate of a deterministic finding is dropped (the deterministic one is
  the stronger guarantee and carries the exact evidence).
* An ML/LLM finding whose turn is already covered by a deterministic finding
  of the same category is also dropped (no double counting).
* Nothing ever removes a deterministic finding.

Fault isolation: each detector runs in its own try/except. An exception is
recorded on the context as ``<detector>: <ExceptionType>`` (no payload, so no
transcript content can leak into errors) and other layers continue.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from src.core.config import AppConfig
from src.core.models import DetectorType, Violation

from .base import DetectionContext
from .llm_judge import LLMJudge
from .ml_detector import MLDetector
from .rules import default_rule_detectors

_PRECEDENCE = {DetectorType.DETERMINISTIC: 0, DetectorType.LLM_JUDGE: 1, DetectorType.ML: 2}


def merge_violations(violations: Sequence[Violation]) -> list[Violation]:
    ordered = sorted(violations, key=lambda v: (_PRECEDENCE[v.detector], -v.confidence))
    kept: list[Violation] = []
    det_cover: dict[str, set[int]] = {}
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for v in ordered:
        key = (v.category, tuple(sorted(v.turn_indices)))
        if key in seen:
            continue
        if v.detector != DetectorType.DETERMINISTIC and set(v.turn_indices) & det_cover.get(v.category, set()):
            continue
        seen.add(key)
        kept.append(v)
        if v.detector == DetectorType.DETERMINISTIC:
            det_cover.setdefault(v.category, set()).update(v.turn_indices)
    return sorted(kept, key=lambda v: (min(v.turn_indices) if v.turn_indices else -1, v.category))


class DetectionEngine:
    def __init__(self, cfg: AppConfig, ml: Optional[MLDetector] = None,
                 judge: Optional[LLMJudge] = None, rules: Optional[list] = None) -> None:
        self.cfg = cfg
        self.rules = rules if rules is not None else default_rule_detectors()
        self.ml = ml if (ml is not None or not cfg.detection.enable_ml) else MLDetector()
        if cfg.detection.enable_llm_judge:
            self.judge = judge or LLMJudge(cfg)
        else:
            self.judge = None

    @property
    def model_version(self) -> str:
        parts = []
        if self.cfg.detection.enable_ml:
            parts.append(self.ml.model_version if self.ml else "unavailable")
        else:
            parts.append("ml-disabled")
        if self.judge is not None:
            parts.append(self.judge.version)
        return "+".join(parts)

    def _run(self, det, ctx: DetectionContext, *args) -> list[Violation]:
        try:
            if args:
                return det.detect_with_proba(ctx, *args)
            return det.detect(ctx)
        except Exception as exc:  # noqa: BLE001 - fault isolation per detector
            ctx.errors.append(f"{getattr(det, 'name', type(det).__name__)}: {type(exc).__name__}")
            return []

    def detect(self, ctx: DetectionContext, ml_proba: Optional[np.ndarray] = None,
               run_judge: Optional[bool] = None) -> list[Violation]:
        found: list[Violation] = []
        if self.cfg.detection.enable_rules:
            for det in self.rules:
                found.extend(self._run(det, ctx))
        if self.cfg.detection.enable_ml and self.ml is not None:
            found.extend(self._run(self.ml, ctx, ml_proba) if ml_proba is not None
                         else self._run(self.ml, ctx))
        if self.judge is not None:
            should = run_judge
            if should is None:
                should = (self.cfg.detection.llm_judge.mode == "all"
                          or bool(ctx.uncertainty) or bool(ctx.errors))
            if should:
                found.extend(self._run(self.judge, ctx))
        return merge_violations(found)
