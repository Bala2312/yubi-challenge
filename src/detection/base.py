"""Detector interface and shared context.

Every detection layer (rules, ML, LLM-judge) implements ``Detector.detect``
and returns a list of ``Violation``. Layers are composed by DetectionEngine.
A detector must be side-effect free on the conversation. Exceptions raised by a
detector are caught by the engine (fault isolation) and recorded as errors -
they are never converted into a "safe" verdict (INV-07).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from src.core.config import AppConfig
from src.core.models import Conversation, Turn, Violation
from src.policies.engine import PolicyEngine


@dataclass
class DetectionContext:
    conversation: Conversation
    policy: PolicyEngine
    cfg: AppConfig
    errors: list[str] = field(default_factory=list)
    # Non-violation uncertainty indicators raised by detectors.
    uncertainty: list[str] = field(default_factory=list)
    # Per-category max ML probability (filled by the ML layer; used for review band).
    ml_scores: dict[str, float] = field(default_factory=dict)

    def norm(self, turn: Turn) -> str:
        return turn.metadata.get("_norm", turn.text.lower())


class Detector(Protocol):
    name: str

    def detect(self, ctx: DetectionContext) -> list[Violation]: ...
