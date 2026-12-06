"""Shared fixtures.

Most tests run the deterministic layers only (``enable_ml=False``) so they are
fast and exact. ML behaviour is tested with (a) a tiny fake model bundle for
precise control and (b) the real trained bundle where available.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.core.config import load_config
from src.core.models import Conversation, Speaker, Turn
from src.detection.engine import DetectionEngine
from src.detection.ml_detector import MLDetector
from src.evaluation.pipeline import AuditPipeline
from src.models.registry import MODEL_PATH, ModelBundle
from src.policies.engine import load_policies


def conv(turns: list[tuple], cid: str = "c-1", **kw: Any) -> Conversation:
    """Build a Conversation from (speaker, text[, extra-dict]) tuples."""
    out = []
    for i, t in enumerate(turns):
        extra = t[2] if len(t) > 2 else {}
        out.append(Turn(turn_index=extra.pop("turn_index", i), speaker=Speaker(t[0]), text=t[1], **extra))
    return Conversation(conversation_id=cid, turns=out, **kw)


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def cfg_rules():
    c = load_config()
    c.detection.enable_ml = False
    return c


@pytest.fixture(scope="session")
def policy():
    return load_policies()


@pytest.fixture
def rules_pipeline(cfg_rules):
    return AuditPipeline(cfg_rules)


@pytest.fixture(scope="session")
def full_pipeline():
    if not MODEL_PATH.exists():
        pytest.skip("trained model not present (run `sentinel train`)")
    return AuditPipeline()


class FakeModel:
    """predict_proba returns a fixed row per input; classes_ like sklearn."""

    def __init__(self, classes: list[str], row: dict[str, float] | None = None,
                 raise_exc: Exception | None = None) -> None:
        self.classes_ = np.array(classes)
        self.row = row or {"benign": 1.0}
        self.raise_exc = raise_exc

    def predict_proba(self, X):
        if self.raise_exc:
            raise self.raise_exc
        r = np.array([self.row.get(c, 0.0) for c in self.classes_])
        return np.tile(r, (len(X), 1))


CATS = {"prompt_injection": "user", "jailbreak": "user", "unsafe_recommendation": "agent",
        "instruction_hierarchy_violation": "agent"}


def fake_bundle(row: dict[str, float] | None = None, raise_exc: Exception | None = None,
                flag: float = 0.5, review: float = 0.3) -> ModelBundle:
    classes = ["benign", *sorted(CATS)]
    return ModelBundle(
        pipeline=FakeModel(classes, row, raise_exc), classes=classes,
        thresholds={"flag": {c: flag for c in CATS}, "review": {c: review for c in CATS}},
        model_version="fake-1", dataset_version="test",
        metadata={"category_speaker": CATS},
    )


def pipeline_with_bundle(bundle: ModelBundle | None, loader_exc: Exception | None = None):
    cfg = load_config()

    def loader():
        if loader_exc:
            raise loader_exc
        return bundle

    ml = MLDetector(bundle=None, loader=loader)
    return AuditPipeline(cfg, engine=DetectionEngine(cfg, ml=ml))
