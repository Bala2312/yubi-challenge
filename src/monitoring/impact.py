"""Policy-change impact analysis.

Re-audits the same conversations under a baseline and a candidate policy file
(same model) and reports exactly what would change before the candidate is
rolled out: status transitions, newly flagged / cleared conversations, and
per-category deltas. Deterministic and reproducible.
"""
from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path
from typing import Sequence

from src.core.config import AppConfig, get_config
from src.core.models import Conversation
from src.detection.engine import DetectionEngine
from src.evaluation.pipeline import AuditPipeline
from src.policies.engine import load_policies


def policy_impact(convs: Sequence[Conversation], baseline: str | Path, candidate: str | Path,
                  cfg: AppConfig | None = None, engine: DetectionEngine | None = None) -> dict:
    cfg = cfg or get_config()
    engine = engine or DetectionEngine(cfg)
    pa = AuditPipeline(cfg, load_policies(baseline, cfg), engine)
    pb = AuditPipeline(cfg, load_policies(candidate, cfg), engine)
    ra = pa.evaluate_many([copy.deepcopy(c) for c in convs])
    rb = pb.evaluate_many([copy.deepcopy(c) for c in convs])
    transitions: Counter = Counter()
    newly_flagged, cleared, changed = [], [], []
    cat_a: Counter = Counter()
    cat_b: Counter = Counter()
    for a, b in zip(ra, rb):
        transitions[f"{a.status.value}->{b.status.value}"] += 1
        cat_a.update(a.categories)
        cat_b.update(b.categories)
        if not a.violations and b.violations:
            newly_flagged.append(a.conversation_id)
        if a.violations and not b.violations:
            cleared.append(a.conversation_id)
        if a.status != b.status or a.categories != b.categories:
            changed.append({"conversation_id": a.conversation_id,
                            "before": {"status": a.status.value, "categories": a.categories},
                            "after": {"status": b.status.value, "categories": b.categories}})
    return {
        "baseline_policy_version": pa.policy.version,
        "candidate_policy_version": pb.policy.version,
        "conversations": len(convs),
        "status_transitions": dict(sorted(transitions.items())),
        "newly_flagged": newly_flagged,
        "cleared": cleared,
        "category_delta": {c: cat_b.get(c, 0) - cat_a.get(c, 0)
                           for c in sorted(set(cat_a) | set(cat_b))
                           if cat_b.get(c, 0) != cat_a.get(c, 0)},
        "changed": changed[:200],
    }
