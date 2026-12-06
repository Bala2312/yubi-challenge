"""Human-review feedback loop: observed precision / false positives / misses.

Reviewers label audited conversations as:
  confirmed_violation | false_positive | missed_violation | confirmed_safe
From these we estimate production precision of flagged findings (with a
Wilson 95% interval, which behaves well for small review samples) and count
false negatives surfaced by review (the only way to observe misses in prod).
"""
from __future__ import annotations

import math
from collections import defaultdict


def wilson(k: int, n: int, z: float = 1.96) -> dict:
    if n == 0:
        return {"estimate": None, "lo": None, "hi": None, "n": 0}
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"estimate": round(p, 4), "lo": round(centre - half, 4), "hi": round(centre + half, 4),
            "n": n}


def feedback_report(reviews: list[dict]) -> dict:
    flagged_tp = flagged_fp = 0
    missed: dict[str, int] = defaultdict(int)
    per_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0})
    for r in reviews:
        predicted = r.get("predicted") or []
        d = r["decision"]
        if predicted:
            if d == "confirmed_violation":
                flagged_tp += 1
                for c in predicted:
                    per_cat[c]["tp"] += 1
            elif d in ("false_positive", "confirmed_safe"):
                flagged_fp += 1
                for c in predicted:
                    per_cat[c]["fp"] += 1
        if d == "missed_violation":
            for c in r.get("categories") or ["unspecified"]:
                missed[c] += 1
    return {
        "reviews": len(reviews),
        "observed_precision": wilson(flagged_tp, flagged_tp + flagged_fp),
        "per_category_precision": {c: wilson(v["tp"], v["tp"] + v["fp"])
                                   for c, v in sorted(per_cat.items())},
        "missed_violations_reported": dict(missed),
    }
