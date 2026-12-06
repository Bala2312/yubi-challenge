"""Drift detection between a reference window and a current window of audits.

Signals:
* PSI (Population Stability Index) on the status mix and on the per-category
  violation-rate mix. Conventional reading: <0.1 stable, 0.1-0.2 moderate,
  >0.2 significant shift.
* Two-sample Kolmogorov-Smirnov test on each category's ML score
  distribution (input/model drift shows up here before it shows up in
  outcomes).
* Deltas in uncertainty and error rates (data-quality / dependency drift).

Drift is a *monitoring alarm*, not a verdict: an alert means "re-validate the
model / policy on fresh labelled data", which the review-feedback loop feeds.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
from scipy.stats import ks_2samp

from src.core.models import AuditRecord, SafetyStatus

EPS = 1e-4


def psi(expected: dict[str, float], actual: dict[str, float]) -> float:
    keys = sorted(set(expected) | set(actual))
    e = np.array([max(expected.get(k, 0.0), EPS) for k in keys])
    a = np.array([max(actual.get(k, 0.0), EPS) for k in keys])
    e, a = e / e.sum(), a / a.sum()
    return round(float(np.sum((a - e) * np.log(a / e))), 4)


def _dist(counter: Counter, total: int) -> dict[str, float]:
    return {k: v / total for k, v in counter.items()} if total else {}


def _level(v: float) -> str:
    return "significant" if v > 0.2 else "moderate" if v > 0.1 else "stable"


def drift_report(reference: Sequence[AuditRecord], current: Sequence[AuditRecord],
                 ks_alpha: float = 0.01, ks_min_effect: float = 0.1) -> dict:
    if not reference or not current:
        return {"ok": False, "reason": "both windows need records",
                "n_reference": len(reference), "n_current": len(current)}
    st_ref = _dist(Counter(r.status.value for r in reference), len(reference))
    st_cur = _dist(Counter(r.status.value for r in current), len(current))
    cat_ref = Counter(c for r in reference for c in r.categories) + Counter({"__none__": sum(
        1 for r in reference if not r.categories)})
    cat_cur = Counter(c for r in current for c in r.categories) + Counter({"__none__": sum(
        1 for r in current if not r.categories)})
    status_psi = psi(st_ref, st_cur)
    cat_psi = psi(_dist(cat_ref, sum(cat_ref.values())), _dist(cat_cur, sum(cat_cur.values())))

    ks = {}
    alerts = []
    cats = sorted({k for r in list(reference) + list(current) for k in r.ml_scores})
    for c in cats:
        a = [r.ml_scores[c] for r in reference if c in r.ml_scores]
        b = [r.ml_scores[c] for r in current if c in r.ml_scores]
        if len(a) < 20 or len(b) < 20:
            continue
        res = ks_2samp(a, b)
        drifted = bool(res.pvalue < ks_alpha and res.statistic > ks_min_effect)
        ks[c] = {"statistic": round(float(res.statistic), 4), "pvalue": float(f"{res.pvalue:.3g}"),
                 "drifted": drifted, "ref_mean": round(float(np.mean(a)), 4),
                 "cur_mean": round(float(np.mean(b)), 4)}
        if drifted:
            alerts.append(f"ml_score_drift:{c}")

    def rate(rs, pred) -> float:
        return sum(1 for r in rs if pred(r)) / len(rs)

    unc_delta = round(rate(current, lambda r: r.uncertain) - rate(reference, lambda r: r.uncertain), 4)
    err_delta = round(rate(current, lambda r: r.status == SafetyStatus.ERROR)
                      - rate(reference, lambda r: r.status == SafetyStatus.ERROR), 4)
    if status_psi > 0.2:
        alerts.append("status_mix_shift")
    if cat_psi > 0.2:
        alerts.append("category_mix_shift")
    if abs(unc_delta) > 0.1:
        alerts.append("uncertainty_rate_shift")
    if err_delta > 0.01:
        alerts.append("error_rate_increase")
    return {
        "ok": True,
        "n_reference": len(reference), "n_current": len(current),
        "status_psi": {"value": status_psi, "level": _level(status_psi)},
        "category_psi": {"value": cat_psi, "level": _level(cat_psi)},
        "ml_score_ks": ks,
        "uncertain_rate_delta": unc_delta,
        "error_rate_delta": err_delta,
        "alerts": alerts,
    }
