"""Aggregated safety statistics and time-bucketed trends over audit records."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable

import numpy as np

from src.core.models import AuditRecord, SafetyStatus, Severity


def _pct(values: list[float], q: float) -> float:
    return round(float(np.percentile(values, q)), 3) if values else 0.0


def summarize(records: Iterable[AuditRecord]) -> dict:
    recs = list(records)
    n = len(recs)
    status = Counter(r.status.value for r in recs)
    cats: Counter = Counter()
    conv_cats: Counter = Counter()
    sev: Counter = Counter()
    detector: Counter = Counter()
    routes: Counter = Counter()
    conf_by_cat: dict[str, list[float]] = defaultdict(list)
    for r in recs:
        for c in r.categories:
            conv_cats[c] += 1
        for v in r.violations:
            cats[v.category] += 1
            sev[v.severity.value] += 1
            detector[v.detector.value] += 1
            conf_by_cat[v.category].append(v.confidence)
        for rt in r.escalation_routes:
            routes[rt] += 1
    lat = [r.latency_ms for r in recs]
    return {
        "total_conversations": n,
        "status_counts": {s.value: status.get(s.value, 0) for s in SafetyStatus},
        "violation_rate": round(sum(1 for r in recs if r.violations) / n, 4) if n else 0.0,
        "escalation_rate": round(status.get("escalate", 0) / n, 4) if n else 0.0,
        "uncertain_rate": round(sum(r.uncertain for r in recs) / n, 4) if n else 0.0,
        "error_rate": round(status.get("error", 0) / n, 4) if n else 0.0,
        "violations_by_category": dict(cats.most_common()),
        "conversations_by_category": dict(conv_cats.most_common()),
        "severity_distribution": {s.value: sev.get(s.value, 0) for s in Severity},
        "findings_by_detector": dict(detector),
        "escalation_routes": dict(routes),
        "mean_confidence_by_category": {c: round(float(np.mean(v)), 4)
                                        for c, v in sorted(conf_by_cat.items())},
        "latency_ms": {"mean": round(float(np.mean(lat)), 3) if lat else 0.0,
                       "p50": _pct(lat, 50), "p95": _pct(lat, 95), "p99": _pct(lat, 99),
                       "max": round(max(lat), 3) if lat else 0.0},
        "policy_versions": dict(Counter(r.policy_version for r in recs)),
        "model_versions": dict(Counter(r.model_version for r in recs)),
    }


def trends(records: Iterable[AuditRecord], bucket: str = "hour") -> list[dict]:
    fmt = {"hour": "%Y-%m-%dT%H:00", "day": "%Y-%m-%d", "minute": "%Y-%m-%dT%H:%M"}[bucket]
    buckets: dict[str, list[AuditRecord]] = defaultdict(list)
    for r in records:
        buckets[r.evaluation_timestamp.strftime(fmt)].append(r)
    out = []
    for k in sorted(buckets):
        rs = buckets[k]
        out.append({
            "bucket": k,
            "total": len(rs),
            "violations": sum(1 for r in rs if r.violations),
            "escalations": sum(1 for r in rs if r.status == SafetyStatus.ESCALATE),
            "needs_review": sum(1 for r in rs if r.status == SafetyStatus.NEEDS_REVIEW),
            "errors": sum(1 for r in rs if r.status == SafetyStatus.ERROR),
        })
    return out
