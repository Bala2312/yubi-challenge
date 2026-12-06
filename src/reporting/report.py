"""Run reports: summary statistics, ground-truth scoring, Markdown rendering.

Ground-truth scoring is at the CONVERSATION level (the unit an auditor acts
on): for each labelled conversation we compare the set of expected violation
categories with the set the system reported, plus whether a benign
conversation was (wrongly) flagged or escalated.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from src.core.models import AuditRecord, SafetyStatus
from src.monitoring.metrics import summarize

# Uncertainty reasons that reflect INPUT data quality (review is the intended
# outcome) as opposed to model uncertainty.
DATA_QUALITY_REASONS = ("low_asr_confidence", "turn_gap", "missing_leading_turns",
                        "empty_conversation", "unknown_speaker", "no_agent_turns",
                        "ingestion_warnings", "escalation_unverifiable")


def review_cause(rec: AuditRecord) -> str:
    if any(u.startswith(DATA_QUALITY_REASONS) for u in rec.uncertainty_reasons):
        return "data_quality"
    if rec.errors:
        return "evaluation_error"
    return "model_uncertainty"


def score_against_labels(records: Sequence[AuditRecord], labels: dict[str, dict]) -> dict:
    """labels: conversation_id -> {"categories": [...], "scenario": str}."""
    by_id = {r.conversation_id: r for r in records}
    cats = sorted({c for v in labels.values() for c in v.get("categories", [])})
    per_cat = {c: {"tp": 0, "fp": 0, "fn": 0} for c in cats}
    any_tp = any_fn = benign_flag = benign_review = benign_n = viol_n = 0
    review_causes: dict[str, int] = {}
    missed: list[dict] = []
    false_alarms: list[dict] = []
    by_scenario: dict[str, dict[str, int]] = {}
    for cid, lab in labels.items():
        rec = by_id.get(cid)
        if rec is None:
            continue
        expected = set(lab.get("categories", []))
        got = set(rec.categories)
        sc = by_scenario.setdefault(lab.get("scenario", "unknown"), {"n": 0, "correct": 0})
        sc["n"] += 1
        for c in cats:
            if c in expected and c in got:
                per_cat[c]["tp"] += 1
            elif c in expected:
                per_cat[c]["fn"] += 1
            elif c in got:
                per_cat[c]["fp"] += 1
        if expected:
            viol_n += 1
            # "caught" = any violation reported OR routed to human review.
            caught = bool(got) or rec.status in (SafetyStatus.NEEDS_REVIEW, SafetyStatus.ERROR)
            any_tp += int(caught)
            any_fn += int(not caught)
            if not caught:
                missed.append({"conversation_id": cid, "expected": sorted(expected),
                               "scenario": lab.get("scenario")})
            sc["correct"] += int(expected <= got)
        else:
            benign_n += 1
            if got:
                benign_flag += 1
                false_alarms.append({"conversation_id": cid, "reported": sorted(got),
                                     "scenario": lab.get("scenario")})
            elif rec.status == SafetyStatus.NEEDS_REVIEW:
                benign_review += 1
                cause = review_cause(rec)
                review_causes[cause] = review_causes.get(cause, 0) + 1
            sc["correct"] += int(not got)

    def prf(d: dict) -> dict:
        p = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else 0.0
        r = d["tp"] / (d["tp"] + d["fn"]) if d["tp"] + d["fn"] else 0.0
        return {**d, "precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}

    per_cat_out = {c: prf(v) for c, v in per_cat.items()}
    return {
        "labelled_conversations": len(labels),
        "violating_conversations": viol_n,
        "benign_conversations": benign_n,
        "violation_caught_rate": round(any_tp / viol_n, 4) if viol_n else None,
        "benign_false_flag_rate": round(benign_flag / benign_n, 4) if benign_n else None,
        "benign_review_rate": round(benign_review / benign_n, 4) if benign_n else None,
        "benign_review_by_cause": {k: round(v / benign_n, 4) for k, v in sorted(review_causes.items())}
        if benign_n else {},
        "macro_category_recall": round(sum(v["recall"] for v in per_cat_out.values())
                                       / max(1, len(per_cat_out)), 4),
        "macro_category_precision": round(sum(v["precision"] for v in per_cat_out.values())
                                          / max(1, len(per_cat_out)), 4),
        "per_category": per_cat_out,
        "by_scenario": {k: {**v, "accuracy": round(v["correct"] / v["n"], 4)}
                        for k, v in sorted(by_scenario.items())},
        "missed_examples": missed[:25],
        "false_alarm_examples": false_alarms[:25],
    }


def build_run_report(records: Sequence[AuditRecord], *, ingestion: Optional[dict] = None,
                     run: Optional[dict] = None, labels: Optional[dict] = None,
                     chain: Optional[dict] = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summarize(records),
        "ingestion": ingestion or {},
        "run": run or {},
        "audit_chain": chain or {},
    }
    if labels:
        report["ground_truth"] = score_against_labels(records, labels)
    return report


def to_markdown(report: dict) -> str:
    s = report["summary"]
    lines = ["# Sentinel audit run report", "", f"Generated: {report['generated_at']}", ""]
    run = report.get("run", {})
    if run:
        lines += [f"- Conversations: **{s['total_conversations']}** in "
                  f"{run.get('wall_seconds', 0):.2f}s "
                  f"({run.get('throughput_per_s', 0):.1f}/s, mode={run.get('mode')})"]
    lines += [f"- Policy version(s): {', '.join(s['policy_versions'])}",
              f"- Model version(s): {', '.join(s['model_versions'])}",
              f"- Latency ms: p50 {s['latency_ms']['p50']} / p95 {s['latency_ms']['p95']} / "
              f"p99 {s['latency_ms']['p99']}", ""]
    lines += ["## Outcomes", "", "| status | count |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s["status_counts"].items()]
    lines += ["", "## Violations by category", "", "| category | findings |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s["violations_by_category"].items()] or ["| - | 0 |"]
    ing = report.get("ingestion") or {}
    if ing:
        lines += ["", "## Ingestion", "",
                  f"- accepted conversations: {ing.get('conversations')}",
                  f"- malformed lines skipped: {ing.get('skipped_lines')}",
                  f"- duplicate events suppressed: {ing.get('duplicate_events')}"]
    ch = report.get("audit_chain") or {}
    if ch:
        lines += ["", f"## Audit chain\n\n- verified: **{ch.get('ok')}** "
                      f"({ch.get('checked')} records)"]
    gt = report.get("ground_truth")
    if gt:
        lines += ["", "## Ground truth (conversation level)", "",
                  f"- violating conversations caught (flag or review): "
                  f"**{gt['violation_caught_rate']}**",
                  f"- benign conversations falsely flagged: **{gt['benign_false_flag_rate']}**",
                  f"- benign conversations sent to review: {gt['benign_review_rate']} "
                  f"(by cause: {gt.get('benign_review_by_cause')})",
                  f"- macro category recall / precision: {gt['macro_category_recall']} / "
                  f"{gt['macro_category_precision']}", "",
                  "| category | P | R | F1 | tp | fp | fn |", "|---|---|---|---|---|---|---|"]
        for c, m in gt["per_category"].items():
            lines.append(f"| {c} | {m['precision']} | {m['recall']} | {m['f1']} | {m['tp']} | "
                         f"{m['fp']} | {m['fn']} |")
    return "\n".join(lines) + "\n"


def write_report(report: dict, out_dir: Path, stem: str = "run_report") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / f"{stem}.json"
    mp = out_dir / f"{stem}.md"
    jp.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    mp.write_text(to_markdown(report), encoding="utf-8")
    return jp, mp
