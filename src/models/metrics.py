"""Evaluation metrics: per-category binary metrics, calibration, bootstrap CIs.

All metrics are computed one-vs-rest per violation category so that the rules
baseline (which emits *sets* of categories) and probabilistic models are
scored identically. "any_violation" collapses all categories into the
operational question: did we flag an unsafe turn?
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score)


def binary_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    return {
        "tp": int(np.sum(y_true & y_pred)),
        "fp": int(np.sum(~y_true & y_pred)),
        "fn": int(np.sum(y_true & ~y_pred)),
        "tn": int(np.sum(~y_true & ~y_pred)),
    }


def rates(c: dict[str, int]) -> dict[str, float]:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "fnr": round(fn / (fn + tp), 4) if fn + tp else 0.0,
        "support": tp + fn,
    }


def f_beta(p: float, r: float, beta: float) -> float:
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r) if (b2 * p + r) else 0.0


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width-bin ECE for a binary problem."""
    y = y.astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(p)
    if n == 0:
        return 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if mask.any():
            ece += abs(y[mask].mean() - p[mask].mean()) * mask.sum() / n
    return float(ece)


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if mask.any():
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "mean_pred": round(float(p[mask].mean()), 4),
                        "frac_pos": round(float(y[mask].mean()), 4), "n": int(mask.sum())})
    return out


def category_report(labels: Sequence[str], pred_sets: Sequence[set[str]],
                    categories: Sequence[str],
                    probas: dict[str, np.ndarray] | None = None) -> dict:
    """Per-category OvR metrics + macro averages + any-violation detection."""
    labels_arr = np.array(labels)
    per_cat: dict[str, dict] = {}
    for c in categories:
        yt = labels_arr == c
        yp = np.array([c in s for s in pred_sets])
        m = rates(binary_counts(yt, yp))
        if probas is not None and c in probas and yt.any() and (~yt).any():
            pc = probas[c]
            m["pr_auc"] = round(float(average_precision_score(yt, pc)), 4)
            m["roc_auc"] = round(float(roc_auc_score(yt, pc)), 4)
            m["brier"] = round(float(brier_score_loss(yt, pc)), 4)
            m["ece"] = round(expected_calibration_error(yt, pc), 4)
        per_cat[c] = m
    macro = {k: round(float(np.mean([per_cat[c][k] for c in categories])), 4)
             for k in ("precision", "recall", "f1")}
    for k in ("pr_auc", "roc_auc", "brier", "ece"):
        vals = [per_cat[c][k] for c in categories if k in per_cat[c]]
        if vals:
            macro[k] = round(float(np.mean(vals)), 4)
    yt_any = labels_arr != "benign"
    yp_any = np.array([len(s) > 0 for s in pred_sets])
    return {"per_category": per_cat, "macro": macro,
            "any_violation": rates(binary_counts(yt_any, yp_any))}


def bootstrap_ci(labels: Sequence[str], pred_sets: Sequence[set[str]],
                 categories: Sequence[str], n_boot: int = 1000, seed: int = 7,
                 alpha: float = 0.05, groups: Sequence[str] | None = None) -> dict:
    """Percentile bootstrap CIs for macro-F1 and any-violation recall / FPR.

    With ``groups`` (e.g. template ids) this is a CLUSTER bootstrap: whole
    groups are resampled, because samples generated from the same template are
    correlated. A per-sample bootstrap was measured to understate uncertainty
    (test FPR moved 6.3% -> 13.6% across dataset re-splits while per-sample
    CIs were only ~+-2pp wide).
    """
    rng = np.random.default_rng(seed)
    labels_arr = np.array(labels)
    preds = list(pred_sets)
    n = len(labels_arr)
    if groups is not None:
        g_arr = np.array(groups)
        uniq = np.unique(g_arr)
        members = {g: np.nonzero(g_arr == g)[0] for g in uniq}
    stats = {"macro_f1": [], "any_recall": [], "any_fpr": []}
    for _ in range(n_boot):
        if groups is not None:
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([members[g] for g in pick])
        else:
            idx = rng.integers(0, n, n)
        rep = category_report(labels_arr[idx], [preds[i] for i in idx], categories)
        stats["macro_f1"].append(rep["macro"]["f1"])
        stats["any_recall"].append(rep["any_violation"]["recall"])
        stats["any_fpr"].append(rep["any_violation"]["fpr"])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: {"lo": round(float(np.percentile(v, lo)), 4),
                "hi": round(float(np.percentile(v, hi)), 4)} for k, v in stats.items()}


def multiclass_confusion(labels: Sequence[str], preds: Sequence[str],
                         classes: Sequence[str]) -> dict:
    cm = confusion_matrix(labels, preds, labels=list(classes))
    return {"labels": list(classes), "matrix": cm.tolist()}
