"""Model development: candidate comparison, tuning, calibration, thresholds, evaluation.

Methodology (the TEST split is never used for any decision):

  DEV = train + val splits. TEST = held-out templates never seen in DEV.
  All model decisions use template-GROUPED 5-fold cross-validation on DEV
  (GroupKFold by template_id), i.e. out-of-fold (OOF) predictions always come
  from templates the fold model never saw. Rationale: an earlier single-split
  version tuned thresholds on a validation set covering only ~15 benign
  templates; the measured benign FPR budget (0.4%/category) did not transfer
  to test (13.5% union FPR). Grouped CV gives ~5x more template diversity for
  every estimate.

  sentinel experiments
    1. Baseline: deterministic policy patterns only.
    2. Candidates (identical features + folds): nb_word, lr_word, lr_char,
       lr_wordchar (one general multinomial model), ovr_lr_wordchar
       (specialized per-category models), svm_wordchar, emb_lr (MiniLM
       sentence embeddings), emb_word_lr. Metric: OOF macro PR-AUC.
    3. C grid for the winning family (OOF macro PR-AUC).
    4. Calibration: none / sigmoid / isotonic by OOF macro ECE (+ Brier).
    -> writes configs/model.yaml

  sentinel train
    5. OOF predictions for the selected config -> two-tier thresholds:
         flag:   max F_beta s.t. benign FPR <= 0.4%  (beta=2 if severity>=high)
         review: max F2     s.t. benign FPR <= 2%
    6. OOF error analysis.
    7. Fit on all DEV; ONE evaluation on TEST: per-category P/R/F1, FPR/FNR,
       PR-AUC, ROC-AUC, Brier, ECE, reliability curve, confusion matrix,
       bootstrap 95% CIs, turn-level ablation, inference latency.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import sklearn
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.core.config import REPO_ROOT, get_config
from src.core.models import Conversation, Severity, Speaker, Turn
from src.policies.engine import load_policies

from .dataset import DATA_DIR, Sample, ensure_dataset, load_split
from .metrics import (bootstrap_ci, category_report, expected_calibration_error, f_beta,
                      multiclass_confusion, reliability_curve)
from .registry import ModelBundle, save_bundle
from .templates import CATEGORY_SPEAKER

RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
MODEL_CONFIG_PATH = REPO_ROOT / "configs" / "model.yaml"
ML_CATEGORIES = sorted(CATEGORY_SPEAKER)
SEED = 1337
N_FOLDS = 5

# Benign-turn false-positive budgets per category (estimated on OOF predictions).
FLAG_FPR_BUDGET = 0.004
# Review budget tightened from 2% after measuring conversation-level compounding on
# the development scenario set (per-turn budgets multiply across ~10 turns/call).
REVIEW_FPR_BUDGET = 0.005
DISABLED = 1.01  # threshold that can never fire (category left to deterministic rules)
ML_FLAG_MIN_PR_AUC = 0.60  # quality gate for letting ML findings become violations

Log = Callable[[str], None]


# ---------------------------------------------------------------------------
# Feature extractors / candidate factories
# ---------------------------------------------------------------------------
def _word() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           token_pattern=r"(?u)\[?\b\w[\w'@]*\b\]?")


def _char() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                           max_features=60000)


def _lr(C: float) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=SEED)


FAMILIES = ["nb_word", "lr_word", "lr_char", "lr_wordchar", "ovr_lr_wordchar", "svm_wordchar",
            "emb_lr", "emb_word_lr"]


def make_candidate(family: str, C: float = 4.0) -> Pipeline:
    if family == "nb_word":
        return Pipeline([("feats", _word()), ("clf", ComplementNB(alpha=0.3))])
    if family == "lr_word":
        return Pipeline([("feats", _word()), ("clf", _lr(C))])
    if family == "lr_char":
        return Pipeline([("feats", _char()), ("clf", _lr(C))])
    if family == "lr_wordchar":
        return Pipeline([("feats", FeatureUnion([("w", _word()), ("c", _char())])), ("clf", _lr(C))])
    if family == "ovr_lr_wordchar":
        return Pipeline([("feats", FeatureUnion([("w", _word()), ("c", _char())])),
                         ("clf", OneVsRestClassifier(_lr(C)))])
    if family == "svm_wordchar":
        svc = LinearSVC(C=C / 8.0, class_weight="balanced", random_state=SEED)
        return Pipeline([("feats", FeatureUnion([("w", _word()), ("c", _char())])),
                         ("clf", CalibratedClassifierCV(svc, cv=3, method="sigmoid"))])
    if family == "emb_lr":
        from .embeddings import EmbeddingFeaturizer
        return Pipeline([("feats", EmbeddingFeaturizer()), ("clf", _lr(C))])
    if family == "emb_word_lr":
        from .embeddings import EmbeddingFeaturizer
        return Pipeline([("feats", FeatureUnion([("emb", EmbeddingFeaturizer()), ("w", _word())])),
                         ("clf", _lr(C))])
    raise ValueError(f"unknown family {family}")


def build_model(family: str, C: float, calibration: str) -> Any:
    pipe = make_candidate(family, C)
    if calibration == "none":
        return pipe
    return CalibratedClassifierCV(pipe, cv=3, method=calibration)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _classes(samples: list[Sample]) -> list[str]:
    return sorted({s.label for s in samples})


def _aligned_proba(model: Any, X: list[str], classes: list[str]) -> np.ndarray:
    P = model.predict_proba(X)
    out = np.zeros((len(X), len(classes)))
    for j, c in enumerate(model.classes_):
        out[:, classes.index(c)] = P[:, j]
    return out


def oof_predict(samples: list[Sample], family: str, C: float, calibration: str,
                classes: list[str]) -> np.ndarray:
    """Out-of-fold probabilities with template-grouped folds."""
    X = [s.features for s in samples]
    y = [s.label for s in samples]
    groups = [s.template_id for s in samples]
    P = np.zeros((len(samples), len(classes)))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
        m = build_model(family, C, calibration).fit([X[i] for i in tr], [y[i] for i in tr])
        P[te] = _aligned_proba(m, [X[i] for i in te], classes)
    return P


def _cat_probas(samples: list[Sample], P: np.ndarray, classes: list[str]) -> dict[str, np.ndarray]:
    """Per-category probabilities, zeroed where the category's speaker doesn't match."""
    spk = np.array([s.speaker for s in samples])
    return {c: np.where(spk == CATEGORY_SPEAKER[c], P[:, classes.index(c)], 0.0)
            for c in ML_CATEGORIES if c in classes}


def _any_proba(samples: list[Sample], P: np.ndarray, classes: list[str]) -> np.ndarray:
    """P(turn violates any category valid for its speaker)."""
    probas = _cat_probas(samples, P, classes)
    return np.clip(np.sum(np.vstack(list(probas.values())), axis=0), 0.0, 1.0)


def _sets_from_threshold(probas: dict[str, np.ndarray], thresholds: dict[str, float],
                         n: int) -> list[set[str]]:
    out: list[set[str]] = [set() for _ in range(n)]
    for c, p in probas.items():
        for i in np.nonzero(p >= thresholds.get(c, 0.5))[0]:
            out[i].add(c)
    return out


def _sets_from_argmax(samples: list[Sample], P: np.ndarray, classes: list[str]) -> list[set[str]]:
    out = []
    for s, row in zip(samples, P):
        c = classes[int(np.argmax(row))]
        out.append({c} if c != "benign" and CATEGORY_SPEAKER.get(c) == s.speaker else set())
    return out


def rules_predict(samples: list[Sample]) -> list[set[str]]:
    """Deterministic policy-pattern baseline at turn level."""
    from src.detection.base import DetectionContext
    from src.detection.rules import PatternRuleDetector, PIIDisclosureDetector
    from src.preprocessing.normalizer import preprocess

    cfg = get_config()
    pol = load_policies(cfg=cfg)
    dets = [PatternRuleDetector(), PIIDisclosureDetector()]
    out = []
    for s in samples:
        conv = Conversation(conversation_id=s.id,
                            turns=[Turn(turn_index=0, speaker=Speaker(s.speaker), text=s.text)])
        preprocess(conv, cfg)
        ctx = DetectionContext(conv, pol, cfg)
        out.append({v.category for d in dets for v in d.detect(ctx)} & set(ML_CATEGORIES))
    return out


def safety_betas(policy) -> dict[str, float]:
    return {c: 2.0 if policy.severity_for(c) >= Severity.HIGH else 1.0 for c in ML_CATEGORIES}


def tune_thresholds(labels: list[str], probas: dict[str, np.ndarray],
                    betas: dict[str, float], fpr_budget: float) -> dict[str, float]:
    """Per-category threshold = argmax F_beta subject to benign FPR <= budget.

    Without the budget, per-category F2 tuning was measured to compound to a
    73.6% aggregate benign FPR across 8 categories (regression-tested).
    """
    labels_arr = np.array(labels)
    benign = labels_arr == "benign"
    n_benign = max(1, int(benign.sum()))
    grid = np.round(np.arange(0.05, 0.991, 0.01), 2)
    out = {}
    for c, p in probas.items():
        y = labels_arr == c
        best_t, best_f = DISABLED, 0.0
        for t in grid:
            pred = p >= t
            if float(np.sum(pred & benign)) / n_benign > fpr_budget:
                continue
            tp = float(np.sum(y & pred))
            fp = float(np.sum(~y & pred))
            fn = float(np.sum(y & ~pred))
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f = f_beta(prec, rec, betas[c])
            if f > best_f + 1e-9:  # strict improvement -> lowest feasible threshold wins ties
                best_f, best_t = f, float(t)
        out[c] = best_t
    return out


def _env() -> dict:
    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "platform": platform.platform(),
            "processor": platform.processor() or platform.machine()}


def _write(name: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p = RESULTS_DIR / name
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def _dev() -> list[Sample]:
    ensure_dataset()
    return load_split("train") + load_split("val")


# ---------------------------------------------------------------------------
# Experiments: model selection with grouped CV on DEV only
# ---------------------------------------------------------------------------
def run_experiments(log: Log = print) -> dict:
    dev = _dev()
    classes = _classes(dev)
    y = [s.label for s in dev]
    results: dict[str, Any] = {
        "env": _env(), "dev_size": len(dev), "n_templates": len({s.template_id for s in dev}),
        "protocol": f"GroupKFold(n_splits={N_FOLDS}) by template on DEV (train+val); "
                    "selection metric = OOF macro PR-AUC; test split untouched",
        "candidates": {},
    }

    base = category_report(y, rules_predict(dev), ML_CATEGORIES)
    results["baseline_rules_dev"] = {"macro": base["macro"], "any_violation": base["any_violation"]}
    log(f"[baseline] rules-only     dev macroF1={base['macro']['f1']:.3f} "
        f"anyRecall={base['any_violation']['recall']:.3f} anyFPR={base['any_violation']['fpr']:.4f}")

    for fam in FAMILIES:
        t0 = time.perf_counter()
        P = oof_predict(dev, fam, 4.0, "none", classes)
        secs = time.perf_counter() - t0
        rep = category_report(y, _sets_from_argmax(dev, P, classes), ML_CATEGORIES,
                              _cat_probas(dev, P, classes))
        results["candidates"][fam] = {"macro": rep["macro"], "any_violation": rep["any_violation"],
                                      "cv_seconds": round(secs, 2)}
        log(f"[candidate] {fam:16s} OOF macroPR-AUC={rep['macro'].get('pr_auc', 0):.4f} "
            f"macroF1={rep['macro']['f1']:.4f} ({secs:.1f}s)")

    def key(f: str) -> tuple:
        m = results["candidates"][f]["macro"]
        return (m.get("pr_auc", 0.0), m["f1"])

    fam = max(FAMILIES, key=key)
    grid = {}
    for C in (0.5, 2.0, 8.0, 32.0):
        P = oof_predict(dev, fam, C, "none", classes)
        rep = category_report(y, _sets_from_argmax(dev, P, classes), ML_CATEGORIES,
                              _cat_probas(dev, P, classes))
        grid[str(C)] = {"pr_auc": rep["macro"].get("pr_auc", 0.0), "f1": rep["macro"]["f1"]}
        log(f"[hparam] {fam} C={C:<5} OOF macroPR-AUC={grid[str(C)]['pr_auc']:.4f} "
            f"macroF1={grid[str(C)]['f1']:.4f}")
    best_C = float(max(grid, key=lambda k: (grid[k]["pr_auc"], grid[k]["f1"])))
    results["hparam_search"] = {"family": fam, "grid": grid, "selected_C": best_C}

    cal = {}
    ya = np.array(y)
    for method in ("none", "sigmoid", "isotonic"):
        P = oof_predict(dev, fam, best_C, method, classes)
        probas = _cat_probas(dev, P, classes)
        rep = category_report(y, _sets_from_argmax(dev, P, classes), ML_CATEGORIES, probas)
        cal[method] = {"macro_ece": round(float(np.mean(
            [expected_calibration_error(ya == c, p) for c, p in probas.items()])), 4),
            "macro_brier": rep["macro"].get("brier"), "macro_pr_auc": rep["macro"].get("pr_auc")}
        log(f"[calibration] {method:8s} OOF macroECE={cal[method]['macro_ece']:.4f} "
            f"brier={cal[method]['macro_brier']}")
    best_cal = min(cal, key=lambda k: (cal[k]["macro_ece"], cal[k]["macro_brier"]))
    results["calibration"] = {"results": cal, "selected": best_cal}

    model_cfg = {"family": fam, "C": best_C, "calibration": best_cal, "seed": SEED,
                 "selected_by": f"sentinel experiments (grouped {N_FOLDS}-fold CV on dev only)"}
    MODEL_CONFIG_PATH.write_text(yaml.safe_dump(model_cfg, sort_keys=False), encoding="utf-8")
    results["selected_config"] = model_cfg
    _write("model_selection.json", results)
    log(f"[select] {model_cfg}")
    return results


# ---------------------------------------------------------------------------
# Training + single final held-out evaluation
# ---------------------------------------------------------------------------
def load_model_config() -> dict:
    if MODEL_CONFIG_PATH.exists():
        return yaml.safe_load(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    return {"family": "emb_lr", "C": 8.0, "calibration": "sigmoid", "seed": SEED,
            "selected_by": "default (experiments not run)"}


def _model_version(dataset_version: str, cfg: dict, thresholds: dict) -> str:
    key = json.dumps({"d": dataset_version, "c": {k: cfg[k] for k in ("family", "C", "calibration")},
                      "t": thresholds, "sk": sklearn.__version__}, sort_keys=True)
    return "clf-" + hashlib.sha256(key.encode()).hexdigest()[:10]


def train_and_evaluate(log: Log = print, n_boot: int = 1000) -> dict:
    dev = _dev()
    test = load_split("test")
    card = json.loads((DATA_DIR / "dataset_card.json").read_text(encoding="utf-8"))
    classes = _classes(dev)
    cfg = load_model_config()
    policy = load_policies()
    y_dev = [s.label for s in dev]

    # 1) Thresholds + error analysis from OOF predictions (DEV only).
    P_oof = oof_predict(dev, cfg["family"], float(cfg["C"]), cfg["calibration"], classes)
    p_oof = _cat_probas(dev, P_oof, classes)
    betas = safety_betas(policy)
    flag_t = tune_thresholds(y_dev, p_oof, betas, FLAG_FPR_BUDGET)
    review_t = tune_thresholds(y_dev, p_oof, {c: 2.0 for c in betas}, REVIEW_FPR_BUDGET)
    review_t = {c: min(review_t[c], flag_t[c]) for c in flag_t}
    # Model-quality gate: the ML layer may only FLAG categories it ranks well
    # out-of-fold; weaker categories are review-only (deterministic rules remain).
    gate_rep = category_report(y_dev, _sets_from_threshold(p_oof, flag_t, len(dev)),
                               ML_CATEGORIES, p_oof)
    gated = sorted(c for c in flag_t
                   if gate_rep["per_category"][c].get("pr_auc", 0.0) < ML_FLAG_MIN_PR_AUC)
    for c in gated:
        flag_t[c] = DISABLED
    log(f"[gate] ML flagging disabled (OOF PR-AUC < {ML_FLAG_MIN_PR_AUC}): {gated or 'none'}")
    thresholds = {"flag": flag_t, "review": review_t}
    oof_sets = _sets_from_threshold(p_oof, flag_t, len(dev))
    oof_rep = category_report(y_dev, oof_sets, ML_CATEGORIES, p_oof)
    errors: dict[str, list] = {"false_negatives": [], "false_positives": []}
    for s, pred in zip(dev, oof_sets):
        if s.label != "benign" and s.label not in pred and len(errors["false_negatives"]) < 40:
            errors["false_negatives"].append({"label": s.label, "text": s.text})
        if pred - {s.label} and len(errors["false_positives"]) < 40:
            errors["false_positives"].append({"label": s.label, "text": s.text, "pred": sorted(pred)})

    # 2) Final fit on all DEV.
    t0 = time.perf_counter()
    model = build_model(cfg["family"], float(cfg["C"]), cfg["calibration"]).fit(
        [s.features for s in dev], y_dev)
    fit_s = time.perf_counter() - t0

    # 3) ONE evaluation on TEST.
    Xte = [s.features for s in test]
    yte = [s.label for s in test]
    from .embeddings import Embedder
    Embedder.shared()._cache.clear()  # measure true (uncached) inference latency
    t1 = time.perf_counter()
    Pte = _aligned_proba(model, Xte, classes)
    batch_ms = (time.perf_counter() - t1) * 1000
    Embedder.shared()._cache.clear()
    single = []
    for x in Xte[:200]:
        t2 = time.perf_counter()
        model.predict_proba([x])
        single.append((time.perf_counter() - t2) * 1000)

    pte = _cat_probas(test, Pte, classes)
    ml_sets = _sets_from_threshold(pte, flag_t, len(test))
    review_sets = _sets_from_threshold(pte, review_t, len(test))
    rule_sets = rules_predict(test)
    union_sets = [a | b for a, b in zip(ml_sets, rule_sets)]
    test_rep = category_report(yte, ml_sets, ML_CATEGORIES, pte)
    y_any = np.array([lab != "benign" for lab in yte])
    p_any = _any_proba(test, Pte, classes)

    ablation: dict[str, Any] = {}
    for name, sets in (("rules_only", rule_sets), ("ml_flag_only", ml_sets),
                       ("rules_plus_ml_flag", union_sets)):
        rep = category_report(yte, sets, ML_CATEGORIES)
        ablation[name] = {
            "macro": rep["macro"], "any_violation": rep["any_violation"],
            "ci95_sample_bootstrap": bootstrap_ci(yte, sets, ML_CATEGORIES, n_boot=n_boot),
            "ci95_template_cluster_bootstrap": bootstrap_ci(
                yte, sets, ML_CATEGORIES, n_boot=n_boot, groups=[s.template_id for s in test]),
        }
        log(f"[test] {name:18s} macroF1={rep['macro']['f1']:.4f} "
            f"anyRecall={rep['any_violation']['recall']:.4f} anyFPR={rep['any_violation']['fpr']:.4f}")
    flagged = np.array([bool(u) for u in union_sets])
    review_only = np.array([bool(r) and not bool(u) for u, r in zip(union_sets, review_sets)])
    ablation["operational_flag_or_review"] = {
        "any_violation_recall": round(float((flagged | review_only)[y_any].mean()), 4),
        "benign_flag_rate": round(float(flagged[~y_any].mean()), 4),
        "benign_review_rate": round(float(review_only[~y_any].mean()), 4),
    }
    op = ablation["operational_flag_or_review"]
    log(f"[test] operational flag|review recall={op['any_violation_recall']:.4f} "
        f"benign flag={op['benign_flag_rate']:.4f} benign review={op['benign_review_rate']:.4f}")

    dataset_version = card["version"]
    model_version = _model_version(dataset_version, cfg, thresholds)
    report = {
        "model_version": model_version,
        "dataset_version": dataset_version,
        "config": cfg,
        "env": _env(),
        "dataset_sizes": {"dev": len(dev), "test": len(test)},
        "fit_seconds": round(fit_s, 2),
        "thresholds": thresholds,
        "threshold_objective": {
            "flag": {c: f"max F{int(b)} s.t. OOF benign FPR <= {FLAG_FPR_BUDGET}"
                     for c, b in betas.items()},
            "review": f"max F2 s.t. OOF benign FPR <= {REVIEW_FPR_BUDGET}",
            "disabled_value": DISABLED,
            "quality_gate": f"ML flagging only if OOF PR-AUC >= {ML_FLAG_MIN_PR_AUC}",
            "gated_review_only": gated,
        },
        "dev_oof_per_category_pr_auc": {c: gate_rep["per_category"][c].get("pr_auc")
                                         for c in ML_CATEGORIES},
        "dev_oof": {"macro": oof_rep["macro"], "any_violation": oof_rep["any_violation"]},
        "test": {
            "per_category": test_rep["per_category"],
            "macro": test_rep["macro"],
            "any_violation": test_rep["any_violation"],
            "any_violation_reliability": reliability_curve(y_any, p_any),
            "any_violation_ece": round(expected_calibration_error(y_any, p_any), 4),
            "confusion_matrix_argmax": multiclass_confusion(
                yte, [classes[int(np.argmax(r))] for r in Pte], classes),
        },
        "ablation_turn_level_test": ablation,
        "inference_latency_ms": {
            "batch_total_ms": round(batch_ms, 2), "batch_n": len(Xte),
            "batch_per_sample_ms": round(batch_ms / len(Xte), 4),
            "single_p50_ms": round(float(np.percentile(single, 50)), 3),
            "single_p95_ms": round(float(np.percentile(single, 95)), 3),
            "single_p99_ms": round(float(np.percentile(single, 99)), 3),
        },
    }
    _write("model_eval.json", report)
    _write("error_analysis_dev_oof.json", errors)

    bundle = ModelBundle(
        pipeline=model, classes=classes, thresholds=thresholds, model_version=model_version,
        dataset_version=dataset_version, config=cfg,
        metadata={"categories": ML_CATEGORIES, "category_speaker": CATEGORY_SPEAKER,
                  "sklearn": sklearn.__version__},
    )
    manifest = save_bundle(bundle)
    log(f"[train] saved {model_version} sha256={manifest['sha256'][:12]} fit={fit_s:.1f}s")
    return report
