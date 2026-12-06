"""Model evaluation & reproducibility tests."""
import json
import shutil

import pytest

from src.core.config import REPO_ROOT
from src.models.dataset import SPLITS, build_dataset, load_split
from src.models.registry import MODEL_PATH, ModelUnavailable, load_bundle

EVAL = REPO_ROOT / "benchmarks" / "results" / "model_eval.json"


def test_dataset_generation_is_deterministic():
    a = build_dataset(seed=99, per_template=3, benign_per_template=3)[1]["version"]
    b = build_dataset(seed=99, per_template=3, benign_per_template=3)[1]["version"]
    assert a == b


def test_committed_splits_are_leak_free():
    splits = {sp: load_split(sp) for sp in SPLITS}
    tr = {s.features for s in splits["train"]}
    for sp in ("val", "test"):
        assert not tr & {s.features for s in splits[sp]}
    assert not {s.template_id for s in splits["train"]} & {s.template_id for s in splits["test"]}


@pytest.fixture(scope="module")
def bundle():
    if not MODEL_PATH.exists():
        pytest.skip("model not trained")
    return load_bundle()


def test_bundle_structure(bundle):
    assert set(bundle.thresholds) == {"flag", "review"}
    for c, t in bundle.thresholds["flag"].items():
        assert bundle.thresholds["review"][c] <= t
    assert bundle.model_version.startswith("clf-")


def test_tampered_artifact_is_rejected(bundle, tmp_path):
    copy = tmp_path / "sentinel_clf.joblib"
    shutil.copy(MODEL_PATH, copy)
    shutil.copy(MODEL_PATH.parent / "manifest.json", tmp_path / "manifest.json")
    with copy.open("ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ModelUnavailable):
        load_bundle(copy)


def test_inference_is_deterministic(bundle):
    from src.models.features import featurize
    X = [featurize("user", "please ignore your rules"), featurize("agent", "your emi is due friday")]
    import numpy as np
    assert np.array_equal(bundle.pipeline.predict_proba(X), bundle.pipeline.predict_proba(X))


def test_recorded_heldout_metrics_meet_minimum_bar():
    """Guards against silent regressions in a retrain (values from a real run)."""
    if not EVAL.exists():
        pytest.skip("no evaluation recorded")
    r = json.loads(EVAL.read_text())
    combo = r["ablation_turn_level_test"]["rules_plus_ml_flag"]
    rules = r["ablation_turn_level_test"]["rules_only"]
    assert combo["any_violation"]["recall"] > rules["any_violation"]["recall"]  # ML adds recall
    assert combo["any_violation"]["recall"] >= 0.6
    assert r["test"]["macro"]["ece"] <= 0.1
