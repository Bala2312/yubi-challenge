"""Model registry: versioned save/load of the classifier bundle.

The bundle stores the fitted pipeline together with its tuned per-category
thresholds, class list, dataset version and training config, and a SHA-256 of
the serialized file is checked on load. A missing/corrupt artifact raises
``ModelUnavailable``; the detection layer turns that into an explicit error
(never into a silent "safe" verdict - INV-07).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib

from src.core.config import REPO_ROOT

MODEL_DIR = REPO_ROOT / "artifacts" / "models"
MODEL_PATH = MODEL_DIR / "sentinel_clf.joblib"
MANIFEST_PATH = MODEL_DIR / "manifest.json"


class ModelUnavailable(Exception):
    """Raised when the model artifact is missing, corrupt or fails integrity checks."""


@dataclass
class ModelBundle:
    pipeline: Any
    classes: list[str]
    thresholds: dict[str, float]
    model_version: str
    dataset_version: str
    config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_bundle(bundle: ModelBundle, path: Path = MODEL_PATH) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    manifest = {
        "model_version": bundle.model_version,
        "dataset_version": bundle.dataset_version,
        "sha256": _sha256(path),
        "classes": bundle.classes,
        "thresholds": bundle.thresholds,
        "config": bundle.config,
    }
    (path.parent / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_bundle(path: Path = MODEL_PATH, verify: bool = True) -> ModelBundle:
    if not path.exists():
        raise ModelUnavailable(f"model artifact not found: {path} (run `sentinel train`)")
    manifest_path = path.parent / "manifest.json"
    if verify:
        if not manifest_path.exists():
            raise ModelUnavailable("model manifest missing; refusing unverified model")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("sha256") != _sha256(path):
            raise ModelUnavailable("model artifact hash mismatch (corrupt or tampered)")
    try:
        bundle = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - any deserialization failure is fatal
        raise ModelUnavailable(f"failed to load model: {exc}") from exc
    if not isinstance(bundle, ModelBundle):
        raise ModelUnavailable("artifact is not a ModelBundle")
    return bundle
