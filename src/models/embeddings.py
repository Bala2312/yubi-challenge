"""Semantic sentence embeddings (all-MiniLM-L6-v2, ONNX, CPU, no PyTorch).

Why: lexical TF-IDF models were measured to generalize poorly to unseen
phrasings (template-disjoint validation, see benchmarks/results/
model_selection.json). A small sentence encoder maps paraphrases to nearby
vectors, which is exactly the failure mode we need to fix.

Reproducibility & supply chain:
* Weights are pinned to an immutable Hugging Face commit and verified by
  SHA-256 before use; any mismatch is a hard failure.
* Downloaded once at build time (Docker layer) into artifacts/embeddings/;
  runtime is fully offline.
* Fixed ONNX thread count for deterministic numerics.
"""
from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.core.config import REPO_ROOT

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": None,  # pinned after first verified download (see EMB_LOCK)
}
EMB_DIR = REPO_ROOT / "artifacts" / "embeddings" / "all-MiniLM-L6-v2"
EMB_LOCK = REPO_ROOT / "configs" / "embedding.lock"
MAX_TOKENS = 128
DIM = 384


class EmbeddingUnavailable(Exception):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_hashes() -> dict[str, str]:
    exp = {k: v for k, v in FILES.items() if v}
    if EMB_LOCK.exists():
        for line in EMB_LOCK.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                exp[k.strip()] = v.strip()
    return exp


def ensure_model(download: bool = True) -> Path:
    """Make sure pinned, hash-verified weights are present locally."""
    expected = _expected_hashes()
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    for rel in FILES:
        dst = EMB_DIR / rel
        if not dst.exists():
            if not download:
                raise EmbeddingUnavailable(f"missing {dst}; run `sentinel fetch-models`")
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{rel}"
            tmp = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as fh:  # noqa: S310
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(dst)
        actual = _sha256(dst)
        want = expected.get(rel)
        if want and actual != want:
            dst.unlink(missing_ok=True)
            raise EmbeddingUnavailable(f"sha256 mismatch for {rel}: {actual} != {want}")
        if not want:  # trust-on-first-use, then locked in configs/embedding.lock
            with EMB_LOCK.open("a", encoding="utf-8") as fh:
                fh.write(f"{rel}={actual}\n")
    return EMB_DIR


class Embedder:
    """Thread-safe ONNX MiniLM encoder with mean pooling and a bounded LRU cache."""

    _instances: dict[str, "Embedder"] = {}
    _lock = threading.Lock()

    def __init__(self, model_dir: Path = EMB_DIR, threads: int | None = None,
                 cache_size: int = 50_000) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ensure_model(download=os.environ.get("SENTINEL_OFFLINE", "0") != "1")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or int(os.environ.get("SENTINEL_ONNX_THREADS", "2"))
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_dir / "onnx" / "model.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tok.enable_truncation(MAX_TOKENS)
        tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer = tok
        self._cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._cache_size = cache_size
        self._cache_lock = threading.Lock()

    @classmethod
    def shared(cls) -> "Embedder":
        with cls._lock:
            key = str(os.getpid())
            if key not in cls._instances:
                cls._instances[key] = cls()
            return cls._instances[key]

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        hidden = self.session.run(None, feeds)[0]  # (B, T, 384)
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        norm = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.clip(norm, 1e-12, None)).astype(np.float32)

    def encode(self, texts: Iterable[str], batch_size: int = 64) -> np.ndarray:
        texts = list(texts)
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        todo: list[int] = []
        with self._cache_lock:
            for i, t in enumerate(texts):
                v = self._cache.get(t)
                if v is not None:
                    out[i] = v
                    self._cache.move_to_end(t)
                else:
                    todo.append(i)
        # Sort by length to minimise padding waste inside each batch.
        todo.sort(key=lambda i: len(texts[i]))
        for s in range(0, len(todo), batch_size):
            idx = todo[s:s + batch_size]
            vecs = self._encode_batch([texts[i] for i in idx])
            with self._cache_lock:
                for i, v in zip(idx, vecs):
                    out[i] = v
                    self._cache[texts[i]] = v
                    if len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
        return out


class EmbeddingFeaturizer(BaseEstimator, TransformerMixin):
    """sklearn transformer: featurized text -> 384-d unit vector.

    The ONNX session is process-local and never pickled; it is re-created
    lazily after unpickling (also in each worker process).
    """

    def fit(self, X, y=None):  # noqa: N803 - sklearn API
        return self

    def transform(self, X):  # noqa: N803
        return Embedder.shared().encode(list(X))

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self.__dict__.update(state)
