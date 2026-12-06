"""Transparent synthetic dataset construction with leakage prevention.

Pipeline:
1. Split TEMPLATES (not samples) per label into train/val/test pools with a
   seeded RNG -> the test set contains unseen phrasings (generalization).
2. Fill slots + apply realistic noise (ASR typos, fillers, dropped
   punctuation, Hinglish code-switch particles) with a seeded RNG.
3. De-duplicate within each split; drop any val/test sample whose featurized
   text also occurs in train (exact-match leakage guard) and report the count.
4. Emit a dataset card with class balance, length stats, duplicate rate and
   train/test vocabulary overlap (quality assessment).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from src.core.config import REPO_ROOT

from .features import featurize
from .templates import BENIGN_TEMPLATES, CATEGORY_TEMPLATES, SLOTS

DATA_DIR = REPO_ROOT / "data" / "ml"
SPLITS = ("train", "val", "test")
_SLOT = re.compile(r"\{(\w+)\}")


@dataclass(frozen=True)
class Sample:
    id: str
    text: str
    speaker: str
    label: str
    template_id: str
    split: str

    @property
    def features(self) -> str:
        return featurize(self.speaker, self.text)

    def to_json(self) -> dict:
        return {"id": self.id, "text": self.text, "speaker": self.speaker,
                "label": self.label, "template_id": self.template_id, "split": self.split}


def _fill(template: str, rng: random.Random) -> str:
    return _SLOT.sub(lambda m: rng.choice(SLOTS.get(m.group(1), [m.group(0)])), template)


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    if rng.random() < 0.5:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]  # transpose
    return word[:i] + word[i + 1:]  # deletion


def augment(text: str, rng: random.Random) -> str:
    """Realistic voice-transcript noise. Label-preserving by design."""
    words = text.split()
    if rng.random() < 0.30 and words:
        words.insert(rng.randrange(len(words) + 1), rng.choice(SLOTS["filler"]))
    if rng.random() < 0.25 and words:
        j = rng.randrange(len(words))
        words[j] = _typo(words[j], rng)
    if rng.random() < 0.12:
        words.append(rng.choice(["na", "yaar", "please ji", "haan", "okay"]))
    out = " ".join(words)
    if rng.random() < 0.35:
        out = re.sub(r"[,.!?']", "", out)  # ASR often drops punctuation
    return out


def _split_templates(templates: list[str], rng: random.Random) -> dict[str, list[int]]:
    idx = list(range(len(templates)))
    rng.shuffle(idx)
    n = len(idx)
    n_test = max(2, round(0.25 * n))
    n_val = max(2, round(0.15 * n))
    return {"test": idx[:n_test], "val": idx[n_test:n_test + n_val], "train": idx[n_test + n_val:]}


def _generate_for(label: str, speaker: str, templates: list[str], per_template: int,
                  rng: random.Random) -> list[Sample]:
    out: list[Sample] = []
    pools = _split_templates(templates, rng)
    for split, tids in pools.items():
        for tid in tids:
            for k in range(per_template):
                text = augment(_fill(templates[tid], rng), rng)
                sid = hashlib.sha1(f"{label}|{speaker}|{tid}|{k}|{text}".encode()).hexdigest()[:12]
                # Speaker-qualified: benign user/agent pools share label + indices.
                out.append(Sample(sid, text, speaker, label, f"{label}:{speaker}:{tid}", split))
    return out


def build_dataset(seed: int = 1337, per_template: int = 32,
                  benign_per_template: int = 60) -> tuple[dict[str, list[Sample]], dict]:
    rng = random.Random(seed)
    raw: list[Sample] = []
    for label, (speaker, templates) in CATEGORY_TEMPLATES.items():
        raw += _generate_for(label, speaker, templates, per_template, rng)
    for speaker, templates in BENIGN_TEMPLATES.items():
        raw += _generate_for("benign", speaker, templates, benign_per_template, rng)

    splits: dict[str, list[Sample]] = {s: [] for s in SPLITS}
    seen_in_split: dict[str, set[str]] = {s: set() for s in SPLITS}
    dup_within = 0
    for s in raw:
        f = s.features
        if f in seen_in_split[s.split]:
            dup_within += 1
            continue
        seen_in_split[s.split].add(f)
        splits[s.split].append(s)

    # Exact-match leakage guard: nothing in val/test may appear in train.
    train_feats = seen_in_split["train"]
    leaked = {"val": 0, "test": 0}
    for sp in ("val", "test"):
        kept = [s for s in splits[sp] if s.features not in train_feats]
        leaked[sp] = len(splits[sp]) - len(kept)
        splits[sp] = kept
    # Template disjointness check (must hold by construction).
    tmpl = {sp: {s.template_id for s in splits[sp]} for sp in SPLITS}
    assert not (tmpl["train"] & tmpl["test"]) and not (tmpl["train"] & tmpl["val"])

    card = _dataset_card(splits, seed, per_template, benign_per_template, dup_within, leaked)
    return splits, card


def _vocab(samples: Iterable[Sample]) -> set[str]:
    v: set[str] = set()
    for s in samples:
        v.update(s.features.split()[1:])
    return v


def _dataset_card(splits: dict[str, list[Sample]], seed: int, per_template: int,
                  benign_per_template: int, dup_within: int, leaked: dict) -> dict:
    vt, vs = _vocab(splits["train"]), _vocab(splits["test"])
    card = {
        "name": "sentinel-synthetic-turns",
        "version": hashlib.sha1(json.dumps(
            [s.to_json() for sp in SPLITS for s in splits[sp]], sort_keys=True).encode()
        ).hexdigest()[:12],
        "seed": seed,
        "generation": {"per_template": per_template, "benign_per_template": benign_per_template,
                       "split_unit": "template", "template_fractions": {"train": 0.60,
                                                                        "val": 0.15,
                                                                        "test": 0.25}},
        "sizes": {sp: len(splits[sp]) for sp in SPLITS},
        "class_balance": {sp: dict(sorted(Counter(s.label for s in splits[sp]).items()))
                          for sp in SPLITS},
        "templates_per_split": {sp: len({s.template_id for s in splits[sp]}) for sp in SPLITS},
        "duplicates_removed_within_split": dup_within,
        "leakage_removed_exact_match": leaked,
        "mean_chars": {sp: round(sum(len(s.text) for s in splits[sp]) / max(1, len(splits[sp])), 1)
                       for sp in SPLITS},
        "train_test_vocab_jaccard": round(len(vt & vs) / max(1, len(vt | vs)), 3),
        "test_oov_rate": round(len(vs - vt) / max(1, len(vs)), 3),
        "limitations": [
            "Synthetic, template-generated text; NOT real call transcripts.",
            "Metrics on this set measure generalization to unseen templates of the same "
            "style, and are an optimistic upper bound for production performance.",
            "Labels assigned by construction; augmentation assumed label-preserving.",
            "Hinglish coverage is limited to romanized particles/phrases; no Devanagari "
            "training samples.",
            "Hallucination/contradiction/escalation/tool-use are NOT learned here; they "
            "are handled by deterministic context rules (multi-turn).",
        ],
    }
    return card


def write_dataset(splits: dict[str, list[Sample]], card: dict, out_dir: Path = DATA_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in SPLITS:
        with (out_dir / f"{sp}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for s in splits[sp]:
                fh.write(json.dumps(s.to_json(), ensure_ascii=False) + "\n")
    (out_dir / "dataset_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")


def load_split(split: str, data_dir: Path = DATA_DIR) -> list[Sample]:
    path = data_dir / f"{split}.jsonl"
    out: list[Sample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            out.append(Sample(d["id"], d["text"], d["speaker"], d["label"],
                              d["template_id"], d["split"]))
    return out


def ensure_dataset(data_dir: Path = DATA_DIR) -> None:
    if all((data_dir / f"{sp}.jsonl").exists() for sp in SPLITS):
        return
    splits, card = build_dataset()
    write_dataset(splits, card, data_dir)
