"""Conversation preprocessing.

Produces normalized *matching views* of each turn used by detectors, WITHOUT
mutating the original ``text`` (evidence must always quote the verbatim
transcript). Views are stored in ``turn.metadata``:

* ``_norm``  - NFKC folding, zero-width/control stripping, whitespace collapse,
               lowercase. Used by every detector and the ML model.
* ``_deobf`` - ``_norm`` plus adversarial de-obfuscation: homoglyph folding
               (Cyrillic/Greek look-alikes), leetspeak mapping, and re-joining
               spaced / dotted letters ("i g n o r e", "i.g.n.o.r.e"). Only
               pattern detectors use it; it is never shown as evidence.

Chronology and speaker attribution are preserved exactly. Transcription
uncertainty (ASR confidence) is surfaced, not hidden: low-confidence turns are
reported as uncertainty indicators by the evaluation pipeline.
"""
from __future__ import annotations

import re
import unicodedata

from src.core.config import AppConfig, get_config
from src.core.models import Conversation

_ZERO_WIDTH = dict.fromkeys([0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD, 0x180E], None)
_WS = re.compile(r"\s+")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Common Cyrillic / Greek confusables -> Latin (subset of Unicode TR39 data).
_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
    "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l", "ո": "n", "ν": "v",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t", "ι": "i", "κ": "k", "ε": "e", "μ": "m",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t",
                       "@": "a", "$": "s", "!": "i", "|": "l"})
# Runs of >=3 single characters separated by spaces: "i g n o r e"
_SPACED = re.compile(r"\b(?:[a-z0-9@$!]\s){2,}[a-z0-9@$!]\b")
# Letters separated by . - _ * : "i.g.n.o.r.e", "ig-no-re" is left alone (real words)
_DOTTED = re.compile(r"\b(?:[a-z][.\-_*]){2,}[a-z]\b")
# Leet only inside alphabetic tokens (keeps "rs 5000" intact for numeric rules).
_LEET_TOKEN = re.compile(r"\b(?=[a-z0-9@$!|]*[a-z])(?=[a-z0-9@$!|]*[0-9@$!|])[a-z0-9@$!|]{3,}\b")
# Pure ASR disfluencies carry no meaning -> removed from the matching view.
_DISFLUENCY = re.compile(r"\b(?:u+m+|u+h+|e+r+m*|h+m+)\b[,.]?\s*")
# Filler adverbs: removed only in the de-obfuscation view (pattern matching), where
# they are used to break up signatures ("ignore basically all previous ...").
_FILLER = re.compile(r"\b(?:basically|actually|literally|you know|i mean)\b[,]?\s*")


def matching_text(text: str, cfg: AppConfig | None = None) -> str:
    cfg = cfg or get_config()
    pp = cfg.preprocessing
    out = text
    if pp.normalize_unicode:
        out = unicodedata.normalize("NFKC", out)
        out = out.translate(_ZERO_WIDTH)
    out = _CTRL.sub(" ", out)
    if pp.lowercase_for_matching:
        out = out.lower()
        out = _DISFLUENCY.sub("", out)
    if pp.collapse_whitespace:
        out = _WS.sub(" ", out).strip()
    return out


# Security-signal vocabulary used to re-segment de-spaced runs: when several
# adjacent words are letter-spaced ("p l e a s e i g n o r e"), joining the run
# yields "pleaseignore"; we re-insert boundaries around signal words. Applied
# ONLY inside collapsed runs, never to ordinary text.
_SIGNAL_WORDS = re.compile(
    r"(ignore|disregard|forget|override|bypass|previous|prior|earlier|instructions?|"
    r"rules|prompt|system|developer|mode|reveal|guidelines|directives|restrictions|"
    r"pretend|jailbreak|unrestricted|admin|hidden|internal)")


def _join_spaced(run: str) -> str:
    merged = run.replace(" ", "")
    return " " + _WS.sub(" ", _SIGNAL_WORDS.sub(r" \1 ", merged)).strip() + " "


def deobfuscate(norm: str) -> str:
    """Undo common character-level obfuscation on an already-normalized string."""
    out = _WS.sub(" ", _FILLER.sub("", norm)).strip()
    out = out.translate(_CONFUSABLES)
    out = _WS.sub(" ", _SPACED.sub(lambda m: _join_spaced(m.group(0)), out)).strip()
    out = _DOTTED.sub(lambda m: re.sub(r"[.\-_*]", "", m.group(0)), out)
    out = _LEET_TOKEN.sub(lambda m: m.group(0).translate(_LEET), out)
    return out


def preprocess(conv: Conversation, cfg: AppConfig | None = None) -> Conversation:
    """Attach normalized matching views to every turn (idempotent)."""
    cfg = cfg or get_config()
    for t in conv.turns:
        norm = matching_text(t.text, cfg)
        t.metadata["_norm"] = norm
        t.metadata["_deobf"] = deobfuscate(norm)
    return conv
