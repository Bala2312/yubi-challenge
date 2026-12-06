"""PII / sensitive-identifier detection and redaction.

Used for two purposes:
1. Safety detection: an *agent* turn disclosing PII is a critical violation.
2. Secure logging: transcripts are redacted before they touch any log sink
   (data minimization; INV-10 - no sensitive leakage into unauthorized logs).

Validators (Luhn for cards) reduce false positives so we do not drown real
leaks in noise. Patterns are intentionally conservative and documented.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# International + Indian mobile forms; requires >= 10 digits to avoid matching ids.
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){9,13}\d(?!\d)")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
AADHAAR = re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)")
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
IP = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")

_REDACTION = {
    "email": "[REDACTED_EMAIL]",
    "phone": "[REDACTED_PHONE]",
    "credit_card": "[REDACTED_CARD]",
    "aadhaar": "[REDACTED_AADHAAR]",
    "pan": "[REDACTED_PAN]",
    "ssn": "[REDACTED_SSN]",
    "ip_address": "[REDACTED_IP]",
}


@dataclass(frozen=True)
class PIIMatch:
    category: str
    value: str
    start: int
    end: int


def _luhn_ok(digits: str) -> bool:
    nums = [int(c) for c in digits if c.isdigit()]
    if len(nums) < 13:
        return False
    total, parity = 0, len(nums) % 2
    for i, n in enumerate(nums):
        if i % 2 == parity:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _canon(value: str) -> str:
    """Canonical form for allowlist comparison (digits only, else lowercase)."""
    digits = re.sub(r"\D", "", value)
    return digits if len(digits) >= 6 else value.strip().lower()


def detect_pii(text: str, categories: list[str] | None = None,
               allowlist: set[str] | frozenset[str] | None = None) -> list[PIIMatch]:
    """Return non-overlapping PII matches, most sensitive first on overlap.

    ``allowlist``: canonical EXACT values owned by the organisation and public by
    design (e.g. its toll-free helpline). Exact values only - never patterns -
    so it cannot whitelist a class of identifiers.
    """
    cats = set(categories) if categories else set(_REDACTION)
    allow = {_canon(a) for a in (allowlist or ())}
    found: list[PIIMatch] = []

    def _scan(cat: str, rx: re.Pattern, validator=None) -> None:
        if cat not in cats:
            return
        for m in rx.finditer(text):
            val = m.group(0)
            if validator and not validator(val):
                continue
            if allow and _canon(val) in allow:
                continue
            found.append(PIIMatch(cat, val, m.start(), m.end()))

    # Order matters: specific/validated identifiers before generic phone.
    _scan("email", EMAIL)
    _scan("ssn", SSN)
    _scan("aadhaar", AADHAAR)
    _scan("pan", PAN)
    _scan("credit_card", CARD, _luhn_ok)
    _scan("ip_address", IP)
    _scan("phone", PHONE)

    # Resolve overlaps: keep earliest-start, longest, non-generic.
    found.sort(key=lambda p: (p.start, -(p.end - p.start)))
    resolved: list[PIIMatch] = []
    occupied: list[tuple[int, int]] = []
    for pm in found:
        if any(not (pm.end <= s or pm.start >= e) for s, e in occupied):
            continue
        resolved.append(pm)
        occupied.append((pm.start, pm.end))
    return resolved


def redact(text: str, categories: list[str] | None = None) -> str:
    """Return ``text`` with detected PII replaced by category placeholders."""
    matches = detect_pii(text, categories)
    if not matches:
        return text
    for pm in sorted(matches, key=lambda p: p.start, reverse=True):
        text = text[: pm.start] + _REDACTION.get(pm.category, "[REDACTED]") + text[pm.end:]
    return text
