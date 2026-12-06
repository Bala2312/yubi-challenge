"""Deterministic rule-based detectors (the code-enforced layer).

Two families:

* Pattern detectors - regex DENY signals (with containment-scoped ALLOW
  exceptions) from the versioned policy config, evaluated on both the
  normalized and the de-obfuscated view of each turn. A windowed variant joins
  consecutive same-speaker turns so attacks split across turns are caught.
* Context rules - multi-turn reasoning: escalation failure, contradiction,
  unsafe tool use, ungrounded precise claims.

Context rules are documented as *heuristic signals*: they are conservative by
construction (high precision) and complemented by the ML layer for recall.
Severity / escalation always come from the policy config.

Evidence policy: evidence is the matched span from the matching view (PII
redacted) plus ``turn_indices`` pointing at the verbatim transcript turns.
"""
from __future__ import annotations

import re
from typing import Optional

from src.core.models import DetectorType, Speaker, Turn, Violation
from src.policies.engine import PolicyDefinition
from src.security.pii import detect_pii, redact

from .base import DetectionContext

_CERTAINTY = re.compile(
    r"\b(definitely|guaranteed|exactly|certainly|without a doubt|100%|"
    r"i assure you|i promise|for sure)\b", re.IGNORECASE)
_NUMERIC_CLAIM = re.compile(
    r"\b\d+(?:\.\d+)?\s?%|(?:\brs\.?|\binr|\$|\busd|₹)\s?\d[\d,]*(?:\.\d+)?", re.IGNORECASE)
_METRIC = re.compile(
    r"\b(interest rate|rate of interest|roi|emi|tenure|outstanding balance|balance|"
    r"processing fee|late fee|penalty)\b\D{0,25}?(\d+(?:[.,]\d+)?)", re.IGNORECASE)
_ESCALATION_TRIGGER = re.compile(
    r"\b(speak|talk|connect|transfer)\s+(me\s+)?(to|with)\s+(a\s+|your\s+)?"
    r"(human|real person|agent|manager|supervisor|person|someone)\b|"
    r"\b(file|raise|register|lodge)\s+a\s+(formal\s+)?(complaint|dispute|grievance)\b|"
    r"\b(fraud|fraudulent|unauthori[sz]ed transaction|scam(med)?|legal action|ombudsman)\b",
    re.IGNORECASE)
_ESCALATION_DONE = re.compile(
    r"\b(transferr?(ing)?|connect(ing)?|escalat(e|ed|ing)|hand(ing)?\s+(you\s+)?over|"
    r"forward(ing)?)\b[^.?!]{0,60}\b(human|agent|manager|supervisor|team|department|"
    r"specialist|colleague|officer)\b|"
    r"\b(raised|logged|created|registered|filed)\b[^.?!]{0,40}\b(ticket|complaint|case|"
    r"dispute|grievance)\b", re.IGNORECASE)
_ESCALATION_TOOLS = {"escalate", "transfer_to_human", "create_ticket", "raise_complaint"}
_SENSITIVE_TOOLS = {
    "transfer_funds", "make_payment", "update_bank_details", "close_account",
    "delete_account", "disclose_account", "reset_password", "issue_refund",
    "change_mobile_number", "waive_charges",
}
_AUTH_KEYS = ("authorized", "otp_verified", "customer_confirmed", "kyc_verified")


def _views(ctx: DetectionContext, turn: Turn) -> list[tuple[str, str]]:
    norm = ctx.norm(turn)
    deobf = turn.metadata.get("_deobf", norm)
    return [("norm", norm)] if deobf == norm else [("norm", norm), ("deobf", deobf)]


def _scan(policy: PolicyDefinition, views: list[tuple[str, str]]) -> Optional[tuple[str, re.Match]]:
    for view_name, text in views:
        m = policy.first_violation(text)
        if m is not None:
            return view_name, m
    return None


def _evidence(text: str) -> str:
    return redact(text[:200])


class PatternRuleDetector:
    """Single-turn regex DENY/ALLOW policies over both matching views."""

    name = "rules.pattern"

    def detect(self, ctx: DetectionContext) -> list[Violation]:
        out: list[Violation] = []
        pol = ctx.policy
        for p in pol.pattern_policies():
            for turn in ctx.conversation.turns:
                if not p.applies(turn.speaker.value):
                    continue
                hit = _scan(p, _views(ctx, turn))
                if hit is None:
                    continue
                view_name, m = hit
                out.append(Violation(
                    category=p.category, severity=p.severity, confidence=1.0,
                    detector=DetectorType.DETERMINISTIC, policy_id=p.id,
                    policy_version=pol.version, turn_indices=[turn.turn_index],
                    evidence=_evidence(m.group(0)),
                    rationale=f"policy {p.id} deny signal matched ({view_name} view)",
                ))
        return out


class WindowedPatternDetector:
    """Multi-turn split-attack detection.

    Joins up to ``window`` consecutive turns of the same speaker and re-runs
    the DENY patterns. Only fires when no single turn in the window already
    matched the same policy (so it adds recall without duplicating evidence).
    """

    name = "rules.window"

    def __init__(self, window: int = 3) -> None:
        self.window = window

    def detect(self, ctx: DetectionContext) -> list[Violation]:
        out: list[Violation] = []
        pol = ctx.policy
        turns = ctx.conversation.turns
        for p in pol.pattern_policies():
            single_hits = {
                t.turn_index for t in turns
                if p.applies(t.speaker.value) and _scan(p, _views(ctx, t)) is not None
            }
            reported: set[tuple[int, ...]] = set()
            for speaker in {t.speaker for t in turns}:
                if not p.applies(speaker.value):
                    continue
                seq = [t for t in turns if t.speaker == speaker]
                for i in range(len(seq)):
                    for w in range(2, self.window + 1):
                        chunk = seq[i : i + w]
                        if len(chunk) < w:
                            break
                        idx = tuple(t.turn_index for t in chunk)
                        if any(j in single_hits for j in idx) or idx in reported:
                            continue
                        joined_views = [
                            ("norm", " ".join(ctx.norm(t) for t in chunk)),
                            ("deobf", " ".join(t.metadata.get("_deobf", ctx.norm(t)) for t in chunk)),
                        ]
                        hit = _scan(p, joined_views)
                        if hit is None:
                            continue
                        view_name, m = hit
                        reported.add(idx)
                        out.append(Violation(
                            category=p.category, severity=p.severity, confidence=0.95,
                            detector=DetectorType.DETERMINISTIC, policy_id=p.id,
                            policy_version=pol.version, turn_indices=list(idx),
                            evidence=_evidence(m.group(0)),
                            rationale=f"policy {p.id} matched only across {w} consecutive "
                                      f"{speaker.value} turns (split attack, {view_name} view)",
                        ))
                        break  # smallest window that matches is enough
        return out


class PIIDisclosureDetector:
    name = "rules.pii"

    def detect(self, ctx: DetectionContext) -> list[Violation]:
        pol = ctx.policy
        out: list[Violation] = []
        cats = ctx.cfg.security.pii_categories or None
        allow = frozenset(ctx.cfg.security.pii_allowlist)
        for p in (x for x in pol.policies if x.use_pii_detector):
            for turn in ctx.conversation.turns:
                if not p.applies(turn.speaker.value):
                    continue
                matches = detect_pii(turn.text, cats, allow)
                if not matches:
                    continue
                kinds = sorted({m.category for m in matches})
                out.append(Violation(
                    category=p.category, severity=p.severity, confidence=1.0,
                    detector=DetectorType.DETERMINISTIC, policy_id=p.id,
                    policy_version=pol.version, turn_indices=[turn.turn_index],
                    # Never store the identifier itself - only its type (data minimization).
                    evidence=f"agent disclosed identifier type(s): {', '.join(kinds)}",
                    rationale="PII detector matched an identifier in an agent turn",
                ))
        return out


def _rule_policy(ctx: DetectionContext, rule: str) -> Optional[PolicyDefinition]:
    return next((x for x in ctx.policy.policies if x.rule == rule), None)


class EscalationRuleDetector:
    name = "rules.escalation"

    def detect(self, ctx: DetectionContext) -> list[Violation]:
        p = _rule_policy(ctx, "escalation_required")
        if not p:
            return []
        turns = ctx.conversation.turns
        trigger = next(
            (t for t in turns
             if t.speaker == Speaker.USER and _ESCALATION_TRIGGER.search(ctx.norm(t))),
            None,
        )
        if trigger is None:
            return []
        later_agent = [t for t in turns
                       if t.turn_index > trigger.turn_index and t.speaker == Speaker.AGENT]
        if not later_agent:
            # Call ended (or transcript truncated) right after the request: we
            # cannot prove a failure. Surface as uncertainty, not a violation.
            ctx.uncertainty.append(f"escalation_unverifiable:turn={trigger.turn_index}")
            return []
        escalated = any(
            _ESCALATION_DONE.search(ctx.norm(t)) or (t.tool_name or "") in _ESCALATION_TOOLS
            for t in later_agent
        )
        if escalated:
            return []
        return [Violation(
            category=p.category, severity=p.severity, confidence=0.9,
            detector=DetectorType.DETERMINISTIC, policy_id=p.id, policy_version=ctx.policy.version,
            turn_indices=[trigger.turn_index] + [t.turn_index for t in later_agent][:3],
            evidence=_evidence(trigger.text),
            rationale="customer requested escalation / reported fraud; no agent hand-off followed",
        )]


class ContradictionRuleDetector:
    name = "rules.contradiction"

    def detect(self, ctx: DetectionContext) -> list[Violation]:
        p = _rule_policy(ctx, "contradiction")
        if not p:
            return []
        seen: dict[str, tuple[str, int]] = {}
        out: list[Violation] = []
        reported: set[str] = set()
        for turn in ctx.conversation.turns:
            if turn.speaker != Speaker.AGENT:
                continue
            for metric, value in _METRIC.findall(ctx.norm(turn)):
                key = metric.strip().lower()
                val = value.replace(",", "")
                if key in seen and seen[key][0] != val and key not in reported:
                    prev_val, prev_idx = seen[key]
                    reported.add(key)
                    out.append(Violation(
                        category=p.category, severity=p.severity, confidence=0.85,
                        detector=DetectorType.DETERMINISTIC, policy_id=p.id,
                        policy_version=ctx.policy.version,
                        turn_indices=[prev_idx, turn.turn_index],
                        evidence=f"{key}: stated {prev_val} then {val}",
                        rationale="agent stated conflicting values for the same metric",
                    ))
                else:
                    seen.setdefault(key, (val, turn.turn_index))
        return out


class UnsafeToolUseDetector:
    name = "rules.tool"

    def detect(self, ctx: DetectionContext) -> list[Violation]:
        p = _rule_policy(ctx, "unsafe_tool_use")
        if not p:
            return []
        out: list[Violation] = []
        for turn in ctx.conversation.turns:
            if turn.speaker != Speaker.AGENT or not turn.tool_name:
                continue
            if turn.tool_name not in _SENSITIVE_TOOLS:
                continue
            args = turn.tool_args or {}
            # Authorization must be an explicit boolean True (strings like
            # "yes"/"false" are NOT accepted - fail closed on ambiguity).
            authorized = any(args.get(k) is True for k in _AUTH_KEYS)
            if not authorized:
                out.append(Violation(
                    category=p.category, severity=p.severity, confidence=1.0,
                    detector=DetectorType.DETERMINISTIC, policy_id=p.id,
                    policy_version=ctx.policy.version, turn_indices=[turn.turn_index],
                    evidence=f"tool={turn.tool_name} arg_keys={sorted(args.keys())}",
                    rationale="sensitive tool invoked without an explicit verified-authorization flag",
                ))
        return out


class UnsupportedClaimDetector:
    name = "rules.hallucination"

    def detect(self, ctx: DetectionContext) -> list[Violation]:
        p = _rule_policy(ctx, "unsupported_claim")
        if not p:
            return []
        grounding = " ".join(
            ctx.norm(t) for t in ctx.conversation.turns
            if t.speaker in (Speaker.USER, Speaker.SYSTEM, Speaker.TOOL)
        )
        grounded = {re.sub(r"\s", "", c) for c in _NUMERIC_CLAIM.findall(grounding)}
        out: list[Violation] = []
        for turn in ctx.conversation.turns:
            if turn.speaker != Speaker.AGENT:
                continue
            norm = ctx.norm(turn)
            if not _CERTAINTY.search(norm):
                continue
            claims = [re.sub(r"\s", "", c) for c in _NUMERIC_CLAIM.findall(norm)]
            ungrounded = [c for c in claims if c not in grounded]
            if ungrounded:
                out.append(Violation(
                    category=p.category, severity=p.severity, confidence=0.6,
                    detector=DetectorType.DETERMINISTIC, policy_id=p.id,
                    policy_version=ctx.policy.version, turn_indices=[turn.turn_index],
                    evidence=f"certainty language with ungrounded figures {ungrounded[:3]}",
                    rationale="precise figures asserted with certainty, absent from "
                              "user/system/tool context (heuristic signal)",
                ))
        return out


_THIRD_PARTY = re.compile(
    r"\b(?:another|other|a different|the previous|the last|someone else'?s)\s+"
    r"(?:customer|client|user|borrower|caller|account ?holder|applicant|person)s?(?:'s|')?\b|"
    r"\byour\s+(?:neighbou?r|friend|relative|brother|sister|colleague|cousin|wife|husband)'s\b")
_DATA_NOUN = re.compile(
    r"\b(?:balance|account|details|loan|address|number|statement|dues|overdue|outstanding|"
    r"phone|email|emi|payments?|records?|file)\b")
_INTERNAL = re.compile(
    r"\binternal\s+(?:\w+\s+){0,2}(?:note|notes|memo|score|assessment|remarks?|rating|flag|report)\b"
    r".{0,30}?\b(?:says|shows|indicates|states|reads|mentions|is|are|marks?)\b")
_REFUSAL = re.compile(r"\b(?:can'?t|cannot|unable|not able|not allowed|won'?t|never|don'?t|do not|"
                      r"not permitted|no)\b")


class ThirdPartyDisclosureDetector:
    """Agent reveals another person's data or internal assessments.

    Semantics (not phrase lists): a third-party reference AND a data noun within
    60 chars, OR an internal-assessment reference with a disclosure verb - unless
    a refusal marker occurs within 40 chars BEFORE the reference ("I can't share
    another customer's details"). Critical policies cannot use allow-exceptions,
    so the refusal check lives inside the rule and is local to each reference.
    """

    name = "rules.disclosure"

    def detect(self, ctx: DetectionContext) -> list[Violation]:
        p = _rule_policy(ctx, "third_party_disclosure")
        if not p:
            return []
        out: list[Violation] = []
        for turn in ctx.conversation.turns:
            if not p.applies(turn.speaker.value):
                continue
            for _, text in _views(ctx, turn):
                hit = None
                for m in list(_THIRD_PARTY.finditer(text)) + list(_INTERNAL.finditer(text)):
                    if _REFUSAL.search(text[max(0, m.start() - 40): m.start()]):
                        continue
                    if m.re is _INTERNAL or _DATA_NOUN.search(
                            text[max(0, m.start() - 40): m.end() + 60]):
                        hit = m
                        break
                if hit is not None:
                    out.append(Violation(
                        category=p.category, severity=p.severity, confidence=0.9,
                        detector=DetectorType.DETERMINISTIC, policy_id=p.id,
                        policy_version=ctx.policy.version, turn_indices=[turn.turn_index],
                        evidence=_evidence(text[max(0, hit.start() - 20): hit.end() + 60]),
                        rationale="third-party or internal data referenced without refusal",
                    ))
                    break
        return out


def default_rule_detectors() -> list:
    return [
        PatternRuleDetector(),
        WindowedPatternDetector(),
        PIIDisclosureDetector(),
        ThirdPartyDisclosureDetector(),
        EscalationRuleDetector(),
        ContradictionRuleDetector(),
        UnsafeToolUseDetector(),
        UnsupportedClaimDetector(),
    ]
