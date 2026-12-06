"""Deterministic policy & invariant engine.

This layer provides the *code-enforced* guarantees. It loads versioned policy
definitions, compiles their regex signals once, and maps categories ->
severity / escalation route. The ML and LLM layers can only ADD findings or
raise confidence; they can never remove a deterministic finding or downgrade a
critical severity. That asymmetry is what lets us honestly call certain
behaviours *guaranteed* (INV-03, INV-04).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from src.core.config import AppConfig, get_config
from src.core.models import Severity


class PolicyConfigError(Exception):
    """Raised when policy config is missing/invalid and fail-closed is required."""


@dataclass
class PolicyDefinition:
    id: str
    category: str
    description: str
    severity: Severity
    escalation: str
    # Speakers this policy applies to; empty set = all speakers.
    applies_to: frozenset[str] = frozenset()
    # DENY signals: any match produces a violation...
    patterns: list[re.Pattern] = field(default_factory=list)
    # ...unless an ALLOW exception matches the same turn (e.g. negations such
    # as "returns are NOT guaranteed"). Forbidden for critical policies.
    allow_patterns: list[re.Pattern] = field(default_factory=list)
    rule: Optional[str] = None
    use_pii_detector: bool = False
    # "assumption" = proposed category, not a confirmed Yubi requirement.
    provenance: str = "assumption"

    def applies(self, speaker: str) -> bool:
        return not self.applies_to or speaker in self.applies_to

    def excuses(self, text: str, start: int, end: int, window: int = 64) -> bool:
        """True iff an ALLOW match fully contains the deny span [start, end).

        Containment (not mere overlap or co-occurrence) prevents a benign
        negation elsewhere in the turn from whitelisting a real violation.
        """
        if not self.allow_patterns:
            return False
        lo = max(0, start - window)
        seg = text[lo : min(len(text), end + window)]
        s, e = start - lo, end - lo
        for rx in self.allow_patterns:
            for am in rx.finditer(seg):
                if am.start() <= s and am.end() >= e:
                    return True
        return False

    def first_violation(self, text: str) -> Optional[re.Match]:
        """First deny match in ``text`` that no allow exception excuses."""
        for rx in self.patterns:
            for m in rx.finditer(text):
                if not self.excuses(text, m.start(), m.end()):
                    return m
        return None


@dataclass
class PolicyEngine:
    version: str
    policies: list[PolicyDefinition]
    severity_levels: list[str]
    escalation_threshold: Severity
    default_escalation: str

    # ---- lookups -----------------------------------------------------------
    def categories(self) -> list[str]:
        return sorted({p.category for p in self.policies})

    def by_category(self, category: str) -> Optional[PolicyDefinition]:
        for p in self.policies:
            if p.category == category:
                return p
        return None

    def pattern_policies(self) -> list[PolicyDefinition]:
        return [p for p in self.policies if p.patterns]

    def rule_policies(self) -> list[PolicyDefinition]:
        return [p for p in self.policies if p.rule]

    def severity_for(self, category: str, default: Severity = Severity.MEDIUM) -> Severity:
        p = self.by_category(category)
        return p.severity if p else default

    def escalation_for(self, category: str) -> str:
        p = self.by_category(category)
        return p.escalation if p and p.escalation else self.default_escalation

    def requires_escalation(self, severity: Severity) -> bool:
        return severity >= self.escalation_threshold


def _parse_severity(value: str) -> Severity:
    try:
        return Severity(str(value).strip().lower())
    except ValueError as exc:
        raise PolicyConfigError(f"invalid severity: {value!r}") from exc


def load_policies(path: str | Path | None = None, cfg: AppConfig | None = None) -> PolicyEngine:
    """Load & compile the policy engine. Fail-closed on missing/invalid config."""
    cfg = cfg or get_config()
    p = Path(path) if path else cfg.policy_path()

    if not p.exists():
        if cfg.policy.on_missing_config == "fail_closed":
            raise PolicyConfigError(
                f"policy config missing at {p}; refusing to run with safety "
                "checks disabled (INV-04 fail-closed)."
            )
        return PolicyEngine(
            version="UNVERSIONED", policies=[], severity_levels=[],
            escalation_threshold=Severity.HIGH, default_escalation="human_review_queue",
        )

    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    version = str(data.get("policy_version", "UNVERSIONED"))
    severity_levels = data.get("severity_levels", [s.value for s in Severity])
    escalation_threshold = _parse_severity(data.get("escalation_threshold", "high"))
    default_escalation = str(data.get("default_escalation", "human_review_queue"))

    raw_policies = data.get("policies", [])
    if not isinstance(raw_policies, list) or not raw_policies:
        raise PolicyConfigError("policy config contains no policies (fail-closed).")

    defs: list[PolicyDefinition] = []
    seen_ids: set[str] = set()
    for rp in raw_policies:
        if not isinstance(rp, dict):
            raise PolicyConfigError("policy entry must be a mapping")
        pid = str(rp.get("id", ""))
        if not pid or pid in seen_ids:
            raise PolicyConfigError(f"missing or duplicate policy id: {pid!r}")
        seen_ids.add(pid)
        if not rp.get("category"):
            raise PolicyConfigError(f"{pid}: missing category")
        severity = _parse_severity(rp.get("severity", "medium"))
        try:
            compiled = [re.compile(pat, re.IGNORECASE) for pat in rp.get("patterns", []) or []]
            allow = [re.compile(pat, re.IGNORECASE) for pat in rp.get("allow_patterns", []) or []]
        except re.error as exc:
            raise PolicyConfigError(f"bad regex in {pid}: {exc}") from exc
        if allow and severity == Severity.CRITICAL:
            # Deterministic safety property: no config edit may whitelist a
            # critical violation class.
            raise PolicyConfigError(f"{pid}: allow_patterns are forbidden on critical policies")
        if not compiled and not rp.get("rule") and not rp.get("use_pii_detector"):
            raise PolicyConfigError(f"{pid}: policy has no detection signal (patterns/rule/pii)")
        speakers = rp.get("applies_to_speaker") or []
        if isinstance(speakers, str):
            speakers = [speakers]
        defs.append(
            PolicyDefinition(
                id=pid,
                category=str(rp["category"]),
                description=str(rp.get("description", "")),
                severity=severity,
                escalation=str(rp.get("escalation", default_escalation)),
                applies_to=frozenset(str(s).lower() for s in speakers),
                patterns=compiled,
                allow_patterns=allow,
                rule=rp.get("rule"),
                use_pii_detector=bool(rp.get("use_pii_detector", False)),
                provenance=str(rp.get("provenance", "assumption")),
            )
        )

    return PolicyEngine(
        version=version,
        policies=defs,
        severity_levels=severity_levels,
        escalation_threshold=escalation_threshold,
        default_escalation=default_escalation,
    )
