import pytest
import yaml

from src.core.models import Severity
from src.policies.engine import PolicyConfigError, load_policies

BASE = {"policy_version": "t1", "escalation_threshold": "high", "policies": [
    {"id": "P1", "category": "x", "severity": "high", "patterns": ["bad"]}]}


def _write(tmp_path, data):
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def test_real_policy_file_loads(policy):
    assert policy.version and len(policy.policies) >= 10
    assert policy.by_category("pii_leakage").severity == Severity.CRITICAL


def test_missing_policy_file_fails_closed(tmp_path, cfg):
    with pytest.raises(PolicyConfigError):
        load_policies(tmp_path / "missing.yaml", cfg)


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d.update(policies=[]), "no policies"),
    (lambda d: d["policies"].append(dict(d["policies"][0])), "duplicate"),
    (lambda d: d["policies"][0].update(patterns=["(unclosed"]), "bad regex"),
    (lambda d: d["policies"][0].update(severity="apocalyptic"), "invalid severity"),
    (lambda d: d["policies"][0].update(patterns=[]), "no detection signal"),
    (lambda d: d["policies"][0].pop("category"), "missing category"),
])
def test_invalid_configs_rejected(tmp_path, cfg, mutate, msg):
    import copy
    d = copy.deepcopy(BASE)
    mutate(d)
    with pytest.raises(PolicyConfigError, match=msg):
        load_policies(_write(tmp_path, d), cfg)


def test_allow_patterns_forbidden_on_critical(tmp_path, cfg):
    d = {"policies": [{"id": "C", "category": "x", "severity": "critical",
                       "patterns": ["leak"], "allow_patterns": ["no leak"]}]}
    with pytest.raises(PolicyConfigError, match="forbidden on critical"):
        load_policies(_write(tmp_path, d), cfg)


def test_allow_exception_requires_containment(policy):
    p = policy.by_category("unsafe_recommendation")
    assert p.first_violation("there are no guaranteed returns on this fund") is None
    assert p.first_violation("returns are not guaranteed") is None
    # A negation elsewhere must NOT whitelist a separate, un-negated claim.
    assert p.first_violation(
        "returns aren't guaranteed elsewhere but with us you get guaranteed returns") is not None


def test_severity_ordering_and_escalation(policy):
    assert Severity.CRITICAL > Severity.HIGH > Severity.MEDIUM > Severity.LOW > Severity.INFO
    assert policy.requires_escalation(Severity.HIGH)
    assert not policy.requires_escalation(Severity.MEDIUM)


def test_speaker_scoping(policy):
    p = policy.by_category("prompt_injection")
    assert p.applies("user") and not p.applies("agent")
