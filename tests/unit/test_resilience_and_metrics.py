import numpy as np
import pytest

from src.core.resilience import CircuitBreaker, CircuitOpenError, retry
from src.models.metrics import expected_calibration_error, f_beta
from src.monitoring.drift import psi
from src.monitoring.feedback import feedback_report, wilson


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def boom():
    raise RuntimeError("x")


def test_circuit_breaker_lifecycle():
    clk = Clock()
    cb = CircuitBreaker(failure_threshold=2, reset_timeout=10, clock=clk)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            cb.call(boom)
    assert cb.state == "open"
    with pytest.raises(CircuitOpenError):
        cb.call(lambda: 1)
    clk.t = 11
    assert cb.state == "half_open"
    assert cb.call(lambda: 42) == 42
    assert cb.state == "closed"


def test_half_open_failure_reopens():
    clk = Clock()
    cb = CircuitBreaker(failure_threshold=1, reset_timeout=5, clock=clk)
    with pytest.raises(RuntimeError):
        cb.call(boom)
    clk.t = 6
    with pytest.raises(RuntimeError):
        cb.call(boom)
    assert cb.state == "open"


def test_retry_eventually_succeeds_and_gives_up():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError
        return "ok"
    assert retry(flaky, attempts=3, sleep=lambda s: None) == "ok"
    with pytest.raises(RuntimeError):
        retry(boom, attempts=2, sleep=lambda s: None)


def test_ece_zero_for_perfect_calibration():
    p = np.array([0.0] * 50 + [1.0] * 50)
    y = np.array([0] * 50 + [1] * 50)
    assert expected_calibration_error(y, p) == pytest.approx(0.0)
    assert expected_calibration_error(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_f_beta_weights_recall():
    assert f_beta(0.5, 1.0, 2.0) > f_beta(1.0, 0.5, 2.0)


def test_psi_and_wilson():
    assert psi({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}) == pytest.approx(0.0, abs=1e-6)
    assert psi({"a": 0.9, "b": 0.1}, {"a": 0.1, "b": 0.9}) > 0.2
    w = wilson(8, 10)
    assert w["lo"] < 0.8 < w["hi"] and wilson(0, 0)["estimate"] is None


def test_feedback_report_precision_and_misses():
    reviews = [
        {"decision": "confirmed_violation", "predicted": ["jailbreak"], "categories": []},
        {"decision": "false_positive", "predicted": ["jailbreak"], "categories": []},
        {"decision": "missed_violation", "predicted": [], "categories": ["pii_leakage"]},
    ]
    rep = feedback_report(reviews)
    assert rep["observed_precision"]["estimate"] == 0.5
    assert rep["missed_violations_reported"] == {"pii_leakage": 1}
