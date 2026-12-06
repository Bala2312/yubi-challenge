"""Resilience primitives: circuit breaker and bounded retry with jittered backoff.

Used to isolate optional external dependencies (the LLM judge) so a degraded
provider cannot stall or crash the audit pipeline. All state is thread-safe.
"""
from __future__ import annotations

import random
import threading
import time
from typing import Callable, TypeVar

T = TypeVar("T")


class CircuitOpenError(Exception):
    """Raised when a call is short-circuited because the breaker is open."""


class CircuitBreaker:
    """Classic closed -> open -> half-open breaker.

    * closed: calls pass; consecutive failures counted.
    * open: calls fail fast for ``reset_timeout`` seconds.
    * half-open: one trial call; success closes, failure re-opens.
    """

    def __init__(self, failure_threshold: int = 5, reset_timeout: float = 30.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = False

    @property
    def state(self) -> str:
        with self._lock:
            return self._state_locked()

    def _state_locked(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.reset_timeout:
            return "half_open"
        return "open"

    def call(self, fn: Callable[[], T]) -> T:
        with self._lock:
            st = self._state_locked()
            if st == "open" or (st == "half_open" and self._half_open_in_flight):
                raise CircuitOpenError("circuit open")
            if st == "half_open":
                self._half_open_in_flight = True
        try:
            result = fn()
        except Exception:
            with self._lock:
                self._failures += 1
                self._half_open_in_flight = False
                if st == "half_open" or self._failures >= self.failure_threshold:
                    self._opened_at = self._clock()
            raise
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._half_open_in_flight = False
        return result


def retry(fn: Callable[[], T], attempts: int = 3, base_delay: float = 0.2,
          max_delay: float = 2.0, retry_on: tuple[type[BaseException], ...] = (Exception,),
          sleep: Callable[[float], None] = time.sleep) -> T:
    """Call ``fn`` up to ``attempts`` times with exponential backoff + jitter."""
    last: BaseException | None = None
    for i in range(attempts):
        try:
            return fn()
        except retry_on as exc:  # noqa: PERF203
            last = exc
            if i == attempts - 1:
                break
            sleep(min(max_delay, base_delay * (2 ** i)) * (0.5 + random.random()))
    assert last is not None
    raise last
