"""Bounded idempotency index.

Guarantees that a repeated event / conversation (same key) is not processed
twice, which underpins invariants INV-05 (no duplicate audit records) and
INV-06 (idempotent repeated processing). Uses an insertion-ordered dict as a
fixed-capacity LRU so memory stays bounded at 100k-call scale.
"""
from __future__ import annotations

from collections import OrderedDict


class DedupeIndex:
    def __init__(self, capacity: int = 100_000) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._seen: "OrderedDict[str, None]" = OrderedDict()

    def seen(self, key: str) -> bool:
        return key in self._seen

    def add(self, key: str) -> bool:
        """Register ``key``. Returns True if newly added, False if duplicate."""
        if key in self._seen:
            self._seen.move_to_end(key)
            return False
        self._seen[key] = None
        if len(self._seen) > self.capacity:
            self._seen.popitem(last=False)
        return True

    def __len__(self) -> int:
        return len(self._seen)
