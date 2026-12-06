"""API-key authentication with role-based access control.

Configuration: ``SENTINEL_API_KEYS="<key>:<role>:<principal>,..."`` where role
is one of ``auditor`` (read), ``reviewer`` (read + submit reviews), ``ingest``
(submit conversations for audit) or ``admin`` (everything).

* Keys are held only as SHA-256 digests and compared in constant time.
* Fail-closed: if no keys are configured, every protected endpoint returns 503
  (the service never runs "open" by accident).
* Raw keys never appear in logs or responses; the principal name is used for
  attribution (e.g. which reviewer made a decision).
"""
from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass
from typing import Callable

from fastapi import Header, HTTPException, Request, status

ROLE_GRANTS = {
    "auditor": {"read"},
    "reviewer": {"read", "review"},
    "ingest": {"ingest"},
    "admin": {"read", "review", "ingest", "admin"},
}


@dataclass(frozen=True)
class Principal:
    name: str
    role: str

    def can(self, perm: str) -> bool:
        return perm in ROLE_GRANTS.get(self.role, set())


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class KeyRing:
    def __init__(self, spec: str | None) -> None:
        self._keys: list[tuple[str, Principal]] = []
        for i, item in enumerate((spec or "").split(",")):
            item = item.strip()
            if not item:
                continue
            parts = item.split(":")
            if len(parts) < 2 or parts[1] not in ROLE_GRANTS or len(parts[0]) < 12:
                raise ValueError(f"invalid SENTINEL_API_KEYS entry #{i} (need key>=12 chars:role)")
            name = parts[2] if len(parts) > 2 and parts[2] else f"{parts[1]}-{i}"
            self._keys.append((_digest(parts[0]), Principal(name, parts[1])))

    @classmethod
    def from_env(cls) -> "KeyRing":
        return cls(os.environ.get("SENTINEL_API_KEYS"))

    @property
    def configured(self) -> bool:
        return bool(self._keys)

    def resolve(self, key: str | None) -> Principal | None:
        if not key:
            return None
        d = _digest(key)
        found = None
        for digest, principal in self._keys:  # constant-time per comparison, no early exit
            if hmac.compare_digest(d, digest):
                found = principal
        return found


def require(perm: str) -> Callable:
    def dep(request: Request, x_api_key: str | None = Header(default=None)) -> Principal:
        ring: KeyRing = request.app.state.keyring
        if not ring.configured:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                "authentication not configured (set SENTINEL_API_KEYS)")
        principal = ring.resolve(x_api_key)
        if principal is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")
        if not principal.can(perm):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"role '{principal.role}' lacks '{perm}'")
        request.state.principal = principal
        return principal
    return dep
