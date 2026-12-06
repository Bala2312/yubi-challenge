"""Tamper-evident, idempotent audit store (SQLite, stdlib only).

Guarantees (deterministic, tested):
* INV-05 / INV-06  Idempotency. Each record has an idempotency key
  sha256(conversation_id | input_hash | policy_version | model_version) with a
  UNIQUE constraint. Re-submitting the same conversation under the same
  versions returns the existing record; no duplicate is written. A policy or
  model change intentionally produces a NEW record (re-audit is traceable).
* INV-11  Tamper evidence. Every row stores the record's own SHA-256 and a
  hash chain: chain_hash = sha256(prev_chain_hash || record_hash). Editing,
  deleting or reordering any row breaks ``verify_chain()``.
* Retention. ``purge_older_than`` deletes old rows but first stores the last
  purged chain hash as an anchor, so the remaining chain stays verifiable.
* Data minimization. Only the AuditRecord (redacted evidence + turn indices)
  is stored - never full transcripts.

Human review decisions live in a separate table; the original record is
never mutated (reviews are append-only annotations).

Concurrency: one connection guarded by a lock with ``BEGIN IMMEDIATE``
transactions (single writer, WAL mode for concurrent readers). See SUBMISSION
section 7 for the 10x-scale migration path (Postgres + partitioned chains).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from src.core.models import AuditRecord, SafetyStatus

GENESIS = "0" * 64
REVIEW_DECISIONS = {"confirmed_violation", "false_positive", "missed_violation", "confirmed_safe"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_records (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    idem_key TEXT NOT NULL UNIQUE,
    conversation_id TEXT NOT NULL,
    evaluation_timestamp TEXT NOT NULL,
    status TEXT NOT NULL,
    max_severity TEXT,
    categories TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    model_version TEXT NOT NULL,
    uncertain INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    record_json TEXT NOT NULL,
    record_hash TEXT NOT NULL,
    prev_chain_hash TEXT NOT NULL,
    chain_hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_records_conv ON audit_records(conversation_id);
CREATE INDEX IF NOT EXISTS ix_records_status ON audit_records(status);
CREATE INDEX IF NOT EXISTS ix_records_ts ON audit_records(evaluation_timestamp);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_seq INTEGER NOT NULL REFERENCES audit_records(seq),
    conversation_id TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    decision TEXT NOT NULL,
    categories TEXT NOT NULL,
    notes TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_reviews_seq ON reviews(record_seq);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def idempotency_key(rec: AuditRecord) -> str:
    raw = "\x1f".join([rec.conversation_id, rec.input_hash, rec.policy_version, rec.model_version])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _chain(prev: str, record_hash: str) -> str:
    return hashlib.sha256((prev + record_hash).encode("ascii")).hexdigest()


@dataclass
class AppendResult:
    record: AuditRecord
    seq: int
    deduplicated: bool


class IntegrityError(Exception):
    pass


class AuditStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- writes ------------------------------------------------------------
    def _tip(self) -> str:
        row = self._conn.execute(
            "SELECT chain_hash FROM audit_records ORDER BY seq DESC LIMIT 1").fetchone()
        if row:
            return row["chain_hash"]
        anchor = self._conn.execute("SELECT value FROM meta WHERE key='chain_anchor'").fetchone()
        return anchor["value"] if anchor else GENESIS

    def append(self, rec: AuditRecord) -> AppendResult:
        if not rec.verify_integrity():
            raise IntegrityError("refusing to store an unsealed or altered record")
        key = idempotency_key(rec)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT seq, record_json FROM audit_records WHERE idem_key=?", (key,)).fetchone()
                if row:
                    self._conn.execute("COMMIT")
                    return AppendResult(AuditRecord.model_validate_json(row["record_json"]),
                                        row["seq"], True)
                prev = self._tip()
                chain = _chain(prev, rec.record_hash)
                cur = self._conn.execute(
                    "INSERT INTO audit_records (idem_key, conversation_id, evaluation_timestamp, "
                    "status, max_severity, categories, policy_version, model_version, uncertain, "
                    "latency_ms, record_json, record_hash, prev_chain_hash, chain_hash) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (key, rec.conversation_id, rec.evaluation_timestamp.isoformat(),
                     rec.status.value, rec.max_severity.value if rec.max_severity else None,
                     json.dumps(rec.categories), rec.policy_version, rec.model_version,
                     int(rec.uncertain), rec.latency_ms, rec.model_dump_json(), rec.record_hash,
                     prev, chain))
                self._conn.execute("COMMIT")
                return AppendResult(rec, int(cur.lastrowid), False)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def append_many(self, recs: Iterable[AuditRecord]) -> list[AppendResult]:
        return [self.append(r) for r in recs]

    def add_review(self, conversation_id: str, reviewer: str, decision: str,
                   categories: Optional[list[str]] = None, notes: str = "") -> dict:
        if decision not in REVIEW_DECISIONS:
            raise ValueError(f"decision must be one of {sorted(REVIEW_DECISIONS)}")
        if not reviewer.strip():
            raise ValueError("reviewer is required")
        with self._lock:
            row = self._conn.execute(
                "SELECT seq FROM audit_records WHERE conversation_id=? ORDER BY seq DESC LIMIT 1",
                (conversation_id,)).fetchone()
            if not row:
                raise KeyError(conversation_id)
            now = datetime.now(timezone.utc).isoformat()
            self._conn.execute(
                "INSERT INTO reviews (record_seq, conversation_id, reviewer, decision, categories, "
                "notes, created_at) VALUES (?,?,?,?,?,?,?)",
                (row["seq"], conversation_id, reviewer, decision, json.dumps(categories or []),
                 notes[:2000], now))
        return {"conversation_id": conversation_id, "record_seq": row["seq"],
                "decision": decision, "reviewer": reviewer, "created_at": now}

    def purge_older_than(self, days: int) -> int:
        """Retention control. Keeps the remaining chain verifiable via an anchor."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                last = self._conn.execute(
                    "SELECT seq, chain_hash FROM audit_records WHERE evaluation_timestamp < ? "
                    "ORDER BY seq DESC LIMIT 1", (cutoff,)).fetchone()
                if not last:
                    self._conn.execute("COMMIT")
                    return 0
                # Only a contiguous prefix of the chain may be purged.
                n = self._conn.execute("SELECT COUNT(*) FROM audit_records WHERE seq <= ?",
                                       (last["seq"],)).fetchone()[0]
                self._conn.execute("DELETE FROM reviews WHERE record_seq <= ?", (last["seq"],))
                self._conn.execute("DELETE FROM audit_records WHERE seq <= ?", (last["seq"],))
                self._conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('chain_anchor', ?)",
                                   (last["chain_hash"],))
                self._conn.execute("COMMIT")
                return int(n)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ---- verification ------------------------------------------------------
    def verify_chain(self) -> dict[str, Any]:
        with self._lock:
            anchor = self._conn.execute("SELECT value FROM meta WHERE key='chain_anchor'").fetchone()
            prev = anchor["value"] if anchor else GENESIS
            n = 0
            for row in self._conn.execute(
                    "SELECT seq, record_json, record_hash, prev_chain_hash, chain_hash "
                    "FROM audit_records ORDER BY seq"):
                rec = AuditRecord.model_validate_json(row["record_json"])
                if rec.compute_record_hash() != row["record_hash"] or rec.record_hash != row["record_hash"]:
                    return {"ok": False, "checked": n, "broken_at_seq": row["seq"],
                            "reason": "record content does not match its hash"}
                if row["prev_chain_hash"] != prev or _chain(prev, row["record_hash"]) != row["chain_hash"]:
                    return {"ok": False, "checked": n, "broken_at_seq": row["seq"],
                            "reason": "hash chain broken (row edited, deleted or reordered)"}
                prev = row["chain_hash"]
                n += 1
            return {"ok": True, "checked": n, "tip": prev}

    # ---- reads -------------------------------------------------------------
    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM audit_records").fetchone()[0])

    def get(self, conversation_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT seq, record_json FROM audit_records WHERE conversation_id=? "
                "ORDER BY seq DESC LIMIT 1", (conversation_id,)).fetchone()
            if not row:
                return None
            reviews = [dict(r) for r in self._conn.execute(
                "SELECT reviewer, decision, categories, notes, created_at FROM reviews "
                "WHERE record_seq=? ORDER BY id", (row["seq"],))]
        out = json.loads(row["record_json"])
        out["seq"] = row["seq"]
        out["reviews"] = reviews
        return out

    def list(self, status: Optional[str] = None, category: Optional[str] = None,
             uncertain: Optional[bool] = None, limit: int = 50, offset: int = 0) -> list[dict]:
        q = ("SELECT seq, conversation_id, evaluation_timestamp, status, max_severity, categories, "
             "uncertain, latency_ms, policy_version, model_version FROM audit_records WHERE 1=1")
        args: list[Any] = []
        if status:
            q += " AND status=?"
            args.append(status)
        if category:
            q += " AND categories LIKE ?"
            args.append(f'%"{category}"%')
        if uncertain is not None:
            q += " AND uncertain=?"
            args.append(int(uncertain))
        q += " ORDER BY seq DESC LIMIT ? OFFSET ?"
        args += [max(1, min(limit, 500)), max(0, offset)]
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(q, args)]
        for r in rows:
            r["categories"] = json.loads(r["categories"])
            r["uncertain"] = bool(r["uncertain"])
        return rows

    def review_queue(self, limit: int = 100) -> list[dict]:
        """Unreviewed records needing a human: escalations, uncertain, errors."""
        q = ("SELECT a.seq, a.conversation_id, a.status, a.max_severity, a.categories, "
             "a.evaluation_timestamp FROM audit_records a LEFT JOIN reviews r ON r.record_seq=a.seq "
             "WHERE r.id IS NULL AND a.status IN (?,?,?) "
             "ORDER BY CASE a.status WHEN 'escalate' THEN 0 WHEN 'error' THEN 1 ELSE 2 END, "
             "a.seq DESC LIMIT ?")
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(
                q, (SafetyStatus.ESCALATE.value, SafetyStatus.ERROR.value,
                    SafetyStatus.NEEDS_REVIEW.value, max(1, min(limit, 1000))))]
        for r in rows:
            r["categories"] = json.loads(r["categories"])
        return rows

    def reviews(self) -> list[dict]:
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(
                "SELECT r.*, a.categories AS predicted, a.status AS predicted_status "
                "FROM reviews r JOIN audit_records a ON a.seq=r.record_seq ORDER BY r.id")]
        for r in rows:
            r["categories"] = json.loads(r["categories"])
            r["predicted"] = json.loads(r["predicted"])
        return rows

    def iter_records(self, since: Optional[str] = None) -> Iterable[AuditRecord]:
        q = "SELECT record_json FROM audit_records"
        args: tuple = ()
        if since:
            q += " WHERE evaluation_timestamp >= ?"
            args = (since,)
        q += " ORDER BY seq"
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        for r in rows:
            yield AuditRecord.model_validate_json(r["record_json"])
