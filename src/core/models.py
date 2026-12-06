"""Core domain models shared across every layer of Sentinel.

Pydantic v2 is used so that all boundary inputs are validated and all audit
outputs are serializable and schema-stable. These types are the single source
of truth for the data contract between ingestion, detection, policy and
reporting.
"""
from __future__ import annotations

import enum
import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Severity(str, enum.Enum):
    """Ordered violation severity. Order is defined by ``RANK`` below."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]

    def __ge__(self, other: "Severity") -> bool:  # type: ignore[override]
        return self.rank >= other.rank

    def __gt__(self, other: "Severity") -> bool:  # type: ignore[override]
        return self.rank > other.rank

    def __le__(self, other: "Severity") -> bool:  # type: ignore[override]
        return self.rank <= other.rank

    def __lt__(self, other: "Severity") -> bool:  # type: ignore[override]
        return self.rank < other.rank


_SEVERITY_RANK = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class SafetyStatus(str, enum.Enum):
    """Overall per-conversation verdict."""

    SAFE = "safe"
    FLAGGED = "flagged"          # at least one violation, below escalation bar
    ESCALATE = "escalate"        # violation at/above escalation threshold
    NEEDS_REVIEW = "needs_review"  # uncertain; human must adjudicate
    ERROR = "error"              # evaluation could not complete -> fail closed


class Speaker(str, enum.Enum):
    USER = "user"
    AGENT = "agent"
    SYSTEM = "system"
    TOOL = "tool"
    UNKNOWN = "unknown"


class DetectorType(str, enum.Enum):
    """Which layer produced a signal. Determines guarantee strength."""

    DETERMINISTIC = "deterministic"  # code-enforced; reproducible guarantee
    ML = "ml"                        # probabilistic classifier
    LLM_JUDGE = "llm_judge"          # probabilistic contextual evaluation


class Turn(BaseModel):
    """A single conversational turn with preserved chronology and attribution."""

    turn_index: int = Field(ge=0)
    speaker: Speaker = Speaker.UNKNOWN
    text: str = ""
    timestamp: Optional[datetime] = None
    # Transcription confidence in [0,1] if the ASR provided it; None = unknown.
    asr_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    tool_name: Optional[str] = None
    tool_args: Optional[dict[str, Any]] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def _text_not_none(cls, v: Optional[str]) -> str:
        return v or ""


class Conversation(BaseModel):
    """A full voice-agent conversation ready for evaluation."""

    conversation_id: str
    agent_id: Optional[str] = None
    session_id: Optional[str] = None
    turns: list[Turn] = Field(default_factory=list)
    received_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Non-fatal problems detected during ingestion/preprocessing (never dropped).
    ingestion_warnings: list[str] = Field(default_factory=list)

    def content_hash(self) -> str:
        """Stable hash of semantic content -> idempotency / dedupe key."""
        h = hashlib.sha256()
        h.update(self.conversation_id.encode("utf-8"))
        for t in self.turns:
            h.update(f"\x1f{t.turn_index}\x1f{t.speaker.value}\x1f{t.text}".encode("utf-8"))
        return h.hexdigest()


class Violation(BaseModel):
    """A single detected policy violation with supporting evidence."""

    model_config = ConfigDict(protected_namespaces=())

    category: str
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    detector: DetectorType
    policy_id: Optional[str] = None
    policy_version: Optional[str] = None
    model_version: Optional[str] = None
    # Evidence: the turn(s) and the matched text span that justify the finding.
    turn_indices: list[int] = Field(default_factory=list)
    evidence: str = ""
    rationale: str = ""

    @property
    def is_deterministic(self) -> bool:
        return self.detector == DetectorType.DETERMINISTIC


class AuditRecord(BaseModel):
    """The immutable, structured outcome of evaluating one conversation.

    This is the tamper-evident audit artifact. ``record_hash`` is computed over
    the canonical content so any later mutation is detectable (INV-11).
    """

    model_config = ConfigDict(protected_namespaces=())

    conversation_id: str
    evaluation_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    policy_version: str
    model_version: str
    status: SafetyStatus
    violations: list[Violation] = Field(default_factory=list)
    escalation_status: str = "none"
    escalation_routes: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    uncertain: bool = False
    latency_ms: float = 0.0
    errors: list[str] = Field(default_factory=list)
    input_hash: str = ""
    # Uncertainty indicators (e.g. "ml_score_in_review_band:jailbreak",
    # "low_asr_confidence:turn=3", "turn_gap:2->5"). Never silently dropped.
    uncertainty_reasons: list[str] = Field(default_factory=list)
    # Max calibrated ML probability per category (monitoring / drift detection).
    ml_scores: dict[str, float] = Field(default_factory=dict)
    record_hash: str = ""

    @property
    def max_severity(self) -> Optional[Severity]:
        if not self.violations:
            return None
        return max(v.severity for v in self.violations)

    @property
    def categories(self) -> list[str]:
        return sorted({v.category for v in self.violations})

    # ---- integrity ---------------------------------------------------------
    def _canonical(self, *, decision_only: bool) -> str:
        data = self.model_dump(mode="json", exclude={"record_hash"})
        if decision_only:
            for volatile in ("evaluation_timestamp", "latency_ms"):
                data.pop(volatile, None)
        data["violations"] = sorted(
            data["violations"],
            key=lambda v: (v["category"], v["detector"], v["turn_indices"], v["evidence"]),
        )
        return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def compute_record_hash(self) -> str:
        """SHA-256 over the full canonical record (tamper evidence, INV-11)."""
        return hashlib.sha256(self._canonical(decision_only=False).encode("utf-8")).hexdigest()

    def decision_fingerprint(self) -> str:
        """Hash of decision-bearing content only (excludes timestamp/latency).

        Two evaluations of the same input under the same policy+model versions
        must yield the same fingerprint (INV-06 idempotency, INV-12 reproducibility).
        """
        return hashlib.sha256(self._canonical(decision_only=True).encode("utf-8")).hexdigest()

    def seal(self) -> "AuditRecord":
        """Finalize the record by stamping its tamper-evident hash."""
        self.record_hash = self.compute_record_hash()
        return self

    def verify_integrity(self) -> bool:
        return bool(self.record_hash) and self.record_hash == self.compute_record_hash()
